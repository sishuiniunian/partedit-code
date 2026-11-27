#!/usr/bin/env python3
"""Bounded single-GPU SCA-V1 training with full state continuation.

Only uses an explicitly verified cache subset. Does not load text encoders.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.bootstrap import configure, configure_models
configure()
import torch
from accelerate.utils import set_seed
from safetensors.torch import save_file
from checkpoints import trainable_state,save_state,restore_state
import train as existing
import patch_part_edit_modules as modules


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def export_weights(model,path):
    raw={name.removeprefix('pipe.dit.'):tensor for name,tensor in trainable_state(model).items()}
    extra={k:v for k,v in raw.items() if k.startswith('x_embedder.color_mlp.')}
    lora=existing.flux_train.convert_lora_format({k:v for k,v in raw.items() if k not in extra})
    partial=path.with_suffix('.partial')
    save_file({**lora,**extra},str(partial))
    os.replace(partial,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-updates',type=int,required=True)
    parser.add_argument('--save-at',type=int,nargs='*',default=[])
    parser.add_argument('--resume-state',type=Path)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--rank',type=int,default=32)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--memory-budget-gib',type=float,default=22)
    parser.add_argument('--method',choices=['sca_v1','rgb_precolor'],default='sca_v1')
    parser.add_argument('--uncheckpointed-single-blocks',type=int,default=0)
    parser.add_argument('--profile-only',action='store_true',help='Perform real updates without writing checkpoints; skip base hashing')
    args=parser.parse_args()
    if int(os.environ.get('WORLD_SIZE','1'))!=1:raise ValueError('Full-state cached runner currently supports one process only')
    if args.profile_only and args.resume_state:raise ValueError('Profiling cannot resume training')
    if args.max_updates<1 or args.output.exists():raise ValueError('Use positive updates and a new output directory')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    total=torch.cuda.get_device_properties(0).total_memory
    free,_=torch.cuda.mem_get_info()
    budget=int(args.memory_budget_gib*1024**3)
    if budget>=total or free<budget+1024**3:raise RuntimeError('Insufficient free VRAM for requested budget plus reserve')
    torch.cuda.set_per_process_memory_fraction(budget/total)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    set_seed(args.seed)
    model_root=configure_models()
    provenance=json.loads((args.cache/'cache_manifest.json').read_text())
    if provenance.get('validation')!='vae_and_mask_verified':raise ValueError('Use a verified cache subset')
    if provenance.get('method','sca_v1')!=args.method:raise ValueError('Cache method mismatch')
    files=[args.cache/item['file'] for item in provenance['samples']]
    hashes=[digest(p) for p in files]
    if hashes!=[s['sha256'] for s in provenance['samples']]:raise ValueError('Cache content changed')
    base=model_root/'black-forest-labs/FLUX.1-Fill-dev/flux1-fill-dev.safetensors'
    print('Hashing frozen base model for resume identity...',flush=True)
    contract={'kind':args.method+'_cached_single_gpu','uncheckpointed_single_blocks':args.uncheckpointed_single_blocks,'precolor_mode':provenance.get('precolor_mode'),'seed':args.seed,'rank':args.rank,'lr':args.lr,
              'cache_hashes':hashes,'base_sha256':None if args.profile_only else digest(base),'torch':torch.__version__,
              'module_sha256':digest(ROOT/'training/patch_part_edit_modules.py'),
              'checkpoint_code_sha256':digest(ROOT/'training/checkpoints.py'),
              'trainer_sha256':digest(Path(__file__)),'targets':existing.__dict__.get('TARGET_MODULES','attention_ffn_norm'),
              'scheduler':'constant_factor_1','data_order':'round_robin_by_completed_update','world_size':1}
    spec='black-forest-labs/FLUX.1-Fill-dev:flux1-fill-dev.safetensors'
    targets='a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,a_to_out,b_to_out,proj_out,norm.linear,norm1_a.linear,norm1_b.linear,to_qkv_mlp'
    contract['targets']=targets
    model=existing.flux_train.FluxTrainingModule(model_id_with_origin_paths=spec,
        tokenizer_1_path=str(model_root/'black-forest-labs/FLUX.1-dev/tokenizer'),
        tokenizer_2_path=str(model_root/'black-forest-labs/FLUX.1-dev/tokenizer_2'),
        lora_base_model='dit',lora_target_modules=targets,lora_rank=args.rank,
        use_gradient_checkpointing=True,fp8_models=spec,task='sft:train',device='cuda')
    model.pipe.flux_fill_keep_source=True
    if args.method=='sca_v1':
        modules.attach_modules_to_pipe(model.pipe,use_spatial_color_cond=True,add_preprocess_units=False,trainable=True)
        model.pipe.units.append(modules.PartEditSpatialColorUnit(strict=True))
    from memory_policy import install_checkpoint_policy
    policy=install_checkpoint_policy(model.pipe.dit,args.uncheckpointed_single_blocks)
    model.train()
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=0.01)
    scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer,factor=1.0,total_iters=1)
    step=restore_state(args.resume_state,model,optimizer,scheduler,contract) if args.resume_state else 0
    if step>=args.max_updates:raise ValueError('Resume step must be below max-updates')
    args.output.mkdir(parents=True)
    original_adapter={k:v for k,v in trainable_state(model).items() if 'color_mlp' in k}
    counts={group:sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and (('color_mlp' in n)==(group=='adapter')))
            for group in ('adapter','lora')}
    if args.method=='sca_v1' and (counts['adapter']!=396800 or model.pipe.dit.x_embedder.in_dim!=3):
        raise RuntimeError('SCA-V1 adapter shape/parameter count mismatch')
    if args.method=='rgb_precolor' and counts['adapter']!=0:raise RuntimeError('Unexpected color adapter in pixel baseline')
    initial_lora_b=sum(float(p.detach().float().abs().sum()) for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n)
    torch.cuda.reset_peak_memory_stats()
    logs=[];started=time.time()
    while step<args.max_updates:
        index=step%len(files)
        inputs=torch.load(files[index],map_location='cpu',weights_only=False)
        inputs=copy.deepcopy(inputs)
        inputs[0].update(rand_device=torch.device('cuda'),use_gradient_checkpointing=True,use_gradient_checkpointing_offload=False)
        optimizer.zero_grad(set_to_none=True)
        loss=model({},inputs=inputs)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        loss.backward()
        grads={}
        for group in (('adapter','lora') if args.method=='sca_v1' else ('lora',)):
            values=[p.grad.float().square().sum() for n,p in model.named_parameters()
                    if p.requires_grad and p.grad is not None and (('color_mlp' in n)==(group=='adapter'))]
            norm=torch.stack(values).sum().sqrt().item() if values else 0.0
            if not 0<norm<float('inf'):raise RuntimeError(f'{group} has zero/nonfinite aggregate gradient')
            grads[group]=norm
        optimizer.step();scheduler.step();step+=1
        record={'step':step,'sample_index':index,'loss':float(loss.detach()),'gradient_norms':grads,'lr':optimizer.param_groups[0]['lr']}
        logs.append(record)
        with (args.output/'loss.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if not args.profile_only and (step in args.save_at or step==args.max_updates):
            save_state(args.output/f'state-{step}.pt',model,optimizer,scheduler,step,contract)
            export_weights(model,args.output/f'step-{step}.safetensors')
    current=trainable_state(model)
    changed=any(not torch.equal(v,current[k]) for k,v in original_adapter.items())
    if args.method=='sca_v1' and not changed:raise RuntimeError('Adapter weights did not change')
    final_lora_b=sum(float(p.detach().float().abs().sum()) for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n)
    if initial_lora_b==final_lora_b:raise RuntimeError('LoRA B weights did not change')
    report={'status':'passed','completed_updates':step,'updates_this_process':len(logs),
            'resumed_from':str(args.resume_state) if args.resume_state else None,
            'trainable_parameters':counts,'method':args.method,'memory_policy':policy,'lora_changed':True,
            'adapter_input_dim':model.pipe.dit.x_embedder.in_dim if args.method=='sca_v1' else None,
            'shading_condition_enabled':False,'adapter_changed':changed if args.method=='sca_v1' else None,'profile_only':args.profile_only,
            'memory_budget_gib':args.memory_budget_gib,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
            'peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3,'seconds':time.time()-started,
            'contract':contract,'losses':[r['loss'] for r in logs]}
    (args.output/'training_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','completed_updates','peak_allocated_gib')},indent=2),flush=True)


if __name__=='__main__':main()
