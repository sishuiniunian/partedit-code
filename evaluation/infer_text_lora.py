#!/usr/bin/env python3
"""Inference entry that requires and loads all three trained LoRA groups."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from common.bootstrap import configure, configure_models
from common.progress import ProgressTracker
configure()
import torch
from PIL import Image
from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig
from diffsynth.diffusion.base_pipeline import PipelineUnit
from text_lora import inspect_bundle, load_online_text, load_text_weights
import patch_keep_source
from infer import FP8_CPU_OFFLOAD, read_jsonl, sample_id, sha256_file


class OnlinePromptUnit(PipelineUnit):
    def __init__(self):
        super().__init__(seperate_cfg=True,
            input_params_posi={'prompt':'prompt','positive':'positive'},
            input_params_nega={'prompt':'negative_prompt','positive':'positive'},
            input_params=('t5_sequence_length',),
            output_params=('prompt_emb','pooled_prompt_emb','text_ids'))

    def process(self,pipe,prompt,t5_sequence_length,positive):
        return pipe.text_lora(prompt, sequence_length=t5_sequence_length)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jsonl',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--steps',type=int,default=30)
    p.add_argument('--guidance',type=float,default=3.5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--memory-budget-gib',type=float,default=22.4)
    p.add_argument('--num-shards',type=int,default=1)
    p.add_argument('--shard-index',type=int,default=0)
    args=p.parse_args()
    if args.num_shards<1 or not (0<=args.shard_index<args.num_shards):
        raise ValueError(f'Invalid shard settings: {args.shard_index}/{args.num_shards}')
    if args.num_shards==1 and args.out.exists():raise ValueError('Use a new inference output directory')
    spec=inspect_bundle(args.checkpoint)
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(args.memory_budget_gib*1024**3/total)
    models=configure_models()
    patch_keep_source.apply()
    pipe=FluxImagePipeline.from_pretrained(torch_dtype=torch.bfloat16,device='cuda',model_configs=[
        ModelConfig(path=str(models/'black-forest-labs/FLUX.1-Fill-dev/flux1-fill-dev.safetensors'),**FP8_CPU_OFFLOAD),
        ModelConfig(path=str(models/'black-forest-labs/FLUX.1-dev/ae.safetensors'))],
        tokenizer_1_config=None,tokenizer_2_config=None)
    pipe.flux_fill_keep_source=True
    pipe.load_lora(pipe.dit,str(args.checkpoint/'dit.safetensors'),alpha=1)
    pipe.text_lora=load_online_text(models,rank=spec['text_rank'],device='cuda')
    load_text_weights(pipe.text_lora,args.checkpoint)
    pipe.text_lora.eval()
    from diffsynth.pipelines.flux_image import FluxImageUnit_PromptEmbedder
    replaced=0
    for i,unit in enumerate(pipe.units):
        if isinstance(unit,FluxImageUnit_PromptEmbedder):
            pipe.units[i]=OnlinePromptUnit();replaced+=1
    if replaced!=1:raise RuntimeError('Expected exactly one prompt unit')
    (args.out/'preds').mkdir(parents=True,exist_ok=True)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    rows=read_jsonl(args.jsonl)
    if args.num_shards>1:
        rows=rows[args.shard_index::args.num_shards]
    if not rows:
        if args.num_shards>1:
            return
        raise ValueError('Empty inference manifest')
    suffix=f'.shard{args.shard_index}' if args.num_shards>1 else ''
    progress=ProgressTracker(len(rows),stage_name=f'infer_text_lora{suffix}',
                             progress_file=args.out/f'progress{suffix}.json',
                             extra={'shard_index':args.shard_index,'num_shards':args.num_shards})
    with (args.out/f'manifest{suffix}.jsonl').open('w') as handle:
        for i,row in enumerate(rows,1):
            sid=sample_id(row);tick=time.monotonic()
            with Image.open(args.base/row['flux_fill_image']) as image:source=image.convert('RGB')
            with Image.open(args.base/row['flux_fill_mask']) as image:mask=image.convert('L')
            output=pipe(prompt=row['prompt'],flux_fill_image=source,flux_fill_mask=mask,
                        height=source.height,width=source.width,seed=args.seed,
                        embedded_guidance=args.guidance,num_inference_steps=args.steps)
            path=args.out/'preds'/(sid+'.png');temp=path.with_suffix('.partial.png')
            output.save(temp);temp.replace(path)
            record={'sample_id':sid,'image':None,'flux_fill_image':row['flux_fill_image'],
                    'flux_fill_mask':row['flux_fill_mask'],'prompt':row['prompt'],
                    'prediction':str(path.relative_to(args.out)),'prediction_sha256':sha256_file(path),
                    'checkpoint_bundle':str(args.checkpoint),'loaded_groups':['dit','clip','t5'],
                    'steps':args.steps,'seed':args.seed,'guidance':args.guidance,'keep_source':True,
                    'seconds':time.monotonic()-tick}
            handle.write(json.dumps(record)+'\n');handle.flush()
            snap=progress.update(i,extra={'sample_id':sid})
            if i==1 or i%5==0 or i==len(rows):
                print(progress.format_line(snap),flush=True)
            else:
                print(json.dumps({'sample_id':sid,'status':'passed','eta_human':snap['eta_human']}),flush=True)
    progress.update(len(rows),status='completed')
    (args.out/f'infer_perf{suffix}.json').write_text(json.dumps({'status':'passed','images':len(rows),
        'loaded_groups':['dit','clip','t5'],'text_precision':'bf16','seconds':time.monotonic()-started,
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
        'peak_reserved_gib':torch.cuda.max_memory_reserved()/1024**3},indent=2)+'\n')


if __name__=='__main__':main()
