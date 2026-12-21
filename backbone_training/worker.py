"""torchrun entry point. All ranks keep their own frozen weights. Reduce adapter gradients only."""
import datetime,fcntl,json,math,os,sys,time,traceback
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from backends import SD,ds_load,encode_ds,inputs,infer_ds,loss_ds,JOBS
from data import rows

rank=int(os.getenv('LOCAL_RANK',0))
world=int(os.getenv('WORLD_SIZE',1))
job,stage=sys.argv[1:]
if job not in JOBS or stage not in ('encode','train'): raise ValueError(sys.argv)
key=job.split('_')[0]
sd=key.startswith('sd')
run=Path(os.environ['RUN'])
logdir=run/'logs'
logdir.mkdir(exist_ok=True,parents=True)
size=int(os.getenv('SIDE','512'))
epochs=int(os.getenv('EPOCHS',5))
if size<256 or size%32: raise ValueError('SIDE must be a multiple of 32 >=256')
steps=int(os.getenv('STEPS',30))
batch=int(os.getenv('GLOBAL_BATCH',8))
limit=int(os.getenv('LIMIT',0))
seed=int(os.getenv('SEED',42))
lorank=int(os.getenv('LORA_RANK',32))
lr=float(os.getenv('LR','0.0001'))
splits=['train','b150','real']
start=time.monotonic()
cfg=dict(job=job,side=size,epochs=epochs,steps=steps,global_batch=batch,world=world,seed=seed,rank=lorank,
         lr=lr,limit=limit,train_limit=int(os.getenv('TRAIN_LIMIT',limit)),precision='NF4' if key in ('kontext','q2511') else 'BF16',
         act_offload='1' if (os.getenv('ACT_OFFLOAD')=='1') else '0',models=os.environ['MODELS'],protocol=1)

def log(event,**info):
    line=dict(time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),elapsed=round(time.monotonic()-start,2),
              stage=stage,job=job,local_rank=rank,event=event,**info)
    if torch.cuda.is_initialized():
        line.update(allocated_MiB=round(torch.cuda.memory_allocated()/2**20),
                    reserved_MiB=round(torch.cuda.memory_reserved()/2**20),peak_MiB=round(torch.cuda.max_memory_reserved()/2**20))
    txt=json.dumps(line,ensure_ascii=False)
    with (logdir/f'rank{rank}.jsonl').open('a') as f:f.write(txt+'\n')
    p=logdir/f'status{rank}.json'
    p.with_suffix('.tmp').write_text(txt+'\n')
    p.with_suffix('.tmp').replace(p)
    if rank==0 or event in ('error','ready','finished'):
        try: print(txt,flush=True)
        except BrokenPipeError: pass

def sample_gpu():
    try:
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        device=getattr(torch.cuda.get_device_properties(rank),'uuid',None)
        if device:
            device='GPU-'+str(device).removeprefix('GPU-')
        else:
            device=visible.split(',')[rank] if visible else str(rank)
        raw=subprocess.check_output(['nvidia-smi','-i',device,
            '--query-gpu=utilization.gpu,memory.used,power.draw',
            '--format=csv,noheader,nounits'],text=True,timeout=6)
        util,used,power=raw.strip().split(',')
        log('gpu',utilization_pct=int(util),device_used_MiB=int(used),watts=power.strip())
        if int(used)>23552:
            raise MemoryError('Device usage exceeds 23 GiB. Recheck co-tenants and lower SIDE.')
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        log('telemetry_warning',message=str(exc))

def progress(event,i,n,t0,**kw):
    if (i==1 or i%int(os.getenv('GPU_LOG_EVERY','25'))==0): sample_gpu()
    rate=i/max(time.monotonic()-t0,1e-6)
    log(event,done=i,total=n,percent=round(i*100/n,2),per_second=round(rate,4),eta_minutes=round((n-i)/rate/60,2),**kw)

@contextmanager
def loading():
    # Serialize heavy CPU model materialization; lock is released after GPU placement.
    log('waiting_for_host_RAM')
    with (run/f"load{rank%int(os.getenv('LOAD_PARALLEL',1))}.lock").open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        log('loading',model=key)
        yield

def move(x,dev):
    if isinstance(x,torch.Tensor):return x.to(dev,non_blocking=True)
    if isinstance(x,dict):return {k:move(v,dev) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(move(v,dev) for v in x)
    return x

def store(data,path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)

def cache(split,row):
    return run/'cache'/split/(row['sample_id']+'.pt')

def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def encode(parts):
    tasks=[(s,r) for s in splits for r in parts[s][rank::world] if not cache(s,r).exists()]
    log('pending',samples=len(tasks))
    if not tasks:return
    with loading():
        p=SD(key,True,0) if sd else ds_load(key,True,0)
    log('ready')
    t=time.monotonic()
    for i,(split,r) in enumerate(tasks,1):
        example=inputs(r,size,job,split=='train')
        d=p.encode(example) if sd else encode_ds(p,key,example)
        if split!='train' and (d.get('gt') is not None or d.get('input_latents') is not None):
            raise ValueError('Target leakage')
        path=cache(split,r)
        path.parent.mkdir(parents=True,exist_ok=True)
        store(move(d,'cpu'),path)
        if i==1 or i%10==0 or i==len(tasks):
            progress('encoding',i,len(tasks),t,split=split,id=r['sample_id'],cache_bytes=path.stat().st_size)

def sync_grad(params):
    # Fixed order even when conditional branches leave some gradients unused.
    if world==1:return
    for j in range(0,len(params),32):
        group=params[j:j+32]
        buf=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).flatten() for v in group])
        if world>1:dist.all_reduce(buf)
        buf.div_(world)
        for v,g in zip(group,buf.split([v.numel() for v in group])):v.grad=g.view_as(v)

def train(parts):
    if batch%world or not batch:raise ValueError('GLOBAL_BATCH must be divisible by GPU count')
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(hours=3))
    with loading():
        p=SD(key,False,lorank) if sd else ds_load(key,False,lorank)
    named={k:v for k,v in p.dit.named_parameters() if v.requires_grad}
    params=list(named.values())
    if not params:raise ValueError('No trainable layers')
    log('ready',parameters=sum(v.numel() for v in params),layers=len(params)//2)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=.01,fused=True)
    cp=run/'latest.pt'
    done=0
    if cp.exists():
        state=read(cp)
        if set(state['weights'])!=set(named) or state['config']!=cfg:raise ValueError('Incompatible checkpoint')
        with torch.no_grad():
            for k,v in named.items():v.copy_(state['weights'][k])
        opt.load_state_dict(state['optimizer'])
        for st in opt.state.values():
            for sk,sv in list(st.items()):
                if isinstance(sv,torch.Tensor): st[sk]=sv.to('cuda',non_blocking=True)
        done=state['step']
        log('resume',step=done)
        del state
    if world>1:
        for v in params:dist.broadcast(v.data,0)
    n=len(parts['train'])
    per=math.ceil(n/batch)
    total=epochs*per
    accum=batch//world
    t=time.monotonic()
    io_pool=ThreadPoolExecutor(max_workers=2)
    try:
      for epoch in range(done//per,epochs):
        order=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        order=(order*math.ceil(per*batch/n))[:per*batch]
        b_start=max(0,done-epoch*per)
        def _submit_batch(b_idx):
            futs=[]
            for j in range(accum):
                idx=b_idx*batch+j*world+rank
                r=parts['train'][order[idx]]
                futs.append((idx,r,io_pool.submit(read,cache('train',r))))
            return futs
        next_futs=_submit_batch(b_start) if b_start<per else None
        for b in range(b_start,per):
            cur_futs=next_futs
            next_futs=_submit_batch(b+1) if b+1<per else None
            step=epoch*per+b+1
            opt.zero_grad(set_to_none=True)
            tick=time.monotonic()
            value=torch.zeros((),device='cuda')
            ids=[]
            for idx,r,fut in cur_futs:
                torch.manual_seed(seed+epoch*per*batch+idx)
                ids.append(r['sample_id'])
                data=move(fut.result(),'cuda')
                loss=(p.loss(data) if sd else loss_ds(p,data,key))/accum
                loss.backward()
                value+=loss.detach()
            if not any(v.grad is not None for v in params):raise RuntimeError('No adapter gradient')
            sync_grad(params)
            if world>1:dist.all_reduce(value)
            avg=value.item()/world
            if not math.isfinite(avg):raise ValueError('Nonfinite loss')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
            opt.step()
            torch.cuda.synchronize()
            dt=time.monotonic()-tick
            progress('training',step-done,total-done,t,step=step,total_steps=total,epoch=epoch+1,epochs=epochs,
                     batch=b+1,batches=per,ids=ids,loss=avg,grad_norm=norm,lr=lr,seconds=round(dt,3),images_sec=round(batch/dt,3))
            if rank==0 and (step%int(os.getenv('SAVE_EVERY','200'))==0 or b+1==per):
                weights={k:v.detach().cpu() for k,v in named.items()}
                store(dict(config=cfg,step=step,optimizer=move(opt.state_dict(),'cpu'),weights=weights),cp)
                if b+1==per:
                    file=run/f'ep{epoch+1}.safetensors'
                    save_file(weights,str(file.with_suffix('.tmp')))
                    file.with_suffix('.tmp').replace(file)
                log('checkpoint',step=step,path=str(cp))
            stop_at=int(os.getenv('STOP_AFTER_STEPS','0'))
            if stop_at and step>=stop_at:
                log('stopped_early',step=step)
                if world>1:
                    dist.barrier(device_ids=[rank])
                    dist.destroy_process_group()
                return
    finally:
        io_pool.shutdown(wait=True)
    if world>1:dist.barrier(device_ids=[rank])
    del opt
    for v in params:v.grad=None
    torch.cuda.empty_cache()
    for split in splits[1:]:
        out=run/split
        out.mkdir(exist_ok=True)
        tasks=parts[split][rank::world]
        t=time.monotonic()
        for i,r in enumerate(tasks,1):
            file=out/(r['sample_id']+'.png')
            if file.exists():continue
            data=move(read(cache(split,r)),'cuda')
            img=p.infer(data,steps) if sd else infer_ds(p,key,data,steps)
            img.save(file.with_suffix('.tmp'),format='PNG')
            file.with_suffix('.tmp').replace(file)
            progress('predict',i,len(tasks),t,split=split,id=r['sample_id'])
    if world>1:dist.destroy_process_group()

def main():
    torch.cuda.set_device(rank)
    free,total=torch.cuda.mem_get_info()
    gib=2**30
    cap=min(float(os.getenv('CAP_GIB',21)),21.5,free/gib-2)
    if cap<18:raise RuntimeError(f'GPU {rank} only {free/gib:.2f} GiB free')
    torch.cuda.set_per_process_memory_fraction(cap*gib/total,rank)
    torch.manual_seed(seed)
    log('start',gpu=torch.cuda.get_device_name(),free_GiB=free/gib,cap_GiB=cap,config=cfg)
    config=run/'config.json'
    with (run/'config.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if config.exists() and json.loads(config.read_text())!=cfg:raise ValueError('Change TAG for a new configuration')
        config.write_text(json.dumps(cfg,indent=2))
    parts={s:rows(s)[:(cfg['train_limit'] if s=='train' else limit) or None] for s in splits}
    log('manifest',counts={s:len(v) for s,v in parts.items()})
    if any(x<1 for x in (epochs,steps,lorank,batch)):raise ValueError('positive parameters required')
    if stage=='encode':encode(parts)
    else:train(parts)
    log('finished')

if __name__=='__main__':
    try:main()
    except Exception:
        log('error',traceback=traceback.format_exc())
        raise
