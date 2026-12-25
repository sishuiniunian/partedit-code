"""torchrun entry point. All ranks keep their own frozen weights. Reduce adapter gradients only."""
import datetime,fcntl,json,math,os,sys,time,traceback
from pathlib import Path
import gc
from runtime import ActivationBudget, batch_order, cap_gib, check_device, host_available, GIB, MIB
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from backends import input_size,native_canvas,use_nf4,SD,ds_load,encode_ds,inputs,infer_ds,loss_ds,JOBS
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
size=os.getenv('SIDE','native')
if size!='native':size=int(size)
if size=='native' and (key=='q2511' or job=='q21_swatch'):
    os.environ.setdefault('ACT_OFFLOAD','1')
epochs=int(os.getenv('EPOCHS',5))
if size!='native' and (size<256 or size%32): raise ValueError('SIDE must be a multiple of 32 >=256')
steps=int(os.getenv('STEPS',30))
batch=int(os.getenv('GLOBAL_BATCH',8))
limit=int(os.getenv('LIMIT',0))
seed=int(os.getenv('SEED',42))
lorank=int(os.getenv('LORA_RANK',32))
lr=float(os.getenv('LR','0.0001'))
splits=['train','b150' if limit else 'b966','real']
start=time.monotonic()
session=os.getenv("RUN_SESSION","manual")
peak_reserved=0
history={}
device_uuid=None
cap=0

cfg=dict(job=job,side=size,epochs=epochs,steps=steps,global_batch=batch,world=world,seed=seed,rank=lorank,
         lr=lr,limit=limit,train_limit=int(os.getenv('TRAIN_LIMIT',limit)),precision='NF4' if use_nf4(key) else 'BF16',
         act_offload='1' if (os.getenv('ACT_OFFLOAD')=='1') else '0',models=os.environ['MODELS'],protocol=1)

def sampling_config():
    mode=os.environ.get('SHAPE_BATCH','auto')
    if mode not in ('auto','0','1'):raise ValueError('SHAPE_BATCH must be auto, 0 or 1')
    existing=run/'config.json'
    if mode=='auto' and existing.exists():
        return json.loads(existing.read_text()).get('shape_batch',False)
    return mode=='1' or (mode=='auto' and not sd and not cfg['train_limit'] and world>=2)

def log(event,**info):
    global peak_reserved
    line=dict(session=session,uuid=device_uuid,world=world,pid=os.getpid(),time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),elapsed=round(time.monotonic()-start,2),
              stage=stage,job=job,local_rank=rank,event=event,**info)
    if torch.cuda.is_initialized():
        peak_reserved=max(peak_reserved,round(torch.cuda.max_memory_reserved()/MIB))
        line.update(allocated_MiB=round(torch.cuda.memory_allocated()/2**20),
                    reserved_MiB=round(torch.cuda.memory_reserved()/2**20),peak_MiB=peak_reserved)
    txt=json.dumps(line,ensure_ascii=False)
    with (logdir/f'rank{rank}.jsonl').open('a') as f:f.write(txt+'\n')
    p=logdir/f'status{rank}.json'
    if event=='epoch_start':history.clear()
    if event in ('training','encoding','predict','resume'):
        history.clear()
        history.update(line)
    p.with_suffix('.tmp').write_text(json.dumps({**history,**line},ensure_ascii=False)+'\n')
    p.with_suffix('.tmp').replace(p)
    if rank==0 or event in ('error','ready','finished'):
        try: print(txt,flush=True)
        except BrokenPipeError: pass

def device_stats():
    free,total=torch.cuda.mem_get_info()
    check_device(free,total)
    return dict(device_used_MiB=round((total-free)/MIB),free_MiB=round(free/MIB),
                headroom_MiB=round((cap*GIB-torch.cuda.memory_reserved())/MIB))

def progress(event,i,n,t0,**kw):
    rate=i/max(time.monotonic()-t0,1e-6)
    log(event,done=i,total=n,percent=round(i*100/n,2),per_second=round(rate,4),
        eta_minutes=round((n-i)/rate/60,2),**device_stats(),**kw)

@contextmanager
def loading():
    slots=int(os.getenv('LOAD_PARALLEL',1))
    if slots<1:raise ValueError('LOAD_PARALLEL must be positive')
    slot=rank%slots
    before=time.monotonic()
    log('waiting_for_host_RAM',slot=slot,load_parallel=slots)
    with (run/f"load{slot}.lock").open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        acquired=time.monotonic()
        log('loading',model=key,slot=slot,wait_s=round(acquired-before,2),
            host_free_GiB=round(host_available()/GIB,2),**device_stats())
        yield
        log('loaded',load_s=round(time.monotonic()-acquired,2),**device_stats())

def move(x,dev):
    if isinstance(x,torch.Tensor):return x.to(dev,non_blocking=(dev=='cuda'))
    if isinstance(x,dict):return {k:move(v,dev) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(move(v,dev) for v in x)
    return x

def store(data,path):
    tmp=path.with_suffix('.tmp')
    torch.save(data,tmp)
    tmp.replace(path)

def cache(split,row):
    name=row['sample_id']+'.pt'
    if split=='b966' and (run/'cache/b150'/name).is_file():
        return run/'cache/b150'/name
    return run/'cache'/split/name

def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def encode(parts):
    tasks=[(s,r) for s in splits for r in parts[s][rank::world] if not cache(s,r).exists()]
    assigned=sum(len(parts[s][rank::world]) for s in splits)
    log('pending',samples=len(tasks),cached=assigned-len(tasks),assigned=assigned)
    if not tasks:return
    with loading():
        p=SD(key,True,0) if sd else ds_load(key,True,0)
    log('ready')
    t=time.monotonic()
    dimensions={}
    with ThreadPoolExecutor(max_workers=1) as loader:
        def submit(task):
            split,row=task
            return loader.submit(inputs,row,size,job,split=='train')
        pending=submit(tasks[0])
        for i,(split,r) in enumerate(tasks,1):
            tick=time.monotonic()
            example=pending.result()
            wait=time.monotonic()-tick
            width,height=example[1][0].size
            geometry=f"{split}/{width}x{height}"
            dimensions[geometry]=dimensions.get(geometry,0)+1
            if i<len(tasks):pending=submit(tasks[i])
            if not sd:check_device(*torch.cuda.mem_get_info())
            d=p.encode(example) if sd else encode_ds(p,key,example)
            if split!='train' and (d.get('gt') is not None or d.get('input_latents') is not None):
                raise ValueError('Target leakage')
            path=cache(split,r)
            path.parent.mkdir(parents=True,exist_ok=True)
            store(move(d,'cpu'),path)
            if i==1 or i%10==0 or i==len(tasks):
                progress('encoding',i,len(tasks),t,split=split,id=r['sample_id'],cache_bytes=path.stat().st_size,
                         input_width=width,input_height=height,
                         input_wait_ms=round(wait*1000,2),cached=assigned-len(tasks),assigned=assigned)

    log('encoded_dimensions',new_samples_by_split_and_size=dimensions)

def buckets(params):
    # Fixed byte budget and order for all ranks, including unused parameters.
    group=[]
    nbytes=0
    for v in params:
        n=v.numel()*v.element_size()
        if group and nbytes+n>32*MIB:
            yield group
            group=[]
            nbytes=0
        group.append(v)
        nbytes+=n
    if group:yield group

@torch.no_grad()
def broadcast_weights(params):
    for group in buckets(params):
        buf=torch.cat([v.flatten() for v in group])
        dist.broadcast(buf,0)
        for v,x in zip(group,buf.split([v.numel() for v in group])):
            v.copy_(x.view_as(v))

def sync_grad(params):
    if world==1:return
    for group in buckets(params):
        buf=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).flatten() for v in group])
        dist.all_reduce(buf)
        buf.div_(world)
        for v,g in zip(group,buf.split([v.numel() for v in group])):v.grad=g.view_as(v)

def pin(x):
    if isinstance(x,torch.Tensor):return x.pin_memory()
    if isinstance(x,dict):return {k:pin(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(pin(v) for v in x)
    return x

def read_batch(path):
    obj=read(path)
    return pin(obj) if not sd else obj

def backward_batch(futs,p,epoch,per,policy):
    value=torch.zeros((),device='cuda')
    wait=0.
    for idx,row,fut in futs:
        torch.manual_seed(seed+epoch*per*batch+idx)
        tick=time.monotonic()
        item=fut.result()
        wait+=time.monotonic()-tick
        data=move(item,'cuda')
        loss=(p.loss(data) if sd else loss_ds(p,data,key,policy is not None))/len(futs)
        loss.backward()
        value+=loss.detach()
    return value,wait

def train(parts):
    if batch%world or not batch:raise ValueError('GLOBAL_BATCH must be divisible by GPU count')
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(hours=3))
    with loading():
        p=SD(key,False,lorank) if sd else ds_load(key,False,lorank)
    named={k:v for k,v in p.dit.named_parameters() if v.requires_grad}
    params=list(named.values())
    if not params:raise ValueError('No trainable layers')
    policy=None
    blocks=0
    if not sd and cfg['act_offload']=='0' and os.getenv('ADAPTIVE_ACT','1')=='1':
        policy=ActivationBudget(cap,float(os.getenv('ACT_TARGET_GIB',15 if (size=='native' and key=='kontext') else 12 if (size=='native' and job=='q21') else 14 if size=='native' else 18 if key=='kontext' else 17)))
        blocks=policy.install(p.dit,key)
    log('ready',parameters=sum(v.numel() for v in params),layers=len(params)//2,
        blocks=blocks,adaptive=bool(policy),activation_target_GiB=policy.target if policy else 0,
        global_batch=batch,accumulation=batch//world,
        gradient_MiB=round(sum(v.numel()*v.element_size() for v in params)/MIB,2),
        buckets=len(list(buckets(params))),**device_stats())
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
        log('sync_weights')
        broadcast_weights(params)
    n=len(parts['train'])
    shapes=[r.get('meta',{}).get('render_batch','unknown') for r in parts['train']]
    per=math.ceil(n/batch)
    total=epochs*per
    accum=batch//world
    t=time.monotonic()
    io_pool=ThreadPoolExecutor(max_workers=2,initializer=torch.cuda.set_device,initargs=(rank,))
    try:
      for epoch in range(done//per,epochs):
        order=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        order=(order*math.ceil(per*batch/n))[:per*batch]
        if cfg.get('shape_batch'):
            order=batch_order(order,shapes,batch,seed+epoch)
        mixed=sum(len({shapes[i] for i in order[j:j+batch]})>1 for j in range(0,len(order),batch))
        b_start=max(0,done-epoch*per)
        log('epoch_start',epoch=epoch+1,epochs=epochs,shape_batch=cfg.get('shape_batch',False),
            mixed_batches=mixed,batches=per,padded=per*batch-n,first_batch=b_start+1)
        def _submit_batch(b_idx):
            futs=[]
            for j in range(accum):
                idx=b_idx*batch+j*world+rank
                r=parts['train'][order[idx]]
                futs.append((idx,r,io_pool.submit(read_batch,cache('train',r))))
            return futs
        next_futs=_submit_batch(b_start) if b_start<per else None
        for b in range(b_start,per):
            cur_futs=next_futs
            next_futs=_submit_batch(b+1) if b+1<per else None
            step=epoch*per+b+1
            tick=time.monotonic()
            ids=[row['sample_id'] for _,row,_ in cur_futs]
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            free,device_total=torch.cuda.mem_get_info()
            check_device(free,device_total)
            if policy:policy.begin(free,torch.cuda.memory_reserved(),warmup=step==done+1)
            marks=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            marks[0].record()
            retry=False
            try:
                value,wait=backward_batch(cur_futs,p,epoch,per,policy)
            except torch.cuda.OutOfMemoryError:
                # No collectives or optimizer updates have run for this step yet.
                if not policy or policy.disabled or not policy.kept:raise
                retry=True
            if retry:
                log('retry_checkpointed',step=step,ids=ids,kept=policy.kept)
                policy.disabled=True
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                device_stats()
                policy.begin(0,0)
                value,wait=backward_batch(cur_futs,p,epoch,per,policy)
            check_device(*torch.cuda.mem_get_info())
            if not any(v.grad is not None for v in params):raise RuntimeError('No adapter gradient')
            marks[1].record()
            sync_grad(params)
            if world>1:dist.all_reduce(value)
            marks[2].record()
            avg=value.item()/world
            if not math.isfinite(avg):raise ValueError('Nonfinite loss')
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
            opt.step()
            marks[3].record()
            marks[3].synchronize()
            dt=time.monotonic()-tick
            timings=[round(a.elapsed_time(z),2) for a,z in zip(marks,marks[1:])]
            peak=torch.cuda.max_memory_allocated()
            peak_res=torch.cuda.max_memory_reserved()
            extra={}
            if policy:
                extra.update(kept_blocks=policy.kept,recomputed_blocks=policy.recomputed,
                             activation_limit_MiB=round(policy.limit/MIB),retry=retry)
                if policy.feedback(peak,peak_res):
                    log('reduce_activation_budget',target_GiB=policy.target,step=step,**device_stats())
                    torch.cuda.empty_cache()
            progress('training',step-done,total-done,t,step=step,total_steps=total,epoch=epoch+1,epochs=epochs,
                     batch=b+1,batches=per,ids=ids,render_batches=[row.get('meta',{}).get('render_batch') for _,row,_ in cur_futs],
                     loss=avg,grad_norm=norm,lr=lr,seconds=round(dt,3),
                     images_sec=round(batch/dt,3),avg_images_sec=round(batch*(step-done)/(time.monotonic()-t),3),
                     input_wait_ms=round(wait*1000,2),forward_backward_ms=timings[0],sync_ms=timings[1],
                     optimizer_ms=timings[2],step_alloc_peak_MiB=round(peak/MIB),
                     step_reserved_peak_MiB=round(peak_res/MIB),**extra)
            if rank==0 and (step%int(os.getenv('SAVE_EVERY','200'))==0 or b+1==per):
                saved=time.monotonic()
                weights={k:v.detach().cpu() for k,v in named.items()}
                store(dict(config=cfg,step=step,optimizer=move(opt.state_dict(),'cpu'),weights=weights),cp)
                if b+1==per:
                    file=run/f'ep{epoch+1}.safetensors'
                    save_file(weights,str(file.with_suffix('.tmp')))
                    file.with_suffix('.tmp').replace(file)
                log('checkpoint',step=step,path=str(cp),bytes=cp.stat().st_size,write_s=round(time.monotonic()-saved,2))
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
        assigned=parts[split][rank::world]
        if split=='b966':
            # Reuse predictions from a completed subset in this same run.
            for r in assigned:
                name=r['sample_id']+'.png'
                old=run/'b150'/name
                if old.is_file() and not (out/name).exists():
                    try:
                        os.link(old,out/name)
                    except OSError:
                        import shutil
                        temp=(out/name).with_suffix('.tmp')
                        shutil.copyfile(old,temp)
                        temp.replace(out/name)
        tasks=[r for r in assigned if not (out/(r['sample_id']+'.png')).exists()]
        history.clear()
        log('predict_start',split=split,pending=len(tasks),denoise_steps=steps,**device_stats())
        t=time.monotonic()
        for i,r in enumerate(tasks,1):
            file=out/(r['sample_id']+'.png')
            if file.exists():continue
            check_device(*torch.cuda.mem_get_info())
            data=move(read(cache(split,r)),'cuda')
            img=p.infer(data,steps) if sd else infer_ds(p,key,data,steps)
            if size=='native':
                original=input_size(r)
                if img.size!=native_canvas(original,job):
                    raise ValueError(f"Unexpected output canvas {img.size} for {original}, {job}")
                if img.size!=original:img=img.crop((0,0,*original))
            img.save(file.with_suffix('.tmp'),format='PNG')
            file.with_suffix('.tmp').replace(file)
            progress('predict',i,len(tasks),t,split=split,id=r['sample_id'],output_size=img.size)
    if world>1:dist.destroy_process_group()

def main():
    global cap,device_uuid
    torch.cuda.set_device(rank)
    device_uuid=str(getattr(torch.cuda.get_device_properties(rank),"uuid",""))
    free,total=torch.cuda.mem_get_info()
    cap=cap_gib(free,float(os.getenv('CAP_GIB',21)))
    torch.cuda.set_per_process_memory_fraction(cap*GIB/total,rank)
    torch.manual_seed(seed)
    config=run/'config.json'
    with (run/'config.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if sampling_config():cfg['shape_batch']=True
        if config.exists() and json.loads(config.read_text())!=cfg:raise ValueError('Change TAG for a new configuration')
        if not config.exists():
            tmp=config.with_suffix('.tmp')
            tmp.write_text(json.dumps(cfg,indent=2))
            tmp.replace(config)
    log('start',gpu=torch.cuda.get_device_name(),total_GiB=total/GIB,free_GiB=free/GIB,
        cap_GiB=cap,config=cfg,**device_stats())
    parts={s:rows(s,check_files=False)[:(cfg['train_limit'] if s=='train' else limit) or None] for s in splits}
    log('manifest',counts={s:len(v) for s,v in parts.items()})
    if any(x<1 for x in (epochs,steps,lorank,batch)):raise ValueError('positive parameters required')
    if stage=='encode':encode(parts)
    else:train(parts)
    log('finished')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        failed_at={k:history[k] for k in ('step','epoch','ids','done','total') if k in history}
        log('error',error_type=type(exc).__name__,last_progress=failed_at,traceback=traceback.format_exc())
        raise
