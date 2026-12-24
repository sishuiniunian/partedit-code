import sys,json,torch,os,gc,time
from pathlib import Path
from backends import *
torch.cuda.set_per_process_memory_fraction(21*1024**3/torch.cuda.get_device_properties(0).total_memory)
from data import rows
job=sys.argv[1]
key=job.split('_')[0]
row=rows('train')[0]
side=os.getenv('SIDE','native')
if side=='native' and key.startswith('q'):
    os.environ.setdefault('ACT_OFFLOAD','1')
if side!='native':side=int(side)
def log(msg):print(time.ctime(),msg,torch.cuda.max_memory_reserved()/2**30,flush=True)
log('cache')
p=ds_load(key,True,0)
data,ev=[encode_ds(p,key,inputs(row,side,job,train)) for train in (True,False)]
log(list(data))
del p
gc.collect()
torch.cuda.empty_cache()
p=ds_load(key,False,32)
log('train')
opt=torch.optim.AdamW([v for v in p.dit.parameters() if v.requires_grad],lr=1e-4)
for i in range(2):
    opt.zero_grad()
    loss=loss_ds(p,data,key)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([v for v in p.dit.parameters() if v.requires_grad],1,error_if_nonfinite=True)
    opt.step()
    log((loss.item(),norm.item()))
del opt
for v in p.dit.parameters(): v.grad=None
torch.cuda.empty_cache()
img=infer_ds(p,key,ev,2)
img.save(os.environ['OUT']+'/'+job+'.png')
log('pass')
