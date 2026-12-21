"""Raw protocol from PART_EDIT_README §3. Fail on missing GT or predictions."""
from pathlib import Path
import csv,sys,os
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import metrics_core as core
from data import rows
from concurrent.futures import ProcessPoolExecutor

def psnr(a,b):
    mse=((a.astype(float)-b)**2).mean()
    return 50. if mse==0 else 10*np.log10(255.**2/mse)

def one(args):
    row,split,pred=args
    src=Path(row['root'])/row['source_image']
    with Image.open(src) as im: size=im.size
    def read(p,mask=False):
        with Image.open(p) as im:
            if p==pred and os.getenv('SIDE')=='native' and im.size!=size:
                raise ValueError(f"{p} has size {im.size}, expected {size}")
            return np.asarray(im.convert('L' if mask else 'RGB').resize(size,Image.Resampling.NEAREST if mask else Image.Resampling.BICUBIC))
    a,b,t=read(src),read(pred),read(Path(row['root'])/row['target_image'])
    g=read(Path(row['root'])/row['exact_mask'],True)>127
    if not g.any() or g.all():raise ValueError(row['sample_id'])
    ring=nd.binary_dilation(g,np.ones((3,3),bool),iterations=15)&~g
    A,B,T=map(core.lab,(a,b,t))
    bg=core.delta(A,B)
    def dominant(img):
        return core.lab(np.array(core.cluster_part_color(img,g)[0],np.uint8).reshape(1,1,3))[0,0]
    ref=core.lab(np.frombuffer(bytes.fromhex(row['target_hex'].lstrip('#')),np.uint8).reshape(1,1,3))[0,0] if split=='real' else dominant(t)
    de=float(core.delta(dominant(b),ref))
    x,y=A[:,:,0].astype(float),B[:,:,0].astype(float)
    r=np.nan if g.sum()<16 or x[g].std()<1e-4 else (0 if y[g].std()<1e-4 else np.corrcoef(x[g],y[g])[0,1])
    m=nd.binary_erosion(g)
    if m.sum()<16:m=g
    u,v=[np.concatenate([nd.sobel(z,axis=k)[m] for k in [1,0]]) for z in (x,y)]
    nu,nv=np.linalg.norm(u),np.linalg.norm(v)
    grad=np.nan if min(nu,nv)<1e-4 else np.dot(u,v)/(nu*nv)
    return {'id':row['sample_id'],'BG-PSNR':psnr(a[~g],b[~g]),'BG-dE00':bg[~g].mean(),
            'Boundary-dE':bg[ring].mean(),'Target-dE':de,'Target_lt5_pct':100.*(de<5),
            'GT-Cov@10':100.*(core.delta(B[g],T[g])<10).mean(),'In-PSNR':psnr(b[g],t[g]),
            'Shading_r_L':r,'Grad-Sim':grad}

def evaluate(split,path,limit=0):
    if split=='b966' and limit:raise ValueError('Full Blender evaluation cannot be truncated')
    cases=rows(split)[:limit or None]
    tasks=[(x,split,path/(x['sample_id']+'.png')) for x in cases]
    results=[]
    with ProcessPoolExecutor(int(os.getenv('EVAL_WORKERS',6))) as pool:
        for j,d in enumerate(pool.map(one,tasks),1):
            results.append(d)
            if j%10==0 or j==len(tasks):print(split,j,'/',len(tasks),flush=True)
    if split=='b966':
        report_blender(path,results,[r['sample_id'] for r in rows('b150')])
    else:
        report(split,path,results)

def report_blender(path,results,subset):
    by_id={r['id']:r for r in results}
    if len(results)!=966 or len(by_id)!=966:raise ValueError('Expected 966 distinct predictions')
    if len(subset)!=150 or len(set(subset))!=150 or not set(subset)<=by_id.keys():
        raise ValueError('Invalid Blender150 subset')
    report('b966',path,results)
    report('b150',path.parent/'b150',[by_id[i] for i in subset])

def report(split,path,results):
    path.mkdir(parents=True,exist_ok=True)
    def write(name,records):
        file=path/name
        with file.with_suffix('.tmp').open('w') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys()); w.writeheader();w.writerows(records)
        file.with_suffix('.tmp').replace(file)
    write('cases.csv',results)
    summary={'split':split,'N':len(results)}
    for k in list(results[0])[1:]:
        vals=[x[k] for x in results if np.isfinite(x[k])]
        summary[k]=np.mean(vals) if vals else np.nan
        if len(vals)!=len(results):summary['valid_'+k]=len(vals)
    write('summary.csv',[summary])
    print(summary)

if __name__=='__main__':
    evaluate(sys.argv[1],Path(sys.argv[2]),int(os.getenv('LIMIT',0)))
