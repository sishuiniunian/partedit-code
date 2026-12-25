"""Download immutable data bundles, or reuse a verified local tree."""
import os,json,hashlib,tarfile,shutil,time
from pathlib import Path
ROOT=Path(os.environ.get('DATA','data'))
BUNDLES={'blender':('dataset','17355762e8db956b2e355c728c0791795813098f'),
         'real':('real_bench','40f4768187755b79e3dd729ce4dea0299db5469b')}

REVISIONS={
    'Qwen/Qwen-Image-2.1':'d26bb61231c349cf6b7896fa83353113880e1ba3',
    'Qwen/Qwen-Image-Edit-2511':'6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9',
    'Qwen/Qwen-Image':'75e0b4be04f60ec59a75f475837eced720f823b6',
    'Qwen/Qwen-Image-Edit':'ac7f9318f633fc4b5778c59367c8128225f1e3de',
}
MIRROR='ZiYu1510/partedit-kontext'
MIRROR_REV='159a50fffbfde5751e368db28a861e3e660e627f'

def download(fn,*args,**kwargs):
    for i in range(4):
        try:
            return fn(*args,**kwargs)
        except Exception as exc:
            status=getattr(getattr(exc,'response',None),'status_code',None)
            if i==3 or status in (401,403,404) or isinstance(exc,(PermissionError,FileNotFoundError)):
                raise
            print('Retry download',args[0],type(exc).__name__,i+1,flush=True)
            time.sleep(5*2**i)

def rows(split,check_files=True):
    if split=='b966':split='test'
    real=split=='real'
    root=Path(os.environ.get('REAL' if real else 'BLENDER',ROOT/('real' if real else 'blender')))
    manifest=root/('human_coarse_manifest.jsonl' if real else 'manifests/'+('test' if split=='b150' else split)+'.jsonl')
    data=[dict(json.loads(line),root=str(root)) for line in manifest.read_text().splitlines() if line.strip()]
    by_id={x['sample_id']:x for x in data}
    if len(data)!=len(by_id): raise ValueError(f'Duplicate IDs in {manifest}')
    if split=='b150':
        ids=Path(__file__).with_name('blender150.txt').read_text().splitlines()
        if len(set(ids))!=150 or len(ids)!=150:raise ValueError('Expected 150 distinct Blender IDs')
        data=[by_id[i] for i in ids]
        if os.getenv('SMOKE_GEOMETRY')=='1':
            # Exercise the wide canvas too, without changing the full evaluation.
            wide=next(i for i,x in enumerate(data) if x['meta']['render_batch']=='bulk')
            data.insert(1,data.pop(wide))
    expected={'train':8343,'val':492,'b150':150,'test':966,'real':186}[split]
    if len(data)!=expected: raise ValueError(f'{split}: expected {expected}, got {len(data)}')
    for x in data:
        if Path(x['sample_id']).name!=x['sample_id']: raise ValueError(x['sample_id'])
        if not check_files:continue
        for f in ('source_image','coarse_mask','target_image','exact_mask'):
            if not (root/x[f]).is_file(): raise FileNotFoundError(root/x[f])
    return data

def download_data():
    from huggingface_hub import hf_hub_download
    for name,(prefix,rev) in BUNDLES.items():
        if os.getenv('BLENDER' if name=='blender' else 'REAL'): continue
        root=ROOT/name
        root.mkdir(parents=True,exist_ok=True)
        def fetch(file):
            return Path(download(hf_hub_download,'ZiYu1510/partedit',prefix+'/'+file,repo_type='dataset',revision=rev,token=False))
        index=json.loads(fetch('bundle_index.json').read_text())
        for i,entry in enumerate(index['shards']):
            done=root/('.ok-'+entry['sha256'])
            if done.exists(): continue
            print('dataset',name,i+1,'/',len(index['shards']),entry['path'],flush=True)
            p=fetch(entry['path'])
            with p.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=entry['sha256']:raise IOError(p)
            with tarfile.open(p) as t:
                for obj in t:
                    if obj.isdir():continue
                    dest=root/obj.name
                    if not obj.isfile() or not dest.resolve().is_relative_to(root.resolve()): raise ValueError(obj.name)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with t.extractfile(obj) as src,dest.open('wb') as out: shutil.copyfileobj(src,out)
            done.touch()
    for split in ('train','val','b150','test','real'):print(split,len(rows(split)),flush=True)

def _local_model_ready(key):
    from backends import paths
    ps = paths(key)
    for p in ps:
        if p.is_file():
            if p.stat().st_size == 0:
                return False
        elif p.is_dir():
            if not any(p.iterdir()):
                return False
        else:
            return False
    return bool(ps)

def download_model(job):
    from huggingface_hub import snapshot_download
    from backends import SOURCES
    key=job.split('_')[0]
    if _local_model_ready(key):
        print(f'SKIP model {key}: all required files already present under {os.environ["MODELS"]}', flush=True)
        return
    if key=='kontext' and os.getenv('PARTEDIT_DIRECT')=='1':
        print('Downloading non-commercial FLUX components from',MIRROR,MIRROR_REV,flush=True)
        download(snapshot_download,MIRROR,revision=MIRROR_REV,token=False,
                 local_dir=Path(os.environ['MODELS']),max_workers=3)
        return
    repos={}
    for repo,d in SOURCES[key]:
        if not d:
            patterns=['model_index.json','scheduler/*.json','tokenizer*/*','text_encoder*/config.json',
                      'text_encoder*/model.fp16.safetensors','unet/config.json','vae/config.json',
                      '*/diffusion_pytorch_model.fp16.safetensors']
        elif d.endswith('.safetensors'):patterns=[d]
        elif d in ['text_encoder','text_encoder_2','vae','transformer']:patterns=[d+'/*.safetensors',d+'/*.json']
        else:patterns=[d+'/*']
        repos.setdefault(repo,[]).extend(patterns)
    for repo,patterns in repos.items():
        print('model',repo,patterns,flush=True)
        download(snapshot_download,repo,allow_patterns=patterns,revision=REVISIONS.get(repo),
                 token=False if repo in REVISIONS else None,
                 local_dir=Path(os.environ['MODELS'])/repo,max_workers=3)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:download_model(sys.argv[1])
    else:download_data()
