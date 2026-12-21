"""Download immutable data bundles, or reuse a verified local tree."""
import os,json,hashlib,tarfile,shutil
from pathlib import Path
ROOT=Path(os.environ.get('DATA','data'))
BUNDLES={'blender':('dataset','17355762e8db956b2e355c728c0791795813098f'),
         'real':('real_bench','40f4768187755b79e3dd729ce4dea0299db5469b')}

def rows(split):
    real=split=='real'
    root=Path(os.environ.get('REAL' if real else 'BLENDER',ROOT/('real' if real else 'blender')))
    manifest=root/('human_coarse_manifest.jsonl' if real else 'manifests/'+('test' if split=='b150' else split)+'.jsonl')
    data=[dict(json.loads(line),root=str(root)) for line in manifest.read_text().splitlines() if line.strip()]
    by_id={x['sample_id']:x for x in data}
    if len(data)!=len(by_id): raise ValueError(f'Duplicate IDs in {manifest}')
    if split=='b150':
        ids=Path(__file__).with_name('blender150.txt').read_text().splitlines()
        data=[by_id[i] for i in ids]
        if os.getenv('SMOKE_GEOMETRY')=='1':
            # Exercise the wide canvas too, without changing the full evaluation.
            wide=next(i for i,x in enumerate(data) if x['meta']['render_batch']=='bulk')
            data.insert(1,data.pop(wide))
    expected={'train':8343,'val':492,'b150':150,'test':966,'real':186}[split]
    if len(data)!=expected: raise ValueError(f'{split}: expected {expected}, got {len(data)}')
    for x in data:
        if Path(x['sample_id']).name!=x['sample_id']: raise ValueError(x['sample_id'])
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
            return Path(hf_hub_download('ZiYu1510/partedit',prefix+'/'+file,repo_type='dataset',revision=rev))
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

def download_model(job):
    from huggingface_hub import snapshot_download
    from backends import SOURCES
    key=job.split('_')[0]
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
        snapshot_download(repo,allow_patterns=patterns,local_dir=Path(os.environ['MODELS'])/repo,max_workers=3)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1:download_model(sys.argv[1])
    else:download_data()
