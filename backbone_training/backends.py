"""Native edit conditions. Never pass exact masks or evaluation targets to the generator."""
from pathlib import Path
import os, math, gc
import torch
from torch import nn
from PIL import Image, ImageFilter, ImageChops

BF = torch.bfloat16
Q = 'Qwen/Qwen-Image'
F = 'black-forest-labs/FLUX'
SOURCES = {
    'q2511': [(Q+'-Edit-2511','transformer'),(Q,'text_encoder'),(Q,'vae'),(Q,'tokenizer'),(Q+'-Edit','processor')],
    'q21': [(Q+'-2.1',d) for d in ('transformer','text_encoder','vae','processor')],
    'flux2': [(F+'.2-dev',d) for d in ('transformer','text_encoder','vae','tokenizer')],
    'kontext': [(F+'.1-Kontext-dev','flux1-kontext-dev.safetensors'),(F+'.1-dev','text_encoder'),
                (F+'.1-dev','text_encoder_2'),(F+'.1-dev','ae.safetensors'),(F+'.1-dev','tokenizer'),(F+'.1-dev','tokenizer_2')],
    'sd15': [('stable-diffusion-v1-5/stable-diffusion-inpainting','')],
    'sdxl': [('diffusers/stable-diffusion-xl-1.0-inpainting-0.1','')],
}
JOBS = ['q2511','q2511_swatch','sdxl','kontext','sd15','q21','q21_swatch','flux2','flux2_swatch']

def paths(key):
    base=Path(os.environ['MODELS'])
    return [base/repo/d for repo,d in SOURCES[key]]

def inputs(row, size, job, train):
    def read(k,mode='RGB'):
        with Image.open(Path(row['root'])/row[k]) as im:
            return im.convert(mode)
    src=read('source_image')
    w,h=src.size
    scale=min(1,size/max(w,h))
    dims=tuple(max(64,32*round(d*scale/32)) for d in (w,h))
    src=src.resize(dims,Image.Resampling.LANCZOS)
    mask=read('coarse_mask','L').resize(dims,Image.Resampling.NEAREST).point(lambda v:255 if v>=128 else 0)
    target=read('target_image').resize(dims,Image.Resampling.LANCZOS) if train else None
    hx=row['target_hex']
    rgb=tuple(bytes.fromhex(hx.lstrip('#')))
    if job=='kontext':
        edge=ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)),mask.filter(ImageFilter.MinFilter(3)))
        src.paste((255,0,0),mask=edge)
        region='part inside the red outline, removing the outline,'
    elif job.startswith('sd'):
        region='masked part'
    else:
        region='part of image 1 marked white in image 2'
    prompt=f'Recolor only the {region} to {hx}. Preserve texture, lighting and background.'
    refs=[src,mask.convert('RGB')]
    if job.endswith('_swatch'):
        refs.append(Image.new('RGB',(256,256),rgb))
        prompt+=' Image 3 shows the exact target color.'
    return prompt,refs,target


class _OffloadMatMul4bit(torch.autograd.Function):
    """Zero-VRAM-retention NF4 matmul: never stashes GPU weight tensors on ctx across checkpointed blocks."""
    @staticmethod
    def forward(ctx, x, w_cpu, bias, qstate):
        import bitsandbytes.functional as bnbF
        w_gpu = w_cpu.to(x.device, non_blocking=True)
        W = bnbF.dequantize_4bit(w_gpu, qstate).to(BF)
        del w_gpu
        out = nn.functional.linear(x.to(BF), W, None if bias is None else bias.to(BF))
        del W
        ctx.w_cpu = w_cpu
        ctx.qstate = qstate
        ctx.in_dtype = x.dtype
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        import bitsandbytes.functional as bnbF
        w_gpu = ctx.w_cpu.to(grad_out.device, non_blocking=True)
        W = bnbF.dequantize_4bit(w_gpu, ctx.qstate).to(BF)
        del w_gpu
        grad_x = torch.matmul(grad_out.to(BF), W)
        del W
        return grad_x.to(ctx.in_dtype), None, None, None

class Offload4bit(nn.Module):
    """Keep huge frozen NF4 packed weights in pinned host RAM; stream to CUDA per call."""
    def __init__(self, lin4):
        super().__init__()
        self.w_cpu = lin4.weight.data.cpu().pin_memory()
        self.qstate = lin4.weight.quant_state
        self.bias = lin4.bias
        self.in_features = lin4.in_features
        self.out_features = lin4.out_features
        del lin4.weight
    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return _OffloadMatMul4bit.apply(x, self.w_cpu, self.bias, self.qstate)
        import bitsandbytes.functional as bnbF
        w_gpu = self.w_cpu.to(x.device, non_blocking=True)
        W = bnbF.dequantize_4bit(w_gpu, self.qstate).to(BF)
        del w_gpu
        out = nn.functional.linear(x.to(BF), W, None if self.bias is None else self.bias.to(BF))
        return out.to(x.dtype)

class Adapter(nn.Module):
    def __init__(self,base,r):
        super().__init__()
        self.base=base
        self.down=nn.Linear(base.in_features,r,bias=False,device='cuda')
        self.up=nn.Linear(r,base.out_features,bias=False,device='cuda')
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        out=self.base(x)
        return out+self.up(self.down(x.float())).to(out.dtype)

def place(model,rank=0,quant=False,sd=False,offload_big=False):
    """Move a single layer at a time. Only frozen linear weights use NF4."""
    model.requires_grad_(False).eval()
    targets=('to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_qkv_mlp','a_to_qkv','b_to_qkv','a_to_out','b_to_out','proj_out')
    if quant:
        import bitsandbytes as bnb
    count=0
    for name,layer in list(model.named_modules()):
        if not isinstance(layer,nn.Linear): continue
        parent,_,attr=name.rpartition('.')
        new=layer
        if quant and layer.weight.numel()>=1024**2 and layer.in_features%64==0 and ('blocks.' in name or 'layers.' in name):
            new=bnb.nn.Linear4bit(layer.in_features,layer.out_features,bias=layer.bias is not None,
                compute_dtype=BF,compress_statistics=True,quant_type='nf4')
            new.load_state_dict(layer.state_dict())
            new.requires_grad_(False).cuda()
            if offload_big and layer.weight.numel() >= 80_000_000:
                new = Offload4bit(new)
        if rank and (sd or 'blocks.' in name) and name.endswith(targets):
            new=Adapter(new,rank)
            count+=1
        if new is not layer:
            setattr(model.get_submodule(parent),attr,new)
    if rank and not count: raise RuntimeError('No adapter matched')
    model.cuda()
    return count

def ds_load(key,encode,rank):
    from diffsynth.core import ModelConfig
    def config(p):
        if p.is_dir():
            files=sorted(str(i) for i in p.glob('*.safetensors'))
            if not files: raise FileNotFoundError(p)
            p=files[0] if len(files)==1 else files
        elif not p.exists(): raise FileNotFoundError(p)
        else: p=str(p)
        return ModelConfig(path=p,skip_download=True)
    def folder(p):
        return ModelConfig(path=str(p),skip_download=True) if encode else None
    paths_=paths(key)
    args={}
    if key=='kontext':
        from diffsynth.pipelines.flux_image import FluxImagePipeline as Pipe
        args.update(tokenizer_1_config=folder(paths_[4]),tokenizer_2_config=folder(paths_[5]))
        files=paths_[1:4] if encode else [paths_[0],paths_[3]]
    else:
        if key=='q2511':
            from diffsynth.pipelines.qwen_image import QwenImagePipeline as Pipe
            args.update(tokenizer_config=folder(paths_[3]),processor_config=folder(paths_[4]))
        elif key=='q21':
            from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline as Pipe
            args.update(processor_config=folder(paths_[3]))
        else:
            from diffsynth.pipelines.flux2_image import Flux2ImagePipeline as Pipe
            args.update(tokenizer_config=folder(paths_[3]))
        files=paths_[1:3] if encode else [paths_[0],paths_[2]]
    p=Pipe.from_pretrained(device='cpu',torch_dtype=BF,model_configs=[config(f) for f in files],**args)
    p.device='cuda'
    p.device_type='cuda'
    p.scheduler.set_timesteps(1000,training=True)
    if encode:
        if key=="flux2":
            # Upstream positional wrapper predates Transformers 5. Use the parent keyword API.
            from transformers import Mistral3ForConditionalGeneration
            p.text_encoder.forward=Mistral3ForConditionalGeneration.forward.__get__(p.text_encoder)
        if key=='kontext':
            from diffsynth.models.flux_dit import FluxDiT
            class Geometry:
                input_dim=64
                prepare_image_ids=FluxDiT.prepare_image_ids
                patchify=FluxDiT.patchify
            p.dit=Geometry()
        for name in ('vae','vae_encoder','text_encoder','text_encoder_1','text_encoder_2'):
            net=getattr(p,name,None)
            if net is not None: place(net,quant=key=='flux2' and name=='text_encoder')
    else:
        place(p.dit,rank,quant=key!='q21',offload_big=(key=='flux2'))
        p.dit.train()
        vae_net=p.vae_decoder if key=='kontext' else p.vae
        if vae_net is not None:
            vae_net.requires_grad_(False).eval().cpu()
    return p

def ensure_infer_vae(p,key):
    vae_net=p.vae_decoder if key=='kontext' else p.vae
    if vae_net is not None:
        param=next(vae_net.parameters(),None)
        if param is not None and param.device.type!='cuda':
            place(vae_net)

@torch.no_grad()
def encode_ds(p,key,example):
    prompt,refs,target=example
    w,h=refs[0].size
    shared=dict(height=h,width=w,input_image=target,seed=42,rand_device='cpu',tiled=False,
        cfg_scale=1.,embedded_guidance=1.,tile_size=256,tile_stride=192,t5_sequence_length=512,
        zero_cond_t=key=='q2511',use_kv_cache=False,use_flex_attention=False,
        edit_image_auto_resize=False,controlnet_inputs=None)
    shared['kontext_images' if key=='kontext' else 'edit_image']=refs[:1] if key=='kontext' else refs
    pos,neg={'prompt':prompt},{'negative_prompt':''}
    for unit in p.units:
        shared,pos,neg=p.unit_runner(unit,p,shared,pos,neg)
    data={**shared,**pos}
    for k in ('input_image','kontext_images','edit_image','prompt','noise'):
        data.pop(k,None)
    if target is not None:
        assert data['input_latents'] is not None
    assert data.get('kontext_latents' if key=='kontext' else 'edit_latents') is not None
    return data

def loss_ds(p,data,key=''):
    from diffsynth.diffusion.loss import FlowMatchSFTLoss
    offload=(key=='flux2') or (os.getenv('ACT_OFFLOAD')=='1')
    return FlowMatchSFTLoss(p,**data,use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=offload)

@torch.no_grad()
def infer_ds(p,key,data,steps):
    h,w=data['height'],data['width']
    p.dit.eval()
    ensure_infer_vae(p,key)
    args={} if key=='kontext' else dict(dynamic_shift_len=(h//(32 if key=='q21' else 16))*(w//(32 if key=='q21' else 16)))
    p.scheduler.set_timesteps(steps,**args)
    models={k:getattr(p,k) for k in p.in_iteration_models}
    for i,t in enumerate(p.scheduler.timesteps):
        pred=p.model_fn(**models,**data,timestep=t.reshape(1).to('cuda',BF),progress_id=i)
        data['latents']=p.step(p.scheduler,progress_id=i,noise_pred=pred,**data)
    x=data['latents']
    if key=='kontext': image=p.vae_decoder(x,device='cuda')
    elif key=='flux2': image=p.vae.decode(x.transpose(1,2).reshape(1,-1,h//16,w//16))
    elif key=='q2511': image=p.vae.decode(x,device='cuda')
    else: image=p.vae.decode(x)
    return p.vae_output_to_image(image).convert('RGB')

class SD:
    """9-channel inpainting. No compositing and no GT pixels in inference."""
    def __init__(self,key,encode,rank):
        from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, DDIMScheduler
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        root=paths(key)[0]
        self.xl=key=='sdxl'
        def load(cls,name,dtype=BF):
            return cls.from_pretrained(str(root/name),torch_dtype=dtype,variant='fp16',local_files_only=True).eval().requires_grad_(False).cuda()
        self.vae=AutoencoderKL.from_pretrained(str(root/'vae'),torch_dtype=torch.float32,variant='fp16',local_files_only=True).eval().requires_grad_(False)
        self.vae.enable_tiling()
        if encode: self.vae.cuda()
        if encode:
            self.text=[]
            for suffix,cls in [('',CLIPTextModel),('_2',CLIPTextModelWithProjection)][:1+int(self.xl)]:
                tok=CLIPTokenizer.from_pretrained(str(root/('tokenizer'+suffix)),local_files_only=True)
                model=cls.from_pretrained(str(root/('text_encoder'+suffix)),torch_dtype=BF,
                   use_safetensors=True,local_files_only=True,**self.text_weights(root/('text_encoder'+suffix)))
                self.text.append((tok,model.eval().requires_grad_(False).cuda()))
        else:
            self.dit=load(UNet2DConditionModel,'unet')
            if self.dit.config.in_channels!=9:raise ValueError('native inpainting required')
            place(self.dit,rank,sd=True)
            self.dit.train().enable_gradient_checkpointing()
            self.train_schedule=DDPMScheduler.from_pretrained(str(root/'scheduler'))
            self.sampler=DDIMScheduler.from_config(self.train_schedule.config)

    @staticmethod
    def text_weights(folder):
        # Transformers 4 supports variant. Local text weights are FP16 only.
        return {'variant':'fp16'}

    @torch.no_grad()
    def encode(self,example):
        import numpy as np
        prompt,(src,mask),target=example
        def image(im):
            return torch.as_tensor(np.array(im),device='cuda').permute(2,0,1)[None].float()/127.5-1
        def latent(x):
            return (self.vae.encode(x).latent_dist.mode()*self.vae.config.scaling_factor).to(BF)
        m=(image(mask)[:,:1]>0).float()
        masked=latent(image(src)*(1-m))
        data={'masked':masked,'mask':nn.functional.interpolate(m,size=masked.shape[2:]).to(BF)}
        if target is not None:data['gt']=latent(image(target))
        embeds=[]
        for tok,encoder in self.text:
            ids=tok([prompt] if target is not None else ['',prompt],padding='max_length',max_length=77,truncation=True,return_tensors='pt').input_ids.cuda()
            h=encoder(ids,output_hidden_states=True)
            embeds.append(h.hidden_states[-2] if self.xl else h.last_hidden_state)
        data['context']=torch.cat(embeds,-1)
        if self.xl:
            w,hgt=src.size
            data['added']={'text_embeds':h.text_embeds,'time_ids':torch.tensor([[hgt,w,0,0,hgt,w]],device='cuda',dtype=BF).expand(len(ids),-1)}
        return data

    def predict(self,z,t,d):
        x=torch.cat([z,d['mask'],d['masked']],dim=1)
        return self.dit(x.expand(len(d['context']),-1,-1,-1),t,encoder_hidden_states=d['context'],added_cond_kwargs=d.get('added')).sample

    def loss(self,d):
        s=self.train_schedule
        t=torch.randint(s.config.num_train_timesteps,(1,),device='cuda')
        noise=torch.randn_like(d['gt'])
        z=s.add_noise(d['gt'],noise,t).requires_grad_(True)
        ref=s.get_velocity(d['gt'],noise,t) if s.config.prediction_type=='v_prediction' else noise
        return nn.functional.mse_loss(self.predict(z,t,d).float(),ref.float())

    @torch.no_grad()
    def infer(self,d,steps):
        self.dit.eval()
        if next(self.vae.parameters()).device.type!='cuda': self.vae.cuda()
        s=self.sampler
        s.set_timesteps(steps,device='cuda')
        z=torch.randn(d['masked'].shape,generator=torch.Generator().manual_seed(42)).cuda().to(BF)*s.init_noise_sigma
        for t in s.timesteps:
            un,cond=self.predict(s.scale_model_input(z,t),t,d).chunk(2)
            z=s.step(un+7.5*(cond-un),t,z).prev_sample
        img=self.vae.decode(z.float()/self.vae.config.scaling_factor).sample[0]
        return Image.fromarray(((img.permute(1,2,0)+1)*127.5).round().clamp(0,255).byte().cpu().numpy())
