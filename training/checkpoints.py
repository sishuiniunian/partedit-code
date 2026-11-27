"""Single-process training state without duplicating frozen base weights."""
import os
from pathlib import Path
import random
import numpy as np
import torch


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def trainable_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def save_state(path,model,optimizer,scheduler,step,contract):
    path=Path(path)
    if path.exists():raise ValueError('Training state already exists')
    state={'schema_version':1,'kind':'single_process_training_state','step':step,'contract':contract,
           'model':trainable_state(model),'parameter_order':[n for n,p in model.named_parameters() if p.requires_grad],
           'optimizer':cpu_tree(optimizer.state_dict()),'scheduler':scheduler.state_dict(),
           'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
                  'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix('.partial')
    torch.save(state,partial)
    os.replace(partial,path)


def restore_state(path,model,optimizer,scheduler,contract):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema_version')!=1 or state.get('kind')!='single_process_training_state':
        raise ValueError('Not a full training-state checkpoint')
    if state['contract']!=contract:raise ValueError('Resume contract mismatch (data/base/model/optimizer configuration)')
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    if list(parameters)!=state['parameter_order'] or parameters.keys()!=state['model'].keys():
        raise ValueError('Trainable parameter layout changed')
    with torch.no_grad():
        for name,param in parameters.items():
            tensor=state['model'][name]
            if tensor.shape!=param.shape or tensor.dtype!=param.dtype:raise ValueError('Parameter shape/dtype mismatch')
            param.copy_(tensor.to(param.device))
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    random.setstate(state['rng']['python']);np.random.set_state(state['rng']['numpy'])
    torch.set_rng_state(state['rng']['torch'])
    if state['rng']['cuda']:
        if len(state['rng']['cuda'])!=torch.cuda.device_count():raise ValueError('CUDA world size changed')
        torch.cuda.set_rng_state_all(state['rng']['cuda'])
    return int(state['step'])
