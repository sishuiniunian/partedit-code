"""Trade recomputation for real saved activations; never pad GPU memory."""
from functools import wraps


def install_checkpoint_policy(dit,uncheckpointed_single_blocks=0):
    import diffsynth.pipelines.flux_image as flux
    if not 0<=uncheckpointed_single_blocks<=len(dit.single_blocks):raise ValueError('Invalid block count')
    if not hasattr(flux,'_part_edit_original_checkpoint'):
        flux._part_edit_original_checkpoint=flux.gradient_checkpoint_forward
        @wraps(flux._part_edit_original_checkpoint)
        def dispatch(block,use_checkpoint,use_offload,*args,**kwargs):
            if getattr(block,'_part_edit_retain_activations',False):
                use_checkpoint,use_offload=False,False
            return flux._part_edit_original_checkpoint(block,use_checkpoint,use_offload,*args,**kwargs)
        flux.gradient_checkpoint_forward=dispatch
    for i,block in enumerate(dit.single_blocks):
        block._part_edit_retain_activations=i>=len(dit.single_blocks)-uncheckpointed_single_blocks
    return {'uncheckpointed_single_blocks':uncheckpointed_single_blocks,
            'checkpointed_joint_blocks':len(dit.blocks),
            'checkpointed_single_blocks':len(dit.single_blocks)-uncheckpointed_single_blocks,
            'mechanism':'retain real activations instead of recomputing selected blocks; no padding'}
