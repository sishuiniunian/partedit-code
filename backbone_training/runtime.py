"""Per-rank VRAM limits and host-side loading policy. No CUDA import at startup."""
import os
from pathlib import Path

GIB = 2**30
MIB = 2**20


def host_available():
    fields = Path('/proc/meminfo').read_text().splitlines()
    free = next(int(x.split()[1])*1024 for x in fields if x.startswith('MemAvailable:'))
    for limit, usage in [('memory.max', 'memory.current'),
                         ('memory/memory.limit_in_bytes', 'memory/memory.usage_in_bytes')]:
        try:
            cg = Path('/sys/fs/cgroup')
            free = min(free, int((cg/limit).read_text()) - int((cg/usage).read_text()))
        except (OSError, ValueError):
            pass
    return max(0, free)


def load_slots(available, world):
    # One BF16 2511 transformer is ~39 GiB before conversion. Leave room for
    # host-side staging, filesystem cache and the other ranks.
    return max(1, min(4, world, int((available/GIB - 24)//64)))


def cap_gib(free, requested):
    if not 18 <= requested <= 21:
        raise ValueError('CAP_GIB must be between 18 and 21')
    cap = min(requested, free/GIB-2)
    if cap < 18:
        raise RuntimeError(f'Only {free/GIB:.2f} GiB free. Need >=20 GiB before loading.')
    return cap


def check_device(free, total):
    # Leave at least 1 GiB for driver/NCCL, even on slightly smaller cards.
    used = total-free
    if used >= 23*GIB or free <= GIB:
        raise MemoryError(f'GPU safety stop: used {used/GIB:.2f} GiB, free {free/GIB:.2f} GiB')


class ActivationBudget:
    """Keep activations while there is headroom. Never grow the effective batch."""
    def __init__(self, cap, target):
        if not 0 < target <= 18:
            raise ValueError('ACT_TARGET_GIB must be in (0, 18]')
        self.cap = cap
        self.target = min(target, cap-3)
        self.disabled = False
        self.sizes = {}
        self.kept = self.recomputed = 0

    def begin(self, free, reserved, warmup=False):
        self.kept = self.recomputed = 0
        self.limit = 0 if self.disabled or warmup else min(
            self.target*GIB, free+reserved-4*GIB)

    def retain(self, index, allocated):
        # Re-evaluate every block. Allow for shape changes from one sample to the next.
        estimate = max(512*MIB, self.sizes.get(index, 0)*1.25)
        return not self.disabled and allocated+estimate <= self.limit

    def feedback(self, peak, reserved):
        old = self.target
        if peak > (self.cap-1)*GIB or reserved > (self.cap-.5)*GIB:
            self.target = max(0, self.target-1)
        return old != self.target

    def install(self, dit, key):
        import torch
        from torch.utils.checkpoint import checkpoint
        blocks = list(dit.blocks)+list(dit.single_blocks) if key=='kontext' else list(dit.transformer_blocks)
        if not blocks:
            raise RuntimeError('No transformer blocks for selective checkpointing')

        def wrap(index, forward):
            def wrapped(*args, **kwargs):
                if not torch.is_grad_enabled():
                    return forward(*args, **kwargs)
                before = torch.cuda.memory_allocated()
                if self.retain(index, before):
                    self.kept += 1
                    out = forward(*args, **kwargs)
                    self.sizes[index] = max(0, torch.cuda.memory_allocated()-before)
                    return out
                self.recomputed += 1
                return checkpoint(forward, *args, use_reentrant=False, **kwargs)
            return wrapped

        for index, block in enumerate(blocks):
            block.forward = wrap(index, block.forward)
        return len(blocks)


if __name__ == '__main__':
    free=host_available()
    world=int(os.environ['NPROC'])
    # Smaller encoders and the 2.1 DiT need less host staging than the 2511 DiT.
    if os.getenv('PARTEDIT_DIRECT')=='1':
        job=os.getenv('LOAD_JOB','')
        budget=32 if os.getenv('LOAD_STAGE')=='encode' or job.startswith('q21') else 64
        print(max(1,min(world,int((free/GIB-32)//budget))))
    else:
        print(load_slots(free,world))


def batch_order(order, shapes, batch, seed):
    """Reorder an already shuffled and padded epoch, retaining its exact multiset."""
    import random
    if len(order)%batch:
        raise ValueError('Expected a padded epoch')
    chunks = []
    groups = {}
    for i in order:
        group = groups.setdefault(shapes[i], [])
        group.append(i)
        if len(group)==batch:
            chunks.append(group)
            groups[shapes[i]]=[]
    tail = [i for group in groups.values() for i in group]
    chunks.extend(tail[i:i+batch] for i in range(0,len(tail),batch))
    random.Random(seed).shuffle(chunks)
    return [i for chunk in chunks for i in chunk]
