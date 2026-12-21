"""One small NCCL operation per device before the first model download."""
from datetime import timedelta
import os
import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
if torch.cuda.device_count() < world:
    raise RuntimeError(f"Visible GPUs: {torch.cuda.device_count()}, required: {world}")
torch.cuda.set_device(rank)
props = torch.cuda.get_device_properties(rank)
free, total = torch.cuda.mem_get_info()
print(f"rank={rank} gpu={props.name} uuid={getattr(props,'uuid','?')} "
      f"free={free/2**30:.2f}/{total/2**30:.2f} GiB torch={torch.__version__} CUDA={torch.version.cuda}")
if free < 20 * 2**30 or not torch.cuda.is_bf16_supported():
    raise RuntimeError(f"GPU {rank} needs 20 GiB free and BF16 support")
dist.init_process_group("nccl", timeout=timedelta(seconds=120))
try:
    result = torch.ones(1, device="cuda")
    dist.all_reduce(result)
    if result.item() != world:
        raise RuntimeError(f"Unexpected NCCL result {result.item()}")
    if rank == 0:
        print(f"NCCL OK, world_size={world}")
finally:
    dist.destroy_process_group()
