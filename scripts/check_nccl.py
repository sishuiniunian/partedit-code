#!/usr/bin/env python3
"""Multi-GPU (4/8 GPU) NCCL All-Reduce, barrier, gather_object, and VRAM guardrail check.
Run with:
  torchrun --standalone --nproc_per_node=<NGPU> scripts/check_nccl.py
"""
from datetime import timedelta
import os
import time
import torch
import torch.distributed as dist


import sys

def main() -> None:
    quick = "--quick" in sys.argv[1:]
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    assert torch.cuda.is_available(), "CUDA is not available"
    assert torch.cuda.device_count() >= world, f"Visible GPUs {torch.cuda.device_count()} < world {world}"

    torch.cuda.set_device(rank)
    props = torch.cuda.get_device_properties(rank)
    free, total = torch.cuda.mem_get_info(rank)
    print(
        f"[rank {rank}/{world}] {props.name} | free={free/2**30:.2f}/{total/2**30:.2f} GiB | "
        f"bf16={torch.cuda.is_bf16_supported()} | torch={torch.__version__} cuda={torch.version.cuda}",
        flush=True,
    )
    assert torch.cuda.is_bf16_supported(), f"GPU {rank} lacks BF16"

    if world == 1:
        print("Single-GPU check passed (launch via torchrun for multi-GPU NCCL test).", flush=True)
        return

    t0 = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    try:
        # 1. Scalar correctness check
        x = torch.ones(1, device="cuda", dtype=torch.float32) * (rank + 1)
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        expected = world * (world + 1) / 2.0
        assert abs(x.item() - expected) < 1e-4, f"All-reduce mismatch: {x.item()} vs {expected}"

        # 2. gather_object + barrier (used in checkpoint saving)
        gathered = [None] * world if rank == 0 else None
        dist.gather_object({"rank": rank, "free_gib": round(free / 2**30, 2)}, gathered, dst=0)
        dist.barrier(device_ids=[rank])

        # 3. Repeated bucketed All-Reduce stress test (1 MiB, 32 MiB training bucket, 128 MiB)
        schedule = [(32, 5)] if quick else [(1, 20), (32, 20), (128, 10)]
        for mib, iters in schedule:
            numel = (mib * 1024 * 1024) // 2  # bf16 = 2 bytes
            buf = torch.ones(numel, device="cuda", dtype=torch.bfloat16)
            # Warmup
            dist.all_reduce(buf)
            torch.cuda.synchronize(rank)
            dist.barrier(device_ids=[rank])

            ts = time.monotonic()
            for _ in range(iters):
                dist.all_reduce(buf)
            torch.cuda.synchronize(rank)
            dt = time.monotonic() - ts
            avg_ms = (dt / iters) * 1000.0
            algbw = (mib / 1024.0) / (dt / iters)  # GiB/s
            if rank == 0:
                print(
                    f"[NCCL stress] size={mib:3d} MiB x {iters} iters | avg={avg_ms:6.2f} ms/op | "
                    f"algbw={algbw:5.2f} GiB/s | world={world}",
                    flush=True,
                )

        if rank == 0:
            print(
                f"NCCL_CHECK_PASSED world={world} total_time={time.monotonic()-t0:.2f}s "
                f"(NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE')}, "
                f"NCCL_IB_DISABLE={os.environ.get('NCCL_IB_DISABLE')})",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
