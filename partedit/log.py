"""Unified structured logging, NVML VRAM reporting, ETA formatting, and status.json updates."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Optional

_LOG_FILE: Optional[Path] = None
_NVML_INIT: Optional[bool] = None
_PYNVML = None


def set_log_file(path: str | Path | None) -> None:
    global _LOG_FILE
    if path is None:
        _LOG_FILE = None
    else:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _LOG_FILE = p


def fmt_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "?"
    s = int(round(seconds))
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    if d > 0:
        return f"{d}d{h}h"
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{sec:02d}s"
    return f"{sec}s"


def _physical_gpu_index(local_idx: int) -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        return local_idx
    parts = [p.strip() for p in vis.split(",") if p.strip()]
    if 0 <= local_idx < len(parts) and parts[local_idx].isdigit():
        return int(parts[local_idx])
    return local_idx


def query_nvml_mem_gib(local_idx: int = 0) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (proc_used_gib, dev_used_gib, dev_total_gib) via NVML or nvidia-smi fallback."""
    global _NVML_INIT, _PYNVML
    phys = _physical_gpu_index(local_idx)
    pid = os.getpid()
    if _NVML_INIT is None:
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            _PYNVML = pynvml
            _NVML_INIT = True
        except Exception:
            _NVML_INIT = False
    if _NVML_INIT and _PYNVML is not None:
        try:
            h = _PYNVML.nvmlDeviceGetHandleByIndex(phys)
            mem = _PYNVML.nvmlDeviceGetMemoryInfo(h)
            proc_used = None
            for p in _PYNVML.nvmlDeviceGetComputeRunningProcesses(h):
                if p.pid == pid and getattr(p, "usedGpuMemory", None) is not None:
                    proc_used = p.usedGpuMemory / (1024 ** 3)
                    break
            return proc_used, mem.used / (1024 ** 3), mem.total / (1024 ** 3)
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(phys), "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        ).strip()
        used_m, tot_m = [float(x.strip()) for x in out.split(",")[:2]]
        proc_used = None
        pout = subprocess.check_output(
            ["nvidia-smi", "-i", str(phys), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
        ).strip()
        for line in pout.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 2 and cols[0].isdigit() and int(cols[0]) == pid:
                proc_used = float(cols[1]) / 1024.0
                break
        return proc_used, used_m / 1024.0, tot_m / 1024.0
    except Exception:
        return None, None, None


def gpu_mem_str(local_idx: int = 0) -> str:
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        res = torch.cuda.memory_reserved(local_idx) / (1024 ** 3)
        alloc = torch.cuda.memory_allocated(local_idx) / (1024 ** 3)
        proc_nvml, dev_nvml, total = query_nvml_mem_gib(local_idx)
        tot = total if total is not None else torch.cuda.get_device_properties(local_idx).total_memory / (1024 ** 3)
        shown = proc_nvml if proc_nvml is not None else (dev_nvml if dev_nvml is not None else res)
        return f"gpu{local_idx} {shown:.1f}/{tot:.1f} GiB (res {res:.1f}, alloc {alloc:.1f})"
    except Exception:
        return "gpu?"


def log(stage: str, msg: str, *, log_file: str | Path | None = None) -> str:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{stage}] {msg}"
    print(line, flush=True)
    target = Path(log_file) if log_file is not None else _LOG_FILE
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return line


def atomic_write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def update_status(suite_dir: str | Path | None, **fields: Any) -> None:
    if not suite_dir:
        return
    p = Path(suite_dir) / "status.json"
    cur: dict[str, Any] = {}
    if p.is_file():
        try:
            cur = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update({k: v for k, v in fields.items() if v is not None})
    cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(p, cur)


def record_failure(exp_dir: str | Path, stage: str, detail: str) -> None:
    p = Path(exp_dir) / "FAILED"
    p.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    text = f"[{ts}] stage={stage}\n{detail}\n"
    tmp = p.with_name(f".FAILED.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--msg", required=True)
    ap.add_argument("--suite-dir", default=None)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--phase", default=None)
    ap.add_argument("--pct", type=float, default=None)
    ap.add_argument("--eta", default=None)
    args = ap.parse_args()
    log(args.stage, args.msg)
    if args.suite_dir:
        update_status(args.suite_dir, experiment=args.exp, stage=args.phase or args.stage,
                      progress_pct=args.pct, eta=args.eta, message=args.msg)


if __name__ == "__main__":
    _cli()
