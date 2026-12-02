"""Unified structured logging, NVML VRAM & GPU-Util reporting, ETA formatting, and status.json updates."""
from __future__ import annotations

import argparse, json, os, subprocess, time
from pathlib import Path
from typing import Any, Optional

_LOG_FILE: Optional[Path] = None
_NVML_INIT: Optional[bool] = None
_PYNVML = None


def set_log_file(path: str | Path | None) -> None:
    global _LOG_FILE
    if path is None:
        _LOG_FILE = None
    else:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True); _LOG_FILE = p


def fmt_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "?"
    d, rem = divmod(int(round(seconds)), 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    return f"{d}d{h}h" if d else (f"{h}h{m:02d}m" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s"))


def _physical_gpu_index(local_idx: int) -> int:
    vis = [p.strip() for p in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if p.strip()]
    return int(vis[local_idx]) if 0 <= local_idx < len(vis) and vis[local_idx].isdigit() else local_idx


def query_nvml_stats(local_idx: int = 0) -> tuple[Optional[float], Optional[float], Optional[float], Optional[int]]:
    """Return (proc_mem_gib, dev_mem_gib, dev_total_gib, gpu_util_pct) in a single NVML query."""
    global _NVML_INIT, _PYNVML
    phys, pid = _physical_gpu_index(local_idx), os.getpid()
    if _NVML_INIT is None:
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit(); _PYNVML, _NVML_INIT = pynvml, True
        except Exception:
            _NVML_INIT = False
    if _NVML_INIT and _PYNVML is not None:
        try:
            h = _PYNVML.nvmlDeviceGetHandleByIndex(phys)
            mem = _PYNVML.nvmlDeviceGetMemoryInfo(h)
            util = int(_PYNVML.nvmlDeviceGetUtilizationRates(h).gpu)
            proc = next((p.usedGpuMemory / 1024**3 for p in _PYNVML.nvmlDeviceGetComputeRunningProcesses(h)
                         if p.pid == pid and getattr(p, "usedGpuMemory", None) is not None), None)
            return proc, mem.used / 1024**3, mem.total / 1024**3, util
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(phys), "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=2, stderr=subprocess.DEVNULL,
        ).strip()
        used_m, tot_m, util_s = [x.strip() for x in out.split(",")[:3]]
        return None, float(used_m) / 1024.0, float(tot_m) / 1024.0, int(float(util_s))
    except Exception:
        return None, None, None, None


def query_nvml_mem_gib(local_idx: int = 0) -> tuple[Optional[float], Optional[float], Optional[float]]:
    p, d, t, _ = query_nvml_stats(local_idx)
    return p, d, t


def gpu_mem_str(local_idx: int = 0, stats: Optional[tuple] = None) -> str:
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        res, alloc = torch.cuda.memory_reserved(local_idx) / 1024**3, torch.cuda.memory_allocated(local_idx) / 1024**3
        proc_nvml, dev_nvml, total, util = stats if stats is not None else query_nvml_stats(local_idx)
        tot = total if total is not None else torch.cuda.get_device_properties(local_idx).total_memory / 1024**3
        shown = proc_nvml if proc_nvml is not None else (dev_nvml if dev_nvml is not None else res)
        u_str = f" util={util}%" if util is not None else ""
        return f"gpu{local_idx} {shown:.1f}/{tot:.1f} GiB{u_str} (res {res:.1f}, alloc {alloc:.1f})"
    except Exception:
        return "gpu?"


def log(stage: str, msg: str, *, log_file: str | Path | None = None) -> str:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{stage}] {msg}"
    print(line, flush=True)
    target = Path(log_file) if log_file is not None else _LOG_FILE
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return line


def atomic_write_json(path: str | Path, data: Any) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def update_status(suite_dir: str | Path | None, **fields: Any) -> None:
    if not suite_dir:
        return
    p = Path(suite_dir) / "status.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    cur.update({k: v for k, v in fields.items() if v is not None})
    cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(p, cur)


def record_failure(exp_dir: str | Path, stage: str, detail: str) -> None:
    p = Path(exp_dir) / "FAILED"; p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".FAILED.{os.getpid()}.tmp")
    tmp.write_text(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] stage={stage}\n{detail}\n", encoding="utf-8")
    os.replace(tmp, p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--msg", required=True)
    ap.add_argument("--suite-dir", default=None); ap.add_argument("--exp", default=None)
    ap.add_argument("--phase", default=None); ap.add_argument("--pct", type=float, default=None); ap.add_argument("--eta", default=None)
    a = ap.parse_args()
    log(a.stage, a.msg)
    if a.suite_dir:
        update_status(a.suite_dir, experiment=a.exp, stage=a.phase or a.stage, progress_pct=a.pct, eta=a.eta, message=a.msg)
