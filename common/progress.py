"""Lightweight progress and ETA tracking utilities (standard library only)."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time


def format_duration(seconds):
    """Format seconds into a concise human-readable duration like '2h 14m 05s'."""
    if seconds is None or seconds < 0:
        return "unknown"
    total = int(round(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m {secs:02d}s"
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class ProgressTracker:
    """Tracks completed units, computes rolling speed/ETA, and persists progress.json."""

    def __init__(self, total_units, stage_name="run", progress_file=None, completed_offset=0, extra=None):
        if total_units < 1:
            raise ValueError("total_units must be positive")
        self.total_units = int(total_units)
        self.stage_name = str(stage_name)
        self.progress_file = Path(progress_file) if progress_file is not None else None
        self.completed_offset = int(completed_offset)
        self.completed_units = int(completed_offset)
        self.extra = dict(extra or {})
        self.started_monotonic = time.monotonic()
        self.started_utc = datetime.now(timezone.utc)

    def update(self, completed_units, status="running", extra=None):
        self.completed_units = int(completed_units)
        elapsed = max(0.0, time.monotonic() - self.started_monotonic)
        done_since_start = max(0, self.completed_units - self.completed_offset)
        remaining = max(0, self.total_units - self.completed_units)
        sec_per_unit = (elapsed / done_since_start) if done_since_start > 0 else None
        eta_seconds = (sec_per_unit * remaining) if sec_per_unit is not None else None
        now_utc = datetime.now(timezone.utc)
        eta_finish_utc = (
            (now_utc + timedelta(seconds=eta_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if eta_seconds is not None
            else None
        )
        pct = min(100.0, 100.0 * self.completed_units / self.total_units)
        payload = {
            "stage": self.stage_name,
            "status": status,
            "completed": self.completed_units,
            "total": self.total_units,
            "progress_pct": round(pct, 2),
            "elapsed_seconds": round(elapsed, 2),
            "elapsed_human": format_duration(elapsed),
            "sec_per_unit": round(sec_per_unit, 4) if sec_per_unit is not None else None,
            "eta_seconds": round(eta_seconds, 2) if eta_seconds is not None else None,
            "eta_human": format_duration(eta_seconds),
            "estimated_finish_utc": eta_finish_utc,
            "updated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if self.extra:
            payload.update(self.extra)
        if extra:
            payload.update(extra)
        if self.progress_file is not None:
            atomic_write_json(self.progress_file, payload)
        return payload

    def format_line(self, snapshot):
        speed = f"{snapshot['sec_per_unit']:.2f}s/step" if snapshot["sec_per_unit"] is not None else "warming-up"
        return (
            f"[PROGRESS:{snapshot['stage']}] "
            f"{snapshot['completed']}/{snapshot['total']} ({snapshot['progress_pct']:.1f}%) | "
            f"speed={speed} | elapsed={snapshot['elapsed_human']} | "
            f"ETA={snapshot['eta_human']}"
            + (f" (est. finish UTC {snapshot['estimated_finish_utc']})" if snapshot["estimated_finish_utc"] else "")
        )
