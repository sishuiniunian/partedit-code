"""Progress and timing for one checkpoint sweep. Times use the machine's local zone."""
import json
import time
from datetime import datetime, timedelta

from partedit.log import atomic_write_json, fmt_eta, log


def estimate(done, total, elapsed, remaining_jobs, history, phase):
    # Durations of completed full jobs include loading and scoring. Never extrapolate
    # from cached checkpoints or count previously saved images as new throughput.
    full = sum(history) / len(history) if history else None
    current = None
    if phase == "inference" and done:
        current = elapsed * (total - done) / done
    if phase == "done":
        current = 0
    if full is None:
        if phase == "inference" and done:
            full = elapsed * total / done
        else:
            return current, None
    if current is None:
        return None, None
    return current, current + full * remaining_jobs


class Progress:
    def __init__(self, out, interval, total):
        self.out, self.interval, self.total = out, interval, total
        self.start = time.monotonic()
        self.history = []
        self.failures = 0
        self.complete = 0

    def msg(self, text):
        log("real_bench", text, log_file=self.out / "progress.log")

    def begin(self, index, exp, epoch, files, remaining):
        self.index, self.exp, self.epoch = index, exp, epoch
        self.remaining = remaining
        self.files = files
        self.started = time.monotonic()
        self.initial = sum(p.is_file() for p in files)
        self.new_run = False
        self.score_start = None
        self.last = 0
        self.report("start", force=True)

    def report(self, phase, force=False):
        now = time.monotonic()
        if not force and now-self.last < self.interval:
            return
        self.last = now
        count = len(self.files)
        done = count if phase in ("cached", "done") else sum(p.is_file() for p in self.files)
        if phase == "inference":
            self.new_run = True
        if phase == "failed":
            self.failures += 1
        if phase in ("cached", "done"):
            self.complete += 1
        if phase == "done" and self.new_run and not self.initial:
            self.history.append(now-self.started)
        cur, eta = estimate(done-self.initial, count-self.initial, now-self.started,
                            self.remaining, self.history, phase)
        scored = None
        if phase == "scoring":
            if self.score_start is None:
                self.score_start = now
            path = self.files[0].parent.parent / "scored.json"
            scored = json.loads(path.read_text())["count"] if path.is_file() else 0
            if scored:
                cur = (now - self.score_start) * (count-scored) / scored
                full = sum(self.history)/len(self.history) if self.history else now-self.started+cur
                eta = cur + self.remaining * full
        if eta is None and self.history:
            mean = sum(self.history)/len(self.history)
            eta = mean * self.remaining + (max(0, mean-(now-self.started)) if phase in ("start", "inference", "scoring") else 0)
        if phase in ("done", "cached", "failed") and self.index == self.total:
            eta = 0
        wall = datetime.now().astimezone()
        finish = (wall + timedelta(seconds=eta)).isoformat(timespec="seconds") if eta is not None else None
        state = dict(updated_at=wall.isoformat(timespec="seconds"), experiment=self.exp, epoch=self.epoch,
                     stage=phase, job=self.index, jobs=self.total, completed=self.complete, failed=self.failures,
                     images=done, cases=count, elapsed_sec=round(now-self.start), job_elapsed_sec=round(now-self.started),
                     scored=scored, stage_eta_sec=round(cur) if cur is not None else None,
                     remaining_sec=round(eta) if eta is not None else None, estimated_finish=finish)
        atomic_write_json(self.out/"progress.json", state)
        stage_count = f"scored {scored}/{count}" if scored is not None else f"images {done}/{count} ({done/count:.1%})"
        self.msg(f"[{self.index}/{self.total}] {self.exp} Ep{self.epoch} {phase} | "
                 f"{stage_count} | jobs OK {self.complete} failed {self.failures} | "
                 f"elapsed {fmt_eta(now-self.start)} | stage left {fmt_eta(cur)} | "
                 f"batch left ~{fmt_eta(eta)} finish {finish or 'pending'}")
