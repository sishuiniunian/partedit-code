#!/usr/bin/env python3
"""Download, SHA256-verify, and unpack ZiYu1510/partedit into $PARTEDIT_ROOT."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

REPO = "ZiYu1510/partedit"
REV_DATASET = "17355762e8db956b2e355c728c0791795813098f"
REV_REAL = "40f4768187755b79e3dd729ce4dea0299db5469b"
DATASET_INDEX_SHA = "b193c6fb40dfd59fb333c263737a1d304535ea9fd6277eee6b4c6fa77480afd4"

METRIC_SPECS = [
    ("metrics/alexnet-owt-7be5be79.pth", "alexnet-owt-7be5be79.pth",
     "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"),
    ("metrics/lpips_alex_lin.pth", "lpips_alex_lin.pth",
     "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_download(endpoint: str, rev: str, remote_path: str, dest: Path, expected_sha: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_sha is None or sha256_file(dest) == expected_sha:
            log(f"SKIP already verified: {dest.name}")
            return dest
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    url = f"{endpoint.rstrip('/')}/datasets/{REPO}/resolve/{rev}/{remote_path}"
    for attempt in range(1, 8):
        t0 = time.time()
        start_sz = part.stat().st_size if part.is_file() else 0
        cmd = [
            "curl", "-fL", "-C", "-", "--silent", "--show-error",
            "--connect-timeout", "20", "--speed-limit", "30000", "--speed-time", "90",
            "--retry", "3", "--retry-delay", "3",
            "-o", str(part), url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt = max(time.time() - t0, 1e-3)
        end_sz = part.stat().st_size if part.is_file() else 0
        mb_s = (end_sz - start_sz) / dt / (1024 * 1024)
        if res.returncode == 0 and part.is_file():
            if expected_sha:
                got = sha256_file(part)
                if got != expected_sha:
                    log(f"SHA mismatch for {remote_path} (attempt {attempt}): {got[:12]} != {expected_sha[:12]}")
                    part.unlink(missing_ok=True)
                    time.sleep(3)
                    continue
            part.replace(dest)
            log(f"DONE {remote_path} ({dest.stat().st_size / (1024**2):.1f} MiB, {mb_s:.2f} MiB/s)")
            return dest
        log(f"Retry {attempt}/7 for {remote_path} (rc={res.returncode}, {mb_s:.2f} MiB/s): {res.stderr.strip()}")
        if "416" in res.stderr:
            part.unlink(missing_ok=True)
        time.sleep(min(5 * attempt, 25))
    raise RuntimeError(f"Failed to download {remote_path} after 7 attempts")


def extract_shard(tar_path: Path, dest_root: Path, shard_sha: str, label: str) -> int:
    done = dest_root / f".ok-{shard_sha}"
    if done.is_file():
        log(f"SKIP already extracted {label}")
        return 0
    dest_root.mkdir(parents=True, exist_ok=True)
    count = 0
    resolved_root = dest_root.resolve()
    with tarfile.open(tar_path) as tf:
        for member in tf:
            if member.isdir():
                continue
            target = dest_root / member.name
            if not member.isfile() or not target.resolve().is_relative_to(resolved_root):
                raise ValueError(f"Unsafe tar entry: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            count += 1
    done.touch()
    log(f"EXTRACTED {label}: {count} files -> {dest_root}")
    return count


def verify_splits(data_root: Path, check_blender: bool, check_real: bool) -> None:
    if check_blender:
        blender = data_root / "blender"
        for split, exp in [("train", 8343), ("val", 492), ("test", 966)]:
            lines = [json.loads(l) for l in (blender / "manifests" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
            assert len(lines) == exp, f"{split}: {len(lines)} != {exp}"
            for row in lines:
                for k in ("source_image", "coarse_mask", "target_image", "exact_mask"):
                    if not (blender / row[k]).is_file():
                        raise FileNotFoundError(blender / row[k])
            log(f"VERIFIED blender/{split}: {len(lines)} samples OK")
    if check_real:
        real = data_root / "real"
        rlines = [json.loads(l) for l in (real / "human_coarse_manifest.jsonl").read_text().splitlines() if l.strip()]
        assert len(rlines) == 186, f"real: {len(rlines)} != 186"
        for row in rlines:
            for k in ("source_image", "coarse_mask", "target_image", "exact_mask"):
                if not (real / row[k]).is_file():
                    raise FileNotFoundError(real / row[k])
        log(f"VERIFIED real: {len(rlines)} samples OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and verify ZiYu1510/partedit datasets & metric weights.")
    ap.add_argument("--root", default=os.environ.get("PARTEDIT_ROOT", os.environ.get("PART_EDIT_RESOURCES", "/root/data")))
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("MAX_WORKERS", "6")))
    ap.add_argument("--only", choices=["all", "metrics", "real", "blender"], default="all")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    data_root = root / "datasets"
    metrics_dir = root / "models" / "metrics"
    dl_dir = root / ".downloads" / "partedit"
    dl_dir.mkdir(parents=True, exist_ok=True)
    rb_link = data_root / "real_bench_pairs"
    if not rb_link.exists():
        data_root.mkdir(parents=True, exist_ok=True)
        rb_link.symlink_to("real")

    want_metrics = args.only in ("all", "metrics")
    want_real = args.only in ("all", "real")
    want_blender = args.only in ("all", "blender")

    t_all = time.time()
    log(f"Starting download into {root} via {args.endpoint} (workers={args.workers}, only={args.only})")
    tasks = []

    if want_metrics:
        for rp, fn, sha in METRIC_SPECS:
            tasks.append(("metric", REV_DATASET, rp, metrics_dir / fn, sha, None, rp))

    real_idx_sha = blender_idx_sha = None
    real_idx = blender_idx = None
    if want_real:
        p = dl_dir / "real_bundle_index.json"
        curl_download(args.endpoint, REV_REAL, "real_bench/bundle_index.json", p)
        real_idx_sha = sha256_file(p)
        real_idx = json.loads(p.read_text(encoding="utf-8"))
        for i, s in enumerate(real_idx["shards"], 1):
            tasks.append(("shard", REV_REAL, f"real_bench/{s['path']}", dl_dir / "real" / s["path"],
                          s["sha256"], data_root / "real", f"real {i}/{len(real_idx['shards'])} ({s['path']})"))

    if want_blender:
        p = dl_dir / "blender_bundle_index.json"
        curl_download(args.endpoint, REV_DATASET, "dataset/bundle_index.json", p, DATASET_INDEX_SHA)
        blender_idx_sha = sha256_file(p)
        blender_idx = json.loads(p.read_text(encoding="utf-8"))
        for i, s in enumerate(blender_idx["shards"], 1):
            tasks.append(("shard", REV_DATASET, f"dataset/{s['path']}", dl_dir / "blender" / s["path"],
                          s["sha256"], data_root / "blender", f"blender {i}/{len(blender_idx['shards'])} ({s['path']})"))

    def run_task(t):
        kind, rev, rp, dst, sha, dest_root, label = t
        if kind == "metric":
            curl_download(args.endpoint, rev, rp, dst, sha)
            return
        if (dest_root / f".ok-{sha}").is_file():
            log(f"SKIP already unpacked {label}")
            return
        curl_download(args.endpoint, rev, rp, dst, sha)
        extract_shard(dst, dest_root, sha, label)
        dst.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_task, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if want_real and real_idx is not None:
        (data_root / "real/.resource_receipt.json").write_text(
            json.dumps({"bundle_index_sha256": real_idx_sha, "subset": bool(real_idx.get("subset", False))}) + "\n",
            encoding="utf-8",
        )
    if want_blender and blender_idx is not None:
        (data_root / "blender/.resource_receipt.json").write_text(
            json.dumps({"bundle_index_sha256": blender_idx_sha, "subset": bool(blender_idx.get("subset", False))}) + "\n",
            encoding="utf-8",
        )
    verify_splits(data_root, want_blender, want_real)
    log(f"ALL_DONE in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
