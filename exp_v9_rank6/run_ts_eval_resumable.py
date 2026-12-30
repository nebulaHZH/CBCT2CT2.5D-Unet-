#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_ts_eval_resumable.py — Deadlock-proof per-case TotalSegmentator runner with timeout & retry.
Ensures every subject in a split has its predicted `.npz` mask cached, then runs eval_v9_suite.py.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--subset", default="test", choices=["val", "test"])
    ap.add_argument("--ts_cache_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--timeout_s", type=int, default=120)
    a = ap.parse_args()

    py_ts = str(ROOT / ".venv_ts" / "Scripts" / "python.exe")
    py_main = str(ROOT / ".venv" / "Scripts" / "python.exe")
    split = json.loads((ROOT / "splits" / "seed42_2025_ALL.json").read_text(encoding="utf-8"))
    subjs = sorted(split[a.subset])
    cache_dir = ROOT / a.ts_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = ROOT / a.pred_dir

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["CUDA_MODULE_LOADING"] = "LAZY"

    todo = [s for s in subjs if not (cache_dir / f"{s}.npz").is_file()]
    print(f"[TS_RESUMABLE] total={len(subjs)} cached={len(subjs)-len(todo)} todo={len(todo)}", flush=True)

    # Chunk in batches of 5 for fast weight-reuse; if a batch hangs/fails, fall back to 1-by-1
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ts_res_") as td:
        td_p = pathlib.Path(td)

        def _run_batch(batch: list[str], to_s: int) -> bool:
            sj = td_p / "b.json"
            oj = td_p / "o.json"
            sj.write_text(json.dumps(batch), encoding="utf-8")
            try:
                r = subprocess.run(
                    [
                        py_ts, str(ROOT / "exp_v9_rank6" / "eval_ts_worker.py"),
                        "--pred_dir", str(pred_dir),
                        "--subjects_json", str(sj),
                        "--native_dir", "data_hr/native_elx_org",
                        "--ts_masks_dir", "exp_v9_rank6/ts_masks",
                        "--out_json", str(oj),
                        "--fast", "1",
                        "--cache_seg_dir", str(cache_dir),
                    ],
                    env=env, timeout=to_s, check=False,
                )
                return r.returncode == 0
            except subprocess.TimeoutExpired:
                print(f"  [TIMEOUT] batch {batch} exceeded {to_s}s", flush=True)
                return False

        for i in range(0, len(todo), 5):
            batch = [s for s in todo[i : i + 5] if not (cache_dir / f"{s}.npz").is_file()]
            if not batch:
                continue
            tb = time.perf_counter()
            ok = _run_batch(batch, to_s=max(a.timeout_s, 55 * len(batch) + 60))
            if not ok:
                # Fall back to single-subject retries with hard timeout
                for s in batch:
                    if (cache_dir / f"{s}.npz").is_file():
                        continue
                    for attempt in range(1, 5):
                        if _run_batch([s], to_s=a.timeout_s) and (cache_dir / f"{s}.npz").is_file():
                            break
                        print(f"  [RETRY {attempt}/4] {s}", flush=True)
                    if not (cache_dir / f"{s}.npz").is_file():
                        raise RuntimeError(f"Failed to segment {s} after 4 retries!")
            done = sum(1 for s in subjs if (cache_dir / f"{s}.npz").is_file())
            print(f"  [PROGRESS] cached={done}/{len(subjs)} batch_dt={time.perf_counter()-tb:.1f}s total={time.perf_counter()-t0:.1f}s", flush=True)

    # Finally run eval_v9_suite.py which scores all 78 cached TS masks cleanly
    cmd = [
        py_main, str(ROOT / "exp_v9_rank6" / "eval_v9_suite.py"),
        "--name", a.name,
        "--pred_dir", a.pred_dir,
        "--subset", a.subset,
        "--run_ts", "1",
        "--ts_cache_dir", a.ts_cache_dir,
        "--out_json", a.out_json,
    ]
    subprocess.run(cmd, check=True)
    print(f"[TS_RESUMABLE DONE] {a.name} total={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
