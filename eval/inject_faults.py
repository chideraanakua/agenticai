"""
eval/inject_faults.py - Fault-injection evaluation of the camera-health monitor.

For every clip it runs a no-fault CONTROL plus four injected faults at three
severities each, several repeats per case (random fault onset and obstruction
side), always at the live pipeline's frame rate (default 5 fps). Ground truth is
the injected window: frames inside it are "unreliable", all others are "reliable".

Outputs (in --out, default eval/results/):
    frames.csv       one row per frame per run  (audit trail / plots)
    summary.csv      one row per (fault, severity): mean +/- s over runs
    thresholds.json  the exact thresholds and arguments used (freeze record)

Metrics (frame level unless noted):
    recall            flagged frames inside the window / frames inside the window
    recall_expected   same, but the flag must name the injected fault type
    detected          share of runs with at least one flag inside the window (event level)
    ttd_s             seconds from fault onset to first flag (detected runs only)
    false_block       flagged frames outside the window / frames outside the window
    ms                mean time spent inside monitor.check()

Usage (from the repo root):
    python eval/inject_faults.py clips/1.mp4 clips/2.mp4 clips/3.mp4
    python eval/inject_faults.py clips/*.mp4 --repeats 10 --seed 1

Thresholds come from HealthConfig (environment overrides CAMHEALTH_* still apply),
so freeze them BEFORE the measured run and do not change them afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.camera_health import CameraHealthMonitor, HealthConfig  # noqa: E402

FRAME_SIZE = (320, 240)   # (w, h): what the browser sends to /api/video/frame

# (fault, severity label, parameter)
#   blur         parameter = Gaussian sigma (px)
#   exposure     parameter = brightness gain (<1 darker)
#   obstruction  parameter = fraction of the frame area covered
#   freeze       parameter = duration of the stalled stream in seconds
CASES = [
    ("none", "control", None),
    ("blur", "sigma0.5", 0.5), ("blur", "sigma1", 1.0), ("blur", "sigma1.5", 1.5), ("blur", "sigma3", 3.0),
    ("exposure", "x0.85", 0.85), ("exposure", "x0.70", 0.70), ("exposure", "x0.45", 0.45), ("exposure", "x0.20", 0.20),
    ("obstruction", "20%", 0.20), ("obstruction", "30%", 0.30), ("obstruction", "40%", 0.40), ("obstruction", "80%", 0.80),
    ("freeze", "1s", 1.0), ("freeze", "3s", 3.0), ("freeze", "6s", 6.0),
]
EXPECTED_REASON = {"blur": "blur", "exposure": "exposure",
                   "obstruction": "obstruction", "freeze": "frozen"}
COVER_VALUE = 35          # gray level of the simulated lens cover


# ============================================================
# CLIP LOADING
# ============================================================

def load_clip(path: str, target_fps: float):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / target_fps))
    frames, idx = [], -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        frames.append(cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA))
    cap.release()
    return frames, src_fps / stride


# ============================================================
# FAULT INJECTION
# ============================================================

def _obstruct(frame, frac, side):
    out = frame.copy()
    h, w = out.shape[:2]
    if side in ("left", "right"):
        k = int(round(w * frac))
        if side == "left":
            out[:, :k] = COVER_VALUE
        else:
            out[:, w - k:] = COVER_VALUE
    else:
        k = int(round(h * frac))
        if side == "top":
            out[:k] = COVER_VALUE
        else:
            out[h - k:] = COVER_VALUE
    return out


def inject(frames, fault, param, start, win, fps, rng):
    """Returns (sequence, ground_truth_mask, window_end)."""
    seq = list(frames)
    gt = np.zeros(len(frames), dtype=bool)
    if fault == "none":
        return seq, gt, start

    if fault == "freeze":
        win = max(1, round(param * fps))
    end = min(len(frames), start + win)
    gt[start:end] = True

    if fault == "freeze":
        held = frames[start - 1]
        for i in range(start, end):
            seq[i] = held.copy()
    elif fault == "blur":
        for i in range(start, end):
            seq[i] = cv2.GaussianBlur(frames[i], (0, 0), param)
    elif fault == "exposure":
        for i in range(start, end):
            seq[i] = np.clip(frames[i].astype(np.float32) * param, 0, 255).astype(np.uint8)
    elif fault == "obstruction":
        side = str(rng.choice(["left", "right", "top", "bottom"]))
        for i in range(start, end):
            seq[i] = _obstruct(frames[i], param, side)
    else:
        raise ValueError(fault)
    return seq, gt, end


def pick_start(n, win, rng, warmup=15):
    lo = max(warmup, int(0.25 * n))
    hi = max(lo + 1, min(int(0.55 * n), n - win - 5))
    return int(rng.integers(lo, hi)) if hi > lo else lo


# ============================================================
# ONE RUN
# ============================================================

def run_case(frames, fps, clip_name, clip_i, case_i, rep, case, args, cfg, frame_writer):
    fault, sev, param = case
    rng = np.random.default_rng([args.seed, clip_i, case_i, rep])
    win = max(1, round(args.window_s * fps))
    start = pick_start(len(frames), max(win, round((param or 0) * fps) if fault == "freeze" else win), rng)
    seq, gt, end = inject(frames, fault, param, start, win, fps, rng)

    mon = CameraHealthMonitor(cfg)
    flagged = np.zeros(len(seq), dtype=bool)
    expected_hit = np.zeros(len(seq), dtype=bool)
    ms = []
    run_id = f"{clip_name}|{fault}|{sev}|{rep}"
    for i, f in enumerate(seq):
        res = mon.check(f)
        flagged[i] = not res.healthy
        expected_hit[i] = EXPECTED_REASON.get(fault, "") in res.reasons
        ms.append(res.ms)
        frame_writer.writerow([run_id, clip_name, fault, sev, rep, i, round(i / fps, 3),
                               int(gt[i]), int(flagged[i]), "+".join(res.reasons), round(res.ms, 3)])

    n_f = int(gt.sum())
    out = {"fault": fault, "severity": sev, "clip": clip_name,
           "recall": np.nan, "recall_expected": np.nan, "detected": np.nan, "ttd_s": np.nan,
           "false_block": float((flagged & ~gt).sum() / max(1, (~gt).sum())),
           "ms": float(np.mean(ms))}
    if n_f:
        out["recall"] = float((flagged & gt).sum() / n_f)
        out["recall_expected"] = float((expected_hit & gt).sum() / n_f)
        hit = np.flatnonzero(flagged & gt)
        out["detected"] = float(hit.size > 0)
        if hit.size:
            out["ttd_s"] = float((hit[0] - start) / fps)
    return out


# ============================================================
# AGGREGATION
# ============================================================

def _ms(vals):
    v = np.array([x for x in vals if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return (np.nan, np.nan, 0)
    return (float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0, int(v.size))


def summarise(results):
    keys = []
    for r in results:
        k = (r["fault"], r["severity"])
        if k not in keys:
            keys.append(k)
    rows = []
    for fault, sev in keys:
        rs = [r for r in results if r["fault"] == fault and r["severity"] == sev]
        row = {"fault": fault, "severity": sev, "runs": len(rs)}
        for m in ("recall", "recall_expected", "detected", "ttd_s", "false_block", "ms"):
            mean, s, n = _ms([r[m] for r in rs])
            row[m + "_mean"], row[m + "_s"] = mean, s
            if m == "ttd_s":
                row["ttd_n"] = n
        rows.append(row)
    return rows


def _fmt(mean, s, pct=False, digits=2):
    if np.isnan(mean):
        return "-"
    if pct:
        return f"{100 * mean:5.1f}±{100 * s:4.1f}%"
    return f"{mean:.{digits}f}±{s:.{digits}f}"


def print_table(rows):
    print(f"\n{'fault':<12}{'severity':<10}{'runs':>5}  {'recall':>13}{'recall(type)':>14}"
          f"{'detected':>10}{'ttd (s)':>13}{'false-block':>14}{'ms':>12}")
    print("-" * 105)
    for r in rows:
        print(f"{r['fault']:<12}{r['severity']:<10}{r['runs']:>5}  "
              f"{_fmt(r['recall_mean'], r['recall_s'], True):>13}"
              f"{_fmt(r['recall_expected_mean'], r['recall_expected_s'], True):>14}"
              f"{_fmt(r['detected_mean'], r['detected_s'], True):>10}"
              f"{_fmt(r['ttd_s_mean'], r['ttd_s_s']):>13}"
              f"{_fmt(r['false_block_mean'], r['false_block_s'], True):>14}"
              f"{_fmt(r['ms_mean'], r['ms_s'], digits=2):>12}")


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--fps", type=float, default=5.0, help="analysis rate (match the live pipeline)")
    ap.add_argument("--repeats", type=int, default=5, help="runs per (clip, case)")
    ap.add_argument("--window-s", type=float, default=6.0, help="fault length for blur/exposure/obstruction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "results"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = HealthConfig.from_env()
    with open(os.path.join(args.out, "thresholds.json"), "w") as f:
        json.dump({"thresholds": asdict(cfg), "args": vars(args)}, f, indent=2)

    results = []
    with open(os.path.join(args.out, "frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run_id", "clip", "fault", "severity", "repeat", "frame", "t_s",
                    "faulty", "flagged", "reasons", "ms"])
        for ci, path in enumerate(args.clips):
            frames, fps = load_clip(path, args.fps)
            name = os.path.basename(path)
            print(f"{name}: {len(frames)} frames at {fps:.1f} fps")
            if len(frames) < 40:
                print("  too short for injection (need >= 40 frames at the analysis rate), skipping")
                continue
            for k, case in enumerate(CASES):
                for rep in range(args.repeats):
                    results.append(run_case(frames, fps, name, ci, k, rep, case, args, cfg, w))

    rows = summarise(results)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print_table(rows)
    print(f"\nWrote frames.csv, summary.csv, thresholds.json to {args.out}")
    print("Control row: false_block there is the monitor's false-block rate on fault-free frames.")


if __name__ == "__main__":
    main()