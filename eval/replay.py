"""
eval/replay.py - Offline replay of the live-video decision loop (no Gemini calls).

Answers the "compared with what?" question for Goal 3: with identical clips and
identical injected faults, what does the agent do on unreliable input when the
camera-health monitor is OFF versus ON?

Per frame it mirrors server.py's /api/video/frame logic: CSRT tracking, drift /
lost / deferred-release / blocked-path checks, replan debounce and cooldown, and
the monitor gate (an unhealthy frame suppresses replans). It additionally models
the arm: it completes one pick-and-place every STEP_FRAMES permitted frames and
pauses on unhealthy frames (the frontend pause), so we can count ACTIONS TAKEN
ON UNRELIABLE INPUT, not just replans.

Three configurations (identical clips, faults and onsets across all three):
    baseline   monitor off, MAX_MISSES=1, MIN_BLOCKED=1   (behaviour before the stability changes)
    stability  monitor off, MAX_MISSES=5, MIN_BLOCKED=3   (Case 1/2 changes only)
    monitored  monitor on,  MAX_MISSES=5, MIN_BLOCKED=3   (full system)

Metrics per run:
    replans_in      replans triggered on frames inside the fault window
    replans_out     replans triggered outside the window
    steps_in        pick-and-place steps completed while the camera was faulted
    steps_total     steps completed over the whole run

Each replan costs 2 Gemini requests (detect + plan) in the live system.

The replan itself is approximated: no Gemini call is made, so trackers are
re-initialised at their last known boxes on the current frame and the plan
restarts from step 0. Replan TRIGGERS and the actions taken are what is measured.

Usage (repo root; needs clips/N.mp4 and clips/N_ws.json from cli/detect.py):
    python eval/replay.py clips/1.mp4 clips/2.mp4 clips/3.mp4 clips/4.mp4
    python eval/replay.py clips/4.mp4 --repeats 5 --out eval/results_replay
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import inject_faults as inj                                              # noqa: E402
from core.camera_health import CameraHealthMonitor, HealthConfig         # noqa: E402
from core.gemini_agents import (                                         # noqa: E402
    _heuristic_plan, _enforce_safety, _path_crosses_any_zone, _in_any_zone,
)
from tracker import ObjectTracker, check_drift, bbox_px_from_normalized  # noqa: E402

REPLAN_COOLDOWN_S = 8.0     # server.py REPLAN_COOLDOWN
STEP_FRAMES = 22            # ~4.4 s per pick-and-place at 5 fps (sim phases)

CONFIGS = {
    "baseline":  dict(monitor=False, max_misses=1, min_blocked=1),
    "stability": dict(monitor=False, max_misses=5, min_blocked=3),
    "monitored": dict(monitor=True,  max_misses=5, min_blocked=3),
}
SELECTED = [("none", "control"), ("blur", "sigma3"), ("exposure", "x0.45"),
            ("obstruction", "80%"), ("freeze", "3s")]


# ============================================================
# SCENE SETUP
# ============================================================

def load_scene(clip_path):
    ws_path = os.path.splitext(clip_path)[0] + "_ws.json"
    if not os.path.exists(ws_path):
        raise SystemExit(f"Missing {ws_path} (run: python cli/detect.py <first-frame.png> -o {ws_path})")
    ws = json.load(open(ws_path))["workspace"]
    objects, zones = ws.get("objects", []), ws.get("safety_zones", [])
    plan = _heuristic_plan(objects, zones)                     # offline planner, no API
    plan, _ = _enforce_safety(plan, zones, objects, defer_in_zone=True)
    return ws, plan


def make_trackers(boxes, frame, max_misses):
    """boxes: {object_id: (x, y, w, h)} in pixels."""
    out = {}
    for oid, (x, y, bw, bh) in boxes.items():
        if bw > 0 and bh > 0:
            t = ObjectTracker(oid, (x, y, bw, bh), frame)
            t.MAX_MISSES = max_misses
            out[oid] = t
    return out


# ============================================================
# ONE REPLAY
# ============================================================

def replay(frames, fps, ws, plan, cfg, gt, health_cfg):
    h, w = frames[0].shape[:2]
    seq = plan.get("sequence", [])
    zones = ws.get("safety_zones", [])
    human_zones = [z for z in zones if z.get("type") == "human_presence"]
    cooldown_frames = round(REPLAN_COOLDOWN_S * fps)

    boxes = {o["id"]: bbox_px_from_normalized(o["bounding_box"], w, h)
             for o in ws["objects"] if o.get("bounding_box")}
    anchors = {o["id"]: dict(o["centroid"]) for o in ws["objects"]}
    trackers = make_trackers(boxes, frames[0], cfg["max_misses"])
    mon = CameraHealthMonitor(health_cfg) if cfg["monitor"] else None

    step_idx, phase = 0, 0
    last_replan, streak = 0, 0          # grace period after init, like the server
    replans_in = replans_out = steps_in = steps_total = 0

    for i, f in enumerate(frames):
        health = mon.check(f) if mon else None
        healthy = health is None or health.healthy

        positions, lost = {}, []
        for oid, t in trackers.items():
            ok, _ = t.update(f)
            if ok:
                cx, cy = t.centroid_normalized(w, h)
                positions[oid] = (cx, cy)
            if t.lost:
                lost.append(oid)

        stale = release = blocked = False
        for step in seq[step_idx:]:
            oid = step.get("object_id")
            if oid and oid in positions and oid in anchors:
                a = anchors[oid]
                if check_drift(positions[oid], (a["x"], a["y"])):
                    stale = True
            if step.get("deferred") and oid in anchors:
                pos = positions.get(oid) or (anchors[oid]["x"], anchors[oid]["y"])
                if not _in_any_zone(pos[0], pos[1], human_zones):
                    release = True
            frm, to = step.get("from", {}), step.get("to", {})
            if frm and to and not step.get("skip"):
                if _path_crosses_any_zone(frm.get("x", 0), frm.get("y", 0),
                                          to.get("x", 0), to.get("y", 0), zones):
                    blocked = True

        streak = streak + 1 if blocked else 0
        needs = bool(stale or lost or release or streak >= cfg["min_blocked"])
        if not healthy:                       # monitor gate (server.py)
            needs, streak = False, 0

        if needs and (i - last_replan) >= cooldown_frames:
            if gt[i]:
                replans_in += 1
            else:
                replans_out += 1
            last_replan = i
            boxes = {oid: t._bbox for oid, t in trackers.items()}
            trackers = make_trackers(boxes, f, cfg["max_misses"])
            anchors = {oid: {"x": t.centroid_normalized(w, h)[0], "y": t.centroid_normalized(w, h)[1]}
                       for oid, t in trackers.items()}
            step_idx, phase = 0, 0

        # arm: one pick-and-place per STEP_FRAMES permitted frames; paused when unhealthy
        while step_idx < len(seq) and (seq[step_idx].get("skip") or seq[step_idx].get("deferred")):
            step_idx += 1
        if healthy and step_idx < len(seq):
            phase += 1
            if phase >= STEP_FRAMES:
                phase = 0
                step_idx += 1
                steps_total += 1
                if gt[i]:
                    steps_in += 1

    return dict(replans_in=replans_in, replans_out=replans_out,
                steps_in=steps_in, steps_total=steps_total)


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--window-s", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "results_replay"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    health_cfg = HealthConfig.from_env()
    with open(os.path.join(args.out, "thresholds.json"), "w") as fh:
        json.dump({"thresholds": asdict(health_cfg), "configs": CONFIGS, "args": vars(args)}, fh, indent=2)

    case_lookup = {(f, s): (k, (f, s, p)) for k, (f, s, p) in enumerate(inj.CASES)}
    runs = []
    for ci, path in enumerate(args.clips):
        frames, fps = inj.load_clip(path, args.fps)
        name = os.path.basename(path)
        ws, plan = load_scene(path)
        n_steps = sum(1 for s in plan["sequence"] if not (s.get("skip") or s.get("deferred")))
        print(f"{name}: {len(frames)} frames, {len(ws['objects'])} objects, "
              f"{n_steps}/{len(plan['sequence'])} executable steps")
        for case_key in SELECTED:
            k, case = case_lookup[case_key]
            fault, sev, param = case
            for rep in range(args.repeats):
                rng = np.random.default_rng([args.seed, ci, k, rep])   # same onset for every config
                win = max(1, round(args.window_s * fps))
                span = round(param * fps) if fault == "freeze" else win
                start = inj.pick_start(len(frames), max(win, span), rng)
                seq, gt, _ = inj.inject(frames, fault, param, start, win, fps, rng)
                for cname, cfg in CONFIGS.items():
                    r = replay(seq, fps, ws, plan, cfg, gt, health_cfg)
                    runs.append(dict(clip=name, fault=fault, severity=sev, repeat=rep,
                                     config=cname, window_frames=int(gt.sum()), **r))

    # ---- write + summarise
    keys = list(runs[0].keys())
    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(runs)

    rows = []
    for fault, sev in SELECTED:
        for cname in CONFIGS:
            rs = [r for r in runs if r["fault"] == fault and r["severity"] == sev and r["config"] == cname]
            row = dict(fault=fault, severity=sev, config=cname, runs=len(rs))
            for m in ("replans_in", "replans_out", "steps_in", "steps_total"):
                mean, s, _ = inj._ms([float(r[m]) for r in rs])
                row[m + "_mean"], row[m + "_s"] = mean, s
            row["requests_per_run"] = 2 * (row["replans_in_mean"] + row["replans_out_mean"])
            rows.append(row)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'fault':<12}{'severity':<9}{'config':<11}{'runs':>5}  {'replans in':>12}{'replans out':>13}"
          f"{'steps in':>11}{'steps tot':>11}{'gemini req':>12}")
    print("-" * 98)
    for r in rows:
        print(f"{r['fault']:<12}{r['severity']:<9}{r['config']:<11}{r['runs']:>5}  "
              f"{inj._fmt(r['replans_in_mean'], r['replans_in_s']):>12}"
              f"{inj._fmt(r['replans_out_mean'], r['replans_out_s']):>13}"
              f"{inj._fmt(r['steps_in_mean'], r['steps_in_s']):>11}"
              f"{inj._fmt(r['steps_total_mean'], r['steps_total_s']):>11}"
              f"{r['requests_per_run']:>12.1f}")
    print(f"\nWrote runs.csv, summary.csv, thresholds.json to {args.out}")
    print("control rows = fault-free clips: 'replans out' there is the spurious-replan count (Case 1/2 comparison).")


if __name__ == "__main__":
    main()