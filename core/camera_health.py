"""
core/camera_health.py - Frame-level camera health monitor (Goal 3).

Flags four fault types using cheap image statistics, no Gemini calls:

    blur         Laplacian variance too low, or a sharp drop vs. the healthy baseline
    exposure     frame too dark / too bright, or a sudden brightness shift
    frozen       consecutive near-identical frames (stalled stream)
    obstruction  large share of flat (low-texture) blocks, or a sudden rise in it

Usage (server.py, inside /api/video/frame, after the frame is resized):

    from core.camera_health import CameraHealthMonitor, monitor_enabled
    camera_monitor = CameraHealthMonitor()
    ...
    health = camera_monitor.check(frame) if monitor_enabled() else None
    if health is not None and not health.healthy:
        needs_replan = False          # block agent actions on unreliable input

Calibrate thresholds on your clean clips, then FREEZE them before measuring:

    python core/camera_health.py clips/clean.mp4

Every threshold can be overridden without editing code, e.g.
    CAMHEALTH_BLUR_MIN_VAR=55 CAMHEALTH_FROZEN_FRAMES=4 python server.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field, fields

import cv2
import numpy as np

ANALYSIS_SIZE = (320, 240)   # (w, h) - matches the tracking frame, keeps thresholds stable
BLOCK = 16                   # block size (px) for the flat-region map


# ============================================================
# CONFIG
# ============================================================

@dataclass
class HealthConfig:
    # blur
    blur_min_var: float = 40.0      # absolute floor on Laplacian variance
    blur_rel_drop: float = 0.35     # flag if variance < this * healthy baseline
    # exposure
    dark_mean: float = 35.0         # mean gray below this = too dark
    bright_mean: float = 220.0      # mean gray above this = washed out
    exposure_jump: float = 30.0     # |mean - baseline mean| above this = sudden shift
    # frozen frames
    frozen_diff: float = 0.15       # mean abs frame difference below this = "identical"
    frozen_frames: int = 5          # consecutive identical frames before flagging
    # obstruction
    flat_block_std: float = 5.0     # a block with gray std below this is "flat"
    obstruct_abs: float = 0.85      # flat fraction above this = covered
    obstruct_delta: float = 0.25    # flat fraction rise over baseline = covered
    # baseline
    baseline_alpha: float = 0.10    # EMA weight for the healthy baseline

    @classmethod
    def from_env(cls) -> "HealthConfig":
        cfg = cls()
        for f in fields(cls):
            raw = os.environ.get("CAMHEALTH_" + f.name.upper())
            if raw is None:
                continue
            try:
                setattr(cfg, f.name, type(getattr(cfg, f.name))(raw))
            except ValueError:
                print(f"[camera_health] ignoring bad value for CAMHEALTH_{f.name.upper()}: {raw!r}")
        return cfg


def monitor_enabled() -> bool:
    """CAMERA_MONITOR=off gives the unmonitored baseline; anything else (default) is on."""
    return os.environ.get("CAMERA_MONITOR", "on").strip().lower() not in ("off", "0", "false", "no")


# ============================================================
# METRICS (stateless)
# ============================================================

def prepare_gray(frame_bgr) -> np.ndarray:
    """Resize to the analysis size and convert to grayscale (uint8)."""
    if (frame_bgr.shape[1], frame_bgr.shape[0]) != ANALYSIS_SIZE:
        frame_bgr = cv2.resize(frame_bgr, ANALYSIS_SIZE, interpolation=cv2.INTER_AREA)
    if frame_bgr.ndim == 3:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return frame_bgr


def compute_metrics(gray: np.ndarray, prev_gray: np.ndarray | None, flat_block_std: float) -> dict:
    """Raw image statistics for one frame. No thresholds applied here."""
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())

    h, w = gray.shape
    bh, bw = h // BLOCK, w // BLOCK
    blocks = gray[: bh * BLOCK, : bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK).astype(np.float32)
    block_std = blocks.std(axis=(1, 3))
    flat_frac = float((block_std < flat_block_std).mean())

    frame_diff = None
    if prev_gray is not None and prev_gray.shape == gray.shape:
        frame_diff = float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean())

    return {"lap_var": lap_var, "mean": mean, "flat_frac": flat_frac, "frame_diff": frame_diff}


# ============================================================
# RESULT
# ============================================================

@dataclass
class HealthResult:
    healthy: bool
    reasons: list = field(default_factory=list)   # subset of: blur, exposure, frozen, obstruction, no_frame
    metrics: dict = field(default_factory=dict)
    ms: float = 0.0                               # time spent in check(), for the added-latency metric

    def to_dict(self) -> dict:
        return {
            "healthy": self.healthy,
            "reasons": list(self.reasons),
            "metrics": {k: (None if v is None else round(v, 3)) for k, v in self.metrics.items()},
            "ms": round(self.ms, 3),
        }


# ============================================================
# MONITOR (stateful)
# ============================================================

class CameraHealthMonitor:
    """
    Stateful per-stream monitor. Thread-safe: /api/video/frame may call check()
    from worker threads.

    The healthy baseline (sharpness, brightness, flat fraction) is updated ONLY
    from frames that pass every check, so a sustained fault cannot teach the
    monitor that "broken is normal". The flip side: a permanent change (lights
    switched off for good) keeps the monitor blocking until reset() is called.
    """

    def __init__(self, config: HealthConfig | None = None):
        self.cfg = config or HealthConfig.from_env()
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Forget the baseline and history (call on a new scan / new camera)."""
        self._prev_gray = None
        self._still_count = 0
        self._base_lap = None
        self._base_mean = None
        self._base_flat = None

    def check(self, frame_bgr) -> HealthResult:
        t0 = time.perf_counter()
        with self._lock:
            if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
                return HealthResult(False, ["no_frame"], {}, (time.perf_counter() - t0) * 1000)

            cfg = self.cfg
            gray = prepare_gray(frame_bgr)
            m = compute_metrics(gray, self._prev_gray, cfg.flat_block_std)
            reasons: list[str] = []

            # --- frozen: N consecutive (near-)identical frames ---
            if m["frame_diff"] is not None and m["frame_diff"] < cfg.frozen_diff:
                self._still_count += 1
            else:
                self._still_count = 0
            if self._still_count >= cfg.frozen_frames:
                reasons.append("frozen")

            # --- blur: absolute floor, or sharp drop vs. healthy baseline ---
            if m["lap_var"] < cfg.blur_min_var:
                reasons.append("blur")
            elif self._base_lap is not None and m["lap_var"] < cfg.blur_rel_drop * self._base_lap:
                reasons.append("blur")

            # --- exposure: too dark / too bright / sudden shift ---
            if m["mean"] < cfg.dark_mean or m["mean"] > cfg.bright_mean:
                reasons.append("exposure")
            elif self._base_mean is not None and abs(m["mean"] - self._base_mean) > cfg.exposure_jump:
                reasons.append("exposure")

            # --- obstruction: mostly flat, or flat share jumped over baseline ---
            if m["flat_frac"] > cfg.obstruct_abs:
                reasons.append("obstruction")
            elif self._base_flat is not None and (m["flat_frac"] - self._base_flat) > cfg.obstruct_delta:
                reasons.append("obstruction")

            healthy = not reasons
            if healthy:
                self._update_baseline(m)

            # always advance prev frame so frozen detection keeps working while unhealthy
            self._prev_gray = gray

            ms = (time.perf_counter() - t0) * 1000
            return HealthResult(healthy, reasons, m, ms)

    def _update_baseline(self, m: dict) -> None:
        a = self.cfg.baseline_alpha
        if self._base_lap is None:
            self._base_lap, self._base_mean, self._base_flat = m["lap_var"], m["mean"], m["flat_frac"]
        else:
            self._base_lap += a * (m["lap_var"] - self._base_lap)
            self._base_mean += a * (m["mean"] - self._base_mean)
            self._base_flat += a * (m["flat_frac"] - self._base_flat)


# ============================================================
# CLI: calibrate thresholds on a clip
# ============================================================

def _calibrate(path: str, target_fps: float = 5.0) -> int:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Could not open {path}")
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / target_fps))   # keep every Nth frame to match the live pipeline

    mon = CameraHealthMonitor()
    rows, flagged, n = [], {}, 0
    prev_gray = None
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        n += 1
        gray = prepare_gray(frame)
        rows.append(compute_metrics(gray, prev_gray, mon.cfg.flat_block_std))
        prev_gray = gray
        res = mon.check(frame)
        for r in res.reasons:
            flagged[r] = flagged.get(r, 0) + 1

    cap.release()
    if n == 0:
        print("No frames read")
        return 1

    print(f"\n{path}: {n} frames analysed (source {src_fps:.1f} fps, "
        f"every {stride}th frame = {src_fps / stride:.1f} fps)")
    for key in ("lap_var", "mean", "flat_frac", "frame_diff"):
        vals = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        if vals.size:
            p = np.percentile(vals, [1, 5, 50, 95, 99])
            print(f"  {key:<10} min={vals.min():8.2f}  p1={p[0]:8.2f}  p5={p[1]:8.2f}  "
                f"p50={p[2]:8.2f}  p95={p[3]:8.2f}  max={vals.max():8.2f}")
    print("\nCurrent thresholds:", {f.name: getattr(mon.cfg, f.name) for f in fields(HealthConfig)})
    if flagged:
        print("\nFlagged frames on this clip:", {k: f"{v}/{n}" for k, v in flagged.items()})
        print("On a CLEAN clip every one of these is a false block - loosen the relevant threshold.")
    else:
        print("\nNo frames flagged (0 false blocks on this clip).")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print("usage: python core/camera_health.py <clip.mp4> [target_fps=5]")
        sys.exit(2)
    fps = float(sys.argv[2]) if len(sys.argv) == 3 else 5.0
    sys.exit(_calibrate(sys.argv[1], fps))