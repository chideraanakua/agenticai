"""Experiment switches, read from environment variables (or .env)."""
import os
from dotenv import load_dotenv

load_dotenv()


def _flag(name, default):
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "on", "yes")


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


CAMERA_MONITOR = _flag("CAMERA_MONITOR", False)  # change default to True once the monitor exists
MAX_MISSES = _int("MAX_MISSES", 5)
MIN_BLOCKED_FRAMES = _int("MIN_BLOCKED_FRAMES", 3)
VIDEO_RULES = _flag("VIDEO_RULES", True)


def summary():
    return (f"CAMERA_MONITOR={CAMERA_MONITOR} MAX_MISSES={MAX_MISSES} "
            f"MIN_BLOCKED_FRAMES={MIN_BLOCKED_FRAMES} VIDEO_RULES={VIDEO_RULES}")