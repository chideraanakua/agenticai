"""
gemini_agents.py — AI Agents

Agent 1 (Hybrid Detection):
    Gemini sees the full image → returns object names + rough bounding boxes
    OpenCV refines each rough box → snaps to precise contours via edge detection
    Result: pixel-perfect coordinates + semantic labels

Agent 2 (Sorting Planner):
    Takes workspace JSON → Gemini plans optimal sorting sequence
    Respects safety zones, minimizes moves, groups by category
    Falls back to heuristic if Gemini fails

Install:
    pip install google-genai opencv-python numpy Pillow
    export GEMINI_API_KEY="your-key-here"
"""

from google import genai
from google.genai import types
import cv2
import numpy as np
import json
import os
import re
import base64
import time
import traceback
from datetime import datetime, timezone
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv
load_dotenv()
from core.config import VIDEO_RULES

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
_client = None

_RETRY_DELAYS = [5, 15, 30]  # seconds between retries on rate-limit


def _gemini_with_retry(fn, status_cb=None):
    """
    Calls fn() which must return a Gemini response.
    Retries up to 3 times with increasing delays on 429 / quota errors.
    Raises on non-rate-limit errors or after all retries exhausted.
    """
    last_err = None
    for attempt, delay in enumerate([0] + _RETRY_DELAYS):
        if delay:
            msg = f"Rate limit — waiting {delay}s (retry {attempt}/{len(_RETRY_DELAYS)})"
            if status_cb:
                status_cb(msg)
            print(f"  [WARN] {msg}")
            time.sleep(delay)
        try:
            return fn()
        except Exception as e:
            err = str(e).lower()
            if any(k in err for k in ("429", "quota", "rate", "resource exhausted", "503", "unavailable", "high demand", "overloaded")):
                last_err = e
                continue
            raise  # non-rate-limit error — fail immediately
    raise last_err


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. "
                "Get a free key from https://aistudio.google.com/apikey"
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _repair_json(text):
    """
    Best-effort repair for common Gemini JSON issues:
    - Trailing commas before } or ]
    - Truncated response: close any unclosed brackets/braces
    """
    # Remove trailing commas
    text = re.sub(r',\s*([}\]])', r'\1', text)

    # If truncated mid-response, close open structures
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')
    # Strip any dangling partial token at the end (incomplete string or value)
    text = re.sub(r',?\s*"[^"]*$', '', text)   # incomplete key
    text = re.sub(r',?\s*\{[^}]*$', '', text)   # incomplete nested object
    if open_brackets > 0:
        text += ']' * open_brackets
    if open_braces > 0:
        text += '}' * open_braces
    return text


def _parse_json_response(text):
    original = text
    text = text.strip()
    fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        obj_match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', text)
        if obj_match:
            text = obj_match.group(1)

    # First attempt: parse as-is
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Second attempt: after repair
    try:
        return json.loads(_repair_json(text))
    except json.JSONDecodeError as e:
        print(f"  [DEBUG] JSON parse failed after repair: {e}")
        print(f"  [DEBUG] Raw Gemini response ({len(original)} chars):\n{original[:1000]}")
        raise


# ================================================================
# AGENT 1: HYBRID DETECTION (Gemini labels + OpenCV precision)
# ================================================================

DETECTION_PROMPT = """You are a workspace object detection system for a robotic sorting pipeline.

Analyze this overhead photo of a workspace (table, floor, lab bench, shelf, or any surface).

For EACH distinct movable object in the scene, provide:
1. A short descriptive label (e.g., "saucepan", "tv_remote", "cookbook", "glasses", "pen")
2. A category: kitchen, reading, electronics, writing, tools, beverage, or other
3. An APPROXIMATE bounding box as normalized coordinates (0.0 to 1.0)
   where (0,0) is top-left and (1,1) is bottom-right of the image

Also identify any humans or human body parts visible (hands, arms, feet, legs).

RULES:
- Detect movable objects only — not the surface itself, fixed furniture, walls, or floors
- Give your best estimate for bounding boxes — they do not need to be perfect
- Be specific with labels: "jim_beam_bottle" not just "bottle"

Respond ONLY with valid JSON, no markdown fences, no explanation:
{
    "objects": [
        {
            "label": "descriptive_name",
            "category": "category_name",
            "bbox": { "x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0 }
        }
    ],
    "humans": [
        {
            "label": "description",
            "bbox": { "x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0 }
        }
    ]
}"""


VIDEO_EXTRA_RULES = """
ADDITIONAL RULES FOR LIVE VIDEO FRAMES:
- Do not classify worn clothing, or items being held or touched by a person, as movable workspace objects. Represent visible people or body parts only in the "humans" list.
- Only list objects fully resting on the surface. If unsure, omit it.
- Include large or close-to-camera objects (e.g. a bottle filling much of the frame).
- If you cannot identify an object, label it "unknown_object" rather than guessing a specific name.
"""

VIDEO_DETECTION_PROMPT = DETECTION_PROMPT.replace(
    "\nRespond ONLY with valid JSON", VIDEO_EXTRA_RULES + "\nRespond ONLY with valid JSON", 1
)


def _video_gen_config(model_name):
    """Generation config for live-video detection (never used for photo uploads)."""
    base = dict(max_output_tokens=4096, response_mime_type="application/json")
    if str(model_name).lower().startswith("gemini-3"):
        # Gemini 3.x: use thinking_level, leave temperature at its default (per Google guidance).
        try:
            return types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="minimal"), **base
            )
        except Exception:  # older google-genai without thinking_level
            return types.GenerateContentConfig(**base)
    # Gemini 2.x: thinking_budget=0 turns thinking off.
    return types.GenerateContentConfig(
        temperature=0.0, thinking_config=types.ThinkingConfig(thinking_budget=0), **base
    )


def _match_previous_ids(objects, prev_objects, status=None):
    """
    Reuse IDs from the previous detection for objects that are clearly the same.
    Greedy nearest-centroid matching, each previous ID used at most once:
      same label    -> match within 0.15 (normalized units)
      same category -> match within 0.07
    Unmatched objects get fresh IDs that never collide with reused or retired ones.
    """
    if not objects or not prev_objects:
        return objects
    pairs = []
    for i, o in enumerate(objects):
        for j, pv in enumerate(prev_objects):
            pc = pv.get("centroid")
            if not pc or not pv.get("id"):
                continue
            d = ((o["centroid"]["x"] - pc["x"]) ** 2 + (o["centroid"]["y"] - pc["y"]) ** 2) ** 0.5
            if o["label"] == pv.get("label"):
                limit = 0.15
            elif o["category"] == pv.get("category"):
                limit = 0.07
            else:
                continue
            if d <= limit:
                pairs.append((d, i, j))
    pairs.sort()
    used_new, used_prev, assigned = set(), set(), {}
    for d, i, j in pairs:
        if i in used_new or j in used_prev:
            continue
        used_new.add(i); used_prev.add(j)
        assigned[i] = prev_objects[j]["id"]

    def _num(oid):
        try:
            return int(str(oid).split("_")[-1])
        except ValueError:
            return 0

    taken = set(assigned.values())
    counter = max([_num(pv.get("id")) for pv in prev_objects] + [_num(v) for v in taken] + [0]) + 1
    for i, o in enumerate(objects):
        if i in assigned:
            o["id"] = assigned[i]
        else:
            o["id"] = f"obj_{counter:03d}"
            counter += 1
    if status:
        status(f"  Reused {len(assigned)}/{len(objects)} object IDs from previous frame")
    return objects


def _build_video_prompt(prev_objects=None):
    prompt = VIDEO_DETECTION_PROMPT
    if prev_objects:
        prev = ", ".join(f"{o.get('id')}={o.get('label')}" for o in prev_objects)
        prompt += (
            "\n\nPREVIOUS FRAME OBJECTS (labels only, for consistency): " + prev +
            "\nIf an object is clearly the same one, reuse the same label."
        )
    return prompt


def _normalize_bbox(raw_bbox: dict) -> dict | None:
    """
    Normalize a Gemini-returned bbox to a {x_min, y_min, x_max, y_max} dict
    with all values in [0, 1]. Handles the 0-1000 convention some Gemini
    models use, reversed corners, and out-of-range values. Returns None
    if the bbox is unusable.
    """
    if not raw_bbox:
        return None
    try:
        x_min = float(raw_bbox.get("x_min", 0))
        y_min = float(raw_bbox.get("y_min", 0))
        x_max = float(raw_bbox.get("x_max", 1))
        y_max = float(raw_bbox.get("y_max", 1))
    except (TypeError, ValueError):
        return None

    # 0-1000 convention: if any value clearly exceeds 1, scale down
    if max(abs(x_min), abs(y_min), abs(x_max), abs(y_max)) > 1.5:
        x_min /= 1000.0
        y_min /= 1000.0
        x_max /= 1000.0
        y_max /= 1000.0

    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min

    x_min = max(0.0, min(1.0, x_min))
    y_min = max(0.0, min(1.0, y_min))
    x_max = max(0.0, min(1.0, x_max))
    y_max = max(0.0, min(1.0, y_max))

    if x_max - x_min < 0.001 or y_max - y_min < 0.001:
        return None

    return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}


def _refine_bbox_with_opencv(img, rough_bbox, padding_ratio=0.15):
    """
    Takes a rough bounding box from Gemini and refines it using
    OpenCV edge detection to snap to the actual object contour.
    """
    h, w = img.shape[:2]
    x_min = float(rough_bbox.get("x_min", 0))
    y_min = float(rough_bbox.get("y_min", 0))
    x_max = float(rough_bbox.get("x_max", 1))
    y_max = float(rough_bbox.get("y_max", 1))

    box_w = x_max - x_min
    box_h = y_max - y_min
    pad_x = box_w * padding_ratio
    pad_y = box_h * padding_ratio

    search_x1 = max(0, min(w, int((x_min - pad_x) * w)))
    search_y1 = max(0, min(h, int((y_min - pad_y) * h)))
    search_x2 = max(0, min(w, int((x_max + pad_x) * w)))
    search_y2 = max(0, min(h, int((y_max + pad_y) * h)))

    if search_x2 - search_x1 < 10 or search_y2 - search_y1 < 10:
        return rough_bbox, 0.0

    crop = img[search_y1:search_y2, search_x1:search_x2]
    if crop.size == 0:
        return rough_bbox, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.erode(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return rough_bbox, 0.0

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    crop_area = crop.shape[0] * crop.shape[1]

    if area < crop_area * 0.05:
        return rough_bbox, 0.0

    cx, cy, cw, ch = cv2.boundingRect(largest)

    refined = {
        "x_min": round((search_x1 + cx) / w, 4),
        "y_min": round((search_y1 + cy) / h, 4),
        "x_max": round((search_x1 + cx + cw) / w, 4),
        "y_max": round((search_y1 + cy + ch) / h, 4),
    }

    refined_area = (
        (refined["x_max"] - refined["x_min"])
        * (refined["y_max"] - refined["y_min"])
    )
    if refined_area < 0.001 or refined_area > 0.8:
        return rough_bbox, 0.0

    return refined, area / crop_area


def _refine_human_zone(img, rough_bbox, margin=0.05):
    """Refines human detection with skin-tone + edge detection."""
    h, w = img.shape[:2]
    x_min = float(rough_bbox.get("x_min", 0))
    y_min = float(rough_bbox.get("y_min", 0))
    x_max = float(rough_bbox.get("x_max", 1))
    y_max = float(rough_bbox.get("y_max", 1))

    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min
    x_min = max(0.0, min(1.0, x_min))
    y_min = max(0.0, min(1.0, y_min))
    x_max = max(0.0, min(1.0, x_max))
    y_max = max(0.0, min(1.0, y_max))

    pad = 0.05
    sx1 = max(0, min(w, int((x_min - pad) * w)))
    sy1 = max(0, min(h, int((y_min - pad) * h)))
    sx2 = max(0, min(w, int((x_max + pad) * w)))
    sy2 = max(0, min(h, int((y_max + pad) * h)))

    if sx2 - sx1 < 10 or sy2 - sy1 < 10:
        return _make_safety_polygon(rough_bbox, margin)

    crop = img[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return _make_safety_polygon(rough_bbox, margin)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    skin1 = cv2.inRange(hsv, np.array([0, 30, 80]), np.array([20, 180, 255]))
    skin2 = cv2.inRange(hsv, np.array([0, 20, 100]), np.array([18, 160, 255]))
    skin = cv2.bitwise_or(skin1, skin2)

    kernel = np.ones((9, 9), np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        largest = max(contours, key=cv2.contourArea)
        cx, cy, cw, ch = cv2.boundingRect(largest)
        refined = {
            "x_min": (sx1 + cx) / w,
            "y_min": (sy1 + cy) / h,
            "x_max": (sx1 + cx + cw) / w,
            "y_max": (sy1 + cy + ch) / h,
        }
        return _make_safety_polygon(refined, margin)

    return _make_safety_polygon(rough_bbox, margin)


def _make_safety_polygon(bbox, margin=0.05):
    return [
        {"x": round(max(0, bbox["x_min"] - margin), 4),
         "y": round(max(0, bbox["y_min"] - margin), 4)},
        {"x": round(min(1, bbox["x_max"] + margin), 4),
         "y": round(max(0, bbox["y_min"] - margin), 4)},
        {"x": round(min(1, bbox["x_max"] + margin), 4),
         "y": round(min(1, bbox["y_max"] + margin), 4)},
        {"x": round(max(0, bbox["x_min"] - margin), 4),
         "y": round(min(1, bbox["y_max"] + margin), 4)},
    ]


def detect_objects_hybrid(image_source, status_callback=None, video=False, prev_objects=None):
    """
    Hybrid detection: Gemini identifies + rough locates,
    OpenCV refines coordinates.

    Args:
        image_source: file path (str) OR base64 string
        status_callback: optional function(message) for progress

    Returns:
        workspace dict matching the locked pipeline schema
    """
    def status(msg):
        if status_callback:
            status_callback(msg)
        else:
            print(f"[DETECT] {msg}")

    status("Loading image...")
    img_pil = None
    if isinstance(image_source, str) and os.path.isfile(image_source):
        img_cv = cv2.imread(image_source)
        img_pil = Image.open(image_source)
    else:
        raw = image_source
        if isinstance(raw, str):
            if "," in raw:
                raw = raw.split(",", 1)[1]
            raw = base64.b64decode(raw)
        img_array = np.frombuffer(raw, dtype=np.uint8)
        img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if img_cv is None:
        raise ValueError("Could not decode image")

    if img_pil is None:
        img_pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

    h, w = img_cv.shape[:2]

    status("Sending to Gemini for object identification...")
    client = _get_client()
    if video and VIDEO_RULES:
        # Live-video path only. Photo uploads keep the original prompt and config below.
        prompt_text = _build_video_prompt(prev_objects)
        gen_cfg = _video_gen_config(GEMINI_MODEL)
    else:
        prompt_text = DETECTION_PROMPT
        gen_cfg = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=8192,
        )
    response = _gemini_with_retry(
        lambda: client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt_text, img_pil],
            config=gen_cfg,
        ),
        status_cb=status,
    )

    gemini_data = _parse_json_response(response.text)
    raw_objects = gemini_data.get("objects", [])
    raw_humans = gemini_data.get("humans", [])

    status(
        f"Gemini found {len(raw_objects)} objects, "
        f"{len(raw_humans)} humans. Refining with OpenCV..."
    )

    objects = []
    obj_counter = 1

    for raw_obj in raw_objects:
        rough = _normalize_bbox(raw_obj.get("bbox"))
        if not rough:
            continue

        refined, coverage = _refine_bbox_with_opencv(img_cv, rough)

        cx = (refined["x_min"] + refined["x_max"]) / 2
        cy = (refined["y_min"] + refined["y_max"]) / 2
        area = (
            (refined["x_max"] - refined["x_min"])
            * (refined["y_max"] - refined["y_min"])
        )

        if area < 0.001:
            continue

        source = "opencv" if coverage > 0.05 else "gemini_estimate"
        obj_id = f"obj_{obj_counter:03d}"
        obj_counter += 1

        objects.append({
            "id": obj_id,
            "label": raw_obj.get("label", "unknown"),
            "category": raw_obj.get("category", "other"),
            "centroid": {"x": round(cx, 4), "y": round(cy, 4)},
            "bounding_box": {
                "top_left": {
                    "x": round(refined["x_min"], 4),
                    "y": round(refined["y_min"], 4),
                },
                "bottom_right": {
                    "x": round(refined["x_max"], 4),
                    "y": round(refined["y_max"], 4),
                },
            },
            "bbox_px": [
                int(refined["x_min"] * w),
                int(refined["y_min"] * h),
                int(refined["x_max"] * w),
                int(refined["y_max"] * h),
            ],
            "area_ratio": round(area, 4),
            "confidence": round(min(0.97, 0.70 + coverage * 0.30), 2) if source == "opencv" else 0.62,
            "coord_source": source,
        })

        status(f"  {raw_obj.get('label', '?')} — refined by {source}")

    if video and prev_objects and VIDEO_RULES:
        objects = _match_previous_ids(objects, prev_objects, status)

    safety_zones = []
    zone_counter = 1
    for raw_human in raw_humans:
        rough = _normalize_bbox(raw_human.get("bbox"))
        if not rough:
            continue
        polygon = _refine_human_zone(img_cv, rough)
        safety_zones.append({
            "id": f"zone_human_{zone_counter:02d}",
            "type": "human_presence",
            "label": raw_human.get("label", "human"),
            "polygon": polygon,
            "risk_level": "high",
        })
        zone_counter += 1

    # Robot base sits at the back-left corner of the table.
    # Normalized coords: arm root ≈ (0.18, 0.10) → guard a box around it.
    safety_zones.append({
        "id": "zone_robot_base",
        "type": "robot_base",
        "label": "robot base",
        "polygon": [
            {"x": 0.05, "y": 0.0},
            {"x": 0.31, "y": 0.0},
            {"x": 0.31, "y": 0.26},
            {"x": 0.05, "y": 0.26},
        ],
        "risk_level": "high",
    })

    status(
        f"Detection complete: {len(objects)} objects, "
        f"{len(safety_zones)} safety zones (incl. robot base)"
    )

    return {
        "workspace": {
            "frame_id": f"frame_{datetime.now().strftime('%H%M%S')}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dimensions": {"width_px": w, "height_px": h},
            "objects": objects,
            "safety_zones": safety_zones,
        }
    }


# ================================================================
# AGENT 2: SORTING PLANNER (Gemini spatial reasoning)
# ================================================================

PLANNING_PROMPT = """You are a spatial sorting planner for an industrial robot arm.

Given a workspace with detected objects and safety zones, plan the optimal
pick-and-place sequence to sort objects into organized groups.

RULES:
1. Group objects by category (kitchen together, reading together, etc.)
2. All target positions MUST be OUTSIDE any safety zone polygon
3. Move largest/most central items first to clear workspace
4. Minimize total movement distance
5. Never route through a safety zone
6. Targets within workspace bounds (0.0 to 1.0)
7. Space placed objects at least 0.08 apart in normalized coords

Respond ONLY with valid JSON, no markdown, no explanation:
{
    "strategy": "brief description",
    "reasoning": "1-2 sentences why this sequence",
    "clusters": [
        {
            "cluster_id": "category_name",
            "label": "Human readable group name",
            "target_zone": { "x": 0.0, "y": 0.0 },
            "members": ["obj_001"]
        }
    ],
    "sequence": [
        {
            "step": 1,
            "action": "pick_and_place",
            "object_id": "obj_001",
            "from": { "x": 0.0, "y": 0.0 },
            "to": { "x": 0.0, "y": 0.0 },
            "reason": "why this move now"
        }
    ]
}"""


def _eff_rating(s):
    """Returns the best available integer rating for a session (1–5), defaulting to 3."""
    r = s.get("rating") or s.get("effective_rating") or s.get("eval_score")
    if r is None:
        return 3
    try:
        return int(float(r))
    except (ValueError, TypeError):
        return 3


def _score_similarity(current_ws, past_session):
    """
    Heuristic similarity score (0–1) between the current workspace and a
    past session. Weighted: category overlap (0.6), object count (0.3),
    zone count (0.1).
    """
    past_ws = past_session.get("workspace", {})
    past_ws = past_ws.get("workspace", past_ws)

    curr_cats = {o.get("category", "other") for o in current_ws.get("objects", [])}
    past_cats = {o.get("category", "other") for o in past_ws.get("objects", [])}

    if curr_cats or past_cats:
        cat_sim = len(curr_cats & past_cats) / len(curr_cats | past_cats)
    else:
        cat_sim = 1.0

    curr_n = len(current_ws.get("objects", []))
    past_n = len(past_ws.get("objects", []))
    obj_sim = 1.0 - abs(curr_n - past_n) / max(curr_n, past_n, 1)

    curr_z = len(current_ws.get("safety_zones", []))
    past_z = len(past_ws.get("safety_zones", []))
    zone_sim = 1.0 - abs(curr_z - past_z) / max(curr_z, past_z, 1)

    return round(0.6 * cat_sim + 0.3 * obj_sim + 0.1 * zone_sim, 4)


def _build_few_shot_context(past_sessions):
    """
    Formats rated past sessions as compact few-shot examples injected into
    the planning prompt. Good plans (4-5★) show what to replicate; bad/mediocre
    plans (1-3★) show what to avoid, with the user's comment explaining why.
    """
    if not past_sessions:
        return ""

    good = [s for s in past_sessions if _eff_rating(s) >= 4]
    bad  = [s for s in past_sessions if _eff_rating(s) <= 2]
    mid  = [s for s in past_sessions if _eff_rating(s) == 3]
    ordered = good[:2] + bad[:2] + mid[:1]
    if not ordered:
        return ""

    lines = ["\n\n--- PAST RATED EXAMPLES ---"]
    lines.append("Learn from these human-rated plans. Replicate good patterns; avoid bad ones.\n")

    for s in ordered:
        # Use user rating if present, fall back to evaluator's predicted score
        rating  = s.get("rating") or s.get("effective_rating") or s.get("eval_score") or "?"
        auto    = s.get("rating") is None
        comment = (s.get("comment") or "").strip()
        ws      = s.get("workspace", {})
        ws      = ws.get("workspace", ws)
        plan    = s.get("plan", {})

        rating_int = int(rating) if str(rating).replace(".", "").isdigit() else 3
        quality = "GOOD" if rating_int >= 4 else ("BAD" if rating_int <= 2 else "MEDIOCRE")
        stars   = "★" * rating_int + "☆" * (5 - rating_int)
        source  = "auto-evaluated" if auto else "human-rated"

        obj_summary = ", ".join(
            f"{o['label']}({o['category']})"
            for o in ws.get("objects", [])[:10]
        )
        zone_types = [z.get("type", "?") for z in ws.get("safety_zones", [])]

        seq      = plan.get("sequence", [])
        skipped  = sum(1 for st in seq if st.get("skip"))
        reloc    = sum(1 for st in seq if "safety enforced" in (st.get("reason") or ""))
        safe_seq = [st for st in seq if not st.get("skip")]
        spread   = ""
        if safe_seq:
            xs = [st["to"]["x"] for st in safe_seq]
            ys = [st["to"]["y"] for st in safe_seq]
            spread = f"x=[{min(xs):.2f},{max(xs):.2f}] y=[{min(ys):.2f},{max(ys):.2f}]"

        lines.append(f"[{quality} PLAN — {stars} ({source})]")
        lines.append(f"  Objects : {obj_summary}")
        lines.append(f"  Zones   : {', '.join(zone_types)}")
        lines.append(f"  Stats   : {len(seq)} steps, {skipped} skipped, {reloc} relocated")
        if spread:
            lines.append(f"  Spread  : {spread}")
        if comment:
            lines.append(f"  Feedback: \"{comment}\"")
        eval_critique = (s.get("eval_critique") or "").strip()
        if eval_critique:
            lines.append(f"  AI critique: \"{eval_critique}\"")
        lines.append("")

    lines.append("KEY LESSONS:")
    lines.append("- Place same-category objects near each other (within 0.20 normalized units)")
    lines.append("- Do NOT split same-category objects across a safety zone boundary")
    lines.append("- Spread destinations across the full safe area — avoid lining up at the same y value")
    lines.append("- Minimise relocations: choose destinations outside safety zones from the start")
    lines.append("--- END EXAMPLES ---\n")
    return "\n".join(lines)


def plan_sorting(workspace_data, past_sessions=None, status_callback=None, video=False):
    """
    Gemini Agent 2: plans the sorting sequence.
    Falls back to heuristic if Gemini fails.

    Args:
        workspace_data: output of detect_objects_hybrid
        past_sessions:  list of rated sessions from storage.get_rated_sessions()
                        injected as few-shot examples into the planning prompt
        status_callback: optional function(message) for progress
    """
    def status(msg):
        if status_callback:
            status_callback(msg)
        print(f"  [PLAN] {msg}")

    ws = workspace_data.get("workspace", workspace_data)
    objects = ws.get("objects", [])
    safety_zones = ws.get("safety_zones", [])

    if not objects:
        return {
            "strategy": "empty",
            "reasoning": "No objects detected",
            "clusters": [],
            "sequence": [],
        }

    ranked = sorted(
        past_sessions or [],
        key=lambda s: _score_similarity(ws, s),
        reverse=True,
    )
    few_shot = _build_few_shot_context(ranked)
    if few_shot:
        status(f"Injecting {len(ranked)} rated example(s) into planning prompt (similarity-ranked)")

    status("Sending workspace to Gemini for sorting plan...")

    workspace_summary = json.dumps({
        "objects": [
            {
                "id": o["id"],
                "label": o["label"],
                "category": o["category"],
                "centroid": {
                    "x": round(o["centroid"]["x"], 2),
                    "y": round(o["centroid"]["y"], 2),
                },
            }
            for o in objects
        ],
        "safety_zones": [
            {
                "id": z["id"],
                "polygon": [
                    {"x": round(p["x"], 2), "y": round(p["y"], 2)}
                    for p in z["polygon"]
                ],
            }
            for z in safety_zones
        ],
    }, separators=(",", ":"))  # no whitespace — cuts token count ~35%

    prompt = f"{PLANNING_PROMPT}{few_shot}\n\nWorkspace state:\n{workspace_summary}"

    try:
        client = _get_client()
        response = _gemini_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=8192,
                ),
            ),
            status_cb=status,
        )
        plan = _parse_json_response(response.text)

        if "sequence" not in plan or not plan["sequence"]:
            raise ValueError("No sequence in plan")

        status(
            f"Gemini plan: {len(plan['sequence'])} steps, "
            f"strategy: {plan.get('strategy', 'unknown')}"
        )

    except Exception as e:
        status(f"Gemini planning failed ({e}), using heuristic")
        plan = _heuristic_plan(objects, safety_zones)

    plan, relocated = _enforce_safety(plan, safety_zones, objects, defer_in_zone=video)
    skipped = sum(1 for s in plan.get("sequence", []) if s.get("skip"))
    if relocated:
        status(f"Safety enforcement: relocated {relocated} target(s) outside safety zones")
    if skipped:
        status(f"Safety enforcement: skipped {skipped} step(s) — no safe path available")

    label_map = {o["id"]: o["label"] for o in objects}
    for step in plan.get("sequence", []):
        step.setdefault("object_label", label_map.get(step.get("object_id"), "unknown"))

    return plan


def _segments_intersect(p1, p2, p3, p4):
    """Return True if segment p1-p2 properly intersects segment p3-p4."""
    def cross2d(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross2d(p3, p4, p1)
    d2 = cross2d(p3, p4, p2)
    d3 = cross2d(p1, p2, p3)
    d4 = cross2d(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True

    def on_seg(p, q, r):
        return (min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and
                min(p[1], r[1]) <= q[1] <= max(p[1], r[1]))

    if d1 == 0 and on_seg(p3, p1, p4): return True
    if d2 == 0 and on_seg(p3, p2, p4): return True
    if d3 == 0 and on_seg(p1, p3, p2): return True
    if d4 == 0 and on_seg(p1, p4, p2): return True
    return False


def _path_crosses_any_zone(x1, y1, x2, y2, safety_zones):
    """True if the straight-line path (x1,y1)→(x2,y2) enters any safety zone."""
    if _in_any_zone(x1, y1, safety_zones) or _in_any_zone(x2, y2, safety_zones):
        return True
    p1, p2 = (x1, y1), (x2, y2)
    for zone in safety_zones:
        poly = zone.get("polygon", [])
        n = len(poly)
        for i in range(n):
            j = (i + 1) % n
            if _segments_intersect(p1, p2,
                                   (poly[i]["x"], poly[i]["y"]),
                                   (poly[j]["x"], poly[j]["y"])):
                return True
    return False


def _point_in_polygon(x, y, polygon):
    """Ray-casting point-in-polygon test (normalized coords)."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]["x"], polygon[i]["y"]
        xj, yj = polygon[j]["x"], polygon[j]["y"]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _in_any_zone(x, y, safety_zones):
    return any(
        _point_in_polygon(x, y, z.get("polygon", []))
        for z in safety_zones
        if z.get("polygon")
    )


def _enforce_safety(plan, safety_zones, objects=None, defer_in_zone=False):
    """
    Hard-constraint pass applied after both Gemini and heuristic planners.

    For every step, two conditions must hold:
      1. The destination ('to') is outside every safety zone.
      2. The straight-line carry path from the object's current position
         ('from') to 'to' does not cross any safety zone polygon.

    If either condition fails, we scan safe_candidates for a replacement
    destination. Candidates are sorted by proximity to the centroid of
    already-placed objects in the same category, so same-category objects
    cluster together naturally even after relocation.

    If no safe candidate exists the step is marked skip=True.
    """
    if not safety_zones or not plan.get("sequence"):
        return plan, 0

    # Build object_id → category map for cluster-aware relocation
    cat_map = {o["id"]: o.get("category", "other") for o in (objects or [])}

    sx_min, sx_max, sy_min, sy_max = _compute_safe_area(safety_zones)
    candidates = _generate_grid_positions(
        len(plan["sequence"]) * 6, sx_min, sx_max, sy_min, sy_max
    )
    # Pre-filter: destination must be outside every zone
    safe_candidates = [
        c for c in candidates if not _in_any_zone(c["x"], c["y"], safety_zones)
    ]

    human_zones = [z for z in safety_zones if z.get("type") == "human_presence"]

    used = []
    # category → list of placed positions for that category
    cat_placed = {}
    relocated = 0
    skipped = 0

    for step in plan["sequence"]:
        frm = step.get("from", {})
        to = step["to"]
        fx, fy = frm.get("x", to["x"]), frm.get("y", to["y"])
        category = cat_map.get(step.get("object_id"), "other")

        # Video mode only: an object that starts inside a HUMAN zone (e.g. under a
        # hand) is deferred until the zone clears. Objects inside the static robot-base
        # zone are not deferred (that zone never clears) and keep the original
        # relocate-or-skip handling. Photos never take this branch (defer_in_zone=False).
        if defer_in_zone and _in_any_zone(fx, fy, human_zones):
            step["skip"] = True
            step["deferred"] = True
            step["reason"] = (
                (step.get("reason") or "")
                + " [deferred: object is inside a human safety zone - waiting for it to clear]"
            )
            skipped += 1
            continue

        dest_unsafe = _in_any_zone(to["x"], to["y"], safety_zones)
        path_unsafe = _path_crosses_any_zone(fx, fy, to["x"], to["y"], safety_zones)
        dest_occupied = any(
            abs(to["x"] - p["x"]) < 0.08 and abs(to["y"] - p["y"]) < 0.08
            for p in used
        )

        if dest_unsafe or path_unsafe or dest_occupied:
            # Sort candidates by distance to the centroid of same-category
            # placements already made — pulls relocated objects toward their peers.
            same_cat = cat_placed.get(category, [])
            if same_cat:
                cx = sum(p["x"] for p in same_cat) / len(same_cat)
                cy = sum(p["y"] for p in same_cat) / len(same_cat)
                ordered = sorted(
                    safe_candidates,
                    key=lambda c: (c["x"] - cx) ** 2 + (c["y"] - cy) ** 2,
                )
            else:
                ordered = safe_candidates

            placed = False
            for cand in ordered:
                if any(
                    abs(cand["x"] - p["x"]) < 0.08 and abs(cand["y"] - p["y"]) < 0.08
                    for p in used
                ):
                    continue
                if _path_crosses_any_zone(fx, fy, cand["x"], cand["y"], safety_zones):
                    continue
                step["to"] = cand
                step["reason"] = (step.get("reason") or "") + " [safety enforced]"
                used.append(cand)
                cat_placed.setdefault(category, []).append(cand)
                relocated += 1
                placed = True
                break

            if not placed:
                step["skip"] = True
                step["reason"] = (
                    (step.get("reason") or "")
                    + " [skipped: no safe path available]"
                )
                skipped += 1
        else:
            used.append(to)
            cat_placed.setdefault(category, []).append(to)

    # Also fix cluster target_zones
    for cluster in plan.get("clusters", []):
        tz = cluster.get("target_zone", {})
        if tz and _in_any_zone(tz["x"], tz["y"], safety_zones):
            for cand in safe_candidates:
                if not any(
                    abs(cand["x"] - p["x"]) < 0.08 and abs(cand["y"] - p["y"]) < 0.08
                    for p in used
                ):
                    cluster["target_zone"] = cand
                    used.append(cand)
                    break

    return plan, relocated


def _compute_safe_area(safety_zones):
    """
    Determines the safe rectangular region by detecting which side of
    the workspace each safety zone occupies.

    Two-pass approach:
      Pass 1 — compute y constraints from all zones.
      Pass 2 — apply x constraints only from zones that actually overlap
                the resulting safe y range. Zones that are entirely above
                or below the safe y band don't constrain x there.
    """
    safe_x_min, safe_x_max = 0.02, 0.95
    safe_y_min, safe_y_max = 0.02, 0.95

    zone_bounds = []
    for zone in safety_zones:
        pts = zone.get("polygon", [])
        if not pts:
            continue
        zx_min = min(p["x"] for p in pts)
        zx_max = max(p["x"] for p in pts)
        zy_min = min(p["y"] for p in pts)
        zy_max = max(p["y"] for p in pts)
        zcx = (zx_min + zx_max) / 2
        zcy = (zy_min + zy_max) / 2
        zone_bounds.append((zx_min, zx_max, zy_min, zy_max, zcx, zcy))

        # Pass 1: y constraints
        if zcy > 0.55 and zy_min > 0.35:
            safe_y_max = min(safe_y_max, zy_min - 0.06)
        elif zcy < 0.45 and zy_max < 0.65:
            safe_y_min = max(safe_y_min, zy_max + 0.06)

    # Pass 2: x constraints only from zones overlapping the safe y range
    for zx_min, zx_max, zy_min, zy_max, zcx, _ in zone_bounds:
        if zy_max < safe_y_min or zy_min > safe_y_max:
            continue
        if zcx > 0.55 and zx_min > 0.35:
            safe_x_max = min(safe_x_max, zx_min - 0.06)
        elif zcx < 0.45 and zx_max < 0.65:
            safe_x_min = max(safe_x_min, zx_max + 0.06)

    # Clamp to valid workspace bounds
    safe_x_min = max(0.02, min(safe_x_min, 0.5))
    safe_x_max = min(0.98, max(safe_x_max, safe_x_min + 0.2))
    safe_y_min = max(0.02, min(safe_y_min, 0.5))
    safe_y_max = min(0.98, max(safe_y_max, safe_y_min + 0.2))

    return safe_x_min, safe_x_max, safe_y_min, safe_y_max


def _generate_grid_positions(n, safe_x_min, safe_x_max, safe_y_min, safe_y_max):
    """
    Generates n unique non-overlapping target positions arranged in a grid
    within the safe area. Objects are spaced at least MIN_SPACING apart.
    """
    MIN_SPACING = 0.11
    avail_w = safe_x_max - safe_x_min
    avail_h = safe_y_max - safe_y_min

    cols = max(1, int(avail_w / MIN_SPACING))
    rows = max(1, int(avail_h / MIN_SPACING))

    col_step = avail_w / cols
    row_step = avail_h / rows

    positions = []
    for row in range(rows):
        for col in range(cols):
            x = safe_x_min + col * col_step + col_step * 0.5
            y = safe_y_min + row * row_step + row_step * 0.5
            positions.append({
                "x": round(min(x, safe_x_max - 0.02), 4),
                "y": round(min(y, safe_y_max - 0.02), 4),
            })
            if len(positions) >= n:
                return positions

    # If grid ran out of cells, extend by adding more rows
    extra_row = rows
    while len(positions) < n:
        for col in range(cols):
            x = safe_x_min + col * col_step + col_step * 0.5
            y = safe_y_min + extra_row * row_step + row_step * 0.5
            positions.append({
                "x": round(min(x, safe_x_max - 0.02), 4),
                "y": round(min(y, 0.97), 4),
            })
            if len(positions) >= n:
                return positions
        extra_row += 1
        if extra_row > 20:
            break

    return positions


def _heuristic_plan(objects, safety_zones):
    """
    Fallback planner: group by category, assign unique non-overlapping
    grid positions within the computed safe area.
    """
    sx_min, sx_max, sy_min, sy_max = _compute_safe_area(safety_zones)

    positions = _generate_grid_positions(
        len(objects), sx_min, sx_max, sy_min, sy_max
    )

    categories = {}
    for obj in objects:
        cat = obj.get("category", "other")
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(obj)

    sequence = []
    clusters = []
    step_num = 1
    pos_idx = 0

    for cat_name, cat_objects in categories.items():
        members = []
        cluster_anchor = (
            positions[pos_idx] if pos_idx < len(positions)
            else {"x": sx_min + 0.05, "y": sy_min + 0.05}
        )

        for obj in cat_objects:
            if pos_idx < len(positions):
                target = positions[pos_idx]
                pos_idx += 1
            else:
                target = {
                    "x": round(sx_min + 0.05, 4),
                    "y": round(sy_min + step_num * 0.06, 4),
                }

            sequence.append({
                "step": step_num,
                "action": "pick_and_place",
                "object_id": obj["id"],
                "from": obj["centroid"],
                "to": target,
                "reason": f"Group {cat_name} items",
            })
            members.append(obj["id"])
            step_num += 1

        clusters.append({
            "cluster_id": cat_name,
            "label": f"{cat_name.capitalize()} items",
            "target_zone": cluster_anchor,
            "members": members,
        })

    return {
        "strategy": "heuristic_category_grouping",
        "reasoning": (
            f"Grouped {len(categories)} categories into safe area "
            f"x=[{sx_min:.2f}, {sx_max:.2f}] y=[{sy_min:.2f}, {sy_max:.2f}]. "
            f"Each object assigned a unique grid position."
        ),
        "clusters": clusters,
        "sequence": sequence,
    }


EVALUATION_PROMPT = """You are an expert evaluator for a robotic pick-and-place sorting system.

Given a sorting plan and a set of past human-rated plans for reference, evaluate the current plan.

Rate the plan on a scale of 1-5:
1 = Very poor (unsafe destinations, no clustering, pile-ups)
2 = Poor (some clustering but major issues)
3 = Mediocre (clustering attempted but inter-cluster separation weak)
4 = Good (clusters mostly correct, good spacing, few relocations)
5 = Excellent (perfect clustering, full workspace utilised, minimal relocations)

Respond ONLY with valid JSON, no markdown, no explanation:
{
    "predicted_score": 3,
    "critique": "one sentence summary of the main issue",
    "suggestions": [
        "specific actionable suggestion 1",
        "specific actionable suggestion 2"
    ]
}"""


def evaluate_plan(workspace_data, plan, past_sessions=None):
    """
    Evaluator agent: critiques the generated plan against past rated examples.
    Returns a predicted quality score (1-5), a one-sentence critique, and
    2-3 actionable suggestions — before the user rates it.
    """
    ws = workspace_data.get("workspace", workspace_data)
    objects = ws.get("objects", [])
    safety_zones = ws.get("safety_zones", [])
    seq = plan.get("sequence", [])

    if not seq:
        return {"predicted_score": None, "critique": "No plan to evaluate.", "suggestions": []}

    # Compact current plan summary
    skipped = sum(1 for s in seq if s.get("skip"))
    reloc   = sum(1 for s in seq if "safety enforced" in (s.get("reason") or ""))
    safe_seq = [s for s in seq if not s.get("skip")]

    obj_summary = ", ".join(
        f"{o['label']}({o['category']})" for o in objects[:10]
    )
    zone_types = [z.get("type", "?") for z in safety_zones]

    step_lines = []
    for s in seq:
        if s.get("skip"):
            step_lines.append(f"  step {s['step']}: {s.get('object_label','?')} — SKIPPED")
        else:
            step_lines.append(
                f"  step {s['step']}: {s.get('object_label','?')} → "
                f"({s['to']['x']:.2f},{s['to']['y']:.2f})"
                + (" [relocated]" if "safety enforced" in (s.get("reason") or "") else "")
            )

    if safe_seq:
        xs = [s["to"]["x"] for s in safe_seq]
        ys = [s["to"]["y"] for s in safe_seq]
        spread = f"x=[{min(xs):.2f},{max(xs):.2f}] y=[{min(ys):.2f},{max(ys):.2f}]"
    else:
        spread = "n/a"

    current_plan_text = (
        f"CURRENT PLAN TO EVALUATE:\n"
        f"  Objects : {obj_summary}\n"
        f"  Zones   : {', '.join(zone_types)}\n"
        f"  Stats   : {len(seq)} steps, {skipped} skipped, {reloc} relocated\n"
        f"  Spread  : {spread}\n"
        f"Steps:\n" + "\n".join(step_lines)
    )

    # Past examples for reference, similarity-ranked to current scene
    ranked = sorted(
        past_sessions or [],
        key=lambda s: _score_similarity(ws, s),
        reverse=True,
    )
    few_shot = _build_few_shot_context(ranked)

    prompt = f"{EVALUATION_PROMPT}{few_shot}\n\n{current_plan_text}"

    try:
        client = _get_client()
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=512,
            ),
        )
        result = _parse_json_response(response.text)
        result.setdefault("predicted_score", None)
        result.setdefault("critique", "")
        result.setdefault("suggestions", [])
        result["based_on"] = len(past_sessions or [])
        return result
    except Exception as e:
        print(f"  [EVAL] Evaluation failed: {e}")
        return {
            "predicted_score": None,
            "critique": f"Evaluation unavailable: {e}",
            "suggestions": [],
            "based_on": 0,
        }


def category_to_color(category):
    return {
        "kitchen": "blue", "reading": "green", "writing": "pink",
        "electronics": "cyan", "beverage": "orange",
        "tools": "yellow", "other": "gray",
    }.get(category, "gray")