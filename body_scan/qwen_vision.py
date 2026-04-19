"""
Optional Qwen-VL (DashScope OpenAI-compatible) preflight for two-view body scans.

Uses vision to catch swapped front/side labels, detect clothing bulk, and estimate
body circumferences as a correction signal on top of the SMPL-X pipeline.

Two separate Qwen roles:
  - Preflight (qwen3-vl-flash, fast/cheap): swap detection only.
  - Measurement estimation (qwen-vl-max, accurate): clothing level + circumferences.
    Auto-runs when QWEN_API_KEY is set; disable with BODY_SCAN_DISABLE_QWEN=1.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3-vl-flash"            # preflight: fast / cheap
DEFAULT_MEASUREMENT_MODEL = "qwen-vl-max"   # measurements: most accurate
SWAP_CONFIDENCE_THRESHOLD = 0.82
DEBUG_QWEN = os.getenv("BODY_SCAN_DEBUG_QWEN", "").strip().lower() in ("1", "true", "yes")


def _image_data_url(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(path)
    suf = p.suffix.lower()
    mime = "image/jpeg" if suf in (".jpg", ".jpeg") else "image/png"
    raw = p.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_json_object(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])
        else:
            text = "\n".join(lines[1:])
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {}
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return {}


def _qwen_chat_completion_raw(
    content: list[dict[str, Any]],
    model: str,
    max_tokens: int,
    temperature: float,
) -> str:
    """Return raw assistant text using OpenAI SDK when available, else HTTP fallback."""
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("missing QWEN_API_KEY or DASHSCOPE_API_KEY")

    base_url = os.getenv("QWEN_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

    # Preferred path: OpenAI SDK
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as sdk_error:
        # Fallback path: direct HTTP for locked-down Windows environments.
        if DEBUG_QWEN:
            msg = str(sdk_error).replace("\n", " ")[:240]
            print(f"[QWEN] SDK path failed, trying HTTP fallback: {msg}")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body[:240]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"network error: {str(e.reason)[:240]}") from e

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"invalid JSON from API: {body[:240]}") from e

    try:
        return str(parsed["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        raise RuntimeError(f"unexpected API response shape: {body[:240]}") from e


def qwen_two_view_preflight(front_path: str, side_path: str) -> dict[str, Any] | None:
    """
    Call Qwen-VL with both images. Returns parsed JSON dict or None if skipped/failed.

    Expected keys from the model (best-effort):
      same_person, likely_labels_swapped, a_is_front_view, b_is_side_view,
      torso_clothing, arms_clear_of_torso, confidence_0_to_1, short_note
    """
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key or os.getenv("BODY_SCAN_DISABLE_QWEN", "").strip().lower() in ("1", "true", "yes"):
        return None

    model = os.getenv("QWEN_VL_MODEL", DEFAULT_MODEL)

    instructions = """You help a body measurement app. Two photos are shown in order.

First image is claimed to be the FRONT view (camera faces the person's chest).
Second image is claimed to be the SIDE / PROFILE view (camera sees the person's side).

Reply with ONLY a single JSON object (no markdown), keys:
{
  "same_person": <bool>,
  "likely_labels_swapped": <bool>,
  "a_is_front_view": <bool>,
  "b_is_side_view": <bool>,
  "torso_clothing": "minimal" | "moderate" | "heavy",
  "arms_clear_of_torso": <bool>,
  "confidence_0_to_1": <number0-1>,
  "short_note": "<one short English sentence>"
}

likely_labels_swapped=true means filenames are probably reversed
(what was called "front" is actually profile and vice versa)."""

    content: list[dict[str, Any]] = [
        {"type": "text", "text": instructions},
        {"type": "text", "text": "Image 1 (claimed FRONT):"},
        {"type": "image_url", "image_url": {"url": _image_data_url(front_path)}},
        {"type": "text", "text": "Image 2 (claimed SIDE):"},
        {"type": "image_url", "image_url": {"url": _image_data_url(side_path)}},
    ]

    try:
        raw = _qwen_chat_completion_raw(content, model=model, max_tokens=400, temperature=0.1)
        parsed = _extract_json_object(raw)
        if not parsed:
            return {"_error": "empty_or_unparseable_response", "_raw": raw[:500]}
        return parsed
    except Exception as e:
        return {"_error": str(e)[:300]}


def _compute_reference_measurements(height_cm: float, weight_kg: float, gender: str) -> dict[str, float]:
    """Population-average reference measurements scaled to given height/weight/gender.

    Used as anchor values in the Qwen prompt so the model adjusts visually
    rather than guessing from BMI alone.
    """
    bmi = weight_kg / (height_cm / 100) ** 2
    h_ratio = height_cm / 170.0

    if gender == "male":
        bmi_ref = 22.0
        base = {
            "neck_cm": 37.0, "shoulder_cm": 44.0, "upper_arm_cm": 28.0,
            "upper_chest_cm": 92.0, "waist_cm": 79.0, "hip_cm": 92.0,
            "thigh_cm": 53.0, "calf_cm": 36.5,
        }
        bmi_sens = {
            "neck_cm": 0.45, "shoulder_cm": 0.20, "upper_arm_cm": 0.80,
            "upper_chest_cm": 1.40, "waist_cm": 2.20, "hip_cm": 1.10,
            "thigh_cm": 0.90, "calf_cm": 0.40,
        }
    else:
        bmi_ref = 21.0
        base = {
            "neck_cm": 31.5, "shoulder_cm": 37.5, "upper_arm_cm": 24.5,
            "upper_chest_cm": 83.0, "waist_cm": 69.0, "hip_cm": 91.0,
            "thigh_cm": 54.5, "calf_cm": 34.5,
        }
        bmi_sens = {
            "neck_cm": 0.35, "shoulder_cm": 0.15, "upper_arm_cm": 0.90,
            "upper_chest_cm": 1.20, "waist_cm": 1.80, "hip_cm": 1.40,
            "thigh_cm": 1.00, "calf_cm": 0.40,
        }

    bmi_delta = bmi - bmi_ref
    refs: dict[str, float] = {}
    for key, base_val in base.items():
        val = base_val + bmi_sens[key] * bmi_delta
        if key == "shoulder_cm":
            val *= h_ratio
        elif key in ("neck_cm", "upper_arm_cm", "calf_cm"):
            val *= h_ratio ** 0.6
        refs[key] = round(val, 1)
    return refs


def qwen_estimate_profile(
    front_path: str,
    side_path: str,
    height_cm: float,
    weight_kg: float,
) -> dict[str, Any] | None:
    """Estimate demographics + measurements in one Qwen-VL call.

    Returns dict with:
      gender, age, confidence_0_to_1, clothing_level,
      neck_cm, shoulder_cm, upper_arm_cm, upper_chest_cm, waist_cm, hip_cm,
      thigh_cm, calf_cm
    """
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key or os.getenv("BODY_SCAN_DISABLE_QWEN", "").strip().lower() in ("1", "true", "yes"):
        if DEBUG_QWEN:
            reason = "no_api_key" if not api_key else "BODY_SCAN_DISABLE_QWEN set"
            print(f"[QWEN][profile] skipping: {reason}")
        return None

    model = os.getenv("QWEN_VL_PROFILE_MODEL", os.getenv("QWEN_VL_MEASUREMENT_MODEL", DEFAULT_MEASUREMENT_MODEL))

    bmi = weight_kg / (height_cm / 100) ** 2
    if bmi < 18.5:
        build_desc = "underweight / slender build"
    elif bmi < 25.0:
        build_desc = "normal weight / lean to average build"
    elif bmi < 30.0:
        build_desc = "overweight / stocky build"
    else:
        build_desc = "obese / heavy-set build"

    prompt = f"""You are an expert body measurement analyst.
Using the front and side photos, estimate this adult person's demographics
and body measurements.

Known profile:
  Height: {height_cm:.0f} cm | Weight: {weight_kg:.0f} kg | BMI: {bmi:.1f} ({build_desc})

Estimate:
1) apparent binary gender ("male" or "female")
2) apparent age in years (adult range only)
3) confidence_0_to_1 for demographics
4) body measurements in centimeters:
   neck_cm, shoulder_cm, upper_arm_cm, upper_chest_cm, waist_cm, hip_cm, thigh_cm, calf_cm
5) clothing_level: "minimal" | "moderate" | "heavy"

Measurement definitions:
  shoulder_cm = straight-line biacromial width (NOT a circumference)
  upper_chest_cm = circumference at fullest chest/bust level
  waist_cm = circumference at narrowest torso point
  hip_cm = circumference at widest hip/buttock point
  all others = circumference

IMPORTANT: estimate BODY values under clothing if bulky garments are present.

Reply with ONLY a JSON object:
{{"gender":"male"|"female","age":<integer>,"confidence_0_to_1":<number0to1>,"clothing_level":"minimal"|"moderate"|"heavy","neck_cm":<n>,"shoulder_cm":<n>,"upper_arm_cm":<n>,"upper_chest_cm":<n>,"waist_cm":<n>,"hip_cm":<n>,"thigh_cm":<n>,"calf_cm":<n>}}"""

    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "FRONT view:"},
        {"type": "image_url", "image_url": {"url": _image_data_url(front_path)}},
        {"type": "text", "text": "SIDE view:"},
        {"type": "image_url", "image_url": {"url": _image_data_url(side_path)}},
    ]
    try:
        raw = _qwen_chat_completion_raw(content, model=model, max_tokens=500, temperature=0.1)
        parsed = _extract_json_object(raw)
        if not parsed:
            if DEBUG_QWEN:
                snippet = raw.replace("\n", " ")[:240]
                print(f"[QWEN][profile] empty/unparseable response, raw_excerpt='{snippet}'")
            return None

        gender = str(parsed.get("gender", "")).strip().lower()
        if gender not in ("male", "female"):
            return None
        try:
            age = int(parsed.get("age"))
        except (TypeError, ValueError):
            return None
        if not (18 <= age <= 80):
            return None
        try:
            confidence = float(parsed.get("confidence_0_to_1", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        clothing = str(parsed.get("clothing_level", "minimal")).strip().lower()
        clothing = clothing if clothing in ("minimal", "moderate", "heavy") else "minimal"

        bounds: dict[str, tuple[float, float]] = {
            "neck_cm": (height_cm * 0.14, height_cm * 0.32),
            "shoulder_cm": (height_cm * 0.18, height_cm * 0.38),
            "upper_arm_cm": (height_cm * 0.09, height_cm * 0.30),
            "upper_chest_cm": (height_cm * 0.36, height_cm * 0.82),
            "waist_cm": (height_cm * 0.30, height_cm * 0.80),
            "hip_cm": (height_cm * 0.36, height_cm * 0.84),
            "thigh_cm": (height_cm * 0.20, height_cm * 0.52),
            "calf_cm": (height_cm * 0.13, height_cm * 0.34),
        }
        out: dict[str, Any] = {
            "gender": gender,
            "age": age,
            "confidence_0_to_1": confidence,
            "clothing_level": clothing,
        }
        valid_count = 0
        for key, (lo, hi) in bounds.items():
            val = parsed.get(key)
            if val is None:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                continue
            if lo <= v <= hi:
                out[key] = v
                valid_count += 1
        if valid_count < 4:
            return None
        return out
    except Exception as e:
        if DEBUG_QWEN:
            msg = str(e).replace("\n", " ")[:240]
            print(f"[QWEN][profile] exception: {msg}")
        return None


def qwen_estimate_demographics(front_path: str, side_path: str) -> dict[str, Any] | None:
    """Estimate apparent gender and age from front+side images using Qwen-VL.

    Returns {"gender": "male"|"female", "age": <int>, "confidence_0_to_1": <float>}
    or None when unavailable/invalid.
    """
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key or os.getenv("BODY_SCAN_DISABLE_QWEN", "").strip().lower() in ("1", "true", "yes"):
        if DEBUG_QWEN:
            reason = "no_api_key" if not api_key else "BODY_SCAN_DISABLE_QWEN set"
            print(f"[QWEN][demographics] skipping: {reason}")
        return None

    model = os.getenv("QWEN_VL_DEMOGRAPHICS_MODEL", os.getenv("QWEN_VL_MODEL", DEFAULT_MODEL))

    prompt = """You are helping a body scanning app estimate demographic defaults from two photos.

Estimate:
1) apparent binary gender: "male" or "female"
2) apparent age in years as an integer
3) confidence_0_to_1

Rules:
- Return ONLY a JSON object (no markdown, no explanation)
- Keep age realistic for adults only (18-80)
- If uncertain, still choose best estimate and lower confidence

Required response format:
{"gender":"male"|"female","age":<integer>,"confidence_0_to_1":<number0to1>}
"""
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "FRONT view:"},
        {"type": "image_url", "image_url": {"url": _image_data_url(front_path)}},
        {"type": "text", "text": "SIDE view:"},
        {"type": "image_url", "image_url": {"url": _image_data_url(side_path)}},
    ]
    try:
        raw = _qwen_chat_completion_raw(content, model=model, max_tokens=150, temperature=0.1)
        parsed = _extract_json_object(raw)
        if not parsed:
            if DEBUG_QWEN:
                snippet = raw.replace("\n", " ")[:240]
                print(f"[QWEN][demographics] empty/unparseable response, raw_excerpt='{snippet}'")
            return None

        gender = str(parsed.get("gender", "")).strip().lower()
        if gender not in ("male", "female"):
            return None
        try:
            age = int(parsed.get("age"))
        except (TypeError, ValueError):
            return None
        if not (18 <= age <= 80):
            return None

        try:
            confidence = float(parsed.get("confidence_0_to_1", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        return {"gender": gender, "age": age, "confidence_0_to_1": confidence}
    except Exception as e:
        if DEBUG_QWEN:
            msg = str(e).replace("\n", " ")[:240]
            print(f"[QWEN][demographics] exception: {msg}")
        return None


def qwen_estimate_measurements(
    front_path: str,
    side_path: str,
    height_cm: float,
    weight_kg: float,
    gender: str = "male",
) -> dict[str, Any] | None:
    """Use Qwen-VL to visually estimate body circumferences from front+side photos.

    Returns a dict of measurement estimates in cm plus a ``_clothing_level`` key
    ("minimal" | "moderate" | "heavy"), or None if unavailable/failed.

    Uses ``qwen-vl-max`` (overridable via QWEN_VL_MEASUREMENT_MODEL env var) for
    best accuracy.  The estimates serve as an individual-level correction signal
    blended on top of the calibrated SMPL-X output.
    """
    api_key = os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key or os.getenv("BODY_SCAN_DISABLE_QWEN", "").strip().lower() in ("1", "true", "yes"):
        if DEBUG_QWEN:
            reason = "no_api_key" if not api_key else "BODY_SCAN_DISABLE_QWEN set"
            print(f"[QWEN][measure] skipping: {reason}")
        return None

    model = os.getenv("QWEN_VL_MEASUREMENT_MODEL", os.getenv("QWEN_VL_MODEL", DEFAULT_MEASUREMENT_MODEL))

    bmi = weight_kg / (height_cm / 100) ** 2
    if bmi < 18.5:
        build_desc = "underweight / slender build"
    elif bmi < 25.0:
        build_desc = "normal weight / lean to average build"
    elif bmi < 30.0:
        build_desc = "overweight / stocky build"
    else:
        build_desc = "obese / heavy-set build"

    refs = _compute_reference_measurements(height_cm, weight_kg, gender)
    refs_lines = "\n".join(f"  {k}: ~{v:.0f} cm" for k, v in refs.items())

    prompt = f"""You are an expert body measurement analyst.
Using the front and side photos, estimate this person's body measurements
in centimeters.

Person profile:
  Height: {height_cm:.0f} cm | Weight: {weight_kg:.0f} kg | BMI: {bmi:.1f} ({build_desc}) | Gender: {gender}

Population-average reference measurements for this profile (use as baseline anchors):
{refs_lines}

Step-by-step analysis:
1. FRONT view: assess neck width, shoulder breadth, arm thickness, chest shape, waist/hip ratio
2. SIDE view: assess torso depth at chest, waist, and hip levels; leg thickness
3. For each measurement, decide if this person is average, noticeably larger, or noticeably smaller than the reference
4. Adjust from the reference accordingly

Measurement definitions:
  shoulder_cm = straight-line biacromial width (bone-tip to bone-tip, NOT a circumference — typically 40–55 cm)
  upper_chest_cm = circumference at the fullest chest/bust level
  waist_cm = circumference at the narrowest torso point
  hip_cm = circumference at the widest hip/buttock point
  All others = circumference of the named body part

IMPORTANT: If the person is wearing bulky clothing (jacket, coat, hoodie),
estimate the BODY measurements underneath the clothing, not the clothing
surface. Also report the clothing level.

Reply with ONLY a JSON object (no markdown, no other text):
{{"clothing_level":"minimal"|"moderate"|"heavy","neck_cm":<n>,
"shoulder_cm":<n>,"upper_arm_cm":<n>,"upper_chest_cm":<n>,
"waist_cm":<n>,"hip_cm":<n>,"thigh_cm":<n>,"calf_cm":<n>}}"""

    content: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "FRONT view:"},
        {"type": "image_url", "image_url": {"url": _image_data_url(front_path)}},
        {"type": "text", "text": "SIDE view:"},
        {"type": "image_url", "image_url": {"url": _image_data_url(side_path)}},
    ]

    try:
        raw = _qwen_chat_completion_raw(content, model=model, max_tokens=400, temperature=0.1)
        parsed = _extract_json_object(raw)
        if not parsed:
            if DEBUG_QWEN:
                snippet = raw.replace("\n", " ")[:240]
                print(f"[QWEN][measure] empty/unparseable response, raw_excerpt='{snippet}'")
            return None

        # Plausibility bounds for each measurement
        h = height_cm
        bounds: dict[str, tuple[float, float]] = {
            "neck_cm":        (h * 0.14, h * 0.32),
            "shoulder_cm":    (h * 0.18, h * 0.38),
            "upper_arm_cm":   (h * 0.09, h * 0.30),
            "upper_chest_cm": (h * 0.36, h * 0.82),
            "waist_cm":       (h * 0.30, h * 0.80),
            "hip_cm":         (h * 0.36, h * 0.84),
            "thigh_cm":       (h * 0.20, h * 0.52),
            "calf_cm":        (h * 0.13, h * 0.34),
        }

        result: dict[str, Any] = {}
        for key, (lo, hi) in bounds.items():
            val = parsed.get(key)
            if val is None:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                continue
            if lo <= v <= hi:
                result[key] = v
            elif DEBUG_QWEN:
                print(f"[QWEN][measure] drop_out_of_bounds key={key} val={v:.1f} bounds=({lo:.1f},{hi:.1f})")

        if len(result) < 4:
            if DEBUG_QWEN:
                print(f"[QWEN][measure] too_few_valid_values count={len(result)} parsed_keys={sorted(parsed.keys())}")
            return None

        clothing = str(parsed.get("clothing_level", "minimal")).strip().lower()
        result["_clothing_level"] = clothing if clothing in ("minimal", "moderate", "heavy") else "minimal"
        if DEBUG_QWEN:
            accepted_keys = sorted(k for k in result.keys() if not k.startswith("_"))
            print(
                f"[QWEN][measure] accepted_keys={accepted_keys} "
                f"clothing={result['_clothing_level']}"
            )
        return result
    except Exception as e:
        if DEBUG_QWEN:
            msg = str(e).replace("\n", " ")[:240]
            print(f"[QWEN][measure] exception: {msg}")
        return None


def apply_qwen_path_corrections(front_path: str, side_path: str) -> tuple[str, str, dict[str, Any]]:
    """
    If Qwen is confident the front/side paths are swapped, return paths reversed.

    Returns (front_path, side_path, summary) where summary is safe to attach to API output.
    """
    summary: dict[str, Any] = {"enabled": True, "swapped_paths": False}
    analysis = qwen_two_view_preflight(front_path, side_path)
    if analysis is None:
        summary["enabled"] = False
        return front_path, side_path, summary
    if "_error" in analysis:
        summary["error"] = analysis["_error"]
        if "_raw" in analysis:
            summary["raw_excerpt"] = analysis["_raw"]
        return front_path, side_path, summary

    summary["analysis"] = {k: v for k, v in analysis.items() if not str(k).startswith("_")}
    try:
        conf = float(analysis.get("confidence_0_to_1", 0))
    except (TypeError, ValueError):
        conf = 0.0
    swapped = bool(analysis.get("likely_labels_swapped"))
    if swapped and conf >= SWAP_CONFIDENCE_THRESHOLD:
        summary["swapped_paths"] = True
        return side_path, front_path, summary
    return front_path, side_path, summary
