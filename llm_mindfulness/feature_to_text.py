"""
Converts 74 IMU statistical features into structured natural language text
for LLM input.
"""

import numpy as np

LABEL_NAMES = ["low", "medium", "high"]

FEATURE_GROUPS = {
    "session": [
        "session_time_seconds", "pre_concentration", "pre_clarity", "pre_equanimity",
    ],
    "accel_mag": ["accel_mag_mean", "accel_mag_std", "accel_mag_range"],
    "accel_x": [
        "accel_x_mean", "accel_x_std", "accel_x_rms", "accel_x_range",
        "accel_x_min", "accel_x_max", "accel_x_median", "accel_x_q25",
        "accel_x_q75", "accel_x_absmean",
    ],
    "accel_y": [
        "accel_y_mean", "accel_y_std", "accel_y_rms", "accel_y_range",
        "accel_y_min", "accel_y_max", "accel_y_median", "accel_y_q25",
        "accel_y_q75", "accel_y_absmean",
    ],
    "accel_z": [
        "accel_z_mean", "accel_z_std", "accel_z_rms", "accel_z_range",
        "accel_z_min", "accel_z_max", "accel_z_median", "accel_z_q25",
        "accel_z_q75", "accel_z_absmean",
    ],
    "gyro_mag": ["gyro_mag_mean", "gyro_mag_std", "gyro_mag_range"],
    "gyro_x": [
        "gyro_x_mean", "gyro_x_std", "gyro_x_rms", "gyro_x_range",
        "gyro_x_min", "gyro_x_max", "gyro_x_median", "gyro_x_q25",
        "gyro_x_q75", "gyro_x_absmean",
    ],
    "gyro_y": [
        "gyro_y_mean", "gyro_y_std", "gyro_y_rms", "gyro_y_range",
        "gyro_y_min", "gyro_y_max", "gyro_y_median", "gyro_y_q25",
        "gyro_y_q75", "gyro_y_absmean",
    ],
    "gyro_z": [
        "gyro_z_mean", "gyro_z_std", "gyro_z_rms", "gyro_z_range",
        "gyro_z_min", "gyro_z_max", "gyro_z_median", "gyro_z_q25",
        "gyro_z_q75", "gyro_z_absmean",
    ],
}


def _fmt(v: float, decimals: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{v:.{decimals}f}"


def features_to_text(feature_dict: dict) -> str:
    """
    feature_dict: {feature_name: float_value} for all 74 features.
    Returns a structured natural-language string.
    """
    g = feature_dict

    session_dur = g["session_time_seconds"]
    if np.isnan(session_dur):
        session_dur = 0
    mins, secs = divmod(int(session_dur), 60)

    def _pre(val):
        if np.isnan(float(val)):
            return "N/A"
        return f"{int(val)}/5"

    lines = []

    # ---- Session context ----
    lines.append("[SESSION]")
    lines.append(
        f"Duration: {mins}m {secs}s  |  "
        f"Pre-session scores — concentration: {_pre(g['pre_concentration'])}, "
        f"clarity: {_pre(g['pre_clarity'])}, "
        f"equanimity: {_pre(g['pre_equanimity'])}"
    )

    # ---- Accelerometer ----
    lines.append("\n[ACCELEROMETER — linear body movement, g units]")
    lines.append(
        f"Magnitude    mean={_fmt(g['accel_mag_mean'])}  std={_fmt(g['accel_mag_std'])}  range={_fmt(g['accel_mag_range'])}"
    )
    for axis, label in [("x", "lateral"), ("y", "vertical"), ("z", "forward")]:
        p = f"accel_{axis}"
        lines.append(
            f"  {axis.upper()}-axis ({label:8s})  "
            f"mean={_fmt(g[p+'_mean']):8s}  std={_fmt(g[p+'_std']):7s}  "
            f"rms={_fmt(g[p+'_rms']):7s}  range={_fmt(g[p+'_range']):7s}  "
            f"[min={_fmt(g[p+'_min'])} q25={_fmt(g[p+'_q25'])} med={_fmt(g[p+'_median'])} q75={_fmt(g[p+'_q75'])} max={_fmt(g[p+'_max'])}]"
        )

    # ---- Gyroscope ----
    lines.append("\n[GYROSCOPE — rotational body movement, rad/s]")
    lines.append(
        f"Magnitude    mean={_fmt(g['gyro_mag_mean'])}  std={_fmt(g['gyro_mag_std'])}  range={_fmt(g['gyro_mag_range'])}"
    )
    for axis, label in [("x", "roll    "), ("y", "pitch   "), ("z", "yaw     ")]:
        p = f"gyro_{axis}"
        lines.append(
            f"  {axis.upper()}-axis ({label:8s})  "
            f"mean={_fmt(g[p+'_mean']):8s}  std={_fmt(g[p+'_std']):7s}  "
            f"rms={_fmt(g[p+'_rms']):7s}  range={_fmt(g[p+'_range']):7s}  "
            f"[min={_fmt(g[p+'_min'])} q25={_fmt(g[p+'_q25'])} med={_fmt(g[p+'_median'])} q75={_fmt(g[p+'_q75'])} max={_fmt(g[p+'_max'])}]"
        )

    return "\n".join(lines)


SKILL_DESCRIPTIONS = {
    "concentration": "ability to sustain focused attention during meditation",
    "clarity":       "mental clarity and sharpness of awareness",
    "equanimity":    "emotional balance and inner steadiness",
}


def build_prompt(feature_dict: dict, skill: str) -> str:
    """Build a single-skill prediction prompt."""
    sensor_text = features_to_text(feature_dict)
    desc = SKILL_DESCRIPTIONS[skill]
    return (
        f"{sensor_text}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data above from a mindfulness meditation session, "
        f"predict the participant's post-session **{skill}** score "
        f"({desc}).\n"
        f"Answer with exactly one word — low, medium, or high:"
    )


def build_cascaded_prompt(feature_dict: dict, clarity_label: str, equanimity_label: str) -> str:
    """Concentration prompt with predicted clarity + equanimity as skill context."""
    sensor_text = features_to_text(feature_dict)
    desc = SKILL_DESCRIPTIONS["concentration"]
    return (
        f"{sensor_text}\n\n"
        "[SKILL CONTEXT — other mindfulness scores predicted for this session]\n"
        f"  Clarity:    {clarity_label}\n"
        f"  Equanimity: {equanimity_label}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data and the predicted skill context above, "
        f"predict the participant's post-session **concentration** score "
        f"({desc}).\n"
        f"Answer with exactly one word — low, medium, or high:"
    )


def build_answer(label_name: str) -> str:
    return label_name  # e.g. "medium"


def parse_answer_single(text: str) -> int:
    """Parse single-skill output into int label 0/1/2. Defaults to 1 (medium)."""
    t = text.strip().lower().split()[0] if text.strip() else ""
    for label_id, name in enumerate(LABEL_NAMES):
        if name in t:
            return label_id
    return 1  # fallback: medium


def parse_answer(text: str) -> dict:
    """Legacy multi-skill parser kept for compatibility."""
    result = {}
    for skill in ["concentration", "clarity", "equanimity"]:
        result[skill] = 1
        for label_id, name in enumerate(LABEL_NAMES):
            if f"{skill}: {name}" in text.lower():
                result[skill] = label_id
                break
    return result
