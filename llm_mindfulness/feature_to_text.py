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

    # ---- Temporal stability (early/mid/late + drift ratio) ----
    # Emitted only when the augmented feature set (sensor_cache_steps512_temporal.npz)
    # is loaded. Probes the "did the session stay focused or drift?" question.
    # ---- Respiration (derived from accelerometer via breath-peak detection) ----
    # Emitted when sensor_cache_steps512_resp.npz is loaded.
    # These are CLINICAL features: bpm, time below threshold, breath variability.
    # The LLM has seen these concepts in its pretraining data, unlike the abstract
    # statistical features above.
    if "resp_avg_bpm" in g:
        lines.append("\n[RESPIRATION — breath-rate features derived from accelerometer "
                     "(slow breathing during meditation is well documented as a "
                     "physiological correlate of mindfulness)]")
        # Core breath-rate summary
        lines.append(
            f"  Breath rate (bpm)   avg={_fmt(g['resp_avg_bpm'], 1):6s}  "
            f"median={_fmt(g['resp_median_bpm'], 1):6s}  "
            f"min={_fmt(g['resp_min_bpm'], 1):6s}  "
            f"max={_fmt(g['resp_max_bpm'], 1):6s}  "
            f"std={_fmt(g['resp_std_bpm'], 1)}"
        )
        # Slow-breath zone (< 9 bpm — meditative range)
        lines.append(
            f"  Time in slow-breath zone (< 9 bpm): "
            f"total={_fmt(g['resp_zone_minutes'], 1)} min  |  "
            f"longest unbroken streak={_fmt(g['resp_longest_streak_below_9bpm_min'], 1)} min  |  "
            f"re-entries into zone={int(g['resp_num_reenter_zone'])}"
        )
        # Settling speed + drift direction
        lines.append(
            f"  Time to first drop into slow-breath zone: "
            f"{int(g['resp_time_to_first_drop_s'])} s   |  "
            f"session-avg vs first-minute baseline: "
            f"{_fmt(g['resp_pct_baseline_to_session_avg'], 1)}% "
            f"(<100% = breathing slowed over the session)"
        )
        # Inter-breath-interval variability (parasympathetic stability)
        lines.append(
            f"  Inter-breath-interval std (lower = steadier breathing rhythm): "
            f"{_fmt(g['resp_ibi_variability'], 2)}"
        )

    if "accel_x_std_early" in g:
        lines.append("\n[TEMPORAL STABILITY — std of each channel computed over the "
                     "first / middle / last third of the session]")
        for ch, label in [("accel_x", "lateral "), ("accel_y", "vertical"),
                          ("accel_z", "forward "),
                          ("gyro_x",  "roll    "), ("gyro_y",  "pitch   "),
                          ("gyro_z",  "yaw     ")]:
            e = g[f"{ch}_std_early"]; m = g[f"{ch}_std_mid"]; l = g[f"{ch}_std_late"]
            lines.append(
                f"  {ch:8s} ({label:8s})  "
                f"early={_fmt(e, 4):7s}  mid={_fmt(m, 4):7s}  late={_fmt(l, 4):7s}"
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


_COT_STEPS = {
    "concentration": (
        "1. What does accelerometer variance indicate about physical restlessness "
        "or stillness during this session?\n"
        "2. What does gyroscope stability indicate about postural control and "
        "freedom from fidgeting?\n"
        "3. How do session duration and pre-session concentration score relate "
        "to the participant's capacity for sustained focus?\n"
        "4. Combining the above, predict post-session concentration (low/medium/high):\n"
        "Answer: low, medium, or high:"
    ),
    "clarity": (
        "1. What do accelerometer magnitude and variability suggest about the "
        "participant's physical engagement and alertness during the session?\n"
        "2. What do gyroscope patterns reveal about responsive micro-adjustments "
        "associated with an alert, attentive state?\n"
        "3. How do session duration and pre-session clarity score inform expected "
        "post-session mental sharpness?\n"
        "4. Combining the above, predict post-session clarity (low/medium/high):\n"
        "Answer: low, medium, or high:"
    ),
    "equanimity": (
        "1. For each accelerometer axis, compare the IQR (q75−q25) and range to "
        "the mean: a tight IQR, small range, and mean≈median indicate a settled, "
        "non-reactive body throughout the session; wide spread or axis asymmetry "
        "signals physical agitation or restless shifting.\n"
        "2. For each gyroscope axis, examine std and range: consistently low values "
        "across ALL axes across the full session reflect sustained inner steadiness; "
        "any single-axis spike in range or std indicates a reactive postural event "
        "inconsistent with emotional balance.\n"
        "3. The pre-session equanimity score is the strongest predictor — treat it "
        "as the baseline; equanimity is slow to shift within a single session. Only "
        "override the prior if sensor variability is strikingly high (agitation) or "
        "strikingly low (deep settled state) AND session duration exceeds 10 minutes.\n"
        "4. Combining the above, predict post-session equanimity (low/medium/high):\n"
        "Answer: low, medium, or high:"
    ),
}


def build_cot_prompt(feature_dict: dict, skill: str) -> str:
    """
    Zero-shot Chain-of-Thought prompt — generic version (3 shared steps).
    Guides the model through structured reasoning before producing a label.
    Final answer must appear as "Answer: low/medium/high" for easy extraction.
    """
    sensor_text = features_to_text(feature_dict)
    desc = SKILL_DESCRIPTIONS[skill]
    return (
        f"{sensor_text}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data above from a mindfulness meditation session, "
        f"predict the participant's post-session **{skill}** score ({desc}).\n\n"
        f"Think step by step:\n"
        f"1. What do the accelerometer patterns reveal about body movement and stillness?\n"
        f"2. What do the gyroscope patterns reveal about postural stability and micro-movements?\n"
        f"3. Combining these signals, what do they indicate about the participant's {skill}?\n"
        f"4. Final answer (exactly one word):\n"
        f"Answer: low, medium, or high:"
    )


def build_cot_skill_prompt(feature_dict: dict, skill: str) -> str:
    """
    Zero-shot Chain-of-Thought prompt — skill-specific reasoning steps.
    Each skill gets reasoning steps tailored to its defining IMU correlates.
    """
    sensor_text = features_to_text(feature_dict)
    desc = SKILL_DESCRIPTIONS[skill]
    steps = _COT_STEPS[skill]
    return (
        f"{sensor_text}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data above from a mindfulness meditation session, "
        f"predict the participant's post-session **{skill}** score ({desc}).\n\n"
        f"Think step by step:\n"
        f"{steps}"
    )


_COT_CONC_VARIANTS = {
    # V1 — cross-skill cascaded reasoning. Inspired by Exp 6's oracle cascading
    # (+3.82 pp conc when given true clarity/equan). Have the model reason about
    # the easier skills first, then use those inferences to ground concentration.
    "cascade": (
        "1. From the IMU sensor data above, first form your best inference about the "
        "participant's CLARITY (mental sharpness, alert attentive awareness). "
        "Justify briefly with one or two specific sensor observations.\n"
        "2. From the IMU sensor data above, form your best inference about the "
        "participant's EQUANIMITY (emotional balance, non-reactive steadiness). "
        "Justify briefly with one or two specific sensor observations.\n"
        "3. Concentration depends on having BOTH sharp awareness (clarity) AND "
        "steady non-reactive focus (equanimity). Given your inferences in steps 1 "
        "and 2 plus the pre-session concentration score, what is the participant's "
        "post-session concentration level?\n"
        "4. Final answer (exactly one word):\n"
        "Answer: low, medium, or high:"
    ),

    # V2 — pre-score-anchored decision rule with explicit shift conditions.
    # Leverages two known findings: pre-session score is the strongest single
    # predictor (already used in equanimity skill-CoT), and concentration is the
    # hardest skill so the prior matters more.
    "anchor": (
        "1. Identify the pre-session concentration value in the data above. "
        "Concentration is largely a stable within-session trait, so the pre-session "
        "score is the single strongest predictor — treat it as the BASELINE.\n"
        "2. Examine temporal CONSISTENCY: gyroscope std/range and accelerometer "
        "IQR across all axes. Sustained low variability across the FULL session "
        "indicates focused, undistracted attention.\n"
        "3. Examine ATTENTION-DRIFT EVENTS: large single-axis range or std outliers "
        "(spikes inconsistent with the overall pattern) indicate brief posture "
        "shifts associated with mind-wandering moments.\n"
        "4. Anchor on the pre-session concentration baseline. ONLY shift UP if "
        "step 2 shows STRIKINGLY sustained low variability AND step 3 shows no "
        "drift events. ONLY shift DOWN if step 3 shows clear drift events with "
        "elevated variability in step 2. Otherwise keep the pre-session level.\n"
        "Answer: low, medium, or high:"
    ),
}


def build_cot_conc_variant(feature_dict: dict, variant: str) -> str:
    """
    Concentration-specific CoT prompt variants for prompt re-engineering.
    Only valid for skill='concentration'. Other skills should use existing builders.
    """
    if variant not in _COT_CONC_VARIANTS:
        raise ValueError(f"Unknown concentration CoT variant: {variant!r}. "
                         f"Available: {list(_COT_CONC_VARIANTS)}")
    sensor_text = features_to_text(feature_dict)
    desc = SKILL_DESCRIPTIONS["concentration"]
    steps = _COT_CONC_VARIANTS[variant]
    return (
        f"{sensor_text}\n\n"
        "[TASK]\n"
        f"Based on the IMU sensor data above from a mindfulness meditation session, "
        f"predict the participant's post-session **concentration** score ({desc}).\n\n"
        f"Think step by step:\n"
        f"{steps}"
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


def parse_cot_answer(text: str) -> int:
    """
    Extract final label from a CoT response.
    Looks for 'Answer:' marker first; falls back to the last occurrence of
    low/medium/high in the text; then defaults to medium.
    """
    t = text.strip().lower()
    # Try to find explicit "Answer: <label>" marker
    for line in reversed(t.splitlines()):
        line = line.strip()
        if line.startswith("answer:") or line.startswith("4."):
            for label_id, name in enumerate(LABEL_NAMES):
                if name in line:
                    return label_id
    # Fall back: last occurrence of any label word in the full text
    last_pos = -1
    last_label = 1  # default medium
    for label_id, name in enumerate(LABEL_NAMES):
        pos = t.rfind(name)
        if pos > last_pos:
            last_pos = pos
            last_label = label_id
    return last_label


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
