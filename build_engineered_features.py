"""
Build session-level engineered features for the multi-scale encoder.

12 features per session (2 per channel × 6 channels):

  {channel}_low_band_frac
    Fraction of spectral power in 0 - 0.5 Hz (breath + slow posture band).
    Range: [0, 1]. High = movement dominated by slow rhythmic signal.

  {channel}_event_rate
    Count of "large excursion" events per minute, where an event is defined as
    |x[t] - rolling_mean_1s[t]| > 3 * session_std. Direct fidget-event count.

These are concatenated with the 3 pre-session scores at the encoder's fusion layer.
Orthogonal to: the conv stem (time-domain shape), pre-scores (semantic priors), and
the temporal-segment stats tested on the LLM today.

Output: artifacts/imu_engineered_features.npz
"""

import numpy as np
from pathlib import Path

SRC_NPZ = "artifacts/imu_session_100hz.npz"
DST_NPZ = "artifacts/imu_engineered_features.npz"

CHANNELS = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
SAMPLE_RATE = 100.0      # Hz
LOW_BAND_HZ = 0.5
EVENT_SIGMA = 3.0        # spike threshold in session-std units
ROLLING_WIN_S = 1.0      # rolling mean window for excursion calc


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    """1D causal rolling mean. x: (T,). Uses cumulative-sum trick."""
    if win <= 1:
        return x.astype(np.float32)
    pad = np.concatenate([np.full(win - 1, x[0], dtype=x.dtype), x])
    cs = np.cumsum(pad, dtype=np.float64)
    out = (cs[win - 1:] - np.concatenate([[0.0], cs[:-win]])) / win
    return out.astype(np.float32)


def compute_features(x_session: np.ndarray, duration_s: float) -> np.ndarray:
    """
    x_session: (6, T) raw 100 Hz signal for one session
    duration_s: session duration in seconds (used to normalize event rate)
    Returns: (12,) feature vector ordered as
      [accel_x_low, accel_x_evt, accel_y_low, ..., gyro_z_evt]
    """
    C, T = x_session.shape
    assert C == 6
    feats = np.zeros(12, dtype=np.float32)

    win = max(1, int(round(ROLLING_WIN_S * SAMPLE_RATE)))
    duration_min = max(duration_s / 60.0, 1e-3)

    # Compute FFT once per channel
    for ci in range(C):
        x = x_session[ci].astype(np.float32)

        # ── Spectral: fraction of power in 0-0.5 Hz band
        mag = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(T, d=1.0 / SAMPLE_RATE)
        power = mag * mag
        total = float(power.sum()) + 1e-12
        low_band_frac = float(power[freqs <= LOW_BAND_HZ].sum() / total)

        # ── Event rate: peaks above 3*std of |x - rolling_mean|
        rm = rolling_mean(x, win)
        resid = x - rm
        sigma = float(np.std(resid)) + 1e-9
        events = int((np.abs(resid) > EVENT_SIGMA * sigma).sum())
        # Coalesce streaks of consecutive event samples into single events
        # to avoid counting a 100 ms wobble as 10 events.
        mask = np.abs(resid) > EVENT_SIGMA * sigma
        if mask.any():
            # number of rising edges
            events = int(np.sum(mask[1:] & ~mask[:-1])) + int(mask[0])
        evt_rate = float(events) / duration_min

        feats[2 * ci]     = low_band_frac
        feats[2 * ci + 1] = evt_rate

    return feats


def main():
    src = np.load(SRC_NPZ, allow_pickle=True)
    x = src["x"]                 # (N, 6, 48000)
    N, C, T = x.shape
    print(f"Loaded: {SRC_NPZ}  shape={x.shape}")

    # Approximate duration: session is downsampled to a fixed 48 000 steps at
    # 100 Hz nominal → 480 s. For event-rate normalisation use this fixed value;
    # the relative ranking across sessions is preserved.
    nominal_duration_s = T / SAMPLE_RATE

    feats = np.zeros((N, 12), dtype=np.float32)
    for i in range(N):
        feats[i] = compute_features(x[i], nominal_duration_s)
        if (i + 1) % 100 == 0 or i == N - 1:
            print(f"  {i + 1}/{N} sessions processed")

    names = []
    for ch in CHANNELS:
        names.extend([f"{ch}_low_band_frac", f"{ch}_event_rate"])
    assert len(names) == 12

    print("\nFeature summary across all sessions:")
    for i, name in enumerate(names):
        col = feats[:, i]
        print(f"  {name:25s}  mean={col.mean():.4f}  std={col.std():.4f}  "
              f"min={col.min():.4f}  max={col.max():.4f}")

    Path(DST_NPZ).parent.mkdir(parents=True, exist_ok=True)
    np.savez(DST_NPZ, features=feats,
             feature_names=np.array(names, dtype=object))
    print(f"\nSaved: {DST_NPZ}  ({feats.nbytes / 1e3:.1f} kB)")


if __name__ == "__main__":
    main()
