"""
Extract respiration-based features for every session using the user's
`respiration.py` algorithm.

Pipeline (per session):
  1. Take raw 100 Hz accelerometer x and z channels from imu_session_100hz.npz
  2. Downsample to 10 Hz (target rate the algorithm expects)
  3. Butterworth high-pass filter at 0.05 Hz (preserves respiration band)
  4. Detect breath peaks via prominence-based peak finding
  5. Compute per-second breath-rate time series
  6. Pick the channel (x or z) with fewer "high bpm" anomalies (algorithm choice)
  7. Compute IBI variability + zone statistics → 12 features

These are physiologically meaningful features that map directly onto the three
target skills:
  - concentration → longest streak below 9 bpm + % drop from baseline
  - clarity       → time-to-first-drop + re-entry count (sharp settling)
  - equanimity    → standardDev + IBI variability (parasympathetic stability)

Output: artifacts/respiration_features.npz
        - features: (N, 12) float32
        - feature_names: list of 12 names
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
from pathlib import Path
from scipy import signal
from scipy.signal import resample

from respiration import get_peaks, bpm_calculation, ie_ratio_ibi, zone_stats

SRC_NPZ      = "artifacts/imu_session_100hz.npz"
DST_NPZ      = "artifacts/respiration_features.npz"
SOURCE_RATE  = 100.0       # Hz, raw signal
TARGET_RATE  = 10.0        # Hz, target the respiration algorithm expects
HP_CUTOFF_HZ = 0.05        # Butterworth high-pass cutoff


# Channel index in the 100Hz cache: 0=accel_x, 1=accel_y, 2=accel_z, 3..5=gyro_*
ACCEL_X = 0
ACCEL_Z = 2


def _high_pass(x: np.ndarray, fs: float = TARGET_RATE,
               cutoff: float = HP_CUTOFF_HZ) -> np.ndarray:
    w = cutoff / (fs / 2.0)
    b, a = signal.butter(2, w, "high")
    return signal.filtfilt(b, a, x)


def _per_axis_bpm(x_100hz: np.ndarray) -> tuple:
    """
    x_100hz: (T,) raw 100 Hz signal for one channel
    Returns (bpm_final list, peaks list) at TARGET_RATE.
    """
    n_target = int(round(len(x_100hz) * TARGET_RATE / SOURCE_RATE))
    x_10hz   = resample(x_100hz, n_target)
    x_filt   = _high_pass(x_10hz)
    peaks    = get_peaks(x_filt)
    bpm      = bpm_calculation(peaks, len(x_10hz), TARGET_RATE)
    return bpm, peaks


def compute_respiration_features(x_session: np.ndarray) -> np.ndarray:
    """
    x_session: (6, T) raw 100 Hz IMU for one session. We use accel_x and accel_z.
    Returns a (12,) float32 feature vector.
    """
    bpm_x, peaks_x = _per_axis_bpm(x_session[ACCEL_X])
    bpm_z, peaks_z = _per_axis_bpm(x_session[ACCEL_Z])

    # Algorithm's heuristic: pick whichever channel has fewer high-bpm anomalies
    count_x = sum(v >= 28 for v in bpm_x)
    count_z = sum(v >= 28 for v in bpm_z)
    if count_z > count_x:
        bpm_final, peaks_final = bpm_x, peaks_x
    else:
        bpm_final, peaks_final = bpm_z, peaks_z

    # "phone on flat" flag: both axes look noisy
    flag = float(count_z > 0.5 * len(bpm_final) and count_x > 0.5 * len(bpm_final))

    ibi_var = float(ie_ratio_ibi(peaks_final, TARGET_RATE)) if len(peaks_final) > 1 else 0.0

    # Smooth the per-second bpm trace (matches the user's count_breath final step)
    if len(bpm_final) > 6:
        w_low = 0.2 / (TARGET_RATE / 2)
        b1, a1 = signal.butter(2, w_low, "low")
        bpm_final = signal.filtfilt(b1, a1, bpm_final)

    bpm_final = list(bpm_final)
    if len(bpm_final) == 0:
        bpm_final = [15.0]      # algorithm's default fallback

    (longest_streak, num_reenters, time_to_first_drop,
     pct_drop_str, avg_br, median_br, max_br, min_br,
     zone_min, std_br) = zone_stats(bpm_final)

    # zone_stats returns the percent-drop as "<value>%" — parse back to float
    pct_drop = 100.0
    try:
        pct_drop = float(pct_drop_str.rstrip("%"))
    except Exception:
        pass

    return np.array([
        avg_br,                # 1
        median_br,             # 2
        max_br,                # 3
        min_br,                # 4
        std_br,                # 5
        zone_min,              # 6
        longest_streak,        # 7
        num_reenters,          # 8
        time_to_first_drop,    # 9
        pct_drop,              # 10
        ibi_var,               # 11
        flag,                  # 12
    ], dtype=np.float32)


def main():
    src = np.load(SRC_NPZ, allow_pickle=True)
    x   = src["x"]    # (N, 6, T)
    N   = x.shape[0]
    print(f"Loaded: {SRC_NPZ}   N={N}   T={x.shape[2]} steps "
          f"(~{x.shape[2]/SOURCE_RATE:.0f}s @ {SOURCE_RATE:.0f} Hz)")

    feats = np.zeros((N, 12), dtype=np.float32)
    n_failures = 0
    for i in range(N):
        try:
            feats[i] = compute_respiration_features(x[i])
        except Exception as e:
            n_failures += 1
            print(f"  [WARN] session {i} failed: {type(e).__name__}: {str(e)[:80]}")
            # Reasonable defaults for failed sessions
            feats[i, 0] = 15.0   # default bpm
            feats[i, 1] = 15.0
        if (i + 1) % 100 == 0 or i == N - 1:
            print(f"  {i + 1}/{N} sessions processed  ({n_failures} failures)")

    names = [
        "resp_avg_bpm",
        "resp_median_bpm",
        "resp_max_bpm",
        "resp_min_bpm",
        "resp_std_bpm",
        "resp_zone_minutes",
        "resp_longest_streak_below_9bpm_min",
        "resp_num_reenter_zone",
        "resp_time_to_first_drop_s",
        "resp_pct_baseline_to_session_avg",
        "resp_ibi_variability",
        "resp_on_flat_flag",
    ]
    assert len(names) == 12

    print("\nFeature summary (over all sessions):")
    for i, name in enumerate(names):
        col = feats[:, i]
        print(f"  {name:42s}  mean={col.mean():8.3f}  std={col.std():8.3f}  "
              f"min={col.min():8.3f}  max={col.max():8.3f}")

    Path(DST_NPZ).parent.mkdir(parents=True, exist_ok=True)
    np.savez(DST_NPZ, features=feats,
             feature_names=np.array(names, dtype=object))
    print(f"\nSaved: {DST_NPZ}  ({feats.nbytes / 1e3:.1f} kB, {n_failures} failures)")


if __name__ == "__main__":
    main()
