"""
Build an augmented feature cache that adds temporal-segment stability features
on top of the existing 74 features in `sensor_cache_steps512.npz`.

For each channel (accel_x/y/z, gyro_x/y/z) we compute:
  - std on the first  1/3 of the session (early)
  - std on the middle 1/3 of the session (mid)
  - std on the last   1/3 of the session (late)
  - drift = late_std / (early_std + eps)
            > 1 → variability *increased* over the session (attention drift)
            < 1 → variability *decreased* (settling in)
            ≈ 1 → stable throughout

Total: 4 features × 6 channels = 24 new features.
Output: `sensor_cache_steps512_temporal.npz` with `features` shape (N, 98).

These features directly probe the concentration question "did the session stay
focused throughout, or drift?" — the encoder gets this via attention; the LLM
currently sees only session-level summary stats.
"""

import numpy as np
from pathlib import Path

SRC_NPZ = "artifacts/sensor_cache_steps512.npz"
DST_NPZ = "artifacts/sensor_cache_steps512_temporal.npz"

CHANNELS = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]


def compute_temporal_features(x_512: np.ndarray):
    """
    x_512 : (N, 6, 512)
    Returns (extra_features (N, 24), extra_names list[24]).
    """
    N, C, T = x_512.shape
    assert C == 6 and T == 512, f"unexpected shape {x_512.shape}"

    n3 = T // 3   # 170; last segment is slightly longer
    seg_e = x_512[:, :, :n3]
    seg_m = x_512[:, :, n3:2 * n3]
    seg_l = x_512[:, :, 2 * n3:]

    extra_cols, extra_names = [], []
    for ci, ch in enumerate(CHANNELS):
        std_e = seg_e[:, ci, :].std(axis=-1)
        std_m = seg_m[:, ci, :].std(axis=-1)
        std_l = seg_l[:, ci, :].std(axis=-1)
        drift = std_l / (std_e + 1e-8)
        extra_cols.extend([std_e, std_m, std_l, drift])
        extra_names.extend([
            f"{ch}_std_early", f"{ch}_std_mid", f"{ch}_std_late", f"{ch}_drift",
        ])

    extra = np.stack(extra_cols, axis=1).astype(np.float32)   # (N, 24)
    return extra, extra_names


def main():
    src = np.load(SRC_NPZ, allow_pickle=True)
    x             = src["x"]               # (N, 6, 512)
    features      = src["features"]        # (N, 74)
    feature_names = list(src["feature_names"])
    N = features.shape[0]
    print(f"Source: {SRC_NPZ}  N={N}  current features={len(feature_names)}")

    extra, extra_names = compute_temporal_features(x)
    print(f"Computed {extra.shape[1]} new features: {extra_names}")

    new_features = np.concatenate([features, extra], axis=1)
    new_names    = feature_names + extra_names
    assert new_features.shape == (N, 74 + 24)
    print(f"New feature matrix shape: {new_features.shape}")

    # Sanity print: range of new feature values across the dataset
    print("\nSummary of new temporal features (across all sessions):")
    for i, name in enumerate(extra_names):
        col = extra[:, i]
        print(f"  {name:25s}  mean={col.mean():.5f}  std={col.std():.5f}  "
              f"min={col.min():.5f}  max={col.max():.5f}")

    Path(DST_NPZ).parent.mkdir(parents=True, exist_ok=True)
    np.savez(DST_NPZ,
             x=x, features=new_features,
             feature_names=np.array(new_names, dtype=object))
    print(f"\nSaved: {DST_NPZ}  ({(features.nbytes + extra.nbytes)/1e6:.1f} MB features)")


if __name__ == "__main__":
    main()
