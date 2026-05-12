"""
Build a session-level 100Hz cache from raw accelerometer/gyroscope JSON files.

Each session is uniformly resampled to N_STEPS = 48000 steps
(≈ 500s × 100Hz — covers the ~75th percentile of session durations).
Shorter sessions are still resampled to N_STEPS (the resampler stretches them);
very long sessions are truncated at 500s before resampling.

Output: artifacts/imu_session_100hz.npz
  x     : float16 (N_sessions, 6, 48000)   channels=[ax,ay,az,gx,gy,gz]
  labels: int8    (N_sessions, 3)           [concentration, clarity, equanimity]
  splits: str array (N_sessions,)

Usage:
    python -m imu_encoder.build_100hz_cache
    python -m imu_encoder.build_100hz_cache --steps 48000 --out artifacts/imu_session_100hz.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse the existing JSON loader + resampler — no duplication
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_mindfulness_experiments import load_sensor_json, resample_sensor

N_STEPS   = 48_000   # 96 windows × 500 steps/window
CSV_PATH  = "artifacts/user_session_split.csv"
OUT_PATH  = "artifacts/imu_session_100hz.npz"
SKILLS    = ["concentration", "clarity", "equanimity"]
MAX_MS    = 500_000  # truncate sessions longer than 500s


def build_cache(csv_path: str, out_path: str, steps: int, max_ms: float):
    df = pd.read_csv(csv_path)
    N  = len(df)
    x  = np.zeros((N, 6, steps), dtype=np.float16)

    for i, row in df.iterrows():
        if i % 50 == 0:
            print(f"  [{i}/{N}] loading sessions ...", flush=True)

        accel = load_sensor_json(row["accelerometer_path"], "accelerometer")
        gyro  = load_sensor_json(row["gyroscope_path"],     "gyroscope")

        # Truncate to max_ms before resampling (avoids stretching very long sessions)
        if accel.shape[0] > 0 and float(accel[-1, 0] - accel[0, 0]) > max_ms:
            t0 = float(accel[0, 0])
            accel = accel[accel[:, 0] - t0 <= max_ms]
        if gyro.shape[0] > 0 and float(gyro[-1, 0] - gyro[0, 0]) > max_ms:
            t0 = float(gyro[0, 0])
            gyro = gyro[gyro[:, 0] - t0 <= max_ms]

        a = resample_sensor(accel, steps).T   # (3, steps)
        g = resample_sensor(gyro,  steps).T   # (3, steps)
        x[i] = np.concatenate([a, g], axis=0).astype(np.float16)

    labels = df[["concentration_label", "clarity_label", "equanimity_label"]].values.astype(np.int8)
    splits = df["split"].values

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, x=x, labels=labels, splits=splits)
    size_mb = Path(out_path).stat().st_size / 1e6
    print(f"\nSaved {out_path}  ({size_mb:.0f} MB)")
    print(f"  x shape : {x.shape}  dtype=float16")
    print(f"  labels  : {labels.shape}")
    print(f"  splits  : { {s: int((splits==s).sum()) for s in ['train','val','test']} }")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--steps",  type=int,   default=N_STEPS,  help="Time steps per session")
    p.add_argument("--max_ms", type=float, default=MAX_MS,   help="Truncate sessions beyond this many ms")
    p.add_argument("--csv",    type=str,   default=CSV_PATH)
    p.add_argument("--out",    type=str,   default=OUT_PATH)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Building 100Hz session cache: {args.steps} steps/session → {args.out}")
    build_cache(args.csv, args.out, args.steps, args.max_ms)
