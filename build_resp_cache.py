"""
Merge the 12 respiration features into the LLM's feature NPZ cache.

The LLM's `MindfulnessLLMDataset` loads `features` from a single NPZ file
(default: sensor_cache_steps512.npz). We need to produce a parallel file that
extends each session's feature vector to include the 12 respiration features
in addition to the 74 standard ones.

Both source files have 1026 rows in the same session order, so this is a
straightforward concatenation.

Output: artifacts/sensor_cache_steps512_resp.npz with features shape (1026, 86).
"""

import numpy as np
from pathlib import Path

SRC_FEAT = "artifacts/sensor_cache_steps512.npz"
SRC_RESP = "artifacts/respiration_features.npz"
DST_NPZ  = "artifacts/sensor_cache_steps512_resp.npz"


def main():
    src   = np.load(SRC_FEAT, allow_pickle=True)
    resp  = np.load(SRC_RESP, allow_pickle=True)

    x             = src["x"]
    features      = src["features"]               # (1026, 74)
    feature_names = list(src["feature_names"])
    resp_feats    = resp["features"]              # (1026, 12)
    resp_names    = list(resp["feature_names"])

    assert features.shape[0] == resp_feats.shape[0], \
        f"row count mismatch: {features.shape[0]} vs {resp_feats.shape[0]}"

    new_features = np.concatenate([features, resp_feats], axis=1).astype(np.float32)
    new_names    = feature_names + resp_names
    print(f"Merged: {features.shape} + {resp_feats.shape} -> {new_features.shape}")

    np.savez(DST_NPZ, x=x, features=new_features,
             feature_names=np.array(new_names, dtype=object))
    print(f"Saved: {DST_NPZ}")
    print(f"New respiration features in feature dict:")
    for n in resp_names:
        print(f"  - {n}")


if __name__ == "__main__":
    main()
