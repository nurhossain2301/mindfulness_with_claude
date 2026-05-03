#!/usr/bin/env python3
import argparse
import csv
import random
from pathlib import Path

import pandas as pd


def mixed_split(n_rows, seed):
    indices = list(range(n_rows))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_train = int(round(n_rows * 0.75))
    n_val = int(round(n_rows * 0.10))
    split = ["test"] * n_rows
    for idx in indices[:n_train]:
        split[idx] = "train"
    for idx in indices[n_train : n_train + n_val]:
        split[idx] = "val"
    return split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="artifacts/user_session_split.csv")
    parser.add_argument("--output", default="artifacts/user_session_mixed_split.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df["split"] = mixed_split(len(df), args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, quoting=csv.QUOTE_MINIMAL)
    print(df["split"].value_counts().to_dict())
    print({split: int(df.loc[df["split"] == split, "user_id"].nunique()) for split in ["train", "val", "test"]})


if __name__ == "__main__":
    main()
