"""
Build synthetic interruption examples from parsed Cricsheet data.

Per first innings of length n_i balls:
  Sample 30 random interruption points b in [5*6, n_i - 5*6].
  For each, compute features at b and target = runs from b to end of innings.

Output: data/dls_audit_dataset.parquet  (~233K rows)

Usage:
    python src/build_examples.py \
        --balls data/parsed/balls.parquet \
        --matches data/parsed/matches.parquet \
        --out data/dls_audit_dataset.parquet \
        --seed 42
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from dls_reference import dls_canonical, FULL_OVERS


SAMPLES_PER_INNINGS = 30
MIN_OVERS_CONTEXT = 5
MIN_OVERS_REMAINDER = 5

TRAIN_END = pd.Timestamp("2022-12-31")
VAL_END = pd.Timestamp("2023-12-31")


def sample_innings(innings_balls: pd.DataFrame, match_meta: dict,
                   rng: np.random.Generator) -> list[dict]:
    """Sample SAMPLES_PER_INNINGS interruption points from a single first innings."""
    n = len(innings_balls)
    fmt = match_meta["format"]
    full_overs = FULL_OVERS[fmt]

    # Min innings length
    min_overs = 30 if fmt == "ODI" else 15
    if n < min_overs * 6:
        return []

    lo = MIN_OVERS_CONTEXT * 6
    hi = n - MIN_OVERS_REMAINDER * 6
    if hi <= lo:
        return []

    # Sample without replacement, but cap at the population size
    k = min(SAMPLES_PER_INNINGS, hi - lo)
    sampled = rng.choice(np.arange(lo, hi), size=k, replace=False)

    cum_runs = innings_balls["cum_runs"].to_numpy()
    cum_wkts = innings_balls["cum_wickets"].to_numpy()
    total_runs = int(cum_runs[-1])

    out = []
    for b in sampled:
        b = int(b)
        # State as of just-after ball b-1 (i.e., before the b-th ball)
        # Using ball_in_innings 1-indexed: at position b, balls 0..b-1 already happened.
        prior_runs = int(cum_runs[b - 1]) if b > 0 else 0
        prior_wkts = int(cum_wkts[b - 1]) if b > 0 else 0
        overs_done = b / 6.0
        overs_remaining = full_overs - overs_done
        if overs_done <= 0 or overs_remaining <= 0:
            continue
        crr = prior_runs / overs_done
        actual_remaining = total_runs - prior_runs
        # DLS prediction
        try:
            pred = dls_canonical(overs_done, prior_wkts, crr, fmt)
        except Exception:
            continue
        out.append({
            "match_id": match_meta["match_id"],
            "format": fmt,
            "gender": match_meta["gender"],
            "date": match_meta["date"],
            "interrupt_ball": b,
            "overs_done": overs_done,
            "overs_remaining": overs_remaining,
            "wickets_lost": prior_wkts,
            "runs_at_interrupt": prior_runs,
            "current_run_rate": crr,
            "actual_remaining_runs": actual_remaining,
            "dls_pred": pred,
            "dls_bias": pred - actual_remaining,
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--balls", type=Path, required=True)
    p.add_argument("--matches", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)

    print("Loading...")
    balls = pd.read_parquet(args.balls)
    matches = pd.read_parquet(args.matches).set_index("match_id")

    # First innings only
    fi = balls[balls["innings"] == 1].copy()
    print(f"First-innings balls: {len(fi):,}")

    out_rows = []
    grouped = fi.groupby("match_id", sort=False)
    for match_id, innings_balls in tqdm(grouped, desc="Sampling"):
        if match_id not in matches.index:
            continue
        meta = matches.loc[match_id].to_dict()
        meta["match_id"] = match_id
        rows = sample_innings(innings_balls.reset_index(drop=True), meta, rng)
        out_rows.extend(rows)

    df = pd.DataFrame(out_rows)
    print(f"\nTotal examples: {len(df):,}")

    # Temporal split
    df["split"] = "train"
    df.loc[df["date"] > TRAIN_END, "split"] = "val"
    df.loc[df["date"] > VAL_END, "split"] = "test"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    print("\nSplit sizes:")
    print(df["split"].value_counts().to_string())
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
