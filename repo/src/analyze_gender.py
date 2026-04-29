"""
Gender-stratified analysis of DLS bias.

Reproduces:
  - paper Table 1 (training-split bias by format x gender)
  - paper §4.3 bucket-matched gender comparison
  - paper §4.3 statistical tests (Welch ANOVA, Mann-Whitney U)

Usage:
    python src/analyze_gender.py --data data/dls_audit_dataset.parquet --train-only
    python src/analyze_gender.py --data data/dls_audit_dataset.parquet --bucket-matched
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from audit_bias import bucketize


def overall_table(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce paper Table 1."""
    rows = []
    for fmt in ["ODI", "T20"]:
        for gender in ["male", "female"]:
            sub = df[(df["format"] == fmt) & (df["gender"] == gender)]
            if len(sub) == 0:
                continue
            rows.append({
                "format": fmt, "gender": gender, "n": len(sub),
                "mean_bias": sub["dls_bias"].mean(),
                "rmse": np.sqrt((sub["dls_bias"] ** 2).mean()),
                "mean_abs_bias": sub["dls_bias"].abs().mean(),
            })
    return pd.DataFrame(rows)


def gender_tests(df: pd.DataFrame, fmt: str) -> dict:
    """Welch's ANOVA + Mann-Whitney U for the gender-bias comparison."""
    sub = df[df["format"] == fmt]
    male_b = sub[sub["gender"] == "male"]["dls_bias"]
    fem_b = sub[sub["gender"] == "female"]["dls_bias"]
    if len(male_b) == 0 or len(fem_b) == 0:
        return {}
    # Welch's t-test (equivalent to Welch ANOVA for two groups)
    t, t_p = stats.ttest_ind(male_b, fem_b, equal_var=False)
    f_stat = t ** 2  # F = t^2 for one-way Welch with two groups
    u, u_p = stats.mannwhitneyu(male_b, fem_b, alternative="two-sided")
    return {
        "format": fmt,
        "male_mean_bias": male_b.mean(),
        "female_mean_bias": fem_b.mean(),
        "gap_female_minus_male": fem_b.mean() - male_b.mean(),
        "welch_F": f_stat,
        "welch_p": t_p,
        "mann_whitney_U": u,
        "mann_whitney_p": u_p,
    }


def bucket_matched_gap(df: pd.DataFrame, fmt: str = "ODI",
                       min_cell_size: int = 30) -> dict:
    """Restrict to cells with >= min_cell_size in BOTH genders, compute within-cell gap."""
    sub = df[df["format"] == fmt]
    cells = []
    for (bucket, wkts), g in sub.groupby(["overs_bucket", "wickets_lost"], observed=True):
        male = g[g["gender"] == "male"]["dls_bias"]
        fem = g[g["gender"] == "female"]["dls_bias"]
        if len(male) >= min_cell_size and len(fem) >= min_cell_size:
            cells.append({
                "bucket": str(bucket), "wickets": int(wkts),
                "n_male": len(male), "n_female": len(fem),
                "male_bias": male.mean(), "female_bias": fem.mean(),
                "gap": fem.mean() - male.mean(),
            })
    cells_df = pd.DataFrame(cells)
    if len(cells_df) == 0:
        return {"n_cells": 0}

    # Naive marginal gap on the full data
    male_all = sub[sub["gender"] == "male"]["dls_bias"]
    fem_all = sub[sub["gender"] == "female"]["dls_bias"]
    naive_gap = fem_all.mean() - male_all.mean()

    # Bucket-matched estimates
    unweighted = cells_df["gap"].mean()
    min_n = np.minimum(cells_df["n_male"], cells_df["n_female"])
    weighted = (cells_df["gap"] * min_n).sum() / min_n.sum()

    # Sign test on cell-level gaps
    n_pos = int((cells_df["gap"] > 0).sum())
    n_total = len(cells_df)
    sign_p = stats.binomtest(n_pos, n_total, p=0.5, alternative="greater").pvalue

    return {
        "n_cells": n_total,
        "naive_marginal_gap": naive_gap,
        "bucket_matched_unweighted": unweighted,
        "bucket_matched_weighted": weighted,
        "sign_test_n_positive": n_pos,
        "sign_test_p": sign_p,
        "cells": cells_df,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/gender"))
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--bucket-matched", action="store_true")
    p.add_argument("--min-cell-size", type=int, default=30)
    args = p.parse_args()

    df = pd.read_parquet(args.data)
    df = bucketize(df)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.train_only:
        df = df[df["split"] == "train"]
        print(f"Restricted to training split: N={len(df):,}\n")

    print("=== Overall bias table ===")
    tbl = overall_table(df)
    print(tbl.to_string(index=False))
    tbl.to_csv(args.out / "overall_table.csv", index=False)

    print("\n=== Gender tests ===")
    for fmt in ["ODI", "T20"]:
        t = gender_tests(df, fmt)
        if not t:
            continue
        print(f"\n{fmt}:")
        print(f"  Male mean bias:   {t['male_mean_bias']:+.2f}")
        print(f"  Female mean bias: {t['female_mean_bias']:+.2f}")
        print(f"  Gap (F-M):        {t['gap_female_minus_male']:+.2f}")
        print(f"  Welch F={t['welch_F']:.2f}, p={t['welch_p']:.2e}")
        print(f"  Mann-Whitney U={t['mann_whitney_U']:.2e}, p={t['mann_whitney_p']:.2e}")

    if args.bucket_matched:
        print(f"\n=== Bucket-matched (ODI, min cell size {args.min_cell_size}) ===")
        bm = bucket_matched_gap(df, fmt="ODI", min_cell_size=args.min_cell_size)
        if bm["n_cells"] == 0:
            print("No qualifying cells.")
            return
        print(f"Qualifying cells: {bm['n_cells']}")
        print(f"Naive marginal gap:        {bm['naive_marginal_gap']:+.2f} runs")
        print(f"Bucket-matched (uniform):  {bm['bucket_matched_unweighted']:+.2f} runs")
        print(f"Bucket-matched (min-n):    {bm['bucket_matched_weighted']:+.2f} runs")
        print(f"Sign test: {bm['sign_test_n_positive']} of {bm['n_cells']} cells, "
              f"p = {bm['sign_test_p']:.2e}")
        bm["cells"].to_csv(args.out / "bucket_matched_cells.csv", index=False)


if __name__ == "__main__":
    main()
