"""
DLS bias audit on synthetic interruption examples.

Reproduces paper §4.2 (bucket-bias structure) and §5.1 footnote 4 (alpha sweep).

Usage:
    python src/audit_bias.py --data data/dls_audit_dataset.parquet
    python src/audit_bias.py --data data/dls_audit_dataset.parquet --alpha-sweep 0.5 0.6 0.7 0.8
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dls_reference import dls_canonical


OVERS_BUCKETS = [
    (0, 5), (5, 10), (10, 15), (15, 20), (20, 25),
    (25, 30), (30, 35), (35, 40), (40, 45), (45, 50),
]


def bucketize(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'overs_bucket' column."""
    df = df.copy()
    df["overs_bucket"] = pd.cut(
        df["overs_remaining"],
        bins=[b[0] for b in OVERS_BUCKETS] + [50],
        right=True, include_lowest=True,
    )
    return df


def per_bucket_summary(df: pd.DataFrame, fmt: str, min_n: int = 30) -> pd.DataFrame:
    """Mean DLS bias per (overs_bucket, wickets_lost), filtered to cells with >= min_n."""
    sub = df[df["format"] == fmt]
    grp = sub.groupby(["overs_bucket", "wickets_lost"], observed=True)["dls_bias"]
    summary = grp.agg(n="size", mean="mean", median="median").reset_index()
    summary = summary[summary["n"] >= min_n].sort_values(["overs_bucket", "wickets_lost"])
    return summary


def test_uniformity(df: pd.DataFrame, fmt: str, min_n: int = 30):
    """ANOVA + Kruskal-Wallis across all per-bucket distributions."""
    sub = df[df["format"] == fmt]
    grouped = sub.groupby(["overs_bucket", "wickets_lost"], observed=True)["dls_bias"]
    groups = [g.values for _, g in grouped if len(g) >= min_n]
    if len(groups) < 2:
        return None
    f_stat, f_p = stats.f_oneway(*groups)
    h_stat, h_p = stats.kruskal(*groups)
    return {
        "n_buckets": len(groups),
        "anova_F": f_stat, "anova_p": f_p,
        "kruskal_H": h_stat, "kruskal_p": h_p,
    }


def alpha_sweep(df: pd.DataFrame, alphas: list[float]) -> pd.DataFrame:
    """Recompute DLS bias under different alpha values and report RMSE + ODI gender gap."""
    results = []
    test = df[df["split"] == "test"].copy()
    for a in alphas:
        preds = []
        for _, row in test.iterrows():
            preds.append(dls_canonical(
                row["overs_done"], row["wickets_lost"],
                row["current_run_rate"], row["format"], alpha=a,
            ))
        test_a = test.copy()
        test_a["pred"] = preds
        test_a["bias"] = test_a["pred"] - test_a["actual_remaining_runs"]
        rmse = np.sqrt(np.mean(test_a["bias"] ** 2))
        odi = test_a[test_a["format"] == "ODI"]
        male_b = odi[odi["gender"] == "male"]["bias"].mean()
        fem_b = odi[odi["gender"] == "female"]["bias"].mean()
        gap = fem_b - male_b
        results.append({"alpha": a, "rmse": rmse, "male_bias": male_b,
                        "female_bias": fem_b, "gender_gap": gap})
    return pd.DataFrame(results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/audit"))
    p.add_argument("--format", type=str, default=None,
                   help="restrict to ODI or T20 (default: both)")
    p.add_argument("--alpha-sweep", type=float, nargs="+", default=None)
    args = p.parse_args()

    df = pd.read_parquet(args.data)
    df = bucketize(df)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.alpha_sweep is not None:
        print(f"Alpha sweep across {args.alpha_sweep}")
        sweep = alpha_sweep(df, args.alpha_sweep)
        print(sweep.to_string(index=False))
        rmse_range = sweep["rmse"].max() - sweep["rmse"].min()
        gap_range = sweep["gender_gap"].max() - sweep["gender_gap"].min()
        print(f"\nRMSE varies by {rmse_range:.2f} runs across alpha range")
        print(f"ODI gender gap varies by {gap_range:.2f} runs across alpha range")
        sweep.to_csv(args.out / "alpha_sweep.csv", index=False)
        return

    train = df[df["split"] == "train"]
    print(f"Training-split N: {len(train):,}")
    print(f"Mean DLS bias:    {train['dls_bias'].mean():+.2f} runs")
    print(f"Median DLS bias:  {train['dls_bias'].median():+.2f} runs")

    formats = [args.format] if args.format else ["ODI", "T20"]
    for fmt in formats:
        sub = train[train["format"] == fmt]
        print(f"\n=== {fmt} (n={len(sub):,}) ===")
        bs = per_bucket_summary(sub, fmt)
        bs.to_csv(args.out / f"bucket_bias_{fmt}.csv", index=False)
        print(f"Bucket-bias range: {bs['mean'].min():+.1f} to {bs['mean'].max():+.1f} runs")
        print(f"\nWorst (most negative) buckets:")
        print(bs.nsmallest(5, "mean").to_string(index=False))
        print(f"\nWorst (most positive) buckets:")
        print(bs.nlargest(5, "mean").to_string(index=False))

        tests = test_uniformity(sub, fmt)
        if tests:
            print(f"\nUniformity tests ({tests['n_buckets']} buckets):")
            print(f"  ANOVA F={tests['anova_F']:.2f}, p={tests['anova_p']:.2e}")
            print(f"  Kruskal H={tests['kruskal_H']:.2f}, p={tests['kruskal_p']:.2e}")


if __name__ == "__main__":
    main()
