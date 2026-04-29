"""
Compute test-set metrics for all methods, with bootstrap CIs.

Reproduces:
  - paper Table 2 (master results, all methods)
  - paper Table 3 (gender-stratified, with 95% CIs)
  - paper §6.5 stratifications (WFR by phase)

Usage:
    python src/evaluate.py --data data/dls_audit_dataset.parquet \
        --models models/ --out results/final/
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_dlscal import DLSCal, build_features, compute_bucket_bias_lookup


def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    err = pred - true
    return {
        "n": len(pred),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(err.mean()),
        "wfr3": float(np.mean(np.abs(err) > 3)),
        "wfr5": float(np.mean(np.abs(err) > 5)),
        "wfr10": float(np.mean(np.abs(err) > 10)),
        "wfr15": float(np.mean(np.abs(err) > 15)),
    }


def bootstrap_bias_ci(pred: np.ndarray, true: np.ndarray,
                      n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Return (ci_low, ci_high) for the mean bias at 95%."""
    rng = np.random.default_rng(seed)
    err = pred - true
    n = len(err)
    boot_means = np.array([
        err[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)
    ])
    return float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))


def load_dlscal(path: Path, in_dim: int = 18, device: str = "cpu") -> tuple:
    """Load a DLS-Cal checkpoint."""
    ckpt = torch.load(path, map_location=device)
    model = DLSCal(in_dim=in_dim).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["mean"], ckpt["std"]


def predict_dlscal(model, mean, std, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    Xn = (X - mean) / std
    with torch.no_grad():
        return model(torch.from_numpy(Xn).float().to(device)).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("models/"))
    p.add_argument("--out", type=Path, default=Path("results/final/"))
    p.add_argument("--gender-aware", action="store_true",
                   help="Only run gender-aware DLS-Cal evaluation")
    p.add_argument("--predictions", type=Path, default=None,
                   help="Optional: path to all_predictions.csv for downstream use")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_parquet(args.data)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"].reset_index(drop=True)
    bucket_lookup = compute_bucket_bias_lookup(train)

    # If predictions file provided, just analyze that
    if args.predictions is not None and args.predictions.exists():
        print(f"Loading saved predictions from {args.predictions}")
        preds = pd.read_csv(args.predictions)
        # Merge with test on key columns
        test = test.merge(preds, on=["match_id", "interrupt_ball"], how="left")

    # Get DLS predictions on test
    print(f"\nTest set: {len(test):,} examples")
    print(f"  ODI: {(test['format']=='ODI').sum():,}")
    print(f"  T20: {(test['format']=='T20').sum():,}")
    print(f"  Male: {(test['gender']=='male').sum():,}")
    print(f"  Female: {(test['gender']=='female').sum():,}")

    # ==========================================================================
    # Compute predictions for whichever models we have
    # ==========================================================================
    test_preds = {"DLS canonical": test["dls_pred"].values}

    # DLS-Cal gender-blind
    blind_path = args.models / "dlscal_v2_best.pt"
    if not blind_path.exists():
        blind_path = args.models / "dlscal_blind.pt"
    if blind_path.exists():
        print(f"\nLoading gender-blind DLS-Cal from {blind_path}")
        m, mean, std = load_dlscal(blind_path, device=device)
        X_te = build_features(test, bucket_lookup)
        delta = predict_dlscal(m, mean, std, X_te, device=device)
        test_preds["DLS-Cal (blind)"] = test["dls_pred"].values + delta

    # DLS-Cal gender-aware
    male_path = args.models / "dlscal_male.pt"
    fem_path = args.models / "dlscal_female.pt"
    if male_path.exists() and fem_path.exists():
        print(f"Loading gender-aware DLS-Cal models")
        m_male, mu_m, sd_m = load_dlscal(male_path, device=device)
        m_fem, mu_f, sd_f = load_dlscal(fem_path, device=device)
        X_te = build_features(test, bucket_lookup)
        delta = np.zeros(len(test))
        male_mask = (test["gender"] == "male").values
        delta[male_mask] = predict_dlscal(m_male, mu_m, sd_m, X_te[male_mask], device=device)
        delta[~male_mask] = predict_dlscal(m_fem, mu_f, sd_f, X_te[~male_mask], device=device)
        test_preds["DLS-Cal (aware)"] = test["dls_pred"].values + delta

    # XGBoost
    import xgboost as xgb
    from train_baselines import build_xgb_features
    for name, fn in [("xgb_model.json", False), ("xgb_plus_model.json", True)]:
        path = args.models / name
        if path.exists():
            m = xgb.XGBRegressor()
            m.load_model(path)
            X = build_xgb_features(test, plus=fn)
            label = "XGBoost-Plus" if fn else "XGBoost"
            test_preds[label] = m.predict(X)

    # ==========================================================================
    # Reports
    # ==========================================================================
    actuals = test["actual_remaining_runs"].values

    print("\n" + "=" * 70)
    print("MASTER RESULTS TABLE (paper Table 2)")
    print("=" * 70)
    rows = []
    for name, pred in test_preds.items():
        m = metrics(pred, actuals)
        m["method"] = name
        # Per-format
        for fmt in ["ODI", "T20"]:
            mask = (test["format"] == fmt).values
            if mask.sum() > 0:
                m_fmt = metrics(pred[mask], actuals[mask])
                m[f"rmse_{fmt}"] = m_fmt["rmse"]
                m[f"wfr5_{fmt}"] = m_fmt["wfr5"]
        rows.append(m)
    master = pd.DataFrame(rows)[
        ["method", "rmse", "mae", "bias", "rmse_ODI", "rmse_T20", "wfr5_ODI", "wfr5_T20"]
    ]
    print(master.to_string(index=False))
    master.to_csv(args.out / "master_table.csv", index=False)

    # Gender-stratified
    print("\n" + "=" * 70)
    print("GENDER-STRATIFIED TABLE (paper Table 3) with 95% bootstrap CIs")
    print("=" * 70)
    rows = []
    for method in ["DLS canonical", "DLS-Cal (blind)", "DLS-Cal (aware)"]:
        if method not in test_preds:
            continue
        pred = test_preds[method]
        for gender in ["male", "female"]:
            mask = (test["gender"] == gender).values
            if mask.sum() == 0:
                continue
            m = metrics(pred[mask], actuals[mask])
            ci_lo, ci_hi = bootstrap_bias_ci(pred[mask], actuals[mask])
            rows.append({
                "method": method, "gender": gender, "n": m["n"],
                "rmse": m["rmse"], "mae": m["mae"],
                "bias": m["bias"], "ci_low": ci_lo, "ci_high": ci_hi,
            })
    gender_table = pd.DataFrame(rows)
    print(gender_table.to_string(index=False))
    gender_table.to_csv(args.out / "gender_aware_table.csv", index=False)


if __name__ == "__main__":
    main()
