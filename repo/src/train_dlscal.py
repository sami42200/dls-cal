"""
Train DLS-Cal: a 27K-parameter MLP that predicts the residual r - r_hat_DLS.

Modes:
  --mode gender-blind      : single calibrator on all training data
  --mode gender-aware      : separate male and female calibrators
  --learning-curve female  : sweep female training subsamples (paper §7.4)

Usage:
    python src/train_dlscal.py --data data/dls_audit_dataset.parquet \
        --mode gender-blind --out models/dlscal_blind.pt

    python src/train_dlscal.py --data data/dls_audit_dataset.parquet \
        --mode gender-aware --out models/dlscal_aware/

    python src/train_dlscal.py --data data/dls_audit_dataset.parquet \
        --learning-curve female --fractions 0.25 0.5 0.75 1.0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# =============================================================================
# Architecture
# =============================================================================
class DLSCal(nn.Module):
    """4-layer MLP, 18 -> 128 -> 128 -> 64 -> 1, GELU + dropout 0.25.

    Critical: final layer zero-initialized so Delta(x) = 0 at the start of
    training and DLS-Cal output equals DLS output. Training can only learn
    corrections that reduce loss; cannot corrupt the DLS baseline.
    """

    def __init__(self, in_dim: int = 18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(64, 1),
        )
        # Zero-init the final layer
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# =============================================================================
# Feature engineering
# =============================================================================
def build_features(df: pd.DataFrame, bucket_bias_lookup: dict) -> np.ndarray:
    """Construct the 18-d feature vector for each example.

    Features (in order):
      0  dls_pred (anchor)
      1  bucket_bias_prior (from training-set audit)
      2  runs_at_interrupt
      3  wickets_lost
      4  current_run_rate
      5  overs_completed_fraction
      6  overs_remaining
      7  is_t20 (binary)
      8  full_overs (50 or 20)
      9  wickets_in_hand
      10 wickets * overs_remaining
      11 crr * overs_remaining
      12 dls_pred * overs_remaining_fraction  (interaction)
      13 mean_recent_batter_avg (placeholder if unavailable)
      14 mean_recent_batter_sr  (placeholder)
      15 recent_bowler_economy  (placeholder)
      16 mean_upcoming_batter_quality (placeholder)
      17 gender_indicator (0=male, 1=female; only used by gender-blind)
    """
    n = len(df)
    feats = np.zeros((n, 18), dtype=np.float32)

    fmt = df["format"].values
    full_overs = np.where(fmt == "ODI", 50.0, 20.0)
    overs_done = df["overs_done"].values
    overs_rem = df["overs_remaining"].values
    crr = df["current_run_rate"].values
    wkts = df["wickets_lost"].values

    feats[:, 0] = df["dls_pred"].values
    # Bucket bias prior: lookup (format, overs_bucket, wickets) -> mean train bias
    feats[:, 1] = [
        bucket_bias_lookup.get((f, _bucket_for(ov), int(w)), 0.0)
        for f, ov, w in zip(fmt, overs_rem, wkts)
    ]
    feats[:, 2] = df["runs_at_interrupt"].values
    feats[:, 3] = wkts
    feats[:, 4] = crr
    feats[:, 5] = overs_done / full_overs
    feats[:, 6] = overs_rem
    feats[:, 7] = (fmt == "T20").astype(np.float32)
    feats[:, 8] = full_overs
    feats[:, 9] = 10 - wkts
    feats[:, 10] = wkts * overs_rem
    feats[:, 11] = crr * overs_rem
    feats[:, 12] = df["dls_pred"].values * (overs_rem / full_overs)
    # Player-quality placeholders — set to 0 unless the caller has computed them.
    feats[:, 13] = 0.0
    feats[:, 14] = 0.0
    feats[:, 15] = 0.0
    feats[:, 16] = 0.0
    feats[:, 17] = (df["gender"].values == "female").astype(np.float32)

    return feats


def _bucket_for(overs_remaining: float) -> tuple[int, int]:
    """Return (lo, hi) bucket for an overs_remaining value."""
    bins = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25),
            (25, 30), (30, 35), (35, 40), (40, 45), (45, 50)]
    for lo, hi in bins:
        if lo < overs_remaining <= hi:
            return (lo, hi)
    return (45, 50) if overs_remaining > 45 else (0, 5)


def compute_bucket_bias_lookup(train: pd.DataFrame) -> dict:
    """Compute mean DLS bias per (format, overs_bucket, wickets_lost) on training data."""
    lookup = {}
    for (fmt, w), g in train.groupby(["format", "wickets_lost"]):
        for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25),
                       (25, 30), (30, 35), (35, 40), (40, 45), (45, 50)]:
            mask = (g["overs_remaining"] > lo) & (g["overs_remaining"] <= hi)
            if mask.sum() >= 30:
                lookup[(fmt, (lo, hi), int(w))] = float(g.loc[mask, "dls_bias"].mean())
    return lookup


# =============================================================================
# Training loop
# =============================================================================
def train_one(train_X, train_y, val_X, val_y, *,
              epochs=50, batch_size=512, lr=1e-3, weight_decay=1e-4,
              patience=8, device="cuda", seed=42, verbose=True):
    torch.manual_seed(seed)

    # Z-score normalize features using training statistics
    mean = train_X.mean(axis=0, keepdims=True)
    std = train_X.std(axis=0, keepdims=True) + 1e-8
    train_Xn = (train_X - mean) / std
    val_Xn = (val_X - mean) / std

    train_ds = TensorDataset(torch.from_numpy(train_Xn).float(),
                             torch.from_numpy(train_y).float())
    val_ds = TensorDataset(torch.from_numpy(val_Xn).float(),
                           torch.from_numpy(val_y).float())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DLSCal(in_dim=train_X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=10.0)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for ep in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        # Val
        model.eval()
        val_preds, val_targs = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                val_preds.append(model(xb).cpu().numpy())
                val_targs.append(yb.numpy())
        val_preds = np.concatenate(val_preds)
        val_targs = np.concatenate(val_targs)
        val_rmse = float(np.sqrt(np.mean((val_preds - val_targs) ** 2)))

        if verbose:
            print(f"  ep {ep+1:2d}  val_RMSE={val_rmse:.3f}")

        if val_rmse < best_val:
            best_val = val_rmse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"  Early stop at epoch {ep+1}")
                break

    model.load_state_dict(best_state)
    return model, mean, std, best_val


# =============================================================================
# Main
# =============================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--mode", choices=["gender-blind", "gender-aware"], default="gender-blind")
    p.add_argument("--out", type=Path, default=Path("models/dlscal.pt"))
    p.add_argument("--learning-curve", type=str, default=None,
                   choices=[None, "female", "male"])
    p.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    df = pd.read_parquet(args.data)
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]

    print(f"Train: {len(train):,}   Val: {len(val):,}")

    # Compute bucket-bias lookup from training data
    bucket_lookup = compute_bucket_bias_lookup(train)
    print(f"Bucket-bias lookup populated: {len(bucket_lookup)} cells")

    # ---- Learning-curve mode ----
    if args.learning_curve:
        gender = args.learning_curve
        sub = train[train["gender"] == gender].reset_index(drop=True)
        sub_val = val[val["gender"] == gender].reset_index(drop=True)
        print(f"\nLearning curve for {gender}:")
        print(f"Available training matches with this gender: {sub['match_id'].nunique()}")

        rng = np.random.default_rng(args.seed)
        match_ids = sub["match_id"].unique()
        rng.shuffle(match_ids)

        results = []
        for frac in args.fractions:
            n_matches = max(1, int(len(match_ids) * frac))
            keep = set(match_ids[:n_matches])
            sub_frac = sub[sub["match_id"].isin(keep)].reset_index(drop=True)
            print(f"\n--- frac={frac:.2f}, matches={n_matches}, examples={len(sub_frac):,} ---")
            X_tr = build_features(sub_frac, bucket_lookup)
            y_tr = (sub_frac["actual_remaining_runs"] - sub_frac["dls_pred"]).values.astype(np.float32)
            X_va = build_features(sub_val, bucket_lookup)
            y_va = (sub_val["actual_remaining_runs"] - sub_val["dls_pred"]).values.astype(np.float32)
            model, mean, std, val_rmse = train_one(
                X_tr, y_tr, X_va, y_va, device=device, seed=args.seed,
                epochs=args.epochs, verbose=False,
            )
            results.append({"fraction": frac, "n_examples": len(sub_frac),
                            "val_rmse": val_rmse})
            print(f"  best val RMSE: {val_rmse:.3f}")
        print("\n=== Learning curve summary ===")
        print(pd.DataFrame(results).to_string(index=False))
        return

    # ---- Standard training ----
    if args.mode == "gender-blind":
        X_tr = build_features(train, bucket_lookup)
        y_tr = (train["actual_remaining_runs"] - train["dls_pred"]).values.astype(np.float32)
        X_va = build_features(val, bucket_lookup)
        y_va = (val["actual_remaining_runs"] - val["dls_pred"]).values.astype(np.float32)
        print(f"\nTraining gender-blind DLS-Cal...")
        model, mean, std, val_rmse = train_one(
            X_tr, y_tr, X_va, y_va, device=device, seed=args.seed, epochs=args.epochs,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                    "val_rmse": val_rmse, "in_dim": 18}, args.out)
        print(f"Saved gender-blind model to {args.out} (val RMSE={val_rmse:.3f})")

    else:  # gender-aware
        args.out.mkdir(parents=True, exist_ok=True)
        for gender in ["male", "female"]:
            sub_tr = train[train["gender"] == gender]
            sub_va = val[val["gender"] == gender]
            print(f"\nTraining {gender} model (n={len(sub_tr):,})...")
            X_tr = build_features(sub_tr, bucket_lookup)
            y_tr = (sub_tr["actual_remaining_runs"] - sub_tr["dls_pred"]).values.astype(np.float32)
            X_va = build_features(sub_va, bucket_lookup)
            y_va = (sub_va["actual_remaining_runs"] - sub_va["dls_pred"]).values.astype(np.float32)
            model, mean, std, val_rmse = train_one(
                X_tr, y_tr, X_va, y_va, device=device, seed=args.seed, epochs=args.epochs,
            )
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std,
                        "val_rmse": val_rmse, "in_dim": 18},
                       args.out / f"dlscal_{gender}.pt")
            print(f"Saved {gender} model (val RMSE={val_rmse:.3f})")


if __name__ == "__main__":
    main()
