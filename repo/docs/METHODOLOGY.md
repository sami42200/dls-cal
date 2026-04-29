# Methodology Notes

This document provides implementation-level details that didn't fit in the paper but are essential for re-implementing or extending the work.

## Table of contents

1. [DLS reconstruction](#1-dls-reconstruction)
2. [Synthetic interruption sampling](#2-synthetic-interruption-sampling)
3. [Temporal split logic](#3-temporal-split-logic)
4. [Feature engineering](#4-feature-engineering)
5. [DLS-Cal architecture and training](#5-dls-cal-architecture-and-training)
6. [Gender-aware variant](#6-gender-aware-variant)
7. [Win-Flip Rate computation](#7-win-flip-rate-computation)
8. [Bootstrap confidence intervals](#8-bootstrap-confidence-intervals)
9. [Player career-stat features](#9-player-career-stat-features)
10. [Why we don't use real interrupted matches](#10-why-we-dont-use-real-interrupted-matches)

---

## 1. DLS reconstruction

We provide **two** DLS implementations because the ICC's exact resource table is proprietary and may have minor differences from any reconstruction. Both are validated against published worked examples.

### Implementation A — parametric (primary, used in paper Tables 2–3)

Uses Stern-style functional form `Z(u, w) = F[w] · (1 − exp(−B[w] · u / F[w]))` with hand-fitted coefficients. Source: `src/dls_reference.py`, function `dls_predict_remaining_runs_v3`.

```python
_F = np.array([1.000, 0.949, 0.864, 0.768, 0.654,
               0.541, 0.422, 0.296, 0.193, 0.106, 0.000])
_B = np.array([0.0344, 0.0366, 0.0418, 0.0496, 0.0594,
               0.0735, 0.0950, 0.1313, 0.1856, 0.2741, 0.0001])
```

Canonical formulation (D3 in paper §5.1):

```python
def dls_canonical(u, w, crr, fmt, alpha=0.7):
    full = 50 if fmt == 'ODI' else 20
    league_rr = Z0[fmt] / full
    blended_rr = alpha * crr + (1 - alpha) * league_rr
    r_window = resource_pct(full - overs_used, w, fmt) - resource_pct(0, w, fmt)
    return (r_window / 100) * blended_rr * full
```

### Implementation B — published table + bilinear interpolation (robustness check)

Looks up resource percentages from the published DLS reference table directly, with bilinear interpolation in `u` and exact lookup in `w`. Source: `src/dls_reference.py`, function `dls_table_lookup`.

This implementation is what we use in §4.3's "Implementation robustness" paragraph. Same gender finding (gap +7.80 vs +6.13 runs), confirming the result isn't an artifact of the parametric reconstruction.

### α = 0.7 blending coefficient

The blending of current run rate with format baseline is **our choice** and not part of canonical DLS. We picked α = 0.7 on validation data and confirmed via sweep (paper §5.1 fn 4) that:
- Overall RMSE varies by 0.77 runs across α ∈ {0.5, 0.6, 0.7, 0.8}
- ODI gender gap varies by 2.19 runs across the same range

The gap is positive and significant for all tested α; magnitude depends on α. We report this transparently rather than claim invariance.

---

## 2. Synthetic interruption sampling

### Why synthetic?

Real rain-interrupted ODI/T20I matches in our corpus number ~310. Insufficient to train any modern ML method. Standard practice (Bhattacharya, Gill & Swartz 2011) is to *simulate* interruptions on completed matches.

### Sampling procedure

For each first innings of length n_i balls, where n_i ≥ 30 overs (ODI) or 15 overs (T20):

1. Define legal sampling window `[5×6, n_i − 5×6]` — at least 5 overs of context, 5 overs of remainder.
2. Sample 30 ball positions uniformly without replacement.
3. For each sampled ball b, compute features at b and target runs from b to end of innings.

```python
# Pseudocode from src/build_examples.py
for innings in qualifying_innings:
    n = len(innings.balls)
    for b in rng.choice(range(30, n-30), size=30, replace=False):
        features = innings.state_at(b)         # crr, wkts, runs_at_interrupt, etc.
        target = innings.total_runs - innings.cum_runs[b-1]
        yield {**features, 'remaining_runs': target}
```

### Why 30 samples per innings?

We chose 30 so that an ODI innings of ~300 balls yields one example per ~2 overs of the legal window — balancing match-state coverage against per-innings data redundancy. We checked at 20 and 50 samples-per-innings; results are qualitatively unchanged (paper §3.2 footnote).

### Output

Total examples: 233,392 (140,133 train / 24,271 val / 68,988 test).

---

## 3. Temporal split logic

We use **temporal** rather than random splits to prevent leakage from future seasons into training. Modern T20 has a sharply different scoring profile from older T20, and a random split would let models see this distribution shift on both sides.

```python
# Per paper §3.3
train: matches up to 31 December 2022
val:   2023 matches
test:  2024 to March 2026
```

Player-level statistics (career batting average, etc.) used as features are computed **only from the training period**. This prevents leakage where a player's 2024 form would inform a feature for a 2024 example.

### Train/test scoring-rate shift

Modern scoring is rising over time. This means DLS canonical bias differs between training and test split (paper Table 1 vs Table 3) — the directional gender finding is preserved across both, but absolute magnitudes shift. We discuss this honestly in §6.3 of the paper.

---

## 4. Feature engineering

### Base features (10) — XGBoost baseline

Replicates Abbas & Haider (2021):

| # | Feature |
|---|---|
| 1 | runs_at_interrupt |
| 2 | wickets_at_interrupt |
| 3 | current_run_rate |
| 4 | overs_completed_fraction |
| 5 | overs_remaining |
| 6 | last_30_balls_runs |
| 7 | last_30_balls_wickets |
| 8 | is_t20 (binary) |
| 9 | full_overs (50 or 20) |
| 10 | wickets_in_hand |

### XGBoost-Plus features (16)

Adds 6 player-quality features computed from training-period data:

| # | Feature | Computation |
|---|---|---|
| 11 | mean batting avg of last 5 batters | training-period career avg |
| 12 | mean strike rate of last 5 batters | training-period career SR |
| 13 | mean economy of recent bowler | training-period career economy |
| 14 | mean upcoming-batter quality | mean career avg of yet-to-bat lineup |
| 15 | run_rate × overs interaction | feature 3 × feature 5 |
| 16 | wickets × overs interaction | feature 5 × feature 9 |

### DLS-Cal features (18)

Adds 2 more on top of XGBoost-Plus:

| # | Feature |
|---|---|
| 17 | DLS prediction itself (anchor) |
| 18 | empirical bucket-bias prior from training audit |

The bucket-bias prior is the mean DLS bias for the example's (format, overs-bucket, wickets-lost) cell, computed on training data only. This gives DLS-Cal a "head start" — the model sees what bias to expect at this match state and then refines.

---

## 5. DLS-Cal architecture and training

### Architecture

4-layer MLP: 18 → 128 → 128 → 64 → 1. GELU activations, dropout 0.25.

```python
class DLSCal(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, 128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(64, 1),
        )
        # Critical: zero-init final layer
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
```

Total parameters: 27,265.

### Why zero-init the final layer?

So that Δ(x) = 0 at the start of training. This means the initial DLS-Cal prediction *is* the DLS prediction. Training can only learn corrections that reduce loss; it cannot corrupt the DLS baseline. This is a stronger guarantee than a randomly-initialized network would give and lets us claim DLS-Cal is "monotonically additive" with respect to DLS performance.

### Training recipe

| Hyperparameter | Value |
|---|---|
| Loss | Huber (δ=10) |
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 512 |
| LR schedule | CosineAnnealingLR |
| Max epochs | 50 |
| Early stop patience | 8 (on val RMSE) |
| Random seed | 42 |

In practice, training converges in 19–25 epochs.

### Target

We train DLS-Cal to predict the **residual** `r − r̂_DLS`, not the raw remaining runs. This makes the learning problem easier (smaller dynamic range) and matches the additive decomposition `r̂_DLS-Cal = r̂_DLS + Δ(x)`.

---

## 6. Gender-aware variant

Train two separate DLS-Cal models with the same architecture and hyperparameters:

- `model_male` — trained on men's training examples (n=107,400)
- `model_female` — trained on women's training examples (n=32,733)

At inference, route examples by gender. No change to the DLS framework; deployable as a drop-in alongside existing DLS infrastructure.

### Female learning curve check (paper §7.4)

We were concerned the smaller female training set (4× smaller than male) could make the female result fragile. We trained the female calibrator on subsamples:

| Fraction | n examples | Test RMSE |
|---|---|---|
| 25% | 8,188 | 25.12 |
| 50% | 16,371 | 25.19 |
| 75% | 24,545 | 24.95 |
| 100% | 32,733 | 24.92 |

ΔRMSE from 75% → 100% = 0.03 runs. **Plateaued.** The female result is not driven by overfitting to a marginal data regime.

---

## 7. Win-Flip Rate computation

WFR_k(M) = fraction of test examples where |r̂_M − r| > k.

```python
def wfr_at_threshold(predictions, actuals, k):
    return np.mean(np.abs(predictions - actuals) > k)
```

We report at k ∈ {3, 5, 10, 15} runs, stratified by format (ODI / T20) and interruption phase (early < 33% / mid 33-67% / late > 67% of innings).

### Why thresholds at these values?

- k=3: roughly the smallest run delta that has plausibly flipped a real chase
- k=5: closer to a rule-of-thumb for "match-altering"
- k=10, 15: increasingly large errors that almost certainly affect outcome

The threshold encodes the analyst's tolerance. WFR is a proxy for outcome-flipping; validating against real interrupted-match outcomes is left for future work (paper §7.5).

---

## 8. Bootstrap confidence intervals

Paper Table 3 reports 95% CIs on the bias estimate. We compute these analytically in the paper using:

```
SE(bias) = σ_residual / √n
where σ_residual = √(RMSE² − bias²)
CI_95% = bias ± 1.96 × SE
```

We also provide a non-parametric bootstrap implementation in `notebooks/03_bootstrap_cis.ipynb` (1,000 resamples). The two methods agree to within 0.02 runs because the residual distributions are not pathologically skewed.

---

## 9. Player career-stat features

Computed once from training-period data (matches up to 31 December 2022) and kept frozen throughout. Per-player aggregates:

- **Batting avg**: total runs / dismissals (across all roles)
- **Strike rate**: 100 × (runs / balls faced)
- **Bowling economy**: 6 × (runs conceded / balls bowled)

Players in val/test that don't appear in training are assigned the format-mean (no test-period leakage). This is conservative; we expect richer features (e.g., recency-weighted form, format-specific stats) would help — flagged as future work.

---

## 10. Why we don't use real interrupted matches

Cricsheet labels matches with `outcome.method = "DLS"` for those that were actually interrupted and re-targeted. In our corpus this is ~310 matches. For training a 27K-parameter MLP, that's far below the threshold where we'd trust the model to generalize.

We instead train on **synthetic** interruptions sampled from completed matches. The train and test distributions are identical (both synthetic), so test-set performance is a clean measure of how well the calibrator learned the bias structure.

The remaining concern: do the patterns DLS-Cal corrects on synthetic data also help on real interruptions? We argue yes, because the bias being corrected is a property of the DLS *formula* applied to a (format, overs-remaining, wickets-lost) state — that property doesn't care whether the interruption was real or simulated. But this is a methodological assumption. Future work simulating chases under each method against the ~310 real interrupted matches (paper §7.5) would directly validate WFR and DLS-Cal in the operational regime.
