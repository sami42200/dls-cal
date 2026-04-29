# Reproducibility Guide

This document gives the exact command-line invocations needed to reproduce every numerical claim in the paper. Each section is annotated with the paper section/table it corresponds to and the expected output.

All commands assume:
- You have run `pip install -r requirements.txt`
- Random seed is fixed at `42` everywhere
- A T4 GPU is available (CPU works but ~3× slower)

---

## 0. Environment check

```bash
python -c "
import torch, pandas, numpy, sklearn, xgboost, scipy
print(f'torch:    {torch.__version__}  cuda={torch.cuda.is_available()}')
print(f'pandas:   {pandas.__version__}')
print(f'numpy:    {numpy.__version__}')
print(f'sklearn:  {sklearn.__version__}')
print(f'xgboost:  {xgboost.__version__}')
print(f'scipy:    {scipy.__version__}')
"
```

Expected output (versions as tested):
```
torch:    2.0.1+cu118  cuda=True
pandas:   2.0.3
numpy:    1.24.3
sklearn:  1.3.0
xgboost:  1.7.6
scipy:    1.10.1
```

---

## 1. Data → parquet

### 1a. Download Cricsheet

```bash
python src/download_data.py --out data/raw/
# → ~200 MB across two folders: data/raw/odis/ and data/raw/t20s/
```

### 1b. Parse YAML to dataframes

```bash
python src/parse_cricsheet.py \
    --odi-dir data/raw/odis \
    --t20-dir data/raw/t20s \
    --out data/parsed/
# → data/parsed/matches.parquet (8,150 rows)
# → data/parsed/balls.parquet   (2,781,465 rows)
# Runtime: ~8 min
```

**Expected console output** (matches §3.1 of paper):
```
Matches parsed: 8,150
Balls parsed:   2,781,465

Format breakdown:
  T20    5055
  ODI    3095

Gender breakdown:
  male      5708
  female    2442

Date range: 2002-06-27 to 2026-03-05
```

### 1c. Build synthetic interruptions + run DLS

```bash
python src/build_examples.py \
    --balls data/parsed/balls.parquet \
    --matches data/parsed/matches.parquet \
    --out data/dls_audit_dataset.parquet \
    --samples-per-innings 30 \
    --min-context-overs 5 \
    --min-remainder-overs 5
# → data/dls_audit_dataset.parquet (~233K rows)
```

**Expected output**:
```
Qualifying first innings: 7,785
Sampled examples: 233,392
Splits — train: 140,133  val: 24,271  test: 68,988
```

---

## 2. DLS bias audit (paper §4.2)

```bash
python src/audit_bias.py \
    --data data/dls_audit_dataset.parquet \
    --out results/audit/
```

### Reproduces:

| Number | Paper location | Expected value |
|---|---|---|
| Mean DLS bias (training) | §4.2 ¶1 | +4.79 runs |
| Median DLS bias | §4.2 ¶1 | +7.98 runs |
| ODI ANOVA F | §4.2 | 527.16 |
| ODI Kruskal–Wallis H | §4.2 | 9,797.69 |
| T20 ANOVA F | §4.2 | 1,540.14 |
| ODI bias range | §4.2 | −111 to +26 runs |
| T20 bias range | §4.2 | −19 to +25 runs |

### Worst-bucket reproduction

The script also prints the top-5 worst buckets per format:

```
ODI worst buckets (≥30 examples):
  (45, 50] overs, 5 wkts: −74.4 runs (n=586)
  (25, 30] overs, 6 wkts: −40.7 runs (n=138)
  ...
T20 worst buckets:
  ( 5, 10] overs, 6 wkts: +25.1 runs (n=1,822)
  (10, 15] overs, 5 wkts: +23.9 runs (n=621)
  ...
```

These match the bullet list in §4.2 of the paper.

---

## 3. Gender-stratified analysis (paper §4.3)

### 3a. Overall gender bias (Table 1)

```bash
python src/analyze_gender.py \
    --data data/dls_audit_dataset.parquet \
    --train-only \
    --out results/gender/
```

Reproduces Table 1 (training split):

| Format | Gender | N | Mean bias | RMSE | Mean \|bias\| |
|---|---|---|---|---|---|
| ODI | male | 60,660 | +1.51 | 41.82 | 32.87 |
| ODI | female | 10,350 | +7.63 | 38.49 | 30.60 |
| T20 | male | 46,740 | +7.07 | 25.51 | 20.50 |
| T20 | female | 22,410 | +7.58 | 23.06 | 18.04 |

Plus the headline statistical tests:
- ODI Welch ANOVA: F=195.16, p=2.66e-44
- ODI Mann–Whitney U: p=8.44e-43
- T20 Welch ANOVA: F=6.96, p=0.008

### 3b. Bucket-matched gap (paper §4.3)

```bash
python src/analyze_gender.py \
    --data data/dls_audit_dataset.parquet \
    --bucket-matched \
    --min-cell-size 30
```

Expected output:
```
Naive marginal gap:        +6.86 runs
Bucket-matched (uniform):  +8.34 runs
Bucket-matched (min-n):    +9.64 runs
Sign test: 55 of 59 cells, p = 8.49e-13
```

### 3c. α sensitivity (paper §5.1 footnote 4)

```bash
python src/audit_bias.py \
    --data data/dls_audit_dataset.parquet \
    --alpha-sweep 0.5 0.6 0.7 0.8
```

Expected output:
```
α=0.5  RMSE=27.13  ODI gender gap=+8.37
α=0.6  RMSE=26.98  ODI gender gap=+7.64
α=0.7  RMSE=27.19  ODI gender gap=+6.91
α=0.8  RMSE=27.75  ODI gender gap=+6.18
RMSE varies by 0.77 runs across α range
ODI gender gap varies by 2.19 runs across α range
```

---

## 4. Train all methods (paper §6.1, Table 2)

### 4a. DLS-Cal (gender-blind + gender-aware)

```bash
python src/train_dlscal.py \
    --data data/dls_audit_dataset.parquet \
    --mode gender-blind \
    --out models/dlscal_blind.pt

python src/train_dlscal.py \
    --data data/dls_audit_dataset.parquet \
    --mode gender-aware \
    --out models/dlscal_aware/
```

Runtime: ~5 min total on a T4. Validation RMSE convergence reported at every epoch.

### 4b. Baselines

```bash
python src/train_baselines.py \
    --data data/dls_audit_dataset.parquet \
    --out models/ \
    --models lstm xgboost xgboost_plus capnet stacking
```

Runtime: ~60 min on a T4 (CAP-Net is the bottleneck at ~30 min).

---

## 5. Final evaluation (paper §6, Tables 2–3)

```bash
python src/evaluate.py \
    --data data/dls_audit_dataset.parquet \
    --models models/ \
    --out results/final/
```

This produces:
- `results/final/master_table.csv` — paper Table 2
- `results/final/gender_aware_table.csv` — paper Table 3 with bootstrap CIs
- `results/final/wfr_by_format.csv` — paper §6.5 stratification
- `results/final/wfr_by_phase.csv` — paper §6.5 phase stratification

### Expected Table 2 reproduction

| Method | RMSE | MAE | Bias | RMSE_ODI | RMSE_T20 | WFR5_ODI | WFR5_T20 |
|---|---|---|---|---|---|---|---|
| DLS (canonical) | 28.92 | 22.61 | +7.57 | 42.84 | 25.57 | 91.0% | 85.0% |
| Simple LSTM | 24.42 | 18.22 | +1.96 | 38.92 | 20.70 | 88.0% | 80.0% |
| XGBoost | 22.20 | 16.77 | +1.84 | 31.00 | 20.19 | 84.0% | 79.0% |
| XGBoost-Plus | 23.46 | 17.57 | −0.69 | 32.33 | 21.45 | 84.0% | 79.0% |
| CAP-Net v2 | 25.93 | 19.48 | −6.67 | 36.70 | 23.43 | 87.0% | 81.0% |
| Stacking Ensemble | 21.49 | 16.19 | −0.20 | 29.69 | 19.62 | 85.0% | 78.0% |
| DLS-Cal (blind) | 23.72 | 17.72 | −1.62 | 31.87 | 21.91 | 83.0% | 79.0% |

### Expected Table 3 reproduction

| Method | Gender | N | RMSE | MAE | Bias [95% CI] |
|---|---|---|---|---|---|
| DLS canonical | male | 40,530 | 30.28 | 23.64 | +8.55 [+8.27, +8.83] |
| DLS canonical | female | 28,560 | 26.88 | 21.15 | +6.19 [+5.89, +6.49] |
| DLS-Cal blind | male | 40,530 | 24.27 | 18.23 | −3.53 [−3.76, −3.30] |
| DLS-Cal blind | female | 28,560 | 22.92 | 17.00 | +1.09 [+0.82, +1.36] |
| DLS-Cal aware | male | 40,530 | 24.50 | 18.41 | −3.47 [−3.71, −3.23] |
| **DLS-Cal aware** | **female** | **28,560** | **22.11** | **16.53** | **+0.65 [+0.39, +0.91]** |

---

## 6. Female learning curve (paper §7.4)

```bash
python src/train_dlscal.py \
    --data data/dls_audit_dataset.parquet \
    --learning-curve female \
    --fractions 0.25 0.50 0.75 1.00 \
    --out results/learning_curve/
```

Expected output:
```
Female DLS-Cal learning curve:
  25% (n=8,188):  test RMSE = 25.12
  50% (n=16,371): test RMSE = 25.19
  75% (n=24,545): test RMSE = 24.95
 100% (n=32,733): test RMSE = 24.92

ΔRMSE from 75% → 100%: 0.03 runs
Verdict: PLATEAUED
```

---

## 7. Figures

All figures regenerate from `figures/`:

```bash
python figures/make_figure1_bias_heatmap.py     # paper Figure 1
python figures/make_figure2_dls_vs_lstm.py      # exists in repo, supplementary
python figures/make_figure3_correction_map.py   # paper Figure 3
python figures/make_figure4_calibration.py      # paper Figure 4
python figures/make_figure5_gender_bias.py      # paper Figure 2 (gender map)
```

---

## Known sources of small numerical drift

If your output differs by ~1% from the paper, check:

1. **GPU non-determinism in CAP-Net training.** Set `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` for fully reproducible CAP-Net. Other models are already deterministic.

2. **XGBoost version.** Tree splits can differ across XGBoost minor versions. Pin `xgboost==1.7.6` for exact reproduction.

3. **Cricsheet updates.** If you re-download Cricsheet after the paper's snapshot date (5 March 2026), you may have additional matches. Use the snapshot tagged in `data/cricsheet_snapshot.json`.

4. **DLS reconstruction.** Our canonical DLS uses a parametric Stern-style resource curve (paper §5.1 D3). If you swap in the published-table bilinear-interpolation form (`src/dls_reference.py --mode table`), DLS bias magnitudes shift by a constant offset but the gender finding reproduces qualitatively (gap goes from +6.13 to +7.80 runs; see §4.3 implementation-robustness paragraph).
