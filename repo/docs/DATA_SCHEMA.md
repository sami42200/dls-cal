# Data Schema Reference

This document describes the columns in every parquet file the pipeline produces. Use this as the authoritative reference when writing analysis code that consumes pipeline outputs.

---

## `data/parsed/matches.parquet`

One row per match. Produced by `src/parse_cricsheet.py`.

| Column | Type | Description |
|---|---|---|
| `match_id` | string | Cricsheet identifier (e.g. `"1339612"`) |
| `format` | string | `"ODI"` or `"T20"` |
| `date` | datetime64 | Match date |
| `venue` | string | Venue name as written in YAML (not normalized) |
| `team1` | string | First team |
| `team2` | string | Second team |
| `winner` | string | Match winner; can be null for ties / no-results |
| `gender` | string | `"male"` or `"female"` |

Total rows: 8,150.

---

## `data/parsed/balls.parquet`

One row per delivery (across all matches and innings). Produced by `src/parse_cricsheet.py`.

| Column | Type | Description |
|---|---|---|
| `match_id` | string | Foreign key to `matches.parquet` |
| `format` | string | `"ODI"` or `"T20"` (denormalized for speed) |
| `innings` | int | 1 or 2 |
| `batting_team` | string | Team batting this delivery |
| `over` | int | Over number, 0-indexed |
| `ball_in_over` | int | Ball within over, 0-indexed |
| `ball_in_innings` | int | Sequential ball index within innings (1-indexed) |
| `batter` | string | Batter name |
| `bowler` | string | Bowler name |
| `runs_batter` | int | Runs scored off the bat |
| `runs_total` | int | Total runs (batter + extras) |
| `extras` | int | Extras runs |
| `wicket` | int | 0 or 1 (1 if a wicket fell on this ball) |
| `cum_runs` | int | Cumulative runs in the innings up to and including this ball |
| `cum_wickets` | int | Cumulative wickets in the innings up to and including this ball |

Total rows: 2,781,465.

### Notes

- `ball_in_innings` is 1-indexed because cumulative counts are post-ball.
- `cum_runs[ball-1]` gives the score *before* this ball.
- Free hits and no-balls count as one ball each in `ball_in_innings`; this matches Cricsheet's own convention.

---

## `data/dls_audit_dataset.parquet`

One row per synthetic interruption example. Produced by `src/build_examples.py`. **This is the canonical input file for all downstream analysis.**

| Column | Type | Description |
|---|---|---|
| `match_id` | string | Foreign key |
| `format` | string | `"ODI"` or `"T20"` |
| `gender` | string | `"male"` or `"female"` |
| `date` | datetime64 | Match date (used for temporal split) |
| `interrupt_ball` | int | Sampled interruption point (`ball_in_innings`) |
| `overs_done` | float | Overs completed at interruption (e.g. 30.833) |
| `overs_remaining` | float | Overs remaining (full_overs − overs_done) |
| `wickets_lost` | int | Wickets lost at interruption (0–10) |
| `runs_at_interrupt` | int | Cumulative runs at interruption |
| `current_run_rate` | float | runs_at_interrupt / overs_done |
| `actual_remaining_runs` | int | **Target**: runs scored from interruption to end of innings |
| `dls_pred` | float | DLS canonical prediction of remaining runs |
| `dls_bias` | float | `dls_pred − actual_remaining_runs` (signed error) |
| `split` | string | `"train"`, `"val"`, or `"test"` |

Total rows: 233,392.

### Split sizes

| Split | Total | ODI female | ODI male | T20 female | T20 male |
|---|---:|---:|---:|---:|---:|
| train | 140,133 | 10,350 | 60,660 | 22,383 | 46,740 |
| val | 24,271 | 1,380 | 5,610 | 7,231 | 10,050 |
| test | 68,988 | 4,890 | 5,790 | 23,568 | 34,740 |

### Loading example

```python
import pandas as pd

df = pd.read_parquet('data/dls_audit_dataset.parquet')

# Separate splits
train = df[df['split'] == 'train']
test  = df[df['split'] == 'test']

# Filter to ODI women
fem_odi_train = train[(train['format']=='ODI') & (train['gender']=='female')]
print(f'Female ODI train: {len(fem_odi_train):,} examples')
```

---

## `paper_assets/all_predictions.csv` (downloadable from Releases)

Per-test-example predictions from every method. Produced by `src/evaluate.py`.

| Column | Description |
|---|---|
| `match_id`, `format`, `gender`, `interrupt_ball` | Identifying keys |
| `cum_runs_at`, `wickets_lost`, `overs_remaining` | State features |
| `true_runs` | Actual remaining runs (target) |
| `dls_pred_canonical` | DLS canonical prediction |
| `dls_pred_recalibrated` | DLS with recalibrated Z₀ |
| `lstm_pred` | Simple LSTM prediction |
| `xgb_pred` | XGBoost prediction |
| `xgb_plus_pred` | XGBoost-Plus prediction |
| `capnet_v2_pred` | CAP-Net v2 prediction |
| `stacking_pred` | Stacking ensemble prediction |
| `dlscal_v2_pred` | DLS-Cal (gender-blind) prediction |
| `dlscal_gender_aware_pred` | DLS-Cal (gender-aware) prediction |
| `dlscal_correction` | The Δ value (= `dlscal_v2_pred − dls_pred_canonical`) |

Use this file to run downstream analyses (CIs, bucket cuts, custom error metrics) without retraining anything.

---

## Trained model files

All under `paper_assets/`:

| File | Format | Description |
|---|---|---|
| `lstm_best.pt` | PyTorch state_dict | Simple LSTM |
| `xgb_model.json` | XGBoost JSON | XGBoost-Plus model |
| `capnet_v2_best.pt` | PyTorch state_dict | CAP-Net v2 |
| `dlscal_v2_best.pt` | PyTorch state_dict | DLS-Cal gender-blind |
| `dlscal_male.pt` | PyTorch state_dict | Gender-aware male model |
| `dlscal_female.pt` | PyTorch state_dict | Gender-aware female model |
| `dlscal_male_norm.npy` | NumPy | Feature normalization for male model |
| `dlscal_female_norm.npy` | NumPy | Feature normalization for female model |

To load DLS-Cal:

```python
import torch
from src.train_dlscal import DLSCal

model = DLSCal()  # 18 → 128 → 128 → 64 → 1 MLP
model.load_state_dict(torch.load('paper_assets/dlscal_v2_best.pt'))
model.eval()
```
