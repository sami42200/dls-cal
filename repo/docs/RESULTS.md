# Full Results Reference

This document contains every numerical result from the paper plus several cuts not included in the main text due to space constraints. Use this as the canonical reference for tables and supplementary numbers.

---

## Paper Table 1 — DLS bias on the training split, by format and gender

| Format | Gender | N | Mean bias | RMSE | Mean \|bias\| |
|---|---|---|---:|---:|---:|
| ODI | male | 60,660 | +1.51 | 41.82 | 32.87 |
| ODI | female | 10,350 | +7.63 | 38.49 | 30.60 |
| T20 | male | 46,740 | +7.07 | 25.51 | 20.50 |
| T20 | female | 22,410 | +7.58 | 23.06 | 18.04 |

### Statistical tests

- **ODI gender gap**: +6.13 runs
  - Welch's ANOVA: F = 195.16, p = 2.66 × 10⁻⁴⁴
  - Mann–Whitney U: U = 287,482,998, p = 8.44 × 10⁻⁴³
- **T20 gender gap**: +0.51 runs
  - Welch's ANOVA: F = 6.96, p = 0.008

---

## Paper Table 2 — Master results table on the test split (N = 69,090)

| Method | Type | RMSE | MAE | Bias | RMSE_ODI | RMSE_T20 | WFR5_ODI | WFR5_T20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DLS (original) | baseline | 37.41 | 30.54 | +17.40 | 43.25 | 36.25 | 92.0% | 90.0% |
| DLS (recalibrated) | baseline | 36.84 | 30.01 | +16.38 | 43.42 | 35.51 | 93.0% | 89.0% |
| DLS (canonical) | baseline | 28.92 | 22.61 | +7.57 | 42.84 | 25.57 | 91.0% | 85.0% |
| Simple LSTM | deep | 24.42 | 18.22 | +1.96 | 38.92 | 20.70 | 88.0% | 80.0% |
| XGBoost | tree | 22.20 | 16.77 | +1.84 | 31.00 | 20.19 | 84.0% | 79.0% |
| XGBoost-Plus | tree | 23.46 | 17.57 | −0.69 | 32.33 | 21.45 | 84.0% | 79.0% |
| CAP-Net v2 | deep | 25.93 | 19.48 | −6.67 | 36.70 | 23.43 | 87.0% | 81.0% |
| **Stacking Ensemble** | ensemble | **21.49** | **16.19** | −0.20 | **29.69** | **19.62** | 85.0% | **78.0%** |
| **DLS-Cal (gender-blind)** | interpretable | 23.72 | 17.72 | −1.62 | 31.87 | 21.91 | **83.0%** | 79.0% |

Bold = best non-baseline value per column. DLS-Cal wins on ODI WFR; Stacking wins overall RMSE.

---

## Paper Table 3 — Test-split performance by gender, with 95% CIs

| Method | Gender | N | RMSE | MAE | Bias [95% CI] |
|---|---|---:|---:|---:|---:|
| DLS canonical | male | 40,530 | 30.28 | 23.64 | +8.55 [+8.27, +8.83] |
| DLS canonical | female | 28,560 | 26.88 | 21.15 | +6.19 [+5.89, +6.49] |
| DLS-Cal (blind) | male | 40,530 | 24.27 | 18.23 | −3.53 [−3.76, −3.30] |
| DLS-Cal (blind) | female | 28,560 | 22.92 | 17.00 | +1.09 [+0.82, +1.36] |
| DLS-Cal (aware) | male | 40,530 | 24.50 | 18.41 | −3.47 [−3.71, −3.23] |
| **DLS-Cal (aware)** | **female** | **28,560** | **22.11** | **16.53** | **+0.65 [+0.39, +0.91]** |

### Headline finding

Women's residual bias under DLS canonical: **+6.19 runs** [+5.89, +6.49]
Women's residual bias under gender-aware DLS-Cal: **+0.65 runs** [+0.39, +0.91]

These intervals do **not** overlap. The 5.54-run absolute reduction is statistically distinguishable from sampling noise.

---

## DLS bias audit — full per-bucket table (paper Figure 1)

### ODI training data

Mean DLS bias (canonical) by overs-remaining bucket × wickets lost. Cells with n < 30 omitted.

| Overs remaining \\ Wickets | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (45, 50] | −39 | −47 | −43 | −55 | — | **−74** | — | — | — | — |
| (40, 45] | −19 | −23 | −29 | −32 | −44 | **−111** | — | — | — | — |
| (35, 40] | −9 | −5 | −9 | −13 | −23 | −51 | **−71** | — | — | — |
| (30, 35] | −2 | −1 | +1 | +4 | −10 | −29 | −46 | **−95** | — | — |
| (25, 30] | −9 | +1 | +8 | +11 | +0 | −16 | **−41** | −55 | −58 | — |
| (20, 25] | −10 | +1 | +11 | +20 | +12 | −1 | −29 | **−49** | −22 | — |
| (15, 20] | −8 | +2 | +11 | +22 | +22 | +12 | −10 | **−39** | −60 | −65 |
| (10, 15] | −22 | +1 | +11 | +21 | +26 | +23 | +7 | −15 | **−33** | −30 |
| (5, 10] | −11 | −7 | +5 | +12 | +19 | +26 | **+24** | +6 | −12 | −19 |

Bold = local extrema. Range: −111 to +26 runs.

### T20 training data

Mean DLS bias by overs-remaining bucket × wickets lost.

| Overs remaining \\ Wickets | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (15, 20] | −12 | −8 | −3 | +0 | +2 | +4 | **−19** | — |
| (10, 15] | −4 | −1 | +5 | +12 | +18 | **+24** | +11 | −14 |
| (5, 10] | −7 | −4 | +4 | +13 | +19 | +24 | **+25** | +15 |

Range: −19 to +25 runs.

---

## Bucket-matched gender comparison (paper §4.3)

We restrict to (overs-bucket, wickets-lost) cells with ≥30 examples in **both** genders. 59 such cells exist on ODI training data.

| Statistic | Value |
|---|---:|
| Naive marginal gender gap | +6.86 runs |
| Bucket-matched gap (uniform across cells) | +8.34 runs |
| Bucket-matched gap (weighted by min cell n) | +9.64 runs |
| Cells where female bias > male bias | 55 of 59 |
| One-sided binomial sign-test p | 8.49 × 10⁻¹³ |

### Interpretation

The bucket-matched gap **exceeds** the marginal gap, meaning the marginal estimate is *conservative*. The gender finding is not an artifact of differential bucket coverage — bucket-matching strengthens it.

---

## α blending sensitivity (paper §5.1 footnote 4)

Test set, DLS canonical with varying blending coefficient.

| α | Overall RMSE | ODI gender gap |
|---:|---:|---:|
| 0.5 | 27.13 | +8.37 |
| 0.6 | 26.98 | +7.64 |
| 0.7 (paper default) | 27.19 | +6.91 |
| 0.8 | 27.75 | +6.18 |

- RMSE varies by 0.77 runs across the range
- Gender gap varies by 2.19 runs across the range
- Gap is positive and significant for every α tested

---

## Stratification by interruption phase (paper §6.5)

WFR₅ by phase (early: <33% innings done, mid: 33–67%, late: >67%).

| Method | Early | Mid | Late |
|---|---:|---:|---:|
| DLS canonical | 87.7% | 85.8% | 86.5% |
| Simple LSTM | 87.1% | 81.8% | 73.4% |
| XGBoost | 85.6% | 80.6% | 73.6% |
| XGBoost-Plus | 86.4% | 80.5% | 74.4% |
| CAP-Net v2 | 86.8% | 82.1% | 76.6% |
| Stacking Ensemble | 85.7% | 79.0% | 72.0% |
| DLS-Cal | 85.9% | 80.2% | 74.1% |

**Late-innings is where target revisions matter most operationally**, and where ML methods give the largest improvement over DLS (>10 percentage points).

---

## Female learning curve (paper §7.4)

Female DLS-Cal trained on subsamples of available female training data.

| Fraction | n examples | Val RMSE | Test RMSE | Test bias |
|---:|---:|---:|---:|---:|
| 25% | 8,188 | 26.90 | 25.12 | −0.54 |
| 50% | 16,371 | 26.52 | 25.19 | −2.57 |
| 75% | 24,545 | 26.82 | 24.95 | −1.18 |
| 100% | 32,733 | 26.69 | 24.92 | −1.71 |

ΔRMSE from 75% → 100%: −0.03 runs. **Plateaued** at the available sample size.

---

## Bias reduction by DLS-Cal (paper §6.2)

| Format | DLS \|bias\| | DLS-Cal \|bias\| | Reduction |
|---|---:|---:|---:|
| ODI | 33.74 | 23.29 | 31.0% |
| T20I | 20.58 | 16.71 | 18.8% |

---

## Implementation-robustness check (paper §4.3)

ODI gender gap measured under two independent DLS reconstructions:

| Implementation | ODI gender gap | T20 gender gap |
|---|---:|---:|
| Primary (parametric Stern resource curve) | +6.13 runs | +0.51 runs |
| Secondary (published table + bilinear interp.) | +7.80 runs | +2.08 runs |

Both implementations yield the same qualitative finding (women's bias > men's on ODI). The implementation-specific magnitude difference (~1.7 runs) is small relative to the gap itself.

---

## Win-Flip Rate at all thresholds

Test set, all methods.

| Method | WFR3 | WFR5 | WFR10 | WFR15 |
|---|---:|---:|---:|---:|
| DLS (canonical) | 91.9% | 86.3% | 72.8% | 60.0% |
| Simple LSTM | 88.6% | 80.9% | 63.1% | 47.2% |
| XGBoost | 87.8% | 79.9% | 61.1% | 44.5% |
| XGBoost-Plus | 88.1% | 80.2% | 61.8% | 46.0% |
| CAP-Net v2 | 88.9% | 81.7% | 65.1% | 50.3% |
| Stacking Ensemble | **87.1%** | **78.6%** | **59.3%** | **42.8%** |
| DLS-Cal | 87.8% | 79.9% | 61.7% | 46.1% |

Stacking Ensemble dominates on overall WFR, but DLS-Cal dominates on **ODI WFR5** (paper Table 2).
