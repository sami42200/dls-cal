# DLS-Cal: A Fairness Audit of the Duckworth–Lewis–Stern Method

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-PDF-red.svg)](paper/dls_cal_paper.pdf)

> **TL;DR** — We audit the Duckworth–Lewis–Stern (DLS) method on 8,150 international cricket matches and document a previously unquantified gender-differential bias of +6.13 runs against women's ODI teams. We propose **DLS-Cal**, a 27K-parameter interpretable calibration layer that reduces this bias by 90% (+6.19 → +0.65 runs) without changing the underlying DLS framework.

📄 **Paper**: [`paper/dls_cal_paper.pdf`](paper/dls_cal_paper.pdf)
📊 **Data**: 8,150 matches (3,095 ODIs, 5,055 T20Is) from [Cricsheet](https://cricsheet.org)
💾 **Trained models + predictions**: see [Releases](../../releases) (~15 MB zip)

---

## Headline findings

| Finding | Number |
|---|---|
| Per-bucket DLS bias range across (overs, wickets) | **−111 to +26 runs** (137-run span) |
| ODI gender gap (training split) | **+6.13 runs**, p < 10⁻⁴³ |
| Bucket-matched gender gap | **+8.34 runs** (unweighted), 55 of 59 cells (sign test p < 10⁻¹²) |
| Women's ODI residual bias after gender-aware DLS-Cal | **+0.65 runs** [95% CI: +0.39, +0.91] |
| DLS-Cal absolute bias reduction | 31% (ODI), 19% (T20I) |

---

## Repository structure

```
.
├── README.md                       ← you are here
├── paper/
│   ├── main.tex                    ← LaTeX source
│   ├── dls_cal_paper.pdf           ← compiled paper
│   └── figures/                    ← all figures used in paper
├── src/
│   ├── parse_cricsheet.py          ← parse YAML files → matches/balls dataframes
│   ├── build_examples.py           ← sample synthetic interruptions, compute DLS
│   ├── dls_reference.py            ← published-table DLS implementation
│   ├── train_dlscal.py             ← train DLS-Cal (gender-blind + gender-aware)
│   ├── train_baselines.py          ← XGBoost, LSTM, XGBoost-Plus, CAP-Net, stacking
│   ├── audit_bias.py               ← DLS bias audit + statistical tests
│   ├── analyze_gender.py           ← gender-stratified analysis + bucket matching
│   └── evaluate.py                 ← test-set metrics for all methods
├── notebooks/
│   ├── 01_full_pipeline.ipynb      ← end-to-end notebook (the original Kaggle nb)
│   ├── 02_fill_todos.ipynb         ← reviewer-fix analyses
│   └── 03_bootstrap_cis.ipynb      ← bootstrap CIs from saved predictions
├── data/
│   └── README.md                   ← data download instructions
├── figures/                        ← reproducible figure-generation
│   └── README.md
├── docs/
│   ├── METHODOLOGY.md              ← detailed methodology notes
│   ├── REPRODUCIBILITY.md          ← exact commands to reproduce paper numbers
│   ├── RESULTS.md                  ← full results tables with CIs
│   └── DATA_SCHEMA.md              ← parquet column reference
├── requirements.txt
├── LICENSE
└── CITATION.cff                    ← machine-readable citation metadata
```

---

## Quick start

### Option A — Use saved predictions (fastest, ~30 seconds)

If you only want to verify our numbers or run new analyses on top of our predictions:

```bash
git clone https://github.com/YOUR-USERNAME/dls-cal.git
cd dls-cal
pip install -r requirements.txt

# Download saved predictions + trained models from Releases (~15 MB)
wget https://github.com/YOUR-USERNAME/dls-cal/releases/download/v1.0/paper_assets.zip
unzip paper_assets.zip -d paper_assets/

# Reproduce Table 3 with bootstrap CIs
jupyter notebook notebooks/03_bootstrap_cis.ipynb
```

### Option B — Run the full pipeline from scratch (~2 hours on a T4 GPU)

```bash
# 1. Download Cricsheet data (~200 MB)
python src/download_data.py

# 2. Parse YAML → dataframes (~8 min)
python src/parse_cricsheet.py --out data/parsed/

# 3. Sample synthetic interruptions and compute DLS (~30 sec)
python src/build_examples.py \
    --balls data/parsed/balls.parquet \
    --matches data/parsed/matches.parquet \
    --out data/dls_audit_dataset.parquet

# 4. Run the bias audit
python src/audit_bias.py --data data/dls_audit_dataset.parquet

# 5. Train DLS-Cal (gender-blind + gender-aware)
python src/train_dlscal.py --data data/dls_audit_dataset.parquet --out models/

# 6. Train all baselines (XGBoost, LSTM, CAP-Net, stacking)
python src/train_baselines.py --data data/dls_audit_dataset.parquet --out models/

# 7. Final evaluation
python src/evaluate.py --models models/ --out results/
```

### Option C — Reproduce on Kaggle / Colab

The full pipeline is also packaged as a single notebook: [`notebooks/01_full_pipeline.ipynb`](notebooks/01_full_pipeline.ipynb). Open it in Kaggle (with GPU enabled) and run all cells. Expected runtime: ~90 min on a T4.

---

## What makes DLS-Cal different

**1. It can only help, never hurt.** The final layer is initialized to zero, so at the start of training Δ = 0 and DLS-Cal predictions exactly equal DLS. The model learns to add corrections only where they reduce error.

```python
# From src/train_dlscal.py
final_layer = nn.Linear(64, 1)
nn.init.zeros_(final_layer.weight)
nn.init.zeros_(final_layer.bias)   # Δ(x) = 0 at init
```

**2. Every prediction decomposes into two interpretable pieces:**

```python
prediction = dls_canonical(state) + delta_correction(features)
#            └─ published, auditable ─┘   └─ learned correction ─┘
```

The correction is attributable to specific input features through standard MLP interpretation tools. Compare to a stacking ensemble where prediction provenance is opaque.

**3. Gender-aware mode is a drop-in.** Train two calibrators (male-only, female-only), route at inference. No change to the DLS framework. A governing body could deploy this alongside existing DLS infrastructure as a transparent calibration layer.

---

## Reproducing specific paper claims

| Claim | Section | How to reproduce |
|---|---|---|
| ODI bias range −111 to +26 runs | §4.2 | `python src/audit_bias.py --format ODI` |
| Gender gap +6.13 runs (p < 10⁻⁴³) | §4.3 | `python src/analyze_gender.py --train-only` |
| Bucket-matched gap +8.34 runs | §4.3 | `python src/analyze_gender.py --bucket-matched` |
| α sensitivity (RMSE Δ = 0.77) | §5.1 fn 4 | `python src/audit_bias.py --alpha-sweep` |
| Women's residual bias +0.65 runs | §6.3 | `python src/evaluate.py --gender-aware` |
| Female learning curve plateaued | §7.4 | `python src/train_dlscal.py --learning-curve` |

Full step-by-step reproduction commands in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Citation

If you use this work, please cite:

```bibtex
@article{roy2026dlscal,
  title  = {A Fairness Audit of the Duckworth--Lewis--Stern Method:
            Format-Specific and Gender-Differential Bias, with an
            Interpretable Calibration Layer for Cricket Target Revision},
  author = {Roy, Soumyadeep},
  year   = {2026},
  note   = {arXiv preprint, see paper/dls_cal_paper.pdf}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is also provided.

---

## Data and ethics

**Data source.** All data is from the public [Cricsheet](https://cricsheet.org) project, which provides ball-by-ball records of international cricket under a CC-BY-4.0 license. We use 8,150 matches from 27 June 2002 to 5 March 2026. No personally identifiable information beyond publicly recorded player names is used.

**Fairness scope.** Our gender finding documents *empirical* over-prediction in women's ODIs relative to scoring-rate-adjusted expectations. Whether this constitutes an unfair disadvantage in operational target-setting depends on context (see §7.1 of the paper). We frame DLS-Cal as a *transparent* mitigation that a governing body could deploy alongside existing DLS — not a proposal to replace DLS.

**Limitations** (full discussion in §7.4 of paper):
- Synthetic interruption supervision approximates true DLS use case (~310 real interrupted matches in our corpus is too few to train on directly).
- Our DLS reconstructs the published formulation; the ICC's annually-updated proprietary table may differ by a few runs.
- Female training set is 4× smaller than male, though learning-curve analysis confirms the female calibrator has plateaued.

---

## Contact and contributions

**Author**: Soumyadeep Roy (`roysam422002@gmail.com`), Department of Data Science, St. Xavier's College, Kolkata.

**Issues**: Please open a [GitHub issue](../../issues) for bugs, reproduction failures, or methodology questions.

**Pull requests welcome** for: extending to other resource-table-style fairness analyses, hierarchical (per-team or per-format-per-gender) calibrators, online-learning extensions, or validating Win-Flip Rate against real interrupted-match outcomes.

---

## License

Code: [MIT](LICENSE).
Paper: [CC-BY-4.0](paper/LICENSE).
Data: derives from Cricsheet (CC-BY-4.0); please respect the original license.
