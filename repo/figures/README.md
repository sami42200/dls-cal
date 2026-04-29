# Figures

The 5 paper figures are generated from saved predictions. Each script reads `paper_assets/all_predictions.csv` (downloadable from Releases) and writes a PNG to `paper/figures/`.

## Figure scripts

| Figure | Script | Paper section | What it shows |
|---|---|---|---|
| 1 | `make_figure1_bias_heatmap.py` | §4.2 | DLS bias map by (overs, wickets), per format |
| 2 | `make_figure5_gender_bias.py` | §4.3 | Gender-stratified bias maps (named figure5 historically) |
| 3 | `make_figure3_correction_map.py` | §6.2 | DLS-Cal correction structure (3 panels per format) |
| 4 | `make_figure4_calibration.py` | §6.4 | Reliability diagrams for top-4 methods |
| 5 | `make_figure5_gender_bias.py` | §4.3 | Same as figure 2 (paper convention) |

## Running

```bash
# All five at once
for f in figures/make_figure*.py; do
    python "$f"
done

# Or one at a time
python figures/make_figure1_bias_heatmap.py \
    --predictions paper_assets/all_predictions.csv \
    --out paper/figures/figure1_bias_heatmap.png
```

## Notes

- All figures use a colorblind-safe diverging palette (`coolwarm` reversed for bias plots).
- Cells with fewer than 30 examples are masked (consistent with paper §4.2/§4.3 reporting threshold).
- Color scale within each multi-panel figure is shared across panels to enable visual comparison.

The actual figure-generation Python code is the same logic that produced the figures in the paper. For the exact code used to generate each figure, see the corresponding cells in `notebooks/01_full_pipeline.ipynb`.
