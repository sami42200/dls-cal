# Paper

## Files

- `main.tex` — LaTeX source
- `dls_cal_paper.pdf` — compiled PDF (add this when you compile)
- `references.bib` — bibliography (add this — see template below)
- `figures/` — figure PNG files

## Compilation

```bash
cd paper/
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or with `latexmk`:

```bash
cd paper/
latexmk -pdf main.tex
```

## Required figures

The LaTeX source references these PNG files in `paper/figures/`:

- `figure1_bias_heatmap.png` — DLS bias map by (overs, wickets)
- `figure3_dlscal_correction_map.png` — DLS-Cal correction structure
- `figure4_calibration.png` — calibration / reliability diagrams
- `figure5_gender_bias.png` — gender-stratified bias maps

Generate with the scripts in `../figures/`.

## references.bib template

You need to fill in the bibliography file at `paper/references.bib`. Here's a starting template based on the paper's citations:

```bibtex
@article{duckworth1998,
  author  = {Duckworth, Frank C. and Lewis, Anthony J.},
  title   = {A Fair Method for Resetting the Target in Interrupted One-Day Cricket Matches},
  journal = {Journal of the Operational Research Society},
  volume  = {49},
  number  = {3},
  pages   = {220--227},
  year    = {1998},
}

@article{stern2016,
  author  = {Stern, Steven E.},
  title   = {The Duckworth-Lewis-Stern Method: Extending the Duckworth-Lewis Methodology to Deal with Modern Scoring Rates},
  journal = {Journal of the Operational Research Society},
  volume  = {67},
  number  = {12},
  pages   = {1469--1480},
  year    = {2016},
}

@article{bhattacharya2011,
  author  = {Bhattacharya, Rachit and Gill, Paramjit S. and Swartz, Tim B.},
  title   = {Duckworth-Lewis and Twenty20 Cricket},
  journal = {Journal of the Operational Research Society},
  volume  = {62},
  number  = {11},
  pages   = {1951--1957},
  year    = {2011},
}

@article{mchale2013,
  author  = {McHale, Ian G. and Asif, M.},
  title   = {A Modified Duckworth-Lewis Method for Adjusting Targets in Interrupted Limited Overs Cricket},
  journal = {European Journal of Operational Research},
  volume  = {225},
  number  = {2},
  pages   = {353--362},
  year    = {2013},
}

@article{hossain2021,
  author  = {Hossain, [first names]},
  title   = {[full title]},
  journal = {[journal name]},
  year    = {2021},
  note    = {PMC8575263},
}

@article{asif2022,
  author  = {Asif, M.},
  title   = {[full title]},
  journal = {[journal name]},
  year    = {2022},
  note    = {PMC9044201},
}

@misc{cricsheet,
  author = {Rushe, Stephen},
  title  = {Cricsheet: Structured ball-by-ball data for international cricket},
  year   = {2024},
  note   = {Accessed: 5 March 2026},
  url    = {https://cricsheet.org},
}

@inproceedings{abbas2021,
  author    = {Abbas, [first name] and Haider, [first name]},
  title     = {[full title]},
  booktitle = {[venue]},
  year      = {2021},
}

@article{chakwate2020,
  author  = {Chakwate, [first name] and others},
  title   = {[full title]},
  journal = {[journal]},
  year    = {2020},
}

@inproceedings{chen2016xgboost,
  author    = {Chen, Tianqi and Guestrin, Carlos},
  title     = {{XGBoost}: A Scalable Tree Boosting System},
  booktitle = {Proceedings of the 22nd ACM SIGKDD},
  year      = {2016},
  pages     = {785--794},
}

@article{hochreiter1997,
  author  = {Hochreiter, Sepp and Schmidhuber, J{\"u}rgen},
  title   = {Long Short-Term Memory},
  journal = {Neural Computation},
  volume  = {9},
  number  = {8},
  pages   = {1735--1780},
  year    = {1997},
}

@inproceedings{niculescu2005,
  author    = {Niculescu-Mizil, Alexandru and Caruana, Rich},
  title     = {Predicting Good Probabilities with Supervised Learning},
  booktitle = {ICML},
  year      = {2005},
  pages     = {625--632},
}

@inproceedings{guo2017,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On Calibration of Modern Neural Networks},
  booktitle = {ICML},
  year      = {2017},
}

@misc{duckworth2019,
  author = {Duckworth, Frank and Lewis, Tony and Stern, Steven},
  title  = {The Duckworth-Lewis-Stern method: A retrospective},
  year   = {2019},
}
```

Replace `[first name]`, `[full title]`, etc. with the proper bibliographic info for your final references.
