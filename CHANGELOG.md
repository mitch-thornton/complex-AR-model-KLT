# Changelog

## 1.2.3 (2026-12-21)

- Repository renamed complex-AR-model-KLT (https://github.com/mitch-thornton/complex-AR-model-KLT). The name is updated in the README, the manual,
  `CITATION.cff` (which now gives the repository URL) and every source header. No code or result changed.

## 1.2.2 (2026-12-21)

- `docs/DATA.md`: the RADIal access note now points to the repository's news section for the current download
  route.

## 1.2.1 (2026-12-21)

- `docs/MANUAL.md`: Section 4.4 describes the IPIX figure (`make_ipix_figure_v2.py`, `fig_ipix.pdf`) and its
  statistics; Section 5 opens with the figures listed by experiment.

## 1.2.0 (2026-12-21)

- `python/make_ipix_figure_v2.py`: per-case figure for the IPIX sea-clutter experiment (measured against predicted
  margin over the Fourier basis, and the exact-KLT coder over the Fourier coder against the model value), with
  `figures/fig_ipix.pdf` and `results/ipix_figure_stats_v1.json` from the reference run.
- README, `reproduce.sh` and `docs/MANUAL.md` updated.

## 1.1.0 (2026-12-21)

- `python/make_rd_figures_v3.py` replaces `make_rd_figures_v2.py`. The rate-distortion figure now draws only the
  DCT-II coder over the Fourier coder, with its model value, and is saved with a tight bounding box. The coder on the
  exact KLT of the fitted model is still computed by `run_radar_rd_v2.py` and kept in `results/radar_rd_v2.json`.
- `figures/fig_rate_distortion.pdf` redrawn from the unchanged result file.
- README, `reproduce.sh` and `docs/MANUAL.md` point to the new script.

## 1.0.0 (2026-12-20)

- First release: Python and C libraries, experiments on RADIal fast-time and IPIX slow-time windows, figure scripts,
  result files, manual, data guide, C/Python cross-check.
