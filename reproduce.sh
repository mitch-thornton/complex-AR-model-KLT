#!/usr/bin/env bash
# ---- header:begin ----
# File: reproduce.sh
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Rerun the experiments and redraw the figures
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
# reproduce.sh: rerun the experiments and redraw the figures.
#
#   RADIAL_ZIP=/path/to/RECORD@2020-11-21_13.42.18.zip IPIX_DIR=/path/to/Dartmouth-1993/data bash reproduce.sh [step]
#
# step: checks | radial | ipix | figures | all (default). Result files go to results/, figures to figures/.
# See docs/MANUAL.md for each script and docs/DATA.md for the data.
set -euo pipefail
cd "$(dirname "$0")"
STEP="${1:-all}"
mkdir -p results figures

if [[ "$STEP" == checks || "$STEP" == all ]]; then
  python3 python/check_props_v1.py --out results
  make -C c && make -C c check
fi
if [[ "$STEP" == radial || "$STEP" == all ]]; then
  [[ -n "${RADIAL_ZIP:-}" && -f "$RADIAL_ZIP" ]] || { echo "set RADIAL_ZIP (see docs/DATA.md)"; exit 1; }
  python3 python/run_radar_orders_v1.py --zip "$RADIAL_ZIP" --library python --out results
  python3 python/run_radar_window_v1.py --zip "$RADIAL_ZIP" --library python --out results
  python3 python/run_radar_rd_v2.py     --zip "$RADIAL_ZIP" --library python --out results
  python3 python/diagnose_rd_v1.py      --zip "$RADIAL_ZIP" --out results/rd_diag_v1.json
  python3 python/synth_radial_v1.py     --psd results/rd_diag_v1.json --out results/synth_rd_v1.json
  python3 python/report_rd_diag_v1.py
fi
if [[ "$STEP" == ipix || "$STEP" == all ]]; then
  [[ -n "${IPIX_DIR:-}" && -d "$IPIX_DIR" ]] || { echo "set IPIX_DIR (see docs/DATA.md)"; exit 1; }
  python3 python/run_ipix_v1.py --dir "$IPIX_DIR" --out results/ipix_v1.json
fi
if [[ "$STEP" == figures || "$STEP" == all ]]; then
  python3 python/make_window_figure_v1.py
  python3 python/make_rd_figures_v3.py
  python3 python/make_structure_figure_v1.py
  python3 python/make_ipix_figure_v2.py
fi
echo "done: $STEP"
