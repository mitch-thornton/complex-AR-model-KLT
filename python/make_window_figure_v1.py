#!/usr/bin/env python3
# ---- header:begin ----
# File: python/make_window_figure_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Figure: margins against window length (RADIal)
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Window-length figure: the measured held-out margin of the exact KLT over the Fourier basis and over the DCT-II on
the RADIal recording, with the closed-form prediction of each, against the window length. Reads
results/radar_window_v1.json. Legend below the axes. Writes figures/fig_window_law.pdf.

Usage: python3 python/make_window_figure_v1.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    for n in ('radar_window_v1.json',):
        p = os.path.join(ROOT, 'results', n)
        if os.path.exists(p):
            Q = json.load(open(p))
            break
    qc = Q['cells']
    M = [c['M'] for c in qc]
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.errorbar(M, [c['d_dft'] for c in qc], yerr=[2 * c['se_dft'] for c in qc], fmt='o-', ms=3.5,
                color='#2a62b8', capsize=2, lw=1.1, label='over Fourier, measured')
    ax.plot(M, [c['pred_dft'] for c in qc], 's--', ms=3, color='#2a62b8', mfc='none', lw=0.9,
            label='over Fourier, closed form')
    ax.errorbar(M, [c['d_dct'] for c in qc], yerr=[2 * c['se_dct'] for c in qc], fmt='o-', ms=3.5,
                color='#c2571f', capsize=2, lw=1.1, label='over DCT-II, measured')
    ax.plot(M, [c['pred_dct'] for c in qc], 's--', ms=3, color='#c2571f', mfc='none', lw=0.9,
            label='over DCT-II, closed form')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(M)
    ax.set_xticklabels([str(m) for m in M])
    ax.set_xlabel('window length $M$')
    ax.set_ylabel('margin (nats per sample)')
    ax.grid(True, which='major', color='#dddddd', lw=0.5)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=7, handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_window_law.pdf'))
    print('wrote figures/fig_window_law.pdf')


if __name__ == '__main__':
    main()
