#!/usr/bin/env python3
# ---- header:begin ----
# File: python/make_ipix_figure_v2.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Figure: IPIX sea clutter, measured against predicted margin and coder gain per case
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Per-case figure for the IPIX sea-clutter experiment, drawn from results/ipix_v1.json.

At the coder window length of the run (M = 256 in the reference run), one point per file and polarization:

(a) the held-out margin of the KLT over the Fourier basis, measured (with two standard errors) against the value the
    fitted model predicts, in nats per sample, on logarithmic axes with the diagonal;
(b) the distortion of the coder on the exact KLT of the fitted model relative to the Fourier coder, measured (median
    over 2, 3 and 4 bits per complex sample, the per-case value used in the text) against the high-resolution value
    of the fitted model, in dB, with the diagonal and the zero line. Negative values are less distortion.

HH and VV are marked separately. Legend below the axes. Writes figures/fig_ipix.pdf and
results/ipix_figure_stats_v1.json, and prints the statistics quoted in the text (counts above the diagonal, counts
below zero, medians, and Pearson correlations, the latter computed on the log margins in panel (a)).

Usage: python3 python/make_ipix_figure_v2.py [--root <repository folder>]

Version 2: units moved from the axis labels into the panel titles (the rotated label of version 1 could touch the
top edge), slightly lower figure, wider save margin.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RC = {'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
      'legend.frameon': False}
STYLE = {'hh': dict(marker='o', color='#2a62b8', label='HH'), 'vv': dict(marker='s', color='#c2571f', label='VV')}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help='repository folder holding results/ and figures/ (default: the folder above this script)')
    a = ap.parse_args()
    fn = os.path.join(a.root, 'results', 'ipix_v1.json')
    if not os.path.exists(fn):
        print(f'{fn} is absent: the IPIX figure is not drawn')
        return
    d = json.load(open(fn))
    Mc = d['meta']['coder_M']
    rows = [r for r in d['rows'] if r['M'] == Mc and 'coder_db' in r]

    meas = np.array([r['margins']['dft']['measured'] for r in rows])
    se = np.array([r['margins']['dft']['se'] for r in rows])
    pred = np.array([r['margins']['dft']['predicted'] for r in rows])
    cod = np.array([float(np.nanmedian([r['coder_db']['klt'][k] for k in ('2', '3', '4')])) for r in rows])
    mod = np.array([r['model_db']['klt'] for r in rows])
    pol = [r['pol'] for r in rows]

    pos = (meas > 0) & (pred > 0)
    stats = {
        'source': 'results/ipix_v1.json',
        'M': Mc,
        'cases': len(rows),
        'margin_above_diagonal': int(np.sum(meas > pred)),
        'margin_measured_median': float(np.median(meas)),
        'margin_predicted_median': float(np.median(pred)),
        'margin_corr_log': float(np.corrcoef(np.log(pred[pos]), np.log(meas[pos]))[0, 1]),
        'margin_corr_linear': float(np.corrcoef(pred, meas)[0, 1]),
        'margin_cases_in_log_corr': int(np.sum(pos)),
        'coder_below_zero': int(np.sum(cod < 0)),
        'coder_median_db': float(np.median(cod)),
        'coder_model_median_db': float(np.median(mod)),
        'coder_below_model': int(np.sum(cod < mod)),
        'coder_corr': float(np.corrcoef(mod, cod)[0, 1]),
    }

    plt.rcParams.update(RC)
    os.makedirs(os.path.join(a.root, 'figures'), exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 1.75))

    lo = 0.6 * min(meas[pos].min(), pred[pos].min())
    hi = 1.6 * max((meas + 2 * se).max(), pred.max())
    a1.plot([lo, hi], [lo, hi], color='0.45', lw=0.7, ls='--')
    for p in ('hh', 'vv'):
        k = np.array([q == p for q in pol]) & pos
        st = STYLE[p]
        a1.errorbar(pred[k], meas[k], yerr=2 * se[k], fmt=st['marker'], color=st['color'], ms=3, lw=0.6,
                    capsize=1.2, mfc='white', mew=0.8, label=st['label'])
    a1.set_xscale('log')
    a1.set_yscale('log')
    a1.set_xlim(lo, hi)
    a1.set_ylim(lo, hi)
    a1.set_xlabel('predicted')
    a1.set_ylabel('measured')
    a1.set_title('(a) margin (nats per sample)', fontsize=7.5)
    a1.grid(True, color='#e3e3e3', lw=0.5)

    lo2 = min(cod.min(), mod.min()) - 0.25
    hi2 = max(cod.max(), mod.max(), 0.0) + 0.25
    a2.plot([lo2, hi2], [lo2, hi2], color='0.45', lw=0.7, ls='--', label='diagonal')
    a2.axhline(0.0, color='0.6', lw=0.6)
    for p in ('hh', 'vv'):
        k = np.array([q == p for q in pol])
        st = STYLE[p]
        a2.plot(mod[k], cod[k], st['marker'], color=st['color'], ms=3, mfc='white', mew=0.8)
    a2.set_xlim(lo2, hi2)
    a2.set_ylim(lo2, hi2)
    a2.set_xlabel('model value')
    a2.set_ylabel('measured')
    a2.set_title('(b) KLT coder (dB)', fontsize=7.5)
    a2.grid(True, color='#e3e3e3', lw=0.5)

    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc='lower center', ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    out = os.path.join(a.root, 'figures', 'fig_ipix.pdf')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)

    sfn = os.path.join(a.root, 'results', 'ipix_figure_stats_v1.json')
    json.dump(stats, open(sfn, 'w'), indent=1)
    print(f"cases {stats['cases']} at M = {Mc}")
    print(f"(a) margin over Fourier: measured above predicted in {stats['margin_above_diagonal']} of {stats['cases']};"
          f" medians {stats['margin_measured_median']:.3f} measured, {stats['margin_predicted_median']:.3f} predicted;"
          f" correlation {stats['margin_corr_log']:.3f} on log margins ({stats['margin_cases_in_log_corr']} cases),"
          f" {stats['margin_corr_linear']:.3f} linear")
    print(f"(b) KLT coder over Fourier: below zero in {stats['coder_below_zero']} of {stats['cases']};"
          f" median {stats['coder_median_db']:+.2f} dB measured, {stats['coder_model_median_db']:+.2f} dB model;"
          f" below the model value in {stats['coder_below_model']}; correlation {stats['coder_corr']:.3f}")
    print(f'wrote {out} and {sfn}')


if __name__ == '__main__':
    main()
