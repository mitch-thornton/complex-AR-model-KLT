#!/usr/bin/env python3
# ---- header:begin ----
# File: python/make_rd_figures_v3.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Figures: spectrum and Jensen gap; DCT-II coder over the Fourier coder (RADIal)
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Two figures from results/radar_rd_v2.json: the fitted radar spectrum and its mirror image with the
Jensen gap shaded (the concept figure of the real-basis floor), and the distortion of the DCT-II coder above that of
the Fourier coder at equal rate on the held-out windows, with the high-resolution value of the fitted model (dashed).
Legends below the axes. Version 3 draws only the DCT-II coder in the second figure; the coder on the exact KLT of the
fitted model is still computed by run_radar_rd_v2.py and stored in the result file. Writes figures/fig_spectrum_gap.pdf
and figures/fig_rate_distortion.pdf; without the result file it writes nothing and says so.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RC = {'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
      'legend.frameon': False}


CODERS = ('dct',)  # version 3: Fig. 3 shows the DCT-II coder only


def main():
    fn = os.path.join(ROOT, 'results', 'radar_rd_v2.json')
    if not os.path.exists(fn):
        print('results/radar_rd_v2.json is absent: the two rate-distortion figures are not drawn')
        return
    d = json.load(open(fn))
    plt.rcParams.update(RC)
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    sp = d['spectrum']
    w = np.array(sp['omega_over_pi'])
    S, Sm, Se = (np.array(sp[k]) for k in ('S', 'S_mirror', 'S_even'))
    ref = S.max()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 2.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    a1.plot(w, 10 * np.log10(S / ref), color='#2a62b8', lw=1.3, label=r'$S(\omega)$')
    a1.plot(w, 10 * np.log10(Sm / ref), color='#c2571f', lw=1.3, label=r'$S(-\omega)$')
    a1.plot(w, 10 * np.log10(Se / ref), color='0.2', lw=1.0, ls='--', label=r'$S_{\rm e}(\omega)$')
    a1.set_ylabel('dB')
    a1.grid(True, color='#e3e3e3', lw=0.5)
    dens = 2 * np.log(Se) - np.log(S) - np.log(Sm)
    a2.fill_between(w, 0, dens, color='#7a7a7a', alpha=0.45, lw=0)
    a2.plot(w, dens, color='0.25', lw=0.8)
    a2.set_ylabel('nats')
    a2.set_xlabel(r'$\omega/\pi$')
    a2.set_xlim(0, 1)
    a2.grid(True, color='#e3e3e3', lw=0.5)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_spectrum_gap.pdf'))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    rk = np.array(d['curves']['dft']['rate'])
    dk = np.array(d['curves']['dft']['dist_db'])
    ok = np.argsort(rk)
    grid = np.linspace(max(0.25, rk.min()), min(8.0, rk.max()), 200)
    base = np.interp(grid, rk[ok], dk[ok])
    pf = d['predicted']['dft']['db']
    style = {'klt': ('model KLT', '#2a62b8', -pf), 'dct': ('DCT-II', '#c2571f', d['predicted']['dct']['db'] - pf)}
    for k in CODERS:
        rb = np.array(d['curves'][k]['rate'])
        db = np.array(d['curves'][k]['dist_db'])
        o = np.argsort(rb)
        sel = (grid >= rb.min()) & (grid <= rb.max())
        lab, col, pr = style[k]
        ax.plot(grid[sel], np.interp(grid[sel], rb[o], db[o]) - base[sel], color=col, lw=1.3, label=lab)
        ax.axhline(pr, color=col, lw=0.9, ls='--', label=f'{lab}, model value')
    ax.axhline(0.0, color='0.5', lw=0.6)
    ax.set_xlabel('rate (bits per complex sample)')
    ax.set_ylabel('over Fourier (dB)')
    ax.set_xlim(left=0)
    ax.grid(True, color='#e3e3e3', lw=0.5)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_rate_distortion.pdf'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote figures/fig_spectrum_gap.pdf and figures/fig_rate_distortion.pdf')


if __name__ == '__main__':
    main()
