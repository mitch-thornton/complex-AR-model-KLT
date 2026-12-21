#!/usr/bin/env python3
# ---- header:begin ----
# File: python/make_structure_figure_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Figure: corner support and singular values of the departure
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Structure figure: the magnitude of the departure sigma^2 Q - P of a complex AR(3) window of length M = 48 from its
circulant counterpart, which is confined to the four corner blocks, and its singular values, of which exactly 2p are
nonzero. Data-free (exact model). Writes figures/fig_structure.pdf and results/structure_v1.json.

Usage: python3 python/make_structure_figure_v1.py
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLES = [0.85 * np.exp(0.6j), 0.7 * np.exp(-1.9j), 0.5 * np.exp(2.5j)]
M = 48


def main():
    a = np.poly(POLES)                               # a_0 = 1, coefficients of prod (1 - zeta z) in z^{-1}
    p = len(a) - 1
    nfft = M * 1024                                  # a multiple of M, so the DFT grid is sampled exactly
    w = np.zeros(nfft, complex)
    w[:p + 1] = a
    S = 1.0 / np.abs(np.fft.fft(w)) ** 2
    rho = np.fft.ifft(S)[:M]
    i = np.arange(M)
    dd = i[:, None] - i[None, :]
    R = np.where(dd >= 0, rho[np.abs(dd)], np.conj(rho[np.abs(dd)]))
    R = (R + R.conj().T) / 2
    Q = np.linalg.inv(R)
    k = np.arange(M)
    Sk = S[(k * nfft) // M]
    F = np.exp(-2j * np.pi * np.outer(k, k) / M) / np.sqrt(M)
    Pc = F.conj().T @ np.diag(1.0 / Sk) @ F          # sigma^2 = 1, so P = C^{-1}
    D = Q - Pc
    sv = np.linalg.svd(D, compute_uv=False)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15]))
    im = a1.imshow(np.log10(np.abs(D) + 1e-17), cmap='Greys', vmin=-16, vmax=np.log10(np.abs(D).max()))
    a1.set_title(r'$\log_{10}|\sigma^2 Q - P|$', fontsize=8)
    a1.set_xticks([0, 16, 32, M - 1]); a1.set_yticks([0, 16, 32, M - 1])
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.04)
    a2.semilogy(np.arange(1, M + 1), np.maximum(sv, 1e-18), 'o', ms=3, color='#2a62b8')
    a2.axvline(2 * p + 0.5, color='0.5', lw=0.8, ls='--')
    a2.set_xlabel('index'); a2.set_ylabel('singular value')
    a2.grid(True, color='#e3e3e3', lw=0.5)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_structure.pdf'))
    off = np.ones((M, M), bool)
    off[:p, :p] = off[:p, M - p:] = off[M - p:, :p] = off[M - p:, M - p:] = False
    res = dict(M=M, p=p, singular_values=sv.tolist(), rank_gap=float(sv[2 * p - 1] / max(sv[2 * p], 1e-300)),
               offcorner_rel=float(np.abs(D[off]).max() / np.abs(D).max()),
               meta=dict(when=time.strftime('%Y-%m-%d %H:%M:%S'), numpy=np.__version__,
                         host=os.uname().sysname + ' ' + os.uname().machine))
    json.dump(res, open(os.path.join(ROOT, 'results', 'structure_v1.json'), 'w'), indent=1)
    print(f"wrote figures/fig_structure.pdf; singular value {2*p} over {2*p+1}: {res['rank_gap']:.1e}, "
          f"off-corner {res['offcorner_rel']:.1e}")


if __name__ == '__main__':
    main()
