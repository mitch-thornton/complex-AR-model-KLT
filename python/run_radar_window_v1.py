#!/usr/bin/env python3
# ---- header:begin ----
# File: python/run_radar_window_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: RADIal fast-time windows: margins by window length
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""The window-length law of the Fourier and cosine margins on the RADIal fast-time windows.

The departure of a complex AR(p) window from its circulant counterpart is supported on the border at rank 2p, so the
likelihood a Fourier basis misses is a border effect that falls roughly like 1/M, while a cosine basis is not matched
to complex data at all and its margin should not move with M. On the same recording, frames and estimator as
run_radar_orders_v1.py, with only the window length changed, the model is refitted and the order reselected by
held-out likelihood at every M, and both margins are measured against their closed-form predictions. Because the
selected order changes with M, the product of M and the Fourier margin is not expected to be exactly constant.

Usage: python3 python/run_radar_window_v1.py --zip <RECORD@....zip> --library python [--out results] [--frames 8]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_radar_orders_v1 as P  # noqa: E402

WINDOWS = [16, 32, 64, 128, 256, 512]


def one_window(frames, M, subsample, lib=None):
    half = len(frames) // 2
    fit = P.windows(frames[:half], M)[::subsample]
    test = P.windows(frames[half:], M)[::subsample]
    maxlag = min(max(P.ORDERS), M - 1)
    r = P.acf(fit, maxlag)
    Tdft = P.dft_matrix(M)
    Tdct = P.dct2_matrix(M)
    out = []
    for p in P.ORDERS:
        if p >= M // 2 or p > maxlag:
            continue
        coef, v = P.levinson(r, p)
        if len(coef) < p:
            continue
        R = P.ar_covariance(coef, v, M)
        ev, U = np.linalg.eigh((R + R.conj().T) / 2)
        if ev.min() <= 0:
            continue
        Tk, vk, chk = U.conj().T, ev, None
        if lib is not None:
            try:
                Tlib, mulib = P.klt_from_library(lib, coef, v, M)
                chk = P.library_check(Tlib, mulib, R)
            except ValueError as e:
                chk = dict(orth=None, offdiag=None, mu_rel=None, ok=False, reason=str(e))
            if chk['ok']:
                Tk, vk = Tlib, mulib
        vd = np.real(np.diag(Tdft @ R @ Tdft.conj().T))
        vc = np.real(np.diag(Tdct @ R @ Tdct.conj().T))
        ll_k = P.loglik(Tk, vk, test)
        gap_real, jensen = P.real_basis_floor(R, coef, v)
        d_dft, se_dft = P.paired(ll_k, P.loglik(Tdft, vd, test))
        d_dct, se_dct = P.paired(ll_k, P.loglik(Tdct, vc, test))
        out.append(dict(p=p, d_dft=d_dft, se_dft=se_dft, pred_dft=P.kl_per_sample(R, Tdft, vd),
                        d_dct=d_dct, se_dct=se_dct, pred_dct=P.kl_per_sample(R, Tdct, vc),
                        ll_klt=float(np.mean(ll_k)), library=chk,
                        gap_real=gap_real, jensen=jensen,
                        from_library=bool(chk and chk['ok'])))
    return out, int(len(fit)), int(len(test))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--out', default='results')
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--library', default='',
                    help="path to the reference implementation's python directory")
    ap.add_argument('--subsample', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P.check_writable(a.out, 'radar_window_v1.json')
    t0 = time.time()
    lib = P.load_library(a.library) if a.library else None
    print(f"reference implementation: {lib.__file__}" if lib else
          'no --library given; the dense route is scored and the released code is not exercised')
    frames = P.read_frames(a.zip, a.frames)
    cells = []
    print(f"{'M':>6} {'sel p':>6} {'margin':>10} {'s.e.':>8} {'predicted':>10} "
          f"{'M*margin':>9} {'DCT margin':>11}")
    for M in WINDOWS:
        rows, nfit, ntest = one_window(frames, M, a.subsample, lib=lib)
        if not rows:
            continue
        sel = max(rows, key=lambda q: q['ll_klt'])
        best = max(rows, key=lambda q: q['d_dft'])
        cells.append(dict(M=M, rows=rows, sel_p=sel['p'], best_p=best['p'],
                          from_library=bool(sel.get('from_library')),
                          fit_rows=nfit, test_rows=ntest,
                          d_dft=sel['d_dft'], se_dft=sel['se_dft'], pred_dft=sel['pred_dft'],
                          d_dct=sel['d_dct'], se_dct=sel['se_dct'], pred_dct=sel['pred_dct'],
                          m_times_margin=M * sel['d_dft'],
                          gap_real=sel['gap_real'], jensen=sel['jensen']))
        print(f"{M:6d} {sel['p']:6d} {sel['d_dft']:+10.4f} {sel['se_dft']:8.4f} "
              f"{sel['pred_dft']:10.4f} {M * sel['d_dft']:9.2f} {sel['d_dct']:+11.3f}")

    lo, hi = cells[0], cells[-1]
    ratio = lo['d_dft'] / hi['d_dft'] if hi['d_dft'] else float('nan')
    dct_span = max(c['d_dct'] for c in cells) / min(c['d_dct'] for c in cells)
    mm = [c['m_times_margin'] for c in cells]
    print(f"\nFourier margin at M={lo['M']} over that at M={hi['M']}: {ratio:.1f}, "
          f"window ratio {hi['M'] / lo['M']:.0f}")
    print(f"M times the margin spans {min(mm):.2f} to {max(mm):.2f}, a factor {max(mm) / min(mm):.2f}")
    print(f"the DCT-II margin spans a factor {dct_span:.2f} over the same windows")
    out = dict(cells=cells,
               summary=dict(ratio_short_over_long=ratio, window_ratio=hi['M'] / lo['M'],
                            m_margin_min=min(mm), m_margin_max=max(mm),
                            m_margin_span=max(mm) / min(mm), dct_span=dct_span),
               meta=dict(when=time.strftime('%Y-%m-%d %H:%M:%S'),
                         seconds=round(time.time() - t0, 1),
                         numpy=np.__version__, python=sys.version.split()[0],
                         zip=os.path.basename(a.zip), frames=a.frames,
                         subsample=a.subsample, windows=WINDOWS,
                         library=(lib.__file__ if lib else None)))
    with open(os.path.join(a.out, 'radar_window_v1.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {a.out}/radar_window_v1.json ({out['meta']['seconds']} s)")


if __name__ == '__main__':
    main()
