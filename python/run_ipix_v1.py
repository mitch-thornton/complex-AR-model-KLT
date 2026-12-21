# ---- header:begin ----
# File: python/run_ipix_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: IPIX sea clutter, slow time: margins and transform coders
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Likelihood margins and transform coders on IPIX sea clutter, slow time.

The McMaster IPIX radar (X band, PRF 1 kHz) recorded the sea at Osborne Head, Nova Scotia, in November 1993 in staring
mode: 131072 pulses at each of 14 range cells, in both transmit and both receive polarizations. The fourteen staring
files of the Dartmouth database that are online each carry a weak target in a few range cells; those cells and one cell
on either side are left out, and the remaining cells are pure clutter. The like-polarized channels (HH and VV) are read
as the reference loader ipixload.m does in its 'auto' mode: the 8-bit samples are taken as unsigned, I and Q are centred
and scaled to unit variance over the cells used, and the phase imbalance is removed.

The slow-time sequence of each clutter cell is cut into windows of M pulses. Windows alternate between fitting and
held-out use, so both sets cover the whole recording (the swell modulates sea clutter over several seconds). For each
file, polarization and M the AR order is selected by the held-out likelihood of the exact model, and on the held-out
windows the script measures, per sample:

  margins     the mean held-out log-likelihood of the exact KLT model minus that of the Fourier-diagonal and of the
              DCT-II-diagonal model, with standard errors, and the predicted margins D(R || K_U) / M of the fitted model
  empirical   the Gaussian high-resolution excess distortion over the Fourier coder from the empirical coefficient
              variances (rdcore_v1.evaluate), for the model KLT, the DCT-II and the sample-covariance eigenbasis
  coder       the measured coders at 2 to 4 bits per complex sample, at M = --coder-M
  halves      at M = --coder-M, the same empirical value with the first half of the recording fitting and the second
              half held out, to show the effect of the slow modulation

Usage: python3 python/run_ipix_v1.py [--dir <Dartmouth-1993/data>] [--out results/ipix_v1.json]
       [--Ms 64,128,256,512] [--orders 1,2,3,4,6,8,12,16,24,32,48,64] [--coder-M 256] [--files N]
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
from scipy.io import netcdf_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_radar_orders_v1 as P                     # noqa: E402
import rdcore_v1 as C                               # noqa: E402

# file number on the IPIX page -> (file name, target cells 1-indexed: primary, secondary first, secondary last)
FILES = {17: ('19931107_135603_starea.cdf', 9, 8, 11), 18: ('19931107_141630_starea.cdf', 9, 8, 11),
         19: ('19931107_145028_starea.cdf', 8, 7, 9), 25: ('19931108_213827_starea.cdf', 7, 6, 8),
         26: ('19931108_220902_starea.cdf', 7, 6, 8), 30: ('19931109_191449_starea.cdf', 7, 6, 8),
         31: ('19931109_202217_starea.cdf', 7, 6, 9), 40: ('19931110_001635_starea.cdf', 7, 5, 8),
         54: ('19931111_163625_starea.cdf', 8, 7, 10), 280: ('19931118_023604_stareC0000.cdf', 8, 7, 10),
         283: ('19931118_035737_stareC0000.cdf', 10, 8, 12), 310: ('19931118_162155_stareC0000.cdf', 7, 6, 9),
         311: ('19931118_162658_stareC0000.cdf', 7, 6, 9), 320: ('19931118_174259_stareC0000.cdf', 7, 6, 9)}


def clutter_cells(nrange, lo, hi):
    """0-indexed cells outside the target cells (1-indexed lo..hi) and one guard cell on each side."""
    return [c for c in range(nrange) if not (lo - 2 <= c <= hi)]


def load(path, pol, cells):
    f = netcdf_file(path, 'r', mmap=False)
    a = f.variables['adc_data'].data.view(np.uint8)          # unsigned, as ipixload.m reads it
    v = f.variables
    tx = {'hh': 0, 'vv': 1}[pol]
    I = a[:, tx, cells, int(v['adc_like_I'].data)].astype(float)
    Q = a[:, tx, cells, int(v['adc_like_Q'].data)].astype(float)
    f.close()
    I = (I - I.mean()) / I.std()
    Q = (Q - Q.mean()) / Q.std()
    s = float(np.mean(I * Q))
    I = (I - Q * s) / np.sqrt(1 - s * s)
    return I + 1j * Q, float(np.degrees(np.arcsin(s)))      # (pulse, cell), phase imbalance removed


def split(x, M, mode='alternate'):
    n = x.shape[0] // M
    W = np.transpose(x[:n * M].reshape(n, M, x.shape[1]), (2, 0, 1))   # (cell, window, M)
    if mode == 'alternate':
        return W[:, 0::2].reshape(-1, M), W[:, 1::2].reshape(-1, M)
    return W[:, :n // 2].reshape(-1, M), W[:, n // 2:].reshape(-1, M)


def margins(fit, test, order):
    M = fit.shape[1]
    coef, v, R, Tk, gk = C.fit_model(fit, order, M)
    F, D = P.dft_matrix(M), P.dct2_matrix(M)
    lk = P.loglik(Tk, gk, test)
    out = {}
    for name, T in (('dft', F), ('dct', D)):
        g = np.real(np.diag(T @ R @ T.conj().T))
        m, se = P.paired(lk, P.loglik(T, g, test))
        out[name] = dict(measured=m, se=se, predicted=P.kl_per_sample(R, T, g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.environ.get('IPIX_DIR', os.path.join('data', 'ipix')))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  'results', 'ipix_v1.json'))
    ap.add_argument('--Ms', default='64,128,256,512')
    ap.add_argument('--orders', default='1,2,3,4,6,8,12,16,24,32,48,64')
    ap.add_argument('--coder-M', type=int, default=256)
    ap.add_argument('--files', type=int, default=0, help='use only the first N files (testing)')
    a = ap.parse_args()
    Ms = [int(x) for x in a.Ms.split(',')]
    orders = [int(x) for x in a.orders.split(',')]
    t0 = time.time()
    rows = []
    items = list(FILES.items())[:a.files] if a.files else list(FILES.items())
    for num, (fn, prim, lo, hi) in items:
        path = os.path.join(a.dir, fn)
        if not os.path.exists(path):
            print(f'  missing {path}, skipped', flush=True)
            continue
        cells = clutter_cells(14, lo, hi)
        for pol in ('hh', 'vv'):
            x, imb = load(path, pol, cells)
            for M in Ms:
                fit, test = split(x, M)
                ordsel = [p for p in orders if p < M // 4]
                best, ll = C.select_order(fit, test, ordsel)
                ev = C.evaluate(fit, test, best, coder=(M == a.coder_M))
                mg = margins(fit, test, best)
                row = dict(file=num, name=fn, pol=pol, M=M, cells=[c + 1 for c in cells], phase_imbalance_deg=imb,
                           fit_rows=int(len(fit)), test_rows=int(len(test)), order=best, margins=mg,
                           emp_db=ev['emp_db'], model_db=ev['model_db'])
                if 'coder_db' in ev:
                    row['coder_db'] = ev['coder_db']
                if best != 3:
                    row['p3_emp_db'] = C.evaluate(fit, test, 3, coder=False)['emp_db']
                if M == a.coder_M:
                    fh, th = split(x, M, 'halves')
                    row['halves_emp_db'] = C.evaluate(fh, th, best, coder=False)['emp_db']
                rows.append(row)
                print(f"#{num:3d} {pol} M={M:3d} p={best:2d}: Fourier margin {mg['dft']['measured']:+.4f} "
                      f"(pred {mg['dft']['predicted']:.4f}) | DCT margin {mg['dct']['measured']:+.3f} "
                      f"(pred {mg['dct']['predicted']:.3f}) | model-KLT coder over Fourier, empirical "
                      f"{ev['emp_db']['klt']:+.2f} dB" + (f", coder {' / '.join(f'{ev['coder_db']['klt'][r]:+.2f}' for r in ('2', '3', '4'))}"
                                                         if 'coder_db' in ev else ''), flush=True)
    meta = dict(script='python/run_ipix_v1.py', when=time.strftime('%Y-%m-%d %H:%M:%S'),
                seconds=round(time.time() - t0, 1), host=platform.platform(), numpy=np.__version__, Ms=Ms,
                orders=orders, coder_M=a.coder_M, source='McMaster IPIX radar, Dartmouth 1993 staring files')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=meta, rows=rows), open(a.out, 'w'), indent=1)
    print('wrote', a.out, f"({meta['seconds']} s, {len(rows)} cases)")


if __name__ == '__main__':
    main()
