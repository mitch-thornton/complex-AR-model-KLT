#!/usr/bin/env python3
# ---- header:begin ----
# File: python/run_radar_rd_v2.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: RADIal fast-time windows: transform coders, rate and distortion
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Operational rate and distortion of three transform coders on held-out radar fast-time windows.

The AR(p) model is fitted on the first half of the frames at the order the held-out likelihood selected
(read from results/radar_orders_v1.json, or --order). Each basis U (the exact KLT of the fitted window, the
unitary DFT and the DCT-II) codes the held-out windows coefficient by coefficient: for a target distortion
theta every coefficient whose model variance g_k exceeds theta gets distortion d_k = theta and is quantized by
a uniform quantizer on its real and imaginary parts with step sqrt(6 d_k); the others are not sent. This is
the reverse water-filling allocation, set from the fitted model only. The rate is the empirical entropy of the
quantizer indices of each coefficient over the held-out windows, real and imaginary parts separately, with
the Miller-Madow correction; the distortion is the mean squared error per complex sample, measured on the
held-out windows, in dB relative to their mean power.

Version 2 also reports, for each basis, what decides the excess at high rate on the recorded windows: the
empirical variances e_k of its coefficients on the held-out windows, through the Gaussian high-resolution
formula 10 log10 of the ratio of geometric means, and the measured rate difference at equal distortion at the
lowest distortion all coders reach. Gaps are given against the KLT coder and against the Fourier coder. A fourth
coder, the eigenvectors of the sample covariance of the fitting windows with their sample eigenvalues as the
allocation variances, is run as a reference that does not assume the AR model.

The script also stores the fitted spectral density at that order, its mirror image and their average, which
the concept figure of the real-basis floor draws, and the high-resolution prediction of each gap,
10 log10(e) D(R || K_U) / M dB at equal rate and D(R || K_U) / (M ln 2) bits at equal distortion.

Usage:
  python3 python/run_radar_rd_v2.py --zip <RECORD@....zip> --library python [--out results]
  python3 python/run_radar_rd_v2.py --synthetic --out /tmp/x       (a complex AR(3) stand-in, for testing)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_radar_orders_v1 as P                     # noqa: E402

NSPEC = 512                                         # points of the stored spectrum on [0, pi]


def entropy_bits(q):
    """Plug-in entropy in bits of an integer sample, with the Miller-Madow correction."""
    vals, cnt = np.unique(q, return_counts=True)
    n = q.size
    pr = cnt / n
    return float(-np.sum(pr * np.log2(pr)) + (len(vals) - 1) / (2.0 * n * np.log(2.0)))


def code_curve(C, g, thetas):
    """Rate (bits per complex sample) and distortion (mean |error|^2 per complex sample) for each theta."""
    n, M = C.shape
    rates, dists = [], []
    for th in thetas:
        act = g > th
        R = 0.0
        err = np.sum(np.abs(C[:, ~act]) ** 2)
        if np.any(act):
            step = np.sqrt(6.0 * th)
            Ca = C[:, act]
            qr = np.round(Ca.real / step)
            qi = np.round(Ca.imag / step)
            err += np.sum((Ca.real - qr * step) ** 2 + (Ca.imag - qi * step) ** 2)
            for k in range(Ca.shape[1]):
                R += entropy_bits(qr[:, k]) + entropy_bits(qi[:, k])
        rates.append(R / M)
        dists.append(err / (n * M))
    return np.array(rates), np.array(dists)


def gap_at(rate_ref, d_ref, rate_b, d_b, r0):
    """Distortion of basis b minus that of the reference, in dB, at rate r0, by interpolation in the rate."""
    def at(r, d):
        o = np.argsort(r)
        return np.interp(r0, r[o], 10 * np.log10(d[o]))
    return float(at(rate_b, d_b) - at(rate_ref, d_ref))


def rate_at(rate, d_db, d0):
    """Rate in bits per complex sample at distortion d0 (dB), by interpolation in the distortion."""
    o = np.argsort(d_db)
    return float(np.interp(d0, np.asarray(d_db)[o], np.asarray(rate)[o]))


def gm_db(e):
    """10 log10 of the geometric mean of positive variances."""
    return float(10 * np.mean(np.log10(np.maximum(e, 1e-300))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='')
    ap.add_argument('--library', default='')
    ap.add_argument('--out', default='results')
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--subsample', type=int, default=8)
    ap.add_argument('--order', type=int, default=0)
    ap.add_argument('--synthetic', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    M = a.window
    if a.synthetic:
        rng = np.random.default_rng(1)
        coef0 = np.poly([0.85 * np.exp(0.6j), 0.7 * np.exp(-1.9j), 0.5 * np.exp(2.5j)])[1:]
        R0 = P.ar_covariance(coef0, 1.0, M)
        L0 = np.linalg.cholesky(R0)
        Z = (rng.standard_normal((4096, M)) + 1j * rng.standard_normal((4096, M))) / np.sqrt(2)
        rows = Z @ L0.T
        fit, test = rows[:2048], rows[2048:]
        source = 'synthetic complex AR(3)'
    else:
        if not a.zip:
            raise SystemExit('give --zip or --synthetic')
        frames = P.read_frames(a.zip, a.frames)
        half = len(frames) // 2
        fit = P.windows(frames[:half], M)[::a.subsample]
        test = P.windows(frames[half:], M)[::a.subsample]
        source = os.path.basename(a.zip)
    order = a.order
    if order <= 0:
        fn = os.path.join(a.out, 'radar_orders_v1.json')
        order = json.load(open(fn))['best_order'] if (os.path.exists(fn) and not a.synthetic) else 3
    r = P.acf(fit, order)
    coef, v = P.levinson(r, order)
    R = P.ar_covariance(coef, v, M)
    ev, U = np.linalg.eigh(R)
    Tklt, gklt, from_lib = U.conj().T, ev, False
    if a.library:
        lib = P.load_library(a.library)
        try:
            Tl, mul = P.klt_from_library(lib, coef, v, M)
            chk = P.library_check(Tl, mul, R)
            if chk['ok']:
                Tklt, gklt, from_lib = Tl, mul, True
        except ValueError:
            pass
    bases = {'klt': (Tklt, np.real(gklt))}
    for name, T in (('dft', P.dft_matrix(M)), ('dct', P.dct2_matrix(M))):
        bases[name] = (T, np.real(np.diag(T @ R @ T.conj().T)))
    Rs = (fit.T @ fit.conj()) / len(fit)              # sample covariance of the fitting windows, E[x x^H]
    es, Us = np.linalg.eigh(Rs)
    bases['sample'] = (Us.conj().T, np.maximum(es, 0.0))
    power = float(np.mean(np.abs(test) ** 2))
    gall = np.concatenate([b[1] for b in bases.values()])
    thetas = np.logspace(np.log10(gall.max() * 0.5), np.log10(power * 10 ** (-40 / 10)), 28)
    curves, pred, emp = {}, {}, {}
    for name, (T, g) in bases.items():
        C = test @ T.T
        rr, dd = code_curve(C, g, thetas)
        curves[name] = dict(rate=rr.tolist(), dist_db=(10 * np.log10(dd / power)).tolist())
        emp[name] = gm_db(np.mean(np.abs(C) ** 2, axis=0))
        if name in ('dft', 'dct'):
            kl = P.kl_per_sample(R, T, g)
            pred[name] = dict(nats=kl, db=10 * np.log10(np.e) * kl, bits=kl / np.log(2))
    pred['klt'] = dict(nats=0.0, db=0.0, bits=0.0)
    gaps, gaps_dft, hr = {}, {}, {}
    rates0 = (1.0, 2.0, 3.0, 4.0)
    for ref, store, names in (('klt', gaps, ('dft', 'dct', 'sample')), ('dft', gaps_dft, ('klt', 'dct', 'sample'))):
        rk, dk = np.array(curves[ref]['rate']), 10 ** (np.array(curves[ref]['dist_db']) / 10)
        for name in names:
            rb, db = np.array(curves[name]['rate']), 10 ** (np.array(curves[name]['dist_db']) / 10)
            store[name] = {f'{r0:g}': gap_at(rk, dk, rb, db, r0) for r0 in rates0}
    d0 = max(min(curves[n]['dist_db']) for n in curves) + 0.5   # lowest distortion every coder reaches
    for name in curves:
        hr[name] = rate_at(curves[name]['rate'], curves[name]['dist_db'], d0)
    hr_bits = {name: {'vs_klt': hr[name] - hr['klt'], 'vs_dft': hr[name] - hr['dft']} for name in curves}
    emp_db = {name: {'vs_klt': emp[name] - emp['klt'], 'vs_dft': emp[name] - emp['dft']} for name in curves}
    # spectrum, its mirror and the even part on [0, pi]
    nfft = 2 * NSPEC
    w = np.zeros(nfft, complex)
    w[0] = 1.0
    w[1:order + 1] = coef
    S = v / np.abs(np.fft.fft(w)) ** 2
    Sm = np.roll(S[::-1], 1)
    Se = 0.5 * (S + Sm)
    k = np.arange(NSPEC + 1)
    gap_real, jensen = P.real_basis_floor(R, coef, v)
    out = dict(source=source, order=order, coef_re=np.real(coef).tolist(), coef_im=np.imag(coef).tolist(), var=v,
               klt_from_library=from_lib, power=power, thetas=thetas.tolist(), curves=curves, predicted=pred,
               gaps_db=gaps, gaps_vs_dft_db=gaps_dft, highrate_dist_db=d0, highrate_bits=hr_bits,
               empirical_gm_db=emp_db, gap_real=gap_real, jensen=jensen,
               spectrum=dict(omega_over_pi=(2.0 * k / nfft).tolist(), S=S[k].tolist(), S_mirror=Sm[k].tolist(),
                             S_even=Se[k].tolist()),
               meta=dict(when=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0, 1),
                         numpy=np.__version__, python=sys.version.split()[0], window=M, frames=a.frames,
                         subsample=a.subsample, fit_rows=int(len(fit)), test_rows=int(len(test)),
                         host=os.uname().sysname + ' ' + os.uname().machine))
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, 'radar_rd_v2.json')
    json.dump(out, open(fn, 'w'), indent=1)
    print(f'order {order}, KLT from library: {from_lib}, {len(test)} held-out windows')
    for name in ('dft', 'dct', 'sample'):
        print(f"  {name} vs KLT: measured gap at 1/2/3/4 bits " + ' '.join(f"{gaps[name][r]:+.2f}" for r in ('1', '2', '3', '4'))
              + (f" dB; model prediction {pred[name]['db']:.2f} dB" if name in pred else ' dB')
              + f"; empirical-variance prediction {emp_db[name]['vs_klt']:+.2f} dB; high-rate {hr_bits[name]['vs_klt']:+.3f} bits")
    for name in ('klt', 'dct', 'sample'):
        print(f"  {name} vs Fourier: at 1/2/3/4 bits " + ' '.join(f"{gaps_dft[name][r]:+.2f}" for r in ('1', '2', '3', '4'))
              + f" dB; empirical-variance prediction {emp_db[name]['vs_dft']:+.2f} dB; high-rate {hr_bits[name]['vs_dft']:+.3f} bits")
    print(f'  real-basis floor {gap_real:.3f} nats per sample, J {jensen:.3f}')
    print(f'wrote {fn} ({out["meta"]["seconds"]} s)')


if __name__ == '__main__':
    main()
