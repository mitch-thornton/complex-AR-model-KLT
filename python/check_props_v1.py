#!/usr/bin/env python3
# ---- header:begin ----
# File: python/check_props_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Checks of the border structure on exact model covariances
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Numerical check of the border structure of complex AR windows and of the real-basis floor.

For each model and window length it computes, from the exact window covariance R:
  - the support and rank of the departure Delta = R^{-1} - C^{-1}, where C is the circulant whose
    eigenvalues are the spectral density on the M-point grid;
  - the divergence D(R || C) and the sum of h(mu_i) = -mu_i - log(1 - mu_i) over the eigenvalues of
    R_B Delta_B on the 2p border coordinates B, and the divergence of the best Fourier-diagonal model;
  - the closed form K_1 = 2|phi|^2/(1-|phi|^2) + log(1-|phi|^2) for a first-order model;
  - the log-determinant gap log det Re R - log det R that every real orthogonal basis concedes, the
    divergence of the DCT-II diagonal model, and the limit J = mean of log(S_e / S) with S_e the even
    part of the spectral density;
  - a direct check that the DCT-II diagonalizes a symmetric Toeplitz matrix plus its Hankel partner.
No data and no random numbers enter the model checks. Writes results/synthetic_checks_v1.json.

Usage: python3 python/check_props_v1.py [--quick] [--out results]
"""
import argparse
import json
import os
import time

import numpy as np

NFFT = 1 << 16


def spectrum(a, v, nfft=NFFT):
    p = len(a)
    w = np.zeros(nfft, complex)
    w[0] = 1.0
    w[1:p + 1] = a
    return v / np.abs(np.fft.fft(w)) ** 2


def window_cov(a, v, M):
    S = spectrum(a, v)
    rho = np.fft.ifft(S)[:M]
    i = np.arange(M)
    d = i[:, None] - i[None, :]
    R = np.where(d >= 0, rho[np.abs(d)], np.conj(rho[np.abs(d)]))
    return (R + R.conj().T) / 2, S


def dft(M):
    n = np.arange(M)
    return np.exp(-2j * np.pi * np.outer(n, n) / M) / np.sqrt(M)


def dct2(M):
    n = np.arange(M)
    T = np.cos(np.pi * (n[:, None] + 0.5) * n[None, :] / M).T
    T[0] *= np.sqrt(1.0 / M)
    T[1:] *= np.sqrt(2.0 / M)
    return T.astype(complex)


def divergence(R, T, var):
    """D(R || T^H diag(var) T) for a unitary T, circular complex convention (no factor 1/2)."""
    M = R.shape[0]
    Rt = T @ R @ T.conj().T
    return float(np.sum(np.real(np.diag(Rt)) / var) - M + np.sum(np.log(var))
                 - np.linalg.slogdet(R)[1])


def jensen_limit(S):
    Sm = np.roll(S[::-1], 1)
    return float(np.mean(np.log((S + Sm) / 2) - np.log(S)))


MODELS = {
    'complex AR(3)': dict(poles=[0.85 * np.exp(1j * 0.6), 0.7 * np.exp(-1j * 1.9),
                                 0.5 * np.exp(1j * 2.5)], v=1.0),
    'complex AR(1)': dict(poles=[0.8 * np.exp(1j * 0.7)], v=1.0),
    'real AR(2)': dict(poles=[0.9, 0.5], v=1.0),
}


def toeplitz_plus_hankel_check(M=33, seed=1):
    """Largest off-diagonal entry of C (T + H) C^T for a random symmetric Toeplitz T and its Hankel partner H.

    T has first column t, and H is the Hankel matrix with first column (t_1, ..., t_{M-1}, 0) and last column
    (0, t_{M-1}, ..., t_1). The DCT-II C diagonalizes T + H exactly, and ||H||_F^2 = 2 sum_m m t_m^2."""
    t = np.random.default_rng(seed).standard_normal(M)
    j = np.arange(M)
    T = t[np.abs(j[:, None] - j[None, :])]
    s = j[:, None] + j[None, :]
    tt = np.r_[t, 0.0]
    H = np.where(s <= M - 2, tt[np.minimum(s + 1, M)], tt[np.clip(2 * M - 1 - s, 0, M)])
    C = np.real(dct2(M))
    A = C @ (T + H) @ C.T
    off = float(np.abs(A - np.diag(np.diag(A))).max() / np.abs(A).max())
    nh = float(np.sum(H ** 2))
    return off, abs(nh - 2 * np.sum(np.arange(M) * t ** 2)) / nh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    lengths = [16, 64] if a.quick else [16, 32, 64, 128, 256, 512]
    t0 = time.time()
    out = dict(models={}, meta={})
    for name, m in MODELS.items():
        coef = np.poly(np.asarray(m['poles']))[1:]      # A(z) = 1 + sum coef_k z^-k
        p = len(coef)
        S = spectrum(coef, m['v'])
        rows = []
        for M in lengths:
            R, _ = window_cov(coef, m['v'], M)
            F = dft(M)
            k = np.arange(M)
            Sk = S[(k * NFFT) // M]
            C = F.conj().T @ np.diag(Sk) @ F
            Delta = np.linalg.inv(R) - np.linalg.inv(C)
            B = np.r_[0:p, M - p:M]
            off = np.abs(np.delete(np.delete(Delta, B, 0), B, 1)).max() / np.abs(Delta).max()
            rank = int(np.linalg.matrix_rank(Delta, tol=1e-9 * np.abs(Delta).max()))
            mu = np.linalg.eigvals(R[np.ix_(B, B)] @ Delta[np.ix_(B, B)])
            hsum = float(np.real(np.sum(-mu - np.log(1 - mu))))
            DC = divergence(R, F, Sk)
            vf = np.real(np.diag(F @ R @ F.conj().T))
            DF = divergence(R, F, vf)
            T = dct2(M)
            vc = np.real(np.diag(T @ R @ T.conj().T))
            Dct = divergence(R, T, vc)
            gap = float(np.linalg.slogdet(np.real(R))[1] - np.linalg.slogdet(R)[1])
            rows.append(dict(M=M, rank=rank, offB_rel=float(off), D_circ=DC, hsum=hsum,
                             ident_err=abs(DC - hsum) / max(abs(DC), 1e-300), D_fourier=DF,
                             D_dct=Dct, gap_real=gap))
        res = dict(p=p, poles=[[float(np.real(z)), float(np.imag(z))] for z in m['poles']],
                   rows=rows, jensen=jensen_limit(S))
        if p == 1:
            r = abs(m['poles'][0])
            res['K1'] = float(2 * r * r / (1 - r * r) + np.log(1 - r * r))
        out['models'][name] = res
    off, nerr = toeplitz_plus_hankel_check()
    out['toeplitz_plus_hankel'] = dict(M=33, offdiag_rel=off, hankel_norm_rel_err=nerr)
    print(f'DCT-II on Toeplitz plus Hankel: off-diagonal {off:.1e}, Hankel norm identity {nerr:.1e}')
    out['meta'] = dict(when=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0, 1),
                       numpy=np.__version__, quick=a.quick, lengths=lengths,
                       host=os.uname().sysname + ' ' + os.uname().machine)
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, 'synthetic_checks_v1' + ('_quick' if a.quick else '') + '.json')
    with open(fn, 'w') as f:
        json.dump(out, f, indent=1)
    for name, res in out['models'].items():
        print(name, 'J =', round(res['jensen'], 5), 'K1 =', res.get('K1'))
        for r in res['rows']:
            print(f"  M={r['M']:4d} rank={r['rank']} offB={r['offB_rel']:.1e} D(R||C)={r['D_circ']:.6f} "
                  f"sum h={r['hsum']:.6f} D_F={r['D_fourier']:.4f} gap/M={r['gap_real'] / r['M']:.5f} "
                  f"DCT/M={r['D_dct'] / r['M']:.5f}")
    print('wrote', fn)


if __name__ == '__main__':
    main()
