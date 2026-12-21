# ---- header:begin ----
# File: python/rdcore_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Shared evaluation of the transform coders
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Shared evaluation of the transform coders for the diagnostic and synthetic runs.

evaluate(fit, test, order) fits a complex AR(order) model to the fitting windows by the Yule-Walker equations,
forms the exact KLT of the model window (dense eigendecomposition), and compares it with the unitary DFT, the
DCT-II and the eigenbasis of the sample covariance of the fitting windows on the held-out windows:

  emp_db      10 log10 of the geometric mean of the empirical coefficient variances on the held-out windows,
              relative to the DFT: the Gaussian high-resolution excess distortion of each coder over the
              Fourier coder (negative means better than Fourier)
  model_db    the same predicted by the fitted model alone, 10 log10(e) D(R || K_U) / M relative to the DFT
  coder_db    the measured distortion of each coder over the Fourier coder at 2, 3 and 4 bits per complex
              sample (reverse water-filling on the allocation variances, uniform quantizers, empirical entropy
              of the indices), when coder=True
  loglik      the mean held-out log-likelihood per sample of the fitted model (for order selection)

select_order(fit, test, orders) picks the order with the largest held-out log-likelihood, as the radar
experiment does (run_radar_orders_v1.py).
"""
import numpy as np

import run_radar_orders_v1 as P
import run_radar_rd_v2 as RD


def fit_model(fit, order, M):
    r = P.acf(fit, order)
    coef, v = P.levinson(r, order)
    R = P.ar_covariance(coef, v, M)
    ev, U = np.linalg.eigh(R)
    return coef, v, R, U.conj().T, np.maximum(ev, 1e-300)


def heldout_loglik(fit, test, order):
    M = fit.shape[1]
    _, _, _, T, g = fit_model(fit, order, M)
    return float(np.mean(P.loglik(T, g, test)))


def select_order(fit, test, orders):
    ll = {int(p): heldout_loglik(fit, test, p) for p in orders}
    return max(ll, key=ll.get), ll


def evaluate(fit, test, order, coder=True, thetas_n=36):
    M = fit.shape[1]
    coef, v, R, Tk, gk = fit_model(fit, order, M)
    F, D = P.dft_matrix(M), P.dct2_matrix(M)
    Rs = (fit.T @ fit.conj()) / len(fit)
    es, Us = np.linalg.eigh(Rs)
    bases = {'klt': (Tk, gk),
             'dft': (F, np.real(np.diag(F @ R @ F.conj().T))),
             'dct': (D, np.real(np.diag(D @ R @ D.conj().T))),
             'sample': (Us.conj().T, np.maximum(es, 0.0))}
    coefs = {k: test @ T.T for k, (T, g) in bases.items()}
    emp = {k: RD.gm_db(np.mean(np.abs(C) ** 2, axis=0)) for k, C in coefs.items()}
    kl = {k: P.kl_per_sample(R, bases[k][0], bases[k][1]) for k in ('dft', 'dct')}
    out = dict(order=int(order), M=int(M), fit_rows=int(len(fit)), test_rows=int(len(test)),
               emp_db={k: emp[k] - emp['dft'] for k in emp},
               model_db={'klt': -10 * np.log10(np.e) * kl['dft'], 'dct': 10 * np.log10(np.e) * (kl['dct'] - kl['dft'])},
               loglik=float(np.mean(P.loglik(Tk, gk, test))))
    if coder:
        power = float(np.mean(np.abs(test) ** 2))
        gall = np.concatenate([b[1] for b in bases.values()])
        thetas = np.logspace(np.log10(gall.max() * 0.5), np.log10(power * 1e-7), thetas_n)
        curves = {}
        for k, (T, g) in bases.items():
            rr, dd = RD.code_curve(coefs[k], g, thetas)
            curves[k] = (rr, dd)
        rf, df = curves['dft']
        def gap(k, r0):
            rb = curves[k][0]
            if not (max(rf.min(), rb.min()) <= r0 <= min(rf.max(), rb.max())):
                return float('nan')                # the rate is outside a measured curve: no extrapolation
            return RD.gap_at(rf, df, rb, curves[k][1], r0)
        out['coder_db'] = {k: {f'{r0:g}': gap(k, r0) for r0 in (2.0, 3.0, 4.0)} for k in ('klt', 'dct', 'sample')}
    return out


def variance_profile(fit, test, order, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """Sorted empirical coefficient variances of the model KLT and the DFT on the held-out windows: the
    difference in dB at given quantiles of the sorted order (0 = strongest), and the share of the total
    log-variance difference carried by the weakest half."""
    M = fit.shape[1]
    _, _, _, Tk, _ = fit_model(fit, order, M)
    F = P.dft_matrix(M)
    ek = np.sort(np.mean(np.abs(test @ Tk.T) ** 2, axis=0))[::-1]
    ef = np.sort(np.mean(np.abs(test @ F.T) ** 2, axis=0))[::-1]
    d = 10 * np.log10(np.maximum(ek, 1e-300)) - 10 * np.log10(np.maximum(ef, 1e-300))
    q = {f'{x:g}': float(d[min(M - 1, int(x * M))]) for x in quantiles}
    tot = float(np.sum(d))
    weak = float(np.sum(d[M // 2:]))
    return dict(diff_db_at_quantile=q, weak_half_share=weak / tot if abs(tot) > 1e-12 else 0.0,
                dynamic_range_db_dft=float(10 * np.log10(ef[0] / max(ef[-1], 1e-300))))
