#!/usr/bin/env python3
# ---- header:begin ----
# File: python/run_radar_orders_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: RADIal fast-time windows: margins by AR order
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""The exact KLT of a fitted complex AR(p) model on fast-time windows of a 77 GHz FMCW radar (RADIal), by order.

Within one chirp the 512 analog-to-digital samples of the RADIal recording form a complex time series whose content
is a sum of beat-frequency sinusoids, one per target range, on a floor of receiver noise, transmit-to-receive leakage
and near-range clutter. The unit of data is one fast-time window per chirp and per receiver. AR(p) models are fitted
by the Yule-Walker equations to windows from the first half of the frames and scored on held-out windows from the
second half: for each basis the held-out circular complex Gaussian log-likelihood per sample under the diagonal model
the basis induces, compared with the closed-form prediction D(R || K_U) / M of the fitted model.

Three bases are scored: the exact KLT of the fitted model (built by the complex library, arpkltc.py, and checked
against a dense eigendecomposition), the unitary DFT, and the DCT-II. The radar's own range transform uses a Hamming
taper, which is not orthonormal and so is not part of a likelihood comparison. The script also records, per order,
the floor log det Re R - log det R that every real orthogonal basis concedes on complex data and its limit J.

Usage:
  python3 python/run_radar_orders_v1.py --zip <RECORD@....zip> --library python [--out results] [--frames 8] [--window 512]
"""
import argparse
import json
import os
import sys
import time
import zipfile

import numpy as np

NSAMP = 512          # analog-to-digital samples per chirp, the chain's range transform length
NCHIRP = 256         # chirps per frame
NRX_CHIP = 4         # receivers per chip, four chips in the recording
ORDERS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
LIB_TOL = 1e-6        # the complex cascade loses eigenvalue accuracy with order; beyond this the dense basis is used


def frame_bytes():
    return NSAMP * NRX_CHIP * NCHIRP * 2 * 2      # complex interleaved int16


def read_frames(zpath, nframes):
    """Decode the first nframes radar frames of one recording, streaming from inside the archive.

    The de-interleaving follows the reference chain: each chip's stream is read as interleaved
    real and imaginary int16, reshaped in Fortran order to (sample, receiver, chirp), and the four
    chips are concatenated along the receiver axis in the chain's order.
    """
    zf = zipfile.ZipFile(zpath)
    chans = {}
    for n in zf.namelist():
        for k in range(4):
            if f'radar_ch{k}.bin' in n:
                chans[k] = n
    if len(chans) != 4:
        raise SystemExit(f'expected four radar channels in the archive, found {sorted(chans)}')
    need = frame_bytes() * nframes
    raw = {}
    for k in range(4):
        with zf.open(chans[k]) as f:
            buf = f.read(need)
        if len(buf) < need:
            raise SystemExit(f'channel {k} holds {len(buf)} bytes, {need} wanted')
        raw[k] = np.frombuffer(buf, dtype='<i2')
    out = []
    per = NSAMP * NRX_CHIP * NCHIRP * 2
    for fi in range(nframes):
        parts = []
        for k in (3, 0, 1, 2):                      # the chain's chip order
            a = raw[k][fi * per:(fi + 1) * per]
            c = a[0::2].astype(np.float64) + 1j * a[1::2].astype(np.float64)
            parts.append(np.reshape(c, (NSAMP, NRX_CHIP, NCHIRP), order='F').transpose(0, 2, 1))
        out.append(np.concatenate(parts, axis=2))   # (sample, chirp, receiver)
    return out


def windows(frames, M):
    """Every fast-time window of a frame list as rows, one per chirp and receiver.

    The DC offset is removed per frame as the reference chain does, over samples and chirps.
    """
    rows = []
    for F in frames:
        F = F - F.mean(axis=(0, 1), keepdims=True)
        X = F[:M]                                   # (M, chirp, receiver)
        rows.append(X.reshape(M, -1).T)
    return np.concatenate(rows, axis=0)


def acf(rows, maxlag):
    """Averaged biased autocorrelation of the rows, lag 0 to maxlag."""
    n, M = rows.shape
    r = np.empty(maxlag + 1, complex)
    for l in range(maxlag + 1):
        r[l] = np.mean(np.sum(rows[:, l:] * np.conj(rows[:, :M - l]), axis=1)) / M
    return r


def levinson(r, p):
    """Levinson-Durbin for a complex autocorrelation sequence; returns coefficients and variance.

    The prediction is x[n] = -sum_k a[k] x[n-k], so the returned a excludes the leading one.
    """
    a = np.zeros(0, complex)
    v = float(np.real(r[0]))
    for k in range(1, p + 1):
        acc = r[k] + (np.dot(a, r[1:k][::-1]) if k > 1 else 0.0)
        if v <= 0:
            break
        g = -acc / v
        a = np.concatenate([a, [0.0]]) + g * np.concatenate([np.conj(a[::-1]), [1.0]]) if k > 1 \
            else np.array([g], complex)
        v = v * (1.0 - float(np.abs(g) ** 2))
        if v <= 0:
            break
    return a, max(v, 1e-300)


def ar_covariance(a, v, M, nfft=1 << 16):
    """Stationary covariance of a length-M window of the AR(p) process (a, v).

    The window of a stationary process is Toeplitz in its autocovariance, which is the inverse
    transform of the spectral density v / |1 + sum_k a_k exp(-i k w)|^2. Taking it this way rather
    than by truncating the precision matters: truncating gives the conditional model, whose first p
    samples carry the wrong variance, and a basis matched to that model is not matched to stationary
    data. nfft is taken well above M so the aliasing of the autocovariance is below the floor the
    likelihood can resolve.
    """
    p = len(a)
    w = np.zeros(nfft, complex)
    w[0] = 1.0
    w[1:p + 1] = a
    A = np.fft.fft(w)
    S = v / np.maximum(np.abs(A) ** 2, 1e-300)
    rho = np.fft.ifft(S)[:M]
    i = np.arange(M)
    d = i[:, None] - i[None, :]
    R = np.where(d >= 0, rho[np.abs(d)], np.conj(rho[np.abs(d)]))
    return (R + R.conj().T) / 2


def dft_matrix(M):
    n = np.arange(M)
    return np.exp(-2j * np.pi * np.outer(n, n) / M) / np.sqrt(M)


def dct2_matrix(M):
    n = np.arange(M)
    T = np.cos(np.pi * (n[:, None] + 0.5) * n[None, :] / M).T
    T[0] *= np.sqrt(1.0 / M)
    T[1:] *= np.sqrt(2.0 / M)
    return T.astype(complex)


def check_writable(out, name):
    """Fail before the compute rather than after it if the result file cannot be written.

    A file delivered through a file-transfer bridge can land owned by another user or without write
    permission, in which case the run would otherwise do all of its work and then lose it on the
    final open.
    """
    path = os.path.join(out, name)
    try:
        with open(path, 'a'):
            pass
    except OSError as e:
        raise SystemExit(
            f'cannot write {path}: {e}\n'
            f'  the existing file or its directory is not writable by this user.\n'
            f'  either remove it, or pass --out to a directory you own, for example\n'
            f'    mkdir -p out_local && ... --out out_local')


def load_library(path):
    """Put the reference implementation on the import path and return its complex module.

    The transform scored in this study is the operator the released code applies, built by feeding
    unit vectors through its own analysis routine. The dense eigendecomposition is kept beside it as a cross-check rather than
    as the thing being measured.
    """
    if path:
        sys.path.insert(0, os.path.abspath(path))
    import arpkltc                                   # noqa: E402
    return arpkltc


def klt_from_library(arpkltc, coef, v, M):
    """Analysis operator and model variances from the released complex path.

    The library carries phi with x_t = sum phi_k x_{t-k} + e_t, while this study carries a with
    A(z) = 1 + sum a_k z^-k, so phi = -a. Its `lam` is the eigenvalues of the precision and
    `mu = sigma2 / lam` is the covariance side, which is what a diagonal Gaussian model wants.
    """
    k = arpkltc.FastKLTC(-np.asarray(coef, complex), int(M), float(v))
    I = np.eye(M, dtype=complex)
    T = np.array([k.analysis(I[:, j]) for j in range(M)]).T
    return T, np.asarray(k.mu, float)


def library_check(T, mu, R):
    """How far the released operator is from being the eigenbasis of the model it was given.

    Three numbers, none of which depends on the data: departure from orthonormality, the off-diagonal
    mass the operator leaves in the model covariance, and the relative error of its variances against
    the eigenvalues. A row outside tolerance is reported rather than quietly scored.
    """
    M = R.shape[0]
    if not np.all(np.isfinite(T)):
        return dict(orth=float('nan'), offdiag=float('nan'), mu_rel=float('nan'), ok=False,
                    reason='the operator carries non-finite entries')
    orth = float(np.abs(T @ T.conj().T - np.eye(M)).max())
    D = T @ R @ T.conj().T
    off = float(np.abs(D - np.diag(np.diag(D))).max() / max(np.abs(np.diag(D)).max(), 1e-300))
    ev = np.linalg.eigvalsh(R)
    mur = float(np.abs(np.sort(mu) - np.sort(ev)).max() / max(ev.max(), 1e-300))
    ok = bool(orth < 1e-10 and mur < LIB_TOL)
    return dict(orth=orth, offdiag=off, mu_rel=mur, ok=ok,
                reason='' if ok else f'outside tolerance, mu relative error {mur:.2e}')


def loglik(T, var, rows):
    """Circular complex Gaussian log-likelihood per sample under the diagonal model in basis T."""
    c = rows @ T.T                      # (T x)_k for each row; conjugating T here would
    #                                   # break the match between the coefficients and var
    v = np.maximum(np.real(np.asarray(var, float)), 1e-300)
    M = rows.shape[1]
    quad = np.sum(np.abs(c) ** 2 / v, axis=1)
    const = np.sum(np.log(v)) + M * np.log(np.pi)
    return -(quad + const) / M


def kl_per_sample(R, T, var):
    """Closed-form likelihood gap per sample of the diagonal model in T against the truth R.

    The log-determinant is taken from the eigenvalues with a floor rather than from slogdet, which
    returns minus infinity on a numerically singular R and would carry an infinite prediction into
    the result file behind nothing more than a runtime warning. The floor is reported through
    `singular` so a caller can tell a floored row from a clean one.
    """
    M = R.shape[0]
    v = np.maximum(np.real(np.asarray(var, float)), 1e-300)
    Rt = T @ R @ T.conj().T
    tr = float(np.real(np.sum(np.diag(Rt) / v)))
    ev = np.linalg.eigvalsh((R + R.conj().T) / 2)
    floor = max(float(ev.max()), 1e-300) * 1e-300
    logdetR = float(np.sum(np.log(np.maximum(ev, floor))))
    return (tr - M + float(np.sum(np.log(v))) - logdetR) / M


def real_basis_floor(R, coef, v, nfft=1 << 16):
    """The real-basis floor: what every real orthogonal basis concedes on this window.

    Returns the per-sample log-determinant gap (log det Re R - log det R) / M, which is the exact
    divergence of the best real orthogonal diagonal model (the KLT of Re R), and its limit
    J = (1/2 pi) int log(S_e / S) with S_e the even part of the fitted spectral density.
    """
    M = R.shape[0]
    gap = (np.linalg.slogdet(np.real(R))[1] - np.linalg.slogdet(R)[1]) / M
    p = len(coef)
    w = np.zeros(nfft, complex)
    w[0] = 1.0
    w[1:p + 1] = coef
    S = v / np.maximum(np.abs(np.fft.fft(w)) ** 2, 1e-300)
    Sm = np.roll(S[::-1], 1)
    J = float(np.mean(np.log((S + Sm) / 2) - np.log(S)))
    return float(gap), J


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True, help='one RaDIal RECORD@....zip')
    ap.add_argument('--out', default='results')
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--library', default='',
                    help="path to the reference implementation's python directory")
    ap.add_argument('--subsample', type=int, default=8,
                    help='keep one window in this many, to hold the scoring set to a sane size; the '
                         'default matches part Q so the two score the same rows')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    check_writable(a.out, 'radar_orders_v1.json')
    t0 = time.time()
    M = a.window
    lib = None
    if a.library:
        lib = load_library(a.library)
        print(f'reference implementation: {lib.__file__}')
    else:
        print('no --library given; the dense route is scored and the released code is not exercised')

    frames = read_frames(a.zip, a.frames)
    half = len(frames) // 2
    fit = windows(frames[:half], M)[::a.subsample]
    test = windows(frames[half:], M)[::a.subsample]
    print(f'{len(frames)} frames, window {M}, fit rows {len(fit)}, held-out rows {len(test)}')

    maxlag = min(max(ORDERS), M - 1)      # a window of length M carries no lag beyond M-1
    r = acf(fit, maxlag)
    print(f'lag-0 power {float(np.real(r[0])):.4g}, '
          f'|r1|/r0 {float(np.abs(r[1]) / np.real(r[0])):.4f}, '
          f'|r2|/r0 {float(np.abs(r[2]) / np.real(r[0])):.4f}')

    # Two diagnostics that decide how to read the order sweep below.
    #
    # The first is how colored the floor is, as the dynamic range of the fitted spectral density.
    # The second is whether the machinery can register any gain here at all: the KLT of the fit
    # set's own sample covariance is the most favourable basis any covariance model could supply,
    # so if that loses on held-out data the comparison is limited by estimation rather than by the
    # transform. With M coordinates and this many rows the smallest sample eigenvalues are biased
    # low, which a KLT using them as variances is punished for and a smoother diagonal is not.
    diag = {}
    a8, v8 = levinson(r, max(1, min(8, M // 2 - 1, maxlag)))
    wz = np.zeros(4096, complex)
    wz[0] = 1.0
    wz[1:len(a8) + 1] = a8
    Sd = v8 / np.maximum(np.abs(np.fft.fft(wz)) ** 2, 1e-300)
    diag['dyn_range_db'] = float(10 * np.log10(Sd.max() / Sd.min()))
    diag['flatness'] = float(np.exp(np.mean(np.log(Sd))) / np.mean(Sd))
    diag['pole_max'] = float(np.abs(np.roots(np.concatenate([[1.0], a8]))).max())
    Rs = (fit.conj().T @ fit) / len(fit)
    Rs = (Rs + Rs.conj().T) / 2
    evs, Us = np.linalg.eigh(Rs)
    evs = np.maximum(evs, 1e-6 * evs.max())
    Tdft0 = dft_matrix(M)
    vds = np.real(np.diag(Tdft0 @ Rs @ Tdft0.conj().T))
    d_s, se_s = paired(loglik(Us.conj().T, evs, test), loglik(Tdft0, vds, test))
    diag['samplecov_klt_vs_dft'] = d_s
    diag['samplecov_klt_vs_dft_se'] = se_s
    diag['samplecov_predicted'] = kl_per_sample(Rs, Tdft0, vds)
    diag['rows_per_coordinate'] = float(len(fit) / M)
    print(f"  fitted floor: dynamic range {diag['dyn_range_db']:.1f} dB, "
          f"flatness {diag['flatness']:.3f}, largest pole {diag['pole_max']:.4f}")
    print(f"  sample-covariance KLT against the DFT on held-out rows: {d_s:+.4f} ({se_s:.4f}), "
          f"predicted {diag['samplecov_predicted']:.4f}, "
          f"{diag['rows_per_coordinate']:.1f} rows per coordinate")

    Tdft = dft_matrix(M)
    Tdct = dct2_matrix(M)
    rows = []
    for p in ORDERS:
        if p >= M // 2 or p > maxlag:
            continue
        coef, v = levinson(r, p)
        if len(coef) < p:
            print(f'  order {p}: Levinson stopped early, skipped')
            continue
        R = ar_covariance(coef, v, M)
        ev, U = np.linalg.eigh((R + R.conj().T) / 2)
        if ev.min() <= 0:
            print(f'  order {p}: model covariance not positive definite, skipped')
            continue
        Tklt = U.conj().T
        chk = None
        if lib is not None:
            try:
                Tlib, mulib = klt_from_library(lib, coef, v, M)
                chk = library_check(Tlib, mulib, R)
            except ValueError as e:
                # the released complex path needs M > 3p, stricter than the M > 2p of the proposition
                chk = dict(orth=None, offdiag=None, mu_rel=None, ok=False, reason=str(e))
            if chk['ok']:
                Tklt, ev = Tlib, mulib          # score the operator the implementation applies
            else:
                print(f"  order {p}: the released operator is {chk['reason']}; "
                      f'the dense route is scored for this row and the row is flagged')
        ll = {}
        ll['klt'] = loglik(Tklt, ev, test)
        ll['dft'] = loglik(Tdft, np.real(np.diag(Tdft @ R @ Tdft.conj().T)), test)
        ll['dct'] = loglik(Tdct, np.real(np.diag(Tdct @ R @ Tdct.conj().T)), test)
        d_dft, se_dft = paired(ll['klt'], ll['dft'])
        d_dct, se_dct = paired(ll['klt'], ll['dct'])
        pred_dft = kl_per_sample(R, Tdft, np.real(np.diag(Tdft @ R @ Tdft.conj().T)))
        pred_dct = kl_per_sample(R, Tdct, np.real(np.diag(Tdct @ R @ Tdct.conj().T)))
        pred_klt = kl_per_sample(R, Tklt, ev)
        gap_real, jensen = real_basis_floor(R, coef, v)
        rows.append(dict(p=p, drive_var=float(v),
                         ll_klt=float(np.mean(ll['klt'])), ll_dft=float(np.mean(ll['dft'])),
                         ll_dct=float(np.mean(ll['dct'])),
                         d_dft=d_dft, se_dft=se_dft, d_dct=d_dct, se_dct=se_dct,
                         pred_dft=pred_dft, pred_dct=pred_dct, pred_klt=pred_klt,
                         gap_real=gap_real, jensen=jensen,
                         ratio_dft=(d_dft / pred_dft) if pred_dft > 0 else None,
                         ratio_dct=(d_dct / pred_dct) if pred_dct > 0 else None,
                         library=chk, from_library=bool(chk and chk['ok'])))
        print(f'  p={p:3d}  KLT-DFT {d_dft:+.4f} ({se_dft:.4f})  predicted {pred_dft:.4f}'
              f'   KLT-DCT {d_dct:+.4f} ({se_dct:.4f})  predicted {pred_dct:.4f}'
              f'   KLT own {pred_klt:.2e}')

    best = max(rows, key=lambda q: q['ll_klt']) if rows else None
    out = dict(rows=rows, diagnostics=diag, best_order=(best['p'] if best else None),
               meta=dict(when=time.strftime('%Y-%m-%d %H:%M:%S'),
                         seconds=round(time.time() - t0, 1),
                         numpy=np.__version__, python=sys.version.split()[0],
                         zip=os.path.basename(a.zip), frames=a.frames, window=M,
                         subsample=a.subsample, fit_rows=int(len(fit)), test_rows=int(len(test)),
                         orders=ORDERS, library=(lib.__file__ if lib else None),
                         library_tol=LIB_TOL))
    with open(os.path.join(a.out, 'radar_orders_v1.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f"\nbest order by held-out likelihood: {out['best_order']}")
    print(f"wrote {a.out}/radar_orders_v1.json ({out['meta']['seconds']} s)")


if __name__ == '__main__':
    main()
