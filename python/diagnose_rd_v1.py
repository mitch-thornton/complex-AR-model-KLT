# ---- header:begin ----
# File: python/diagnose_rd_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: RADIal fast-time windows: diagnosis of the model-KLT coder
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Why the coder on the exact KLT of the fitted model trails the Fourier coder on the RADIal windows.

Runs on the same windows as the coding experiment (run_radar_rd_v2.py: 8 frames, every 8th window,
first half of the frames to fit and second half to test, M = 512, order from results/radar_orders_v1.json) and
separates the candidate causes, each by a check that changes one thing:

  baseline     the comparison of run_radar_rd_v2.py (dense model KLT; the library KLT agrees with it to rounding)
  in_sample    the model fitted on the test windows themselves: removes any change of the scene between halves
  mean_removed the mean window of each receiver (estimated on the fitting windows) subtracted from both halves:
               removes components with the same phase in every chirp, such as transmit-to-receive leakage
  trim8, trim16  8 or 16 samples dropped from each end of every window (M = 496, 480): removes start- and
               end-of-chirp transients, where the border correction of the KLT acts
  orders       the empirical comparison (Gaussian high-resolution form) at orders 1, 2, 3, 4, 6, 8, 12, 16

and measures, on the held-out windows,

  improper     || E[x x^T] ||_F / || E[x x^H] ||_F after the receiver means are removed, the size of the
               pseudo-covariance an I/Q imbalance creates (zero for a proper signal)
  mean_share   the power of the mean window of each receiver over the mean window power
  edge_profile the mean power of each sample index over the windows, first and last 32 samples and the median of
               the middle half, which shows transients at the window ends
  halves_lsd   the log-spectral distance in dB between the fitting and the test windows (Hann periodograms)
  profile      sorted coefficient variances of the model KLT against the DFT, the difference at quantiles and the
               share of the total carried by the weakest half
  psd          the Hann-windowed averaged periodogram of the fitting windows on a 4M grid over [-1/2, 1/2) cycles
               per sample, and its floor, which synth_radial_v1.py uses to build a matched synthetic scene

Usage: python3 python/diagnose_rd_v1.py --zip <RECORD@....zip> [--out results/rd_diag_v1.json]
       python3 python/diagnose_rd_v1.py --npz <file with fit, test, rx_fit, rx_test> (for testing)
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_radar_orders_v1 as P                     # noqa: E402
import rdcore_v1 as C                               # noqa: E402

ORDERS = (1, 2, 3, 4, 6, 8, 12, 16)


def radial_windows(zpath, nframes, M, sub):
    """Windows as in run_radar_rd_v2.py, with the receiver index of each row (rows run chirp-major, receiver-minor)."""
    frames = P.read_frames(zpath, nframes)
    half = len(frames) // 2

    def rows(fr):
        X = P.windows(fr, M)
        nrx = fr[0].shape[2]
        rx = np.arange(len(X)) % nrx
        return X[::sub], rx[::sub]
    fit, rfit = rows(frames[:half])
    test, rtest = rows(frames[half:])
    return fit, test, rfit, rtest


def hann_psd(X, nfft):
    w = np.hanning(X.shape[1])
    w = w / np.sqrt(np.mean(w ** 2))
    S = np.mean(np.abs(np.fft.fft(X * w[None, :], n=nfft, axis=1)) ** 2, axis=0) / X.shape[1]
    return np.fft.fftshift(S), np.fft.fftshift(np.fft.fftfreq(nfft))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='')
    ap.add_argument('--npz', default='')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  'results', 'rd_diag_v1.json'))
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--subsample', type=int, default=8)
    ap.add_argument('--order', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    if a.npz:
        z = np.load(a.npz)
        fit, test, rfit, rtest = z['fit'], z['test'], z['rx_fit'], z['rx_test']
        source = os.path.basename(a.npz)
    else:
        fit, test, rfit, rtest = radial_windows(a.zip, a.frames, a.window, a.subsample)
        source = os.path.basename(a.zip)
    M = fit.shape[1]
    order = a.order
    if order <= 0:
        fn = os.path.join(os.path.dirname(a.out), 'radar_orders_v1.json')
        order = json.load(open(fn))['best_order'] if (os.path.exists(fn) and not a.npz) else 3
    out = dict(source=source, order=order, M=M, fit_rows=int(len(fit)), test_rows=int(len(test)), checks={})
    say = lambda name, e: print(f"  {name:13s} model KLT vs Fourier: empirical {e['emp_db']['klt']:+.2f} dB"
                                + (', coder ' + ' '.join(f"{e['coder_db']['klt'][r]:+.2f}" for r in ('2', '3', '4'))
                                   if 'coder_db' in e else '')
                                + f" dB; model {e['model_db']['klt']:+.3f} dB | DCT-II empirical {e['emp_db']['dct']:+.2f} dB"
                                f" | sample KLT {e['emp_db']['sample']:+.2f} dB", flush=True)
    e = C.evaluate(fit, test, order); out['checks']['baseline'] = e; say('baseline', e)
    e = C.evaluate(test, test, order); out['checks']['in_sample'] = e; say('in_sample', e)
    mf, mt = fit.copy(), test.copy()
    for r in np.unique(rfit):
        mu = fit[rfit == r].mean(axis=0)
        mf[rfit == r] -= mu
        mt[rtest == r] -= mu
    e = C.evaluate(mf, mt, order); out['checks']['mean_removed'] = e; say('mean_removed', e)
    for k in (8, 16):
        e = C.evaluate(fit[:, k:M - k], test[:, k:M - k], order)
        out['checks'][f'trim{k}'] = e
        say(f'trim{k}', e)
    out['orders'] = {}
    for p in ORDERS:
        e = C.evaluate(fit, test, p, coder=False)
        out['orders'][str(p)] = dict(emp_db=e['emp_db'], model_db=e['model_db'], loglik=e['loglik'])
    print('  orders: model KLT vs Fourier, empirical: '
          + ', '.join(f"p={p} {out['orders'][str(p)]['emp_db']['klt']:+.2f}" for p in ORDERS), flush=True)
    Rh = mt.T @ mt.conj() / len(mt)                 # centered by the receiver means, so a fixed component does
    Ph = mt.T @ mt / len(mt)                        # not count as impropriety
    out['improper'] = float(np.linalg.norm(Ph) / np.linalg.norm(Rh))
    pw = float(np.mean(np.abs(test) ** 2))
    shares = []
    for r in np.unique(rtest):
        mu = test[rtest == r].mean(axis=0)
        shares.append(float(np.mean(np.abs(mu) ** 2) / np.mean(np.abs(test[rtest == r]) ** 2)))
    out['mean_share'] = dict(per_receiver=shares, max=max(shares))
    prof = np.mean(np.abs(test) ** 2, axis=0) / pw
    mid = float(np.median(prof[M // 4:3 * M // 4]))
    out['edge_profile'] = dict(first32=(prof[:32] / mid).tolist(), last32=(prof[-32:] / mid).tolist(), middle_median=1.0,
                               max_first8=float(np.max(prof[:8]) / mid), max_last8=float(np.max(prof[-8:]) / mid))
    nfft = 4 * M
    Sf, fr = hann_psd(fit, nfft)
    St, _ = hann_psd(test, nfft)
    out['halves_lsd_db'] = float(np.sqrt(np.mean((10 * np.log10(Sf / St)) ** 2)))
    out['profile'] = C.variance_profile(fit, test, order)
    floor = float(np.percentile(Sf, 5))
    out['psd'] = dict(freq=fr.tolist(), S=Sf.tolist(), floor=floor,
                      dynamic_range_db=float(10 * np.log10(Sf.max() / floor)))
    print(f"  improper {out['improper']:.3f}; mean share max {out['mean_share']['max']:.3f}; edge power first 8 x"
          f"{out['edge_profile']['max_first8']:.2f}, last 8 x{out['edge_profile']['max_last8']:.2f} of the middle; "
          f"halves differ by {out['halves_lsd_db']:.2f} dB; PSD dynamic range {out['psd']['dynamic_range_db']:.1f} dB; "
          f"weakest half carries {100 * out['profile']['weak_half_share']:.0f} percent of the KLT-DFT log-variance gap",
          flush=True)
    out['meta'] = dict(script='python/diagnose_rd_v1.py', when=time.strftime('%Y-%m-%d %H:%M:%S'),
                       seconds=round(time.time() - t0, 1), host=platform.platform(), numpy=np.__version__,
                       frames=a.frames, subsample=a.subsample)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out, f"({out['meta']['seconds']} s)")


if __name__ == '__main__':
    main()
