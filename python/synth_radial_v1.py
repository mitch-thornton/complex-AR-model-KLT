# ---- header:begin ----
# File: python/synth_radial_v1.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Synthetic radar scenes, clean and impaired, and the coder comparison on them
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Synthetic radar fast-time windows in the form of the RADIal recording, clean and with one impairment at a time.

Each window is the dechirped (beat) signal of one chirp at one receiver: M = 512 complex samples of a sum of
point scatterers, each a complex sinusoid at a normalized beat frequency f = R / R_max in (0, 1) with a phase that
is independent from window to window (Doppler and angle), plus circular white noise. The scene has

  clutter   N_c scatterers with range spread over the whole window, amplitude proportional to 1 / R^2 times a
            log-normal reflectivity (6 dB spread), so near range dominates and the spectrum falls with frequency
  targets   N_t stronger scatterers (20 dB more reflectivity) at ranges uniform in the first 60 percent
  noise     at a level that puts the weakest clutter near the noise floor (about 60 dB below the strongest return)

Every scatterer frequency is off the DFT grid. The fitting windows and the test windows are drawn from the same
scene unless an impairment changes it. The impairments, each added alone to the clean scene and then all together:

  move      the scene of the test windows is the fitting scene with every scatterer moved by a normal draw of
            standard deviation 3 range bins (vehicles moving between frames)
  leak      a fixed-phase component, identical in every window: transmit-to-receive leakage at 0.002 and 0.006 of
            the unambiguous range, 10 dB above the strongest scatterer
  transient a start-of-chirp settling a exp(-n / 4) at the beginning of every window, with a random amplitude
            20 dB above the strongest scatterer and random phase
  iq        I/Q imbalance, x -> mu x + nu conj(x), with gain error 5 percent and phase error 3 degrees
  dc        the per-frame mean removal of the reading chain applied to the synthetic frames (the mean over samples
            and chirps), which the real windows have had

With --psd results/rd_diag_v1.json the scene is matched to the recording instead (the "matched" scene): its
second-order statistics follow the Hann-windowed periodogram of the RADIal fitting windows, as a dense set of
off-grid scatterers (one per cell of the 4M grid above the floor, power equal to the excess of the periodogram over
its floor times the cell width) plus white noise at the floor. That is a clean, stationary, synthesized version of
the RADIal windows with the same spectrum. The impairments are then scaled to the mean window power: leakage at half
of it, the transient at ten times it at the first sample.

For each variant the order is selected by held-out likelihood over the candidate orders, and the coders are
compared at the selected order and at p = 3 (rdcore_v1.evaluate).

Usage: python3 python/synth_radial_v1.py [--psd results/rd_diag_v1.json] [--out results/synth_rd_v1.json]
       [--rows 2048] [--seed 7] [--orders 1,2,3,4,6,8,12,16] [--variants clean,move,leak,transient,iq,dc,all]
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdcore_v1 as C                               # noqa: E402

M = 512


def scene(rng, n_c=200, n_t=8):
    fc = rng.uniform(0.01, 0.98, n_c)
    ac = 10 ** (rng.normal(0, 6, n_c) / 20) / (fc / 0.01) ** 2
    ft = rng.uniform(0.03, 0.6, n_t)
    at = 10 ** ((20 + rng.normal(0, 6, n_t)) / 20) / (ft / 0.01) ** 2
    return np.concatenate([fc, ft]), np.concatenate([ac, at])


def matched_scene(rng, psd):
    fr = np.asarray(psd['freq'])
    S = np.asarray(psd['S'])
    df = fr[1] - fr[0]
    ex = S - psd['floor']
    keep = ex > 0.5 * psd['floor']
    f = (fr[keep] + rng.uniform(-0.5, 0.5, keep.sum()) * df) % 1.0
    a = np.sqrt(ex[keep] * df)
    return f, a, float(np.sqrt(psd['floor']))


def windows(rng, f, a, n, noise):
    t = np.arange(M)
    S = np.exp(2j * np.pi * np.outer(f, t))                       # scatterers x samples
    Ph = np.exp(2j * np.pi * rng.uniform(0, 1, (n, len(f)))) * a[None, :]
    X = Ph @ S
    X += noise * (rng.standard_normal((n, M)) + 1j * rng.standard_normal((n, M))) / np.sqrt(2)
    return X


def make(variant, rng, rows, psd=None):
    if psd is None:
        f, a = scene(rng)
        amax = a.max()
        noise = amax * 10 ** (-60 / 20)
        lk_amp, tr_amp = amax * 10 ** (10 / 20), amax * 10 ** (20 / 20)
    else:
        f, a, noise = matched_scene(rng, psd)
        pw = float(np.sum(a ** 2) + noise ** 2)
        lk_amp, tr_amp = np.sqrt(0.5 * pw), np.sqrt(10 * pw)
    fit = windows(rng, f, a, rows, noise)
    ftest = f.copy()
    if variant in ('move', 'all'):
        ftest = np.clip(f + rng.normal(0, 3.0 / M, len(f)), 0.005, 0.995)
    test = windows(rng, ftest, a, rows, noise)
    t = np.arange(M)
    if variant in ('leak', 'all'):
        lk = lk_amp * (np.exp(2j * np.pi * 0.002 * t + 0.4j) + 0.5 * np.exp(2j * np.pi * 0.006 * t + 1.9j))
        fit = fit + lk[None, :]
        test = test + lk[None, :]
    if variant in ('transient', 'all'):
        tr = np.exp(-t / 4.0)
        for X in (fit, test):
            amp = tr_amp * rng.uniform(0.5, 1.0, len(X)) * np.exp(2j * np.pi * rng.uniform(0, 1, len(X)))
            X += amp[:, None] * tr[None, :]
    if variant in ('iq', 'all'):
        g, ph = 0.05, np.deg2rad(3.0)
        mu = 0.5 * (1 + (1 + g) * np.exp(-1j * ph))
        nu = 0.5 * (1 - (1 + g) * np.exp(1j * ph))
        fit = mu * fit + nu * np.conj(fit)
        test = mu * test + nu * np.conj(test)
    if variant in ('dc', 'all'):
        for X in (fit, test):                       # frames of 256 windows, mean over samples and windows removed
            for k in range(0, len(X), 256):
                X[k:k + 256] -= X[k:k + 256].mean()
    return fit, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  'results', 'synth_rd_v1.json'))
    ap.add_argument('--rows', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--orders', default='1,2,3,4,6,8,12,16')
    ap.add_argument('--variants', default='clean,move,leak,transient,iq,dc,all')
    ap.add_argument('--psd', default='')
    a = ap.parse_args()
    orders = [int(x) for x in a.orders.split(',')]
    psd = json.load(open(a.psd))['psd'] if a.psd else None
    kinds = [('generic', None)] + ([('matched', psd)] if psd else [])
    t0 = time.time()
    res = {}
    for kind, ps in kinds:
      for var in a.variants.split(','):
        rng = np.random.default_rng(a.seed)          # the same scene for every variant
        fit, test = make(var, rng, a.rows, ps)
        var = f'{kind}_{var}'
        best, ll = C.select_order(fit, test, orders)
        ev = {'selected': C.evaluate(fit, test, best)}
        if best != 3:
            ev['p3'] = C.evaluate(fit, test, 3)
        ev['selected_order'] = best
        ev['loglik_by_order'] = ll
        ev['profile'] = C.variance_profile(fit, test, best)
        res[var] = ev
        s = ev['selected']
        print(f"{var:18s} order {best:2d}: model KLT vs Fourier  empirical {s['emp_db']['klt']:+.2f} dB, coder "
              + ' '.join(f"{s['coder_db']['klt'][r]:+.2f}" for r in ('2', '3', '4'))
              + f" dB, model {s['model_db']['klt']:+.3f} dB | DCT-II empirical {s['emp_db']['dct']:+.2f} dB, model "
              f"{s['model_db']['dct']:+.2f} dB | sample KLT {s['emp_db']['sample']:+.2f} dB", flush=True)
    meta = dict(script='python/synth_radial_v1.py', when=time.strftime('%Y-%m-%d %H:%M:%S'),
                seconds=round(time.time() - t0, 1), host=platform.platform(), numpy=np.__version__,
                rows=a.rows, seed=a.seed, orders=orders, M=M)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=meta, variants=res), open(a.out, 'w'), indent=1)
    print('wrote', a.out, f'({meta["seconds"]} s)')


if __name__ == '__main__':
    main()
