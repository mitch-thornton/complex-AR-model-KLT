# ---- header:begin ----
# File: python/compare_c_python.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Cross-check of the C and Python implementations
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Compare the C and Python implementations of the exact KLT of a complex AR(p) window.

For several complex AR models, including the AR(3) model fitted to the RADIal windows (results/radar_rd_v2.json), the
script runs c/klt_check and builds the Python transform (arpkltc.FastKLTC) with the same coefficients, and compares the
eigenvalues of the window covariance and the exact log-likelihood of a fixed test window. Both are compared with a
dense eigendecomposition of the covariance as well.

Usage (from the repository root, after `make -C c`): python3 python/compare_c_python.py
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import arpkltc                                      # noqa: E402


def test_window(M):
    n = np.arange(M)
    return np.exp(1j * (0.3 * n + 0.002 * n * n)) + 0.5 * np.exp(-0.7j * n)


def dense(phi, M, s2):
    R = arpkltc.covariance(phi, M, s2)
    ev = np.linalg.eigvalsh(R)
    x = test_window(M)
    sign, logdet = np.linalg.slogdet(R)
    ll = -(np.real(x.conj() @ np.linalg.solve(R, x)) + logdet + M * np.log(np.pi))
    return np.sort(ev), float(ll)


def main():
    exe = os.path.join(ROOT, 'c', 'klt_check')
    if not os.path.exists(exe):
        raise SystemExit('build the C program first: make -C c')
    cases = [('AR(1), pole 0.9 e^{0.5i}', [0.9 * np.exp(0.5j)], 1.0),
             ('AR(2), poles 0.8 e^{1.1i}, 0.6 e^{-0.4i}', list(-np.poly([0.8 * np.exp(1.1j), 0.6 * np.exp(-0.4j)])[1:]), 1.0)]
    fn = os.path.join(ROOT, 'results', 'radar_rd_v2.json')
    if os.path.exists(fn):
        d = json.load(open(fn))
        a = np.array(d['coef_re']) + 1j * np.array(d['coef_im'])
        cases.append((f"AR({d['order']}) fitted to the RADIal windows", list(-a), 1.0))
    worst = 0.0
    for name, phi, s2 in cases:
        for M in (64, 512):
            args = [exe, str(M), repr(s2)] + [f'{v:.17g}' for z in phi for v in (z.real, z.imag)]
            out = subprocess.run(args, capture_output=True, text=True, check=True).stdout.split()
            llc, muc = float(out[0]), np.array([float(v) for v in out[1:]])
            k = arpkltc.FastKLTC(np.array(phi, complex), M, s2)
            mup = np.sort(np.asarray(k.mu, float))
            llp = float(k.loglik(test_window(M)))
            evd, lld = dense(np.array(phi, complex), M, s2)
            e_cp = float(np.max(np.abs(muc - mup)) / mup.max())
            e_pd = float(np.max(np.abs(mup - evd)) / evd.max())
            l_cp = abs(llc - llp) / abs(llp)
            l_pd = abs(llp - lld) / abs(lld)
            worst = max(worst, e_cp, l_cp)
            print(f'{name:45s} M={M:3d}: eigenvalues C vs Python {e_cp:.1e}, Python vs dense {e_pd:.1e}; '
                  f'log-likelihood C vs Python {l_cp:.1e}, Python vs dense {l_pd:.1e}')
    print(f'largest relative difference between C and Python: {worst:.1e}')
    return 0 if worst < 1e-8 else 1


if __name__ == '__main__':
    sys.exit(main())
