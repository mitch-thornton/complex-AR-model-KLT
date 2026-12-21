# ---- header:begin ----
# File: python/arpkltc.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Exact KLT of a complex AR(p) window: DFT core and Hermitian Cauchy stages
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""arpkltc: the fast Karhunen-Loeve transform of a complex autoregressive window.

This is the complex-data extension of Proposition 5 of arXiv:2611.11624. Theorem, proposition and corollary
numbers below refer to that paper. docs/MANUAL.md describes the use.

Two cases have to be separated, and which one applies is decided by the model and not by the data.

Real coefficients, complex data. The window covariance is real symmetric Toeplitz, so the construction of the
paper applies unchanged and the transform is real. A complex window is transformed by applying it to the real
and imaginary parts, at the cost of the real transform. FastKLTC takes this path automatically.

Complex coefficients. The window covariance is Hermitian Toeplitz and is no longer real symmetric, so the
symbol c(omega) = |a(e^{-i omega})|^2 is no longer even in omega. The reversal no longer commutes with the
precision; what commutes is the conjugate reversal x -> J conj(x), which is antilinear and so gives no linear
block decomposition. The matched group is therefore the cyclic group of order M rather than the dihedral group,
the core is the DFT rather than the two half-length cosine transforms, and the parity fold is unavailable.

In that case the construction is

1. DFT core. The circulant of the symbol is diagonalized by the unitary DFT with diagonal c(2 pi j / M),
   j = 0 .. M-1, so the core costs O(M log M) through an FFT.
2. Border correction. The circulant minus sigma^2 Q is supported entirely on the index set of the first p and
   last p positions, so it has rank at most 2p. Its 2p by 2p block carries the wrap-around of the banded
   Toeplitz part together with the two corner blocks of Theorem 1.
3. Cauchy stages. Eigendecomposing that 2p by 2p Hermitian block turns the correction into 2p successive
   Hermitian rank-one updates of a real diagonal, each a secular problem whose eigenvectors are Cauchy vectors.

The price of losing the fold is visible in the count: 2p stages on a grid of length M, against p stages on each
of two grids of length M/2 in the real case, so about four times the work for the same p, before the cost of
complex arithmetic. The eigenvalue bound of Corollary 1 carries over with the rank bound 2p unchanged, since the rank is
the same object, but the interlacing is now against the DFT grid and not the DCT-II grid.

Cost. Design O(p^2 M^2), one application O(p M^2) with the dense Cauchy stages, O(M) memory per stage in
generator form. The core alone is O(M log M)."""
import numpy as np

from cauchy import rank_one_stage

__all__ = ['coef_vector', 'symbol_coefficients', 'symbol', 'autocovariance', 'covariance',
           'precision_symbol_matrix', 'circulant_symbol_matrix', 'corner_block', 'border_block',
           'dft_grid', 'symbol_range', 'accuracy_estimate', 'covariance2d', 'FastKLTC', 'FastKLTC2D']


# ---------------------------------------------------------------- model
def coef_vector(phi):
    """a = (1, -phi_1, ..., -phi_p), complex."""
    return np.concatenate(([1.0 + 0.0j], -np.asarray(phi, complex)))


def symbol_coefficients(phi):
    """c_0, ..., c_p with c_d = sum_k conj(a_k) a_{k+d}; c_{-d} = conj(c_d)."""
    a = coef_vector(phi)
    p = a.size - 1
    return np.array([np.vdot(a[:p + 1 - d], a[d:]) for d in range(p + 1)])


def symbol(phi, omega):
    """c(omega) = |a(e^{-i omega})|^2, real and nonnegative, even in omega only for real coefficients."""
    a = coef_vector(phi)
    k = np.arange(a.size)
    scalar = np.ndim(omega) == 0
    w = np.atleast_1d(np.asarray(omega, float))
    val = np.abs(np.exp(-1j * np.outer(w, k)) @ a) ** 2
    return float(val[0]) if scalar else val


def dft_grid(phi, M):
    """c(2 pi j / M), j = 0 .. M-1, the diagonal the DFT core produces."""
    return symbol(phi, 2.0 * np.pi * np.arange(M) / M)


def symbol_range(phi, M):
    """max c(omega) / min c(omega) over the DFT grid of a window of length M.

    The complex-coefficient route carries the border correction through 2p stages on the DFT grid, so the
    cancellation it has to survive is set by the spread of the grid values. This is the complex counterpart
    of arpklt.symbol_range, on the grid this route actually uses, and the cosine-grid version would be the
    wrong one here. See docs/CASCADE-CONDITIONING.md."""
    g = np.asarray(dft_grid(phi, M), float)
    lo = float(np.min(g))
    return float('inf') if lo <= 0.0 else float(np.max(g)) / lo


def accuracy_estimate(phi, M):
    """symbol_range times the machine epsilon, a relative accuracy to expect of the cascade.

    On the fitted models tested this sits within a factor of two of the measured
    eigenvalue error up to order thirty-two. A figure at or above one says to use a dense
    eigendecomposition of the window covariance instead."""
    return symbol_range(phi, M) * float(np.finfo(float).eps)


def autocovariance(phi, M, sigma2=1.0):
    """r_0 .. r_{M-1} with r_k = E[x_t conj(x_{t-k})], from the p by p state covariance.

    The state covariance P = A P A^H + sigma^2 e_1 e_1^H of the companion form is solved exactly as a linear
    system of size p^2, which gives r_0 .. r_{p-1}; the rest follow from r_k = sum_j phi_j r_{k-j}."""
    phi = np.atleast_1d(np.asarray(phi, complex))
    p = phi.size
    A = np.zeros((p, p), complex)
    A[0] = phi
    if p > 1:
        A[1:, :-1] = np.eye(p - 1)
    rhs = np.zeros((p, p), complex)
    rhs[0, 0] = sigma2
    Pv = np.linalg.solve(np.eye(p * p) - np.kron(A.conj(), A), rhs.reshape(-1, order='F'))
    P = Pv.reshape((p, p), order='F')
    r = np.zeros(max(M, p + 1), complex)
    r[:p] = P[0, :p]
    for k in range(p, max(M, p + 1)):
        r[k] = np.dot(phi, r[k - 1 - np.arange(p)])
    return r[:M]


def covariance(phi, M, sigma2=1.0):
    """The Hermitian Toeplitz window covariance R with R[i, j] = r_{i-j}."""
    r = autocovariance(phi, M, sigma2)
    i = np.arange(M)
    dif = i[:, None] - i[None, :]
    return np.where(dif >= 0, r[np.abs(dif)], np.conj(r[np.abs(dif)]))


def corner_block(phi):
    """The p by p top-left block of sigma^2 Q, sum_{s <= min(u, v)} a_{u-s} conj(a_{v-s}).

    It is the truncation of the Toeplitz value c_{u-v} that keeps only the terms available inside the window.
    The bottom-right block is its conjugate reversed in both indices."""
    a = coef_vector(phi)
    p = a.size - 1
    return np.array([[sum(a[u - s] * np.conj(a[v - s]) for s in range(min(u, v) + 1))
                      for v in range(p)] for u in range(p)])


def precision_symbol_matrix(phi, M, sigma2=1.0):
    """sigma^2 Q: the banded Hermitian Toeplitz matrix of the symbol with the two p by p corner blocks."""
    c = symbol_coefficients(phi)
    p = c.size - 1
    i = np.arange(M)
    dif = i[:, None] - i[None, :]
    Q = np.zeros((M, M), complex)
    for d in range(-p, p + 1):
        Q[dif == d] = c[d] if d >= 0 else np.conj(c[-d])
    k = corner_block(phi)
    Q[:p, :p] = k
    Q[M - p:, M - p:] = np.conj(k[::-1, ::-1])
    return Q / sigma2


def circulant_symbol_matrix(phi, M):
    """The circulant of the symbol, entry (i, j) equal to c_{(i-j) mod M}, diagonalized by the DFT."""
    c = symbol_coefficients(phi)
    p = c.size - 1
    cc = np.zeros(M, complex)
    for d in range(p + 1):
        cc[d] = c[d]
        if d:
            cc[M - d] = np.conj(c[d])
    i = np.arange(M)
    return cc[(i[:, None] - i[None, :]) % M]


def border_block(phi, M):
    """The index set B of the first p and last p positions, and the 2p by 2p Hermitian block of
    circulant - sigma^2 Q, which is supported on B by B and so has rank at most 2p.

    Built entrywise, so that the M by M precision is never formed. Needs M > 2p, which is Proposition 9's
    own condition and what keeps the two corner regions from sharing an index.

    The requirement is M > 2p and not M > 3p. In a shorter window the band reaches from one corner region
    to the other, harmlessly: where the wrap term and the band term both apply,
    the circulant entry and the precision entry are the same number and the departure there is zero, so the
    block is unchanged. `probe_guard_v1.py` checks that against the dense difference over every pair with
    2p < M <= 3p up to order eight and finds the block exact and the rank 2p in every case."""
    phi = np.atleast_1d(np.asarray(phi))
    p = phi.size
    if M <= 2 * p:
        raise ValueError('needs M > 2p')
    c = symbol_coefficients(phi)
    k = corner_block(phi)
    B = np.r_[np.arange(p), np.arange(M - p, M)]

    def cval(d):
        d %= M
        if d <= p:
            return c[d]
        if M - d <= p:
            return np.conj(c[M - d])
        return 0.0 + 0.0j

    WB = np.zeros((2 * p, 2 * p), complex)
    for i, bi in enumerate(B):
        for j, bj in enumerate(B):
            d = bi - bj
            if bi < p and bj < p:
                q = k[bi, bj]
            elif bi >= M - p and bj >= M - p:
                q = np.conj(k[p - 1 - (bi - (M - p)), p - 1 - (bj - (M - p))])
            elif abs(d) <= p:
                q = c[d] if d >= 0 else np.conj(c[-d])
            else:
                q = 0.0 + 0.0j
            WB[i, j] = cval(d) - q
    return B, WB


# ---------------------------------------------------------------- the transform
class FastKLTC:
    """The KLT of a complex AR(p) window of length M.

    For real coefficients the real construction of the paper is used on the real and imaginary parts, which is
    both exact and cheaper; set force_general=True to take the DFT route instead. For complex coefficients the DFT
    route is the only one available.

    Attributes
    ----------
    mu      KLT eigenvalues of the covariance, matching the coefficient order
    lam     eigenvalues of sigma^2 Q in the same order
    mode    'real-fold' or 'general'
    """

    def __init__(self, phi, M, sigma2=1.0, force_general=False, stage_form='dense', design='dense'):
        phi = np.atleast_1d(np.asarray(phi))
        p = phi.size
        if 2 * p >= M:
            raise ValueError('needs M > 2p')
        if stage_form not in ('dense', 'generator', 'fmm'):
            raise ValueError("stage_form must be 'dense', 'generator' or 'fmm'")
        if design not in ('dense', 'fmm'):
            raise ValueError("design must be 'dense' or 'fmm'")
        self.design = design
        self.phi, self.M, self.p, self.sigma2 = phi, int(M), p, float(sigma2)
        real_phi = not np.iscomplexobj(phi) or np.max(np.abs(phi.imag)) == 0.0
        # Odd M used to be excluded from the fold route because the real transform required an even
        # length. Part (f) removed that restriction, so the cheaper route now serves any length.
        # The fold route needs p < L with L = M // 2, which is one sample stricter than Proposition 9's
        # M > 2p. At the length the fold cannot take, the general route serves instead of failing.
        if real_phi and not force_general and p < M // 2:
            from arpklt import FastKLT
            self.mode = 'real-fold'
            self._real = FastKLT(phi.real, M, sigma2, stage_form=stage_form, design=design)
            self.lam = self._real.lam
            self.mu = self._real.mu
            self.nstages = sum(len(b['stages']) for b in self._real._branches)
            return
        self.mode = 'general'
        self._real = None
        grid = dft_grid(phi, M)
        B, WB = border_block(phi, M)
        s, G = np.linalg.eigh(WB)
        n = np.arange(M)
        cols = np.exp(-2j * np.pi * np.outer(B, n) / M).T / np.sqrt(M)    # F^H restricted to the border columns
        lam = grid.copy()
        self._stages = []
        for i in range(s.size):
            if abs(s[i]) < 1e-15 * max(1.0, float(np.max(np.abs(s)))):
                continue
            z = cols @ G[:, i]
            for st in self._stages:
                z = st.apply_adjoint(z)
            st = rank_one_stage(lam, z, -float(s[i]), mode=design)
            if stage_form == 'dense':
                st.materialize()
            elif stage_form == 'fmm':
                st.use_fmm()
            lam = st.lam
            self._stages.append(st)
        self.lam = lam
        self.mu = self.sigma2 / lam
        self.grid = np.sort(grid)
        self.nstages = len(self._stages)

    # -- application, without ever forming the M by M basis
    def analysis(self, x):
        """Coefficients U^H x, with U the KLT basis whose columns match self.mu."""
        x = np.asarray(x, complex)
        if self.mode == 'real-fold':
            return self._real.analysis(x.real) + 1j * self._real.analysis(x.imag)
        y = np.fft.fft(x) / np.sqrt(self.M)
        for st in self._stages:
            y = st.apply_adjoint(y)
        return y

    def synthesis(self, cfs):
        """U c."""
        cfs = np.asarray(cfs, complex)
        if self.mode == 'real-fold':
            return self._real.synthesis(cfs.real) + 1j * self._real.synthesis(cfs.imag)
        y = cfs
        for st in reversed(self._stages):
            y = st.apply(y)
        return np.fft.ifft(y) * np.sqrt(self.M)

    def basis(self):
        """The M by M KLT basis with columns matching self.mu. For checking only."""
        return np.column_stack([self.synthesis(e) for e in np.eye(self.M, dtype=complex)])

    def loglik(self, x):
        """The exact log-likelihood of a zero-mean circularly symmetric complex Gaussian window."""
        c = self.analysis(x)
        return float(-np.sum(np.log(np.pi * self.mu) + np.abs(c) ** 2 / self.mu))


class FastKLTC2D:
    """The KLT of a separable complex field, covariance R1 kron R2, as the Kronecker product of two
    one-dimensional complex transforms. A non-separable lattice model is not a Kronecker product and is
    outside the construction."""

    def __init__(self, phi1, phi2, M1, M2, sigma2=1.0, force_general=False, stage_form='dense'):
        self.axis0 = FastKLTC(phi1, M1, sigma2, force_general, stage_form)
        self.axis1 = FastKLTC(phi2, M2, 1.0, force_general, stage_form)
        self.M1, self.M2 = int(M1), int(M2)
        self.mu = np.outer(self.axis0.mu, self.axis1.mu)

    def analysis(self, X):
        X = np.asarray(X, complex).reshape(self.M1, self.M2)
        T = np.array([self.axis1.analysis(row) for row in X])
        return np.array([self.axis0.analysis(col) for col in T.T]).T

    def synthesis(self, C):
        C = np.asarray(C, complex).reshape(self.M1, self.M2)
        T = np.array([self.axis0.synthesis(col) for col in C.T]).T
        return np.array([self.axis1.synthesis(row) for row in T])

    def loglik(self, X):
        C = self.analysis(X)
        return float(-np.sum(np.log(np.pi * self.mu) + np.abs(C) ** 2 / self.mu))


def covariance2d(phi1, phi2, M1, M2, sigma2=1.0):
    """R1 kron R2, the separable field covariance in row-major vectorization."""
    return np.kron(covariance(phi1, M1, sigma2), covariance(phi2, M2, 1.0))
