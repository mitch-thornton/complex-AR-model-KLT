# ---- header:begin ----
# File: python/arpklt.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Exact KLT of a real AR(p) window: parity fold, cosine cores and Cauchy stages
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""arpklt: the fast Karhunen-Loeve transform of an autoregressive window, Proposition 5 of
arXiv:2611.11624 (Thornton, "Karhunen-Loeve transforms of autoregressive windows based on matched symmetry
groups"). Theorem, proposition and corollary numbers refer to that paper.

The window covariance R of a stationary AR(p) process of length M = 2L has a precision Q whose scaled form
sigma^2 Q is the banded Toeplitz matrix of the symbol c(omega) = |a(e^{i omega})|^2 together with two p by p
corner blocks. Proposition 5 decomposes its eigenproblem in three steps.

1. Parity fold. Q commutes with the reversal, so F Q F^T is block diagonal with two blocks of size L, where
   F = [[I, J], [I, -J]] / sqrt(2) and J is the reversal. The KLT is F^T (U_even + U_odd).
2. Half-length cosine cores. The member of the DCT-II class with the same symbol splits the same way, and the
   two blocks are diagonalized by the orthonormal DCT-II and DCT-IV of length L, with diagonals
   Lambda_II = c(pi j / L) and Lambda_IV = c(pi (2j+1) / 2L), j = 0 .. L-1.
3. Cauchy stages. In the core coordinates each branch is Lambda - W D1 W^T, a symmetric perturbation of rank at
   most p of a diagonal matrix, where W holds the first p columns of the core transform and D1 is the corner
   block. Writing D1 = G diag(s) G^T turns the perturbation into p successive rank-one updates, each solved by
   the secular equation 1 + rho sum_k z_k^2 / (d_k - lambda) = 0 whose eigenvectors are Cauchy vectors
   v_k proportional to z_k / (d_k - lambda). That is the cascade of first-order Cauchy stages of the paper.

The KLT eigenvalue of R is mu = sigma^2 / lambda.

Cost. The design stage costs O(p^2 L^2) and one application of the transform costs O(p L^2) with the dense
Cauchy stages written here, against O(L^3) to form the KLT by a dense eigendecomposition. The paper's O(M log M)
figure needs a fast multipole evaluation of the Cauchy sums, which is not implemented here.

Scope. Even length M = 2L, simple nonzero poles, p < L. Part (f) of the proposition, odd length, is not
implemented."""
import math

import numpy as np

try:
    from scipy.fft import dct as _scipy_dct
    HAVE_SCIPY = True
except ImportError:                                           # NumPy alone still works, through the matrices
    _scipy_dct = None
    HAVE_SCIPY = False

__all__ = ['coef_vector', 'symbol_coefficients', 'symbol', 'autocovariance', 'covariance',
           'precision_symbol_matrix', 'dct2_class_matrix', 'corner_block', 'fold_matrix',
           'symbol_range', 'accuracy_estimate',
           'core_dct2', 'core_dct4', 'rank_one_update', 'FastKLT', 'HAVE_SCIPY',
           'fast_dct2', 'fast_dct3', 'fast_dct4', 'FAST_CORE_MIN',
           'core_dct7', 'core_dct8', 'fast_dct7', 'fast_dct7_t', 'fast_dct8',
           'polyphase_order', 'polyphase_factor']

# The length above which the fast cores beat the explicit matrix product.
FAST_CORE_MIN = 64


def fast_dct2(x):
    """Orthonormal DCT-II, the analysis direction of the even branch core, in O(L log L)."""
    return _scipy_dct(np.asarray(x, float), type=2, norm='ortho')


def fast_dct3(x):
    """Orthonormal DCT-III, the transpose of the DCT-II."""
    return _scipy_dct(np.asarray(x, float), type=3, norm='ortho')


def fast_dct4(x):
    """Orthonormal DCT-IV, which is its own transpose."""
    return _scipy_dct(np.asarray(x, float), type=4, norm='ortho')


# ---------------------------------------------------------------- model
def coef_vector(phi):
    """a = (1, -phi_1, ..., -phi_p)."""
    return np.concatenate(([1.0], -np.asarray(phi, float)))


def symbol_coefficients(phi):
    """c_0, ..., c_p with c_k = sum_m a_m a_{m+k}, so c(omega) = c_0 + 2 sum_{k>=1} c_k cos(k omega)."""
    a = coef_vector(phi)
    p = len(a) - 1
    return np.array([float(np.dot(a[:p + 1 - k], a[k:])) for k in range(p + 1)])


def symbol(phi, omega):
    c = symbol_coefficients(phi)
    omega = np.asarray(omega, float)
    return c[0] + 2.0 * sum(c[k] * np.cos(k * omega) for k in range(1, len(c)))


def symbol_range(phi, M):
    """max c(omega) / min c(omega) over the core grid of a window of length M.

    The cascade carries the departure from the class member through p rank-one stages on this grid, and the
    cancellation it has to survive is set by how far apart the grid values are, not by the order. The two
    measurements that separate those are in docs: a model of order twelve whose spectrum is well spread gives
    a basis good to 2e-13, while a model of order eight whose poles stack a deep null gives 8e-4. Used with
    accuracy_estimate as a screen that costs one O(M log M) evaluation and no design."""
    L = M // 2
    g = symbol(phi, np.pi * np.arange(max(L, 1)) / max(L, 1))
    g = np.asarray(g, float)
    lo = float(np.min(g))
    return float('inf') if lo <= 0.0 else float(np.max(g)) / lo


def accuracy_estimate(phi, M):
    """A relative accuracy to expect of the cascade, symbol_range times the machine epsilon.

    On the eighteen models of docs/CASCADE-CONDITIONING.md the measured off-diagonal mass sits within about
    an order of magnitude either side of this figure wherever the figure is below one, so it reads as an
    estimate of the exponent over that set and not as a bound. A figure at or above one says to use a dense
    eigendecomposition of the window covariance instead."""
    return symbol_range(phi, M) * float(np.finfo(float).eps)


def autocovariance(phi, M, sigma2=1.0):
    """r_0 .. r_{M-1} from the Yule-Walker equations."""
    phi = np.asarray(phi, float)
    p = len(phi)
    A = np.zeros((p + 1, p + 1))
    b = np.zeros(p + 1)
    b[0] = sigma2
    for k in range(p + 1):
        A[k, k] += 1.0
        for j in range(1, p + 1):
            A[k, abs(k - j)] -= phi[j - 1]
    r = np.zeros(max(M, p + 1))
    r[:p + 1] = np.linalg.solve(A, b)
    for k in range(p + 1, M):
        r[k] = float(np.dot(phi, r[k - 1 - np.arange(p)]))
    return r[:M]


def covariance(phi, M, sigma2=1.0):
    r = autocovariance(phi, M, sigma2)
    i = np.arange(M)
    return r[np.abs(i[:, None] - i[None, :])]


def precision_symbol_matrix(phi, M):
    """sigma^2 Q: the banded Toeplitz matrix of the symbol with the two p by p corner blocks of Theorem 1."""
    a = coef_vector(phi)
    p = len(a) - 1
    c = symbol_coefficients(phi)
    i = np.arange(M)
    d = np.abs(i[:, None] - i[None, :])
    Q = np.where(d <= p, c[np.minimum(d, p)], 0.0)
    corner = np.array([[sum(a[u - s] * a[v - s] for s in range(min(u, v) + 1)) for v in range(p)] for u in range(p)])
    Q[:p, :p] = corner
    Q[M - p:, M - p:] = corner[::-1, ::-1]
    return Q


def dct2_class_matrix(c, M):
    """T_c + H_c, entry (i, j) equal to c_{i-j} + c_{i+j+1} with c even and 2M-periodic."""
    cc = np.zeros(2 * M)
    for k, v in enumerate(c):
        if k < 2 * M:
            cc[k] = v
            if 0 < k != M:
                cc[2 * M - k] += v
    i = np.arange(M)
    return cc[(i[:, None] - i[None, :]) % (2 * M)] + cc[(i[:, None] + i[None, :] + 1) % (2 * M)]


def polyphase_order(phi, M=None):
    """The largest m >= 2 for which a(z) = b(z^m), and m divides M when M is given, else 1.

    a(z) = 1 - sum_k phi_k z^k equals b(z^m) exactly when every k carrying a nonzero coefficient is a
    multiple of m, so the admissible m are the divisors of the greatest common divisor of the support. Among
    those the largest that also divides M is the one to use, since the saving grows with m. This is the
    condition of Theorem 1(c), and part (e) of the proposition is what it buys."""
    phi = np.atleast_1d(np.asarray(phi, float))
    support = [k + 1 for k in range(phi.size) if phi[k] != 0.0]
    if not support:
        return 1
    g = 0
    for k in support:
        g = math.gcd(g, k)
    if M is None:
        return max(1, g)
    for m in range(g, 1, -1):
        if g % m == 0 and M % m == 0:
            return m
    return 1


def polyphase_factor(phi, m):
    """The coefficients of b, where a(z) = b(z^m). Order p / m."""
    phi = np.atleast_1d(np.asarray(phi, float))
    return phi[m - 1::m].copy()


def corner_block(phi, M=None):
    """D1, the p by p block with (T_c + H_c) - sigma^2 Q supported on the two corners. Independent of M for
    M > 2p; a small M is used by default."""
    p = len(np.atleast_1d(phi))
    Mw = int(M if M is not None else max(4 * p + 4, 16))
    delta = dct2_class_matrix(symbol_coefficients(phi), Mw) - precision_symbol_matrix(phi, Mw)
    return delta[:p, :p].copy()


# ---------------------------------------------------------------- transforms
def fold_matrix(M):
    """F = [[I, J], [I, -J]] / sqrt(2), the parity fold, for even M."""
    L = M // 2
    F = np.zeros((M, M))
    I = np.eye(L)
    J = I[::-1]
    F[:L, :L] = I
    F[:L, L:] = J
    F[L:, :L] = I
    F[L:, L:] = -J
    return F / np.sqrt(2.0)


def core_dct2(L):
    """Orthonormal DCT-II of length L, rows indexed by frequency."""
    j = np.arange(L)[:, None]
    n = np.arange(L)[None, :]
    K = np.sqrt(2.0 / L) * np.cos(np.pi * j * (n + 0.5) / L)
    K[0] /= np.sqrt(2.0)
    return K


def core_dct7(M):
    """Orthonormal even-branch core for odd M = 2L+1, dimension L+1, rows indexed by frequency.

    The kernel is cos(2 pi (n+1/2) k / M). A J-symmetric vector of the full length M has exactly this form,
    since the half-sample offset is what makes cos(2 pi (m+1/2) k / M) invariant under m -> M-1-m, and the
    fold multiplies the first L entries by sqrt 2 while leaving the centre entry as it is, which is where the
    extra 1/sqrt2 on the last column comes from. In Martucci's taxonomy this is the DCT-VII of L+1 points."""
    L = (M - 1) // 2
    j = np.arange(L + 1)[:, None]
    n = np.arange(L)[None, :]
    K = np.zeros((L + 1, L + 1))
    K[:, :L] = np.sqrt(4.0 / M) * np.cos(2 * np.pi * (n + 0.5) * j / M)
    K[:, L] = np.sqrt(2.0 / M) * np.cos(np.pi * np.arange(L + 1))
    K[0] /= np.sqrt(2.0)
    return K


def core_dct8(M):
    """Orthonormal odd-branch core for odd M = 2L+1, dimension L, rows indexed by frequency.

    The kernel is cos(2 pi (n+1/2)(k+1/2) / M), which is the J-antisymmetric family, and it vanishes at the
    centre sample, as the antisymmetric subspace must. Both indices carry the half-sample offset, so the
    matrix is symmetric and is its own transpose, as the DCT-IV is at even lengths. In Martucci's taxonomy
    this is the DCT-VIII of L points."""
    L = (M - 1) // 2
    j = np.arange(L)[:, None]
    n = np.arange(L)[None, :]
    return 2.0 / np.sqrt(M) * np.cos(2 * np.pi * (n + 0.5) * (j + 0.5) / M)


def fast_dct7(x):
    """core_dct7(M) @ x in O(M log M), with one complex FFT of length M = 2L+1.

    Unfold to the J-symmetric vector of length M, where the sum becomes a half-sample-shifted DFT, take one
    FFT, apply the shift twiddle and keep the real part."""
    x = np.asarray(x, float)
    L = x.size - 1
    M = 2 * L + 1
    u = np.empty(M)
    u[:L] = x[:L] / np.sqrt(2.0)
    u[L] = x[L]
    u[L + 1:] = u[:L][::-1]
    U = np.fft.ifft(u) * M
    k = np.arange(L + 1)
    y = np.sqrt(2.0 / M) * np.real(np.exp(1j * np.pi * k / M) * U[:L + 1])
    y[0] /= np.sqrt(2.0)
    return y


def fast_dct7_t(y):
    """core_dct7(M).T @ y in O(M log M), with one complex FFT of length M = 2L+1.

    As a function of the frequency index the kernel cos(2 pi (n+1/2) k / M) is anti-periodic with period M,
    so extending y evenly in k cancels the sum rather than doubling it. The sum over k = 0 to L is instead
    written directly as a shifted DFT of the zero-padded sequence, and the entry at n = L comes out of the
    same transform, since cos(2 pi (L+1/2) k / M) is cos(pi k)."""
    y = np.asarray(y, float)
    L = y.size - 1
    M = 2 * L + 1
    yy = y.astype(complex)
    yy[0] /= np.sqrt(2.0)
    Z = np.zeros(M, complex)
    k = np.arange(L + 1)
    Z[:L + 1] = yy * np.exp(1j * np.pi * k / M)
    A = np.real(np.fft.ifft(Z) * M)
    out = np.empty(L + 1)
    out[:L] = np.sqrt(4.0 / M) * A[:L]
    out[L] = np.sqrt(2.0 / M) * A[L]
    return out


def fast_dct8(x):
    """core_dct8(M) @ x in O(M log M), with one complex FFT of length M = 2L+1. The core is symmetric, so
    this serves both directions."""
    x = np.asarray(x, float)
    L = x.size
    M = 2 * L + 1
    v = np.zeros(M)
    v[:L] = x / np.sqrt(2.0)
    v[L + 1:] = -v[:L][::-1]
    m = np.arange(M)
    V = np.fft.ifft(v * np.exp(1j * np.pi * m / M)) * M
    j = np.arange(L)
    return np.sqrt(2.0 / M) * np.real(np.exp(1j * np.pi * (j + 0.5) / M) * V[:L])


def core_dct4(L):
    """Orthonormal DCT-IV of length L, rows indexed by frequency."""
    j = np.arange(L)[:, None]
    n = np.arange(L)[None, :]
    return np.sqrt(2.0 / L) * np.cos(np.pi * (2 * j + 1) * (2 * n + 1) / (4.0 * L))


# ---------------------------------------------------------------- rank-one secular stage
def _secular_positive(d, z, rho, iters=36):
    """diag(d) + rho z z^T for ascending distinct d, nonzero z and rho > 0.

    The secular equation 1 + rho sum_j z_j^2 / (d_j - lambda) = 0 has exactly one root in each interval
    (d_k, d_{k+1}), and the last in (d_m, d_m + rho z^T z). All roots are found together by bisection in the
    shifted variable delta = lambda - d_k, which avoids the cancellation that evaluating near a pole would
    otherwise cause. The eigenvectors use the Loewner recomputation of the weights,
        zhat_i^2 = prod_j (lambda_j - d_i) / (rho prod_{j != i} (d_j - d_i)),
    with the sign of z_i, which is what makes the computed vectors orthogonal to working precision."""
    m = d.size
    w = z ** 2
    nz = float(rho * w.sum())
    Dkj = d[None, :] - d[:, None]                             # (k, j) = d_j - d_k
    lo = np.zeros(m)
    hi = np.empty(m)
    hi[:-1] = np.diff(d)
    hi[-1] = nz
    for _ in range(iters):                                    # bisection to put every root in a safe bracket
        mid = 0.5 * (lo + hi)
        F = 1.0 + rho * np.sum(w[None, :] / (Dkj - mid[:, None]), axis=1)
        neg = F < 0.0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    delta = 0.5 * (lo + hi)
    for _ in range(10):                                       # safeguarded Newton, which converges quadratically
        G = w[None, :] / (Dkj - delta[:, None])
        F = 1.0 + rho * np.sum(G, axis=1)
        Fp = rho * np.sum(G / (Dkj - delta[:, None]), axis=1)
        neg = F < 0.0
        lo = np.where(neg, delta, lo)
        hi = np.where(neg, hi, delta)
        step = np.where(np.abs(Fp) > 0, F / np.where(np.abs(Fp) > 0, Fp, 1.0), 0.0)
        cand = delta - step
        bad = ~np.isfinite(cand) | (cand <= lo) | (cand >= hi)
        delta = np.where(bad, 0.5 * (lo + hi), cand)
    lam = d + delta
    den = Dkj.copy()                                          # (i, j) = d_j - d_i
    np.fill_diagonal(den, 1.0)
    ratio = 1.0 + delta[None, :] / den                        # (lambda_j - d_i) / (d_j - d_i), each factor near 1
    np.fill_diagonal(ratio, 1.0)
    zhat = np.sign(z) * np.sqrt(np.abs(delta / rho) * np.prod(ratio, axis=1))
    V = zhat[:, None] / (-Dkj - delta[None, :])               # entry (i, j) is zhat_i / (d_i - lambda_j)
    V /= np.linalg.norm(V, axis=0, keepdims=True)
    return lam, V


def rank_one_update(d, z, rho, tol=1e-12):
    """Eigenvalues and eigenvectors of diag(d) + rho z z^T, by the secular equation.

    Returns (lam, V) with lam ascending and V orthonormal, the columns matching lam. Components of z below the
    tolerance and repeated entries of d are deflated first, which keeps the solver away from the poles. A
    negative rho is handled by solving the reflected problem, since diag(d) + rho z z^T is the negative of
    diag(-d) + |rho| z z^T."""
    # The work is done by the stage of cauchy.py, which measures each root from the nearer grid point and
    # so keeps full accuracy when a root lies within rounding of the next grid value.
    from cauchy import rank_one_stage
    st = rank_one_stage(np.asarray(d, float), np.asarray(z, float), float(rho), tol=tol, mode='dense')
    return st.lam, st.dense()


# ---------------------------------------------------------------- core and stage helpers
def _core_columns(which, L, p):
    """The first p columns of the branch core, in closed form, which is all the design stage needs."""
    j = np.arange(L)[:, None]
    m = np.arange(p)[None, :]
    if which == 0:
        W = np.sqrt(2.0 / L) * np.cos(np.pi * j * (m + 0.5) / L)
        W[0] /= np.sqrt(2.0)
        return W
    return np.sqrt(2.0 / L) * np.cos(np.pi * (2 * j + 1) * (2 * m + 1) / (4.0 * L))


def _core_columns_odd(which, M, p):
    """The same first p columns for odd M = 2L+1, where the cores are core_dct7 and core_dct8. The departure
    from the class member is border-supported on the first p rows at both lengths, with the same corner block
    D1, so only the core changes and the cascade is identical."""
    L = (M - 1) // 2
    m = np.arange(p)[None, :]
    if which == 0:
        k = np.arange(L + 1)[:, None]
        W = np.sqrt(4.0 / M) * np.cos(2 * np.pi * (m + 0.5) * k / M)
        W[0] /= np.sqrt(2.0)
        return W
    k = np.arange(L)[:, None]
    return np.sqrt(4.0 / M) * np.cos(2 * np.pi * (m + 0.5) * (k + 0.5) / M)


def _core_forward(b, x):
    if b['K'] is not None:
        return b['K'] @ x
    if b.get('odd'):
        return fast_dct7(x) if b['which'] == 0 else fast_dct8(x)
    return fast_dct2(x) if b['which'] == 0 else fast_dct4(x)


def _core_inverse(b, y):
    if b['K'] is not None:
        return b['K'].T @ y
    if b.get('odd'):
        return fast_dct7_t(y) if b['which'] == 0 else fast_dct8(y)
    return fast_dct3(y) if b['which'] == 0 else fast_dct4(y)


def _stage_adjoint(st, x):
    return st.T @ x if isinstance(st, np.ndarray) else st.apply_adjoint(x)


def _stage_apply(st, x):
    return st @ x if isinstance(st, np.ndarray) else st.apply(x)


# ---------------------------------------------------------------- the transform
class FastKLT:
    """The KLT of an AR(p) window of even length M, as a fold, a cosine core and a cascade of Cauchy stages.

    Attributes
    ----------
    mu        KLT eigenvalues of the covariance, in the order of the columns of the basis
    lam       eigenvalues of sigma^2 Q in the same order
    branch    0 for the even branch and 1 for the odd branch, per column
    grid      the core grid value each eigenvalue moved from, per column
    """

    def __init__(self, phi, M, sigma2=1.0, core='auto', stage_form='dense', polyphase='auto',
                 design='dense'):
        if polyphase not in ('auto', 'off'):
            raise ValueError("polyphase must be 'auto' or 'off'")
        # Part (e). When a(z) = b(z^m) with m dividing M, the polyphase permutation precedes the fold and the
        # transform becomes m independent copies of the transform of length M/m and order p/m. The phases are
        # uncorrelated and identical at second order, so Theorem 1(c) gives R = I_m kron R_b and no mixing of
        # the phases is needed: the identity is as valid a KLT as any other orthonormal mixing, since every
        # eigenvalue carries multiplicity m. The saving is a factor of about m, since p / m stages act on
        # m sequences of length M / m rather than p stages on one of length M.
        self._poly = None
        if polyphase == 'auto':
            m = polyphase_order(phi, M)
            if m >= 2:
                sub = FastKLT(polyphase_factor(phi, m), M // m, sigma2, core, stage_form, polyphase,
                              design)
                self.phi = np.atleast_1d(np.asarray(phi, float))
                self.M, self.p, self.sigma2 = int(M), self.phi.size, float(sigma2)
                self.L = M // 2
                self.odd = bool(M % 2)
                self.core_mode, self.stage_form = core, stage_form
                self.fast_core = sub.fast_core
                self._poly = (m, sub)
                self._branches = []
                self.dims = (sub.M, 0)
                self.lam = np.tile(sub.lam, m)
                self.mu = np.tile(sub.mu, m)
                self.branch = np.tile(sub.branch, m)
                self.grid = np.tile(sub.grid, m)
                self.nstages = m * sub.nstages
                self.m_poly = m
                return
        odd = bool(M % 2)
        phi = np.atleast_1d(np.asarray(phi, float))
        p = phi.size
        L = (M - 1) // 2 if odd else M // 2
        if p >= L:
            raise ValueError('needs p < L')
        if core not in ('auto', 'fast', 'explicit'):
            raise ValueError("core must be 'auto', 'fast' or 'explicit'")
        if stage_form not in ('dense', 'generator', 'fmm'):
            raise ValueError("stage_form must be 'dense', 'generator' or 'fmm'")
        if design not in ('dense', 'fmm'):
            raise ValueError("design must be 'dense' or 'fmm'")
        self.design = design
        self.phi, self.M, self.L, self.p, self.sigma2 = phi, M, L, p, float(sigma2)
        self.odd = odd
        # Odd M = 2L+1 is part (f). The fold keeps the centre sample unscaled, so the symmetric branch has
        # dimension L+1 and the antisymmetric branch L. The cores become core_dct7 and core_dct8 on the
        # grids c(2 pi k / M) and c(pi (2k+1) / M), and the departure from the class member is still
        # border-supported on the first p rows with the same corner block D1, so the cascade is unchanged.
        self.dims = (L + 1, L) if odd else (L, L)
        self.core_mode = core
        self.fast_core = HAVE_SCIPY and (core == 'fast' or (core == 'auto' and L >= FAST_CORE_MIN))
        if core == 'fast' and not HAVE_SCIPY:
            raise RuntimeError('the fast cores need SciPy; install it or use core="explicit"')
        self.stage_form = stage_form
        c = symbol_coefficients(phi)
        self.D1 = corner_block(phi)
        s, G = np.linalg.eigh(self.D1)
        j = np.arange(L)
        self._branches = []
        if odd:
            grids = (symbol(phi, 2 * np.pi * np.arange(L + 1) / M),
                     symbol(phi, np.pi * (2 * j + 1) / M))
        else:
            grids = (symbol(phi, np.pi * j / L), symbol(phi, np.pi * (2 * j + 1) / (2.0 * L)))
        for which, grid in enumerate(grids):
            if self.fast_core:
                K = None
            elif odd:
                K = core_dct7(M) if which == 0 else core_dct8(M)
            else:
                K = core_dct2(L) if which == 0 else core_dct4(L)
            W = (_core_columns_odd(which, M, p) if odd
                 else _core_columns(which, L, p))             # the first p columns, in closed form
            lam = grid.copy()
            stages = []
            for i in range(p):
                if abs(s[i]) < 1e-15:
                    continue
                z = W @ G[:, i]                               # the stage vector, carried through the earlier
                for st in stages:                             # stages rather than through an accumulated basis,
                    z = _stage_adjoint(st, z)                 # which keeps the design stage at O(p^2 L^2)
                if stage_form == 'dense':
                    lam, st = rank_one_update(lam, z, -float(s[i]))
                else:
                    from cauchy import rank_one_stage
                    # The stage form is the form of the application. The design is a separate choice, so
                    # that a caller who asks for fast stages can also have an O(p M log M) design.
                    st = rank_one_stage(lam, z, -float(s[i]), mode=design)
                    if stage_form == 'fmm':
                        st.use_fmm()
                    lam = st.lam
                stages.append(st)
            self._branches.append(dict(K=K, which=which, grid=grid, lam=lam, stages=stages, odd=odd))
        self.lam = np.concatenate([b['lam'] for b in self._branches])
        self.mu = self.sigma2 / self.lam
        self.branch = np.concatenate([np.zeros(self.dims[0], int), np.ones(self.dims[1], int)])
        self.grid = np.concatenate([np.sort(b['grid']) for b in self._branches])
        self.nstages = sum(len(b['stages']) for b in self._branches)

    # -- application, without ever forming the M by M basis
    def analysis(self, x):
        """Coefficients U^T x, with U the KLT basis whose columns match self.mu."""
        x = np.asarray(x, float)
        if self._poly is not None:
            m, sub = self._poly
            return np.concatenate([sub.analysis(x[s::m]) for s in range(m)])
        L = self.L
        if self.odd:
            u, w = x[:L], x[L + 1:][::-1]
            s = np.append((u + w) / np.sqrt(2.0), x[L])
            a = (u - w) / np.sqrt(2.0)
        else:
            u, w = x[:L], x[L:][::-1]
            s = (u + w) / np.sqrt(2.0)
            a = (u - w) / np.sqrt(2.0)
        out = []
        for part, b in zip((s, a), self._branches):
            y = _core_forward(b, part)
            for st in b['stages']:
                y = _stage_adjoint(st, y)
            out.append(y)
        return np.concatenate(out)

    def synthesis(self, cfs):
        """U c."""
        cfs = np.asarray(cfs, float)
        if self._poly is not None:
            m, sub = self._poly
            out = np.empty(self.M)
            nb = sub.M
            for s in range(m):
                out[s::m] = sub.synthesis(cfs[s * nb:(s + 1) * nb])
            return out
        L = self.L
        n0 = self.dims[0]
        parts = []
        for half, b in zip((cfs[:n0], cfs[n0:]), self._branches):
            y = half
            for st in reversed(b['stages']):
                y = _stage_apply(st, y)
            parts.append(_core_inverse(b, y))
        s, a = parts
        if self.odd:
            u = (s[:L] + a) / np.sqrt(2.0)
            w = (s[:L] - a) / np.sqrt(2.0)
            return np.concatenate((u, [s[L]], w[::-1]))
        u = (s + a) / np.sqrt(2.0)
        w = (s - a) / np.sqrt(2.0)
        return np.concatenate((u, w[::-1]))

    def basis(self):
        """The M by M KLT basis with the columns matching self.mu. For checking; the point of the construction
        is that analysis and synthesis never form it."""
        return np.column_stack([self.synthesis(e) for e in np.eye(self.M)])

    def loglik(self, x):
        """The exact Gaussian log-likelihood of a zero-mean window, from the eigenvalues and the coefficients."""
        c = self.analysis(x)
        return float(-0.5 * np.sum(np.log(2 * np.pi * self.mu) + c ** 2 / self.mu))
