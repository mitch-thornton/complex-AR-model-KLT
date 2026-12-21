# ---- header:begin ----
# File: python/cauchy.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Rank-one secular (Cauchy) stages in generator form
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Rank-one secular stages held in generator form.

A stage of the construction is the eigenvector matrix of diag(d) + rho z z^H. Its columns are Cauchy vectors,
    V[i, j] proportional to zhat_i / (d_i - lambda_j),
so the whole M by M matrix is determined by three vectors of length M, namely d, lambda and zhat, together with
the column norms. Storing those generators instead of the dense matrix takes O(M) memory in place of O(M^2) and
costs the same flops per application. It is also the form a fast multipole evaluation of the Cauchy sums would
plug into, since such a method needs the generators and not the entries.

Deflation of tied diagonal entries is kept as a list of plane rotations rather than an accumulated matrix, which
matters when the ties are systematic: a stage on the DFT grid of a real-coefficient model has about M/2 of them,
and forming the rotation product densely would cost O(M^3)."""
import numpy as np

from fmm import CauchyFmm, SecularFmm, loewner_log_sums

__all__ = ['secular_positive', 'secular_fmm', 'CauchyStage', 'rank_one_stage', 'FMM_MIN']

# Below this active size the dense stage is faster, so the fast path falls back to it.
# The interpolation order and leaf size default to the pair measured best in C; see arpklt.c.
FMM_MIN = 512


def secular_fmm(d, w, rho, gaps=None, iters=2, newton=12, K=16, nleaf=32, tol=2.0e-15,
                with_delta=False, with_eta=False, straggler=1.0e-13):
    """secular_positive with every O(m^2) pass replaced by a fast multipole evaluation.

    Each sweep evaluates the secular function and its derivative at all m iterates with one fast multipole
    pass instead of an m by m array, and the Loewner weights come from the log1p expansion of
    fmm.loewner_log_sums instead of a product over all j. Since a sweep costs a whole pass, the sweep count
    is what sets the design cost, so the root finder is the middle way rather than safeguarded Newton.

    For root k the function is written

        f(tau) = h(tau) - rho w_k / tau + rho w_{k+1} / (g - tau),   g = d_{k+1} - d_k,

    with tau the shift from d_k and h collecting every term whose pole lies outside the interval. The two
    bounding poles are carried in closed form and each one-sided sum is fitted with a pole of its own at the
    end it faces, matched to the sum and its derivative:

        A = rho (psi' tau^2 + w_k),            B = rho (psi + psi' tau),
        C = rho (phi' (g - tau)^2 + w_{k+1}),  D = rho (phi - phi' (g - tau)),   E = 1 + B + D,

    and the next iterate is the root of E tau^2 - (E g + A + C) tau + A g = 0 inside the current bracket.
    Written on the totals those coefficients are all cancellation; written on the split sums, with the two
    bounding poles held back, they come out clean, which is why eval is called with split=True. The smaller
    root is taken from the product of the roots rather than from the differencing branch of the quadratic
    formula, because a root glued to a pole makes that branch pure noise.

    Safeguarded Newton on the same brackets needs 46 sweeps for machine precision on the windows measured,
    because the root often sits close to one of the two bounding poles and the Newton step overshoots past
    it, so the safeguard replaces it with a bisection. This converges in 4 to 5 steps after two halvings.
    Two guards matter as much as the step: a root is frozen once its scaled residual reaches the evaluation
    floor, since the far end of its bracket can be several iterates stale and the midpoint fallback would
    then discard a converged iterate, and the best iterate seen is kept per root.

    Each root is held in the variable measured from the nearer of its two grid points: u = tau in the lower
    half of its gap and u = g - tau in the upper half, where the model reads E u^2 - (E g - A - C) u - C g = 0.
    A root the sweeps do not bring to the evaluation floor (scaled residual above `straggler`) is finished on
    its own by the dense solver, at O(m). with_eta also returns eta_k = d_{k+1} - lambda_k."""
    d = np.asarray(d, float)
    w = np.asarray(w, float)
    m = d.size
    if gaps is None:
        gaps = np.diff(d)
    gaps = np.asarray(gaps, float)
    S = SecularFmm(d, w, rho, gaps, K=K, nleaf=nleaf)
    lo = np.zeros(m)
    hi = np.empty(m)
    hi[:-1] = gaps
    hi[-1] = float(rho * w.sum())
    # The extreme root is bracketed only by rho times the sum of the weights, orders wider than its own
    # shift, so it is solved directly. One root costs O(m), negligible against one fast pass.
    a0, b0 = lo[-1], hi[-1]
    sh = (d - d[-1])
    for _ in range(60):
        mid = 0.5 * (a0 + b0)
        F = 1.0 + rho * np.sum(w / (sh - mid))
        a0, b0 = (mid, b0) if F < 0.0 else (a0, mid)
    mid = 0.5 * (a0 + b0)
    for _ in range(12):
        den = sh - mid
        G = w / den
        F = 1.0 + rho * G.sum()
        Fp = rho * (G / den).sum()
        a0, b0 = (mid, b0) if F < 0.0 else (a0, mid)
        cand = mid - F / Fp if Fp != 0.0 else 0.5 * (a0 + b0)
        mid = cand if (np.isfinite(cand) and a0 < cand < b0) else 0.5 * (a0 + b0)
    lo[-1] = hi[-1] = mid

    for _ in range(max(0, int(iters))):
        delta = 0.5 * (lo + hi)
        psi, phi, _, _ = S.eval(delta)
        F = 1.0 + rho * (psi + phi)
        neg = F < 0.0
        lo = np.where(neg, delta, lo)
        hi = np.where(neg, hi, delta)
    g = gaps
    wk, wk1 = w[:-1], w[1:]
    up = lo[:-1] >= 0.5 * g                               # the half of its gap each root lies in
    ulo = np.where(up, np.maximum(g - hi[:-1], 0.0), lo[:-1])
    uhi = np.where(up, g - lo[:-1], hi[:-1])
    u = 0.5 * (ulo + uhi)
    delta = np.empty(m)
    delta[-1] = lo[-1]
    best = u.copy()
    bres = np.full(m - 1, np.inf)
    tb = d.copy()
    tb[:-1] = np.where(up, d[1:], d[:-1])
    to = np.empty(m)
    to[-1] = delta[-1]
    for _ in range(max(1, int(newton))):
        delta[:-1] = np.where(up, g - u, u)
        to[:-1] = np.where(up, -u, u)
        psi, phi, dpsi, dphi = S.eval(delta, split=True, tb=tb, to=to)
        tau = np.where(up, g - u, u)
        rt = np.where(up, u, g - u)
        pk = rho * wk / tau
        pk1 = rho * wk1 / rt
        ps, ph = psi[:-1], phi[:-1]
        dps, dph = dpsi[:-1], dphi[:-1]
        F = 1.0 + rho * (ps + ph) - pk + pk1
        sc = 1.0 + rho * (np.abs(ps) + np.abs(ph)) + pk + pk1
        r = np.abs(F) / sc
        better = r < bres
        bres = np.where(better, r, bres)
        best = np.where(better, u, best)
        live = bres > tol
        if not live.any():
            break
        neg = F < 0.0
        raise_lo = np.where(up, ~neg, neg)                 # f rises in tau and falls in g - tau
        ulo = np.where(live & raise_lo, u, ulo)
        uhi = np.where(live & ~raise_lo, u, uhi)
        A = rho * (dps * tau * tau + wk)
        C = rho * (dph * rt * rt + wk1)
        E = 1.0 + rho * (ps + dps * tau) + rho * (ph - dph * rt)
        bq = np.where(up, E * g - A - C, E * g + A + C)
        disc = np.where(up, bq * bq + 4.0 * E * C * g, bq * bq - 4.0 * E * A * g)
        sq = np.sqrt(np.maximum(disc, 0.0))
        qq = np.where(bq >= 0.0, bq + sq, bq - sq)
        safe = (disc >= 0.0) & (qq != 0.0) & (E != 0.0)
        qs = np.where(safe, qq, 1.0)
        t2 = qs / (2.0 * np.where(E != 0.0, E, 1.0))
        t1 = np.where(up, -2.0 * C * g, 2.0 * A * g) / qs
        mid = np.where(ulo > 0.0, 0.5 * (ulo + uhi), uhi * (1.0 / 256.0))
        ok1 = safe & (t1 > ulo) & (t1 < uhi)
        ok2 = safe & ~ok1 & (t2 > ulo) & (t2 < uhi)
        cand = np.where(ok1, t1, np.where(ok2, t2, mid))
        cand = np.where(np.isfinite(cand), cand, mid)
        u = np.where(live, cand, u)
    delta[:-1] = np.where(up, g - best, best)
    eta = np.empty(m)
    eta[:-1] = np.where(up, best, g - best)
    eta[-1] = np.inf
    slow = np.flatnonzero(~(bres <= straggler))
    if slow.size:
        # finished directly, each from the full bracket of its gap, in the variable of its nearer grid point
        for c0 in range(0, slow.size, 256):
            kk = slow[c0:c0 + 256]
            gk = g[kk]
            D0 = d[None, :] - d[kk][:, None]
            a0, b0 = np.zeros(kk.size), gk.copy()
            for _ in range(36):
                mid = 0.5 * (a0 + b0)
                Fm = 1.0 + rho * np.sum(w[None, :] / (D0 - mid[:, None]), axis=1)
                a0 = np.where(Fm < 0.0, mid, a0)
                b0 = np.where(Fm < 0.0, b0, mid)
            right = a0 >= 0.5 * gk
            dl_k, et_k = np.empty(kk.size), np.empty(kk.size)
            if (~right).any():
                q = np.flatnonzero(~right)
                x = _polish(D0[q], w, rho, a0[q], b0[q], 0.5 * (a0[q] + b0[q]), True)
                dl_k[q], et_k[q] = x, gk[q] - x
            if right.any():
                q = np.flatnonzero(right)
                D1 = d[None, :] - d[kk[q] + 1][:, None]
                ea, eb = np.maximum(gk[q] - b0[q], 0.0), gk[q] - a0[q]
                x = _polish(D1, w, rho, ea, eb, 0.5 * (ea + eb), False)
                et_k[q], dl_k[q] = x, gk[q] - x
            delta[kk], eta[kk] = dl_k, et_k
    eta[:-1] = np.maximum(eta[:-1], 5e-324)
    secular_fmm.stragglers = int(slow.size)
    bi, off = nearer_base(delta, eta)
    logprod = loewner_log_sums(d, delta, gaps, K=K, nleaf=nleaf, lb=d[bi], lo=off)
    mag = np.sqrt(np.abs(delta / rho) * np.exp(logprod))
    out = (d + delta, mag)
    if with_delta:
        out = out + (delta,)
    if with_eta:
        out = out + (eta,)
    return out


def nearer_base(delta, eta):
    """For roots lambda_k = d_k + delta_k = d_{k+1} - eta_k, the index of the grid point each is nearer and
    its offset from that point: (k, delta_k) or (k + 1, -eta_k). Every difference d_i - lambda_k is then
    (d_i - d[base_k]) - offset_k, a correctly rounded difference of grid values less a small offset. Measured
    from its own grid point alone, a root that sits within rounding of the next one leaves the differences to
    that point and to the points just beyond it as cancelled quantities."""
    m = delta.size
    up = np.zeros(m, bool)
    up[:-1] = eta[:-1] < delta[:-1]
    bi = np.arange(m) + up
    return bi, np.where(up, -eta, delta)


def _polish(D, w, rho, lo, hi, x, rising):
    """Roots of 1 + rho sum_j w_j / (D_kj -/+ x_k) in the brackets [lo, hi], to relative convergence.

    rising=True is the shift from the root's own grid point, denominators D - x, where the function
    rises through its root. rising=False is the distance to the next grid point, denominators D + x,
    where it falls. Newton steps that leave the bracket fall back on halving, or, while the bracket
    still starts at zero, on a geometric step, which reaches a root at any depth in a few steps."""
    eps = np.finfo(float).eps
    sgn = -1.0 if rising else 1.0
    for it in range(200):
        den = D + sgn * x[:, None]
        G = w[None, :] / den
        F = 1.0 + rho * np.sum(G, axis=1)
        Fp = -sgn * rho * np.sum(G / den, axis=1)
        below = (F < 0.0) if rising else (F > 0.0)             # the root lies above x
        lo = np.where(below, x, lo)
        hi = np.where(below, hi, x)
        step = np.where(np.abs(Fp) > 0, F / np.where(np.abs(Fp) > 0, Fp, 1.0), 0.0)
        cand = x - step
        bad = ~np.isfinite(cand) | (cand <= lo) | (cand >= hi)
        new = np.where(bad, np.where(lo > 0.0, 0.5 * (lo + hi), hi * (1.0 / 256.0)), cand)
        done = (np.abs(new - x) <= 4.0 * eps * np.abs(new)) | (hi - lo <= 4.0 * eps * hi)
        x = new
        if it >= 2 and bool(np.all(done)):
            break
    return x


def secular_positive(d, w, rho, iters=36, newton=10, with_delta=False, with_eta=False):
    """Eigenvalues of diag(d) + rho z z^H and the Loewner weight magnitudes, for ascending distinct d,
    w = |z|^2 strictly positive and rho > 0.

    The secular equation 1 + rho sum_j w_j / (d_j - lambda) = 0 has exactly one root in each gap
    (d_k, d_{k+1}), and the last in (d_m, d_m + rho sum w). Each root is located by bisection and then
    refined to relative convergence in the variable measured from the nearer of its two grid points:
    delta = lambda - d_k when the root is in the left half of its gap, and eta = d_{k+1} - lambda when
    it is in the right half. Both quantities are returned for every root. A root within rounding of
    either neighbour is then represented to full relative accuracy, which is what the eigenvector
    needs. A root measured from its left grid point alone cannot be represented next to the right one,
    which would limit the affected eigenvector to about 1e-9.

    The returned weight magnitudes come from the Loewner recomputation
        |zhat_i|^2 = (delta_i / rho) prod_{j != i} [1 + delta_j / (d_j - d_i)],
    every factor of which is near one, with the factor j = i - 1 taken as eta_j over its gap, the same
    number written without the cancellation."""
    d = np.asarray(d, float)
    w = np.asarray(w, float)
    m = d.size
    nz = float(rho * w.sum())
    Dkj = d[None, :] - d[:, None]                             # entry (k, j) is d_j - d_k
    lo = np.zeros(m)
    hi = np.empty(m)
    gap = np.diff(d)
    hi[:-1] = gap
    hi[-1] = nz
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        F = 1.0 + rho * np.sum(w[None, :] / (Dkj - mid[:, None]), axis=1)
        neg = F < 0.0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    right = np.zeros(m, bool)
    right[:-1] = lo[:-1] >= 0.5 * gap
    left = ~right
    delta = np.empty(m)
    eta = np.full(m, np.inf)
    if left.any():
        delta[left] = _polish(Dkj[left], w, rho, lo[left], hi[left], 0.5 * (lo[left] + hi[left]), True)
    if right.any():
        k = np.flatnonzero(right)
        D1 = d[None, :] - d[k + 1][:, None]                   # entry (row, j) is d_j - d_{k+1}
        elo, ehi = gap[k] - hi[k], gap[k] - lo[k]
        eta[k] = _polish(D1, w, rho, np.maximum(elo, 0.0), ehi, 0.5 * (np.maximum(elo, 0.0) + ehi), False)
        delta[k] = gap[k] - eta[k]
    kl = np.flatnonzero(left[:-1])
    eta[kl] = gap[kl] - delta[kl]
    den = Dkj.copy()                                          # entry (i, j) is d_j - d_i
    np.fill_diagonal(den, 1.0)
    bi, off = nearer_base(delta, eta)
    # |1 + delta_j / (d_j - d_i)| = |lambda_j - d_i| / |d_j - d_i|, the numerator from the nearer grid point
    ratio = np.abs(((d[:, None] - d[bi][None, :]) - off[None, :]) / den)
    np.fill_diagonal(ratio, 1.0)
    mag = np.sqrt(np.abs(delta / rho) * np.prod(ratio, axis=1))
    if with_eta:
        return d + delta, mag, delta, eta
    if with_delta:
        return d + delta, mag, delta
    return d + delta, mag


class CauchyStage:
    """The eigenvector matrix of diag(d) + rho z z^H, in generator form.

    The matrix is V = P_sort^T (V' + I_inactive) U_k ... U_1 P_order, where P_order sorts d, the U are the
    deflation rotations, V' is the Cauchy block on the active indices and P_sort orders the eigenvalues. Only
    apply_adjoint and apply are used by the transform; dense is for checking.

    Attributes
    ----------
    lam     eigenvalues, ascending
    n       dimension
    nact    number of active indices, that is, the size of the Cauchy block
    """

    def __init__(self, order, rotations, act, d_act, lam_act, zhat_act, norms, lam, perm, dtype,
                 shifts=None, near=None):
        self._order = order
        self._rot = rotations
        self._act = act
        self._iact = np.flatnonzero(act)
        self._inact = np.flatnonzero(~act)
        self._d = d_act
        self._l = lam_act
        self._z = zhat_act
        self._nrm = norms
        self.lam = lam
        self._perm = perm
        self._iperm = np.argsort(perm)
        self.n = lam.size
        self.nact = int(act.sum())
        self._dtype = dtype
        # The shifts delta_j = lambda_j - d_j, as the secular solver computed them. Forming them here by
        # subtraction would reintroduce the cancellation the shifted variable exists to avoid, so they are
        # passed in; the fallback is for callers that predate the argument.
        self._shift = (lam_act - d_act) if shifts is None else np.asarray(shifts, float)
        # (rows, columns, values) of the entries d_i - lambda_j between each root and its other neighbour,
        # as the solver measured them; None when the solver did not supply them (the fast multipole solver)
        self._near = near
        self._V = None
        self._F = None

    # -- the Cauchy block, applied through the generators
    def materialize(self):
        """Form and keep the dense active block. Trades the O(M) memory of the generator form for the speed of
        a single matrix times vector call, which is what makes the Python timings comparable to v1."""
        if self._V is None and self._d.size:
            self._V = self._z[:, None] / self._denom() / self._nrm
        return self

    def use_fmm(self, K=16, nleaf=32, gaps=None):
        """Evaluate the Cauchy sums by the fast multipole scheme of fmm.py instead of densely, which takes the
        stage from O(M^2) to O(K M log M). The two node sets are already sorted and interlaced, which is what
        the scheme needs, and the shifts are passed through so that the near field never forms the differences
        that cancel."""
        if self._d.size > 2 * nleaf:
            if gaps is None:
                gaps = np.diff(self._d)
            self._F = CauchyFmm(self._d, self._l, self._shift, gaps, K=K, nleaf=nleaf, near=self._near)
            self._V = None
        return self

    def _denom(self):
        """Entry (i, j) is d_i - lambda_j, formed as (d_i - d_j) - delta_j.

        Writing it this way keeps the node differences exact and leaves the only inexact term the shift the
        solver returned, so the diagonal is exactly -delta_j rather than a cancelled difference. Forming
        d_i - lambda_j directly loses all significance once a root sits within rounding of its node, which
        for a high order on a dense core grid gives a zero denominator and a NaN eigenvector.
        """
        if self._near is not None:                           # (base index, offset) of every root
            return (self._d[:, None] - self._d[self._near[0]][None, :]) - self._near[1][None, :]
        return (self._d[:, None] - self._d[None, :]) - self._shift[None, :]

    def _kernel(self):
        return 1.0 / self._denom()                             # entry (i, j) is 1 / (d_i - lambda_j)

    def _cauchy_adjoint(self, xa):
        """y_j = (1 / norm_j) sum_i conj(zhat_i) x_i / (d_i - lambda_j)."""
        if xa.size == 0:
            return xa
        if self._V is not None:
            return np.conj(self._V).T @ xa
        if self._F is not None:
            return self._F.apply_t(np.conj(self._z) * xa) / self._nrm
        return (np.conj(self._z) * xa) @ self._kernel() / self._nrm

    def _cauchy(self, ya):
        """x_i = sum_j zhat_i y_j / ((d_i - lambda_j) norm_j)."""
        if ya.size == 0:
            return ya
        if self._V is not None:
            return self._V @ ya
        if self._F is not None:
            return self._z * self._F.apply(ya / self._nrm)
        return self._z * (self._kernel() @ (ya / self._nrm))

    def apply_adjoint(self, x):
        """V^H x."""
        y = np.asarray(x, self._dtype)[self._order].copy()
        for i, j, U in self._rot:
            yi, yj = y[i], y[j]
            y[i] = U[0, 0] * yi + U[0, 1] * yj
            y[j] = U[1, 0] * yi + U[1, 1] * yj
        out = np.empty(self.n, self._dtype)
        out[self._iact] = self._cauchy_adjoint(y[self._iact])
        out[self._inact] = y[self._inact]
        return out[self._perm]

    def apply(self, c):
        """V c."""
        y = np.empty(self.n, self._dtype)
        t = np.asarray(c, self._dtype)[self._iperm]
        y[self._iact] = self._cauchy(t[self._iact])
        y[self._inact] = t[self._inact]
        for i, j, U in reversed(self._rot):
            yi, yj = y[i], y[j]
            y[i] = np.conj(U[0, 0]) * yi + np.conj(U[1, 0]) * yj
            y[j] = np.conj(U[0, 1]) * yi + np.conj(U[1, 1]) * yj
        out = np.empty(self.n, self._dtype)
        out[self._order] = y
        return out

    def dense(self):
        """The explicit matrix V. For checking only."""
        return np.column_stack([self.apply(e) for e in np.eye(self.n, dtype=self._dtype)])


def rank_one_stage(d, z, rho, tol=1e-12, mode='dense', K=16, nleaf=32):
    """A CauchyStage for diag(d) + rho z z^H, real or complex z, real d, real rho of either sign.

    Components of z below the tolerance are deflated, and tied entries of d are rotated so that only one of each
    tied group keeps a nonzero component. A negative rho is handled by solving the reflected problem, since
    diag(d) + rho z z^H is the negative of diag(-d) + |rho| z z^H."""
    d = np.asarray(d, float)
    z = np.asarray(z)
    dtype = complex if np.iscomplexobj(z) else float
    z = z.astype(dtype).copy()
    n = d.size
    order = np.argsort(d, kind='stable')
    d = d[order]
    z = z[order]
    zscale = max(float(np.max(np.abs(z))), 1.0)
    rotations = []
    i = 0
    while i < n - 1:                                          # rotate each tied group of d onto one component
        j = i + 1
        # relative tie test; see the note in arpklt.rank_one_update
        while j < n and d[j] - d[i] <= tol * max(abs(d[i]), abs(d[j]), 1e-300):
            r = float(np.hypot(abs(z[i]), abs(z[j])))
            if r > 0:
                U = np.array([[np.conj(z[i]), np.conj(z[j])], [-z[j], z[i]]], dtype) / r
                rotations.append((i, j, U))
                z[i], z[j] = r, 0.0
            j += 1
        i = j if j > i + 1 else i + 1
    act = np.abs(z) > tol * zscale
    iact = np.flatnonzero(act)
    lam = d.copy()
    d_a = np.empty(0)
    l_a = np.empty(0)
    z_a = np.empty(0, dtype)
    nrm = np.empty(0)
    if iact.size:
        da, za = d[iact], z[iact]
        fast = mode == 'fmm' and da.size >= FMM_MIN and da.size > 2 * nleaf
        solve = ((lambda dd, ww, rr: secular_fmm(dd, ww, rr, K=K, nleaf=nleaf, with_delta=True, with_eta=True))
                 if fast else (lambda dd, ww, rr: secular_positive(dd, ww, rr, with_eta=True)))
        ma = da.size
        if rho > 0:
            out = solve(da, np.abs(za) ** 2, rho)
            la, mag, dl = out[0], out[1], out[2]
            bi, off = nearer_base(out[2], out[3])
        else:
            # the reflected problem attaches each root to a reflected grid point, so shift, base index and
            # offset reflect with it
            out = solve(-da[::-1], np.abs(za[::-1]) ** 2, -rho)
            lb, mag, dlb = out[0], out[1], out[2]
            la = -lb[::-1]
            mag = mag[::-1]
            dl = -dlb[::-1]
            bir, offr = nearer_base(out[2], out[3])
            bi = (ma - 1 - bir)[::-1]
            off = -offr[::-1]
        tiny = np.finfo(float).tiny * np.finfo(float).eps
        off = np.where(off == 0.0, np.where((rho > 0) == (bi == np.arange(ma)), tiny, -tiny), off)
        near = (bi, off)
        lam[iact] = la
        d_a, l_a = da, la
        z_a = mag * (za / np.abs(za))
        if fast:
            # The shifts come from the solver, not from l_a - d_a. Forming the difference here loses the
            # significance the shifted variable exists to keep, and the near field of the norm sum is where
            # that loss shows: on an AR(1) grid of length 1024 it costs the column norms eight digits, which
            # the eigenvectors inherit, and no interpolation order repairs it because the error is
            # cancellation in the near field and not truncation in the far field.
            gp = np.diff(d_a)
            F = CauchyFmm(d_a, l_a, dl, gp, K=K, nleaf=nleaf, near=near)
            nrm = np.sqrt(F.column_norms(np.abs(z_a) ** 2))
        else:
            den = (d_a[:, None] - d_a[bi][None, :]) - off[None, :]   # see CauchyStage._denom
            nrm = np.sqrt(np.sum(np.abs(z_a[:, None] / den) ** 2, axis=0))
    perm = np.argsort(lam, kind='stable')
    shifts = dl if iact.size else np.empty(0)
    return CauchyStage(order, rotations, act, d_a, l_a, z_a, nrm, lam[perm], perm, dtype,
                       shifts=shifts, near=near if iact.size else None)
