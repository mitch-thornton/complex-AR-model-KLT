# ---- header:begin ----
# File: python/fmm.py
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Fast multipole evaluation of the Cauchy stages and secular sums
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
"""Fast multipole evaluation of the three kernels the construction needs, in the triangular form with local
shifting (docs/FAST-MULTIPOLE-STAGES.md).

The plain fast multipole method applied to the unshifted sums is the step the literature reports as
unstable. This module follows the triangular variant with local shifting of Ou and Xia ("SuperDC: superfast divide-and-conquer eigenvalue decomposition with improved stability
for rank-structured matrices", SIAM J. Sci. Comput., doi:10.1137/21M1438633; preprint arXiv:2108.04209), which
builds on Gu and Eisenstat (SIAM J. Matrix Anal. Appl. 16(1):172-191, 1995, doi:10.1137/S0895479892241287),
Dutt, Gu and Rokhlin (SIAM J. Numer. Anal. 33(5):1689-1711, 1996, doi:10.1137/0733082) and Vogel, Xia, Cauley
and Balakrishnan (SIAM J. Sci. Comput. 38(3):A1358-A1382, 2016, doi:10.1137/15M1018812). That is what this
module implements.

Three kernels, all on one tree.

1. **The stage apply**, y_i = sum_j q_j / (d_i - lambda_j) and its transpose. Far field by Chebyshev
   interpolation of the kernel in the source variable; near field evaluated directly from the shifts
   delta_j = lambda_j - d_j and the grid gaps, so that the two differences that cancel, d_i - lambda_i and
   d_{i+1} - lambda_i, are never formed by subtracting nearly equal numbers.
2. **The secular function and its derivative**, f(lambda) = 1 + rho sum_j w_j / (d_j - lambda). The sum is
   accumulated in two parts, over sources below the target and over sources above it, which is the triangular
   split: the two parts have opposite signs and cancel against each other, so they are kept apart and combined
   once at the end rather than accumulated into one running total. The far field splits on its own, since a box
   that is far from the target lies entirely on one side of it.
3. **The Loewner weights**, sum_{j != i} log|1 + delta_j / (d_j - d_i)|. Writing the summand as
   log1p(x_{ij}) with x_{ij} = delta_j / (d_j - d_i), the far field has |x| well below one and is expanded as
   sum_k (-1)^{k+1} x^k / k, each term a Cauchy-type sum with charges delta_j^k and kernel (d_j - d_i)^{-k}, so
   all of them ride on the same tree. The near field uses log1p directly. This never forms the two large
   logarithm sums whose difference is the known cancellation.

Because the nodes arrive sorted, a tree balanced by count is also an adaptive tree over values, so clustering of
the nodes near a zero of the symbol costs accuracy in the interpolation order rather than complexity.

Everything here was checked against the dense evaluation, on node sets taken from real
symbols including ones whose nodes cluster."""
import numpy as np

__all__ = ['cheb_nodes', 'barycentric_weights', 'lagrange_matrix', 'FmmTree', 'CauchyFmm', 'SecularFmm',
           'loewner_log_sums', 'dense_cauchy']

LOG_TERMS = 10          # terms of the log1p expansion used in the far field of the Loewner sums


def cheb_nodes(a, b, K):
    """K Chebyshev points of the second kind on [a, b]."""
    t = np.cos(np.pi * np.arange(K) / (K - 1))
    return 0.5 * (a + b) + 0.5 * (b - a) * t


def barycentric_weights(K):
    w = np.ones(K)
    w[1::2] = -1.0
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def lagrange_matrix(t, w, x):
    """L[k, i] = l_k(x_i), the Lagrange basis of the nodes t evaluated at x, barycentric form."""
    D = x[None, :] - t[:, None]
    hit = np.abs(D) < 1e-300
    D = np.where(hit, 1.0, D)
    num = w[:, None] / D
    den = num.sum(axis=0)[None, :]
    L = num / den
    if hit.any():
        for c in np.flatnonzero(hit.any(axis=0)):
            L[:, c] = 0.0
            L[np.argmax(hit[:, c]), c] = 1.0
    return L


def dense_cauchy(d, lam, q):
    return (1.0 / (d[:, None] - lam[None, :])) @ q


class FmmTree:
    """A balanced binary tree over the index range, with the strong-admissibility interaction lists of a
    one-dimensional fast multipole method.

    The tree is index-based. Both node sets are sorted and interlaced, so an index box is a value box, a box
    balanced by count adapts to clustering on its own, and a box that is not adjacent to the target box lies
    entirely on one side of it, which is what makes the triangular split fall out of the far field."""

    def __init__(self, n, nleaf=64):
        self.n = int(n)
        self.nleaf = int(nleaf)
        nb = max(1, int(np.ceil(self.n / self.nleaf)))
        self.levels = max(1, int(np.ceil(np.log2(nb))) + 1)
        self.edges = [np.linspace(0, self.n, (1 << lv) + 1).astype(int) for lv in range(self.levels + 1)]
        self.inter = []
        for lv in range(2, self.levels + 1):
            nbox = 1 << lv
            lst = []
            for b in range(nbox):
                pb = b // 2
                lst.append([b2 for b2 in range(nbox)
                            if abs(b2 - b) > 1 and abs(b2 // 2 - pb) <= 1
                            and self.edges[lv][b2 + 1] > self.edges[lv][b2]])
            self.inter.append((lv, lst))
        self.leaf = self.edges[self.levels]

    def leaf_of(self):
        """The leaf index of every target."""
        out = np.empty(self.n, int)
        e = self.leaf
        for b in range(e.size - 1):
            out[e[b]:e[b + 1]] = b
        return out


class _SourceExpansion:
    """Chebyshev interpolation of the sources inside each box, for one set of source positions.

    The positions are base + shift, with base a grid of doubles and shift an optional array of small
    offsets from it. Nodes and positions are held as offsets from the first point of their box. A clustered
    grid has boxes far narrower than the spacing of doubles at their own magnitude, so absolute node
    positions cannot be represented there, and every difference is formed from grid values, whose
    difference is rounded correctly, and from these offsets. `diff` returns node minus target."""

    def __init__(self, tree, pos, K, base=None, shift=None):
        self.tree = tree
        self.K = int(K)
        self.base = np.asarray(pos if base is None else base, float)
        self.shift = None if shift is None else np.asarray(shift, float)
        unit = 0.5 * (1.0 + np.cos(np.pi * np.arange(self.K) / (self.K - 1)))
        w = barycentric_weights(self.K)
        self.levels = {}
        for lv, _ in tree.inter:
            e = tree.edges[lv]
            boxes = []
            for b in range(e.size - 1):
                j0, j1 = e[b], e[b + 1]
                if j1 <= j0:
                    boxes.append(None)
                    continue
                a, c = pos[j0], pos[j1 - 1]
                if not (c > a):
                    c = a + max(abs(a), 1.0) * 1e-300
                xl = self.base[j0:j1] - self.base[j0]
                if self.shift is not None:
                    xl = xl + (self.shift[j0:j1] - self.shift[j0])
                wl = float(xl[-1])
                if not (wl > 0.0):
                    wl = max(abs(a), 1.0) * 1e-300
                tl = wl * unit
                boxes.append(dict(j0=j0, j1=j1, tl=tl, lo=a, hi=c, width=c - a,
                                  L=lagrange_matrix(tl, w, xl)))
            self.levels[lv] = boxes

    def diff(self, bx, td, tsh=None):
        """Node positions of box bx minus the targets at td + tsh, shape (targets, K)."""
        ref = self.base[bx['j0']] - np.asarray(td, float)
        if self.shift is not None:
            ref = ref + self.shift[bx['j0']]
        if tsh is not None:
            ref = ref - tsh
        return ref[:, None] + bx['tl'][None, :]

    def moments(self, q, power=1):
        """Per box, the interpolation coefficients of the charges; power>1 raises the charges to that power,
        which is what the Loewner expansion needs."""
        out = {}
        for lv, boxes in self.levels.items():
            mm = []
            for bx in boxes:
                if bx is None:
                    mm.append(None)
                else:
                    qq = q[bx['j0']:bx['j1']]
                    mm.append(bx['L'] @ (qq if power == 1 else qq ** power))
            out[lv] = mm
        return out


ETA_GEOM = 0.75   # geometric admissibility, set by measurement; see the note on FMM_ETA in c/fmmcauchy.h


def _target_cells(d, lam):
    """Bounds on the targets at lambda: each one stays inside its own grid cell while the roots are being
    found, so the cell is a bound that holds for every sweep. The top cell is bounded by the largest root,
    which is solved before the plan is built."""
    d = np.asarray(d, float)
    lam = np.asarray(lam, float)
    lo = np.minimum(d, lam)
    hi = np.maximum(lam, np.append(d[1:], lam[-1]))
    return lo, np.maximum(hi, lo)


def build_pairs(tree, src, tlo, thi, eta=ETA_GEOM):
    """The deferred interaction plan for one pairing of target bounds with a source expansion.

    The level by level interaction list of a uniform tree assumes every box at a level is comparable in
    extent. That holds for the symbol grid of a first order window and fails for the node sets the later
    stages of the cascade act on, which are the eigenvalues the earlier stages produced and are clustered
    over many orders of magnitude. There an index balanced box can span a large part of the value range, the
    geometric test fails, and the pair falls back to a direct evaluation whose cost is the product of two
    coarse box sizes. Measured on an AR(3) window at M = 16384 that fallback came to about ten times the cost
    of a dense evaluation of the same sum, and it is what made the cascade grow faster than M log M.

    The adaptive rule fixes it: a pair that is not admissible at its own level is not evaluated there, it is
    deferred to the four pairs of children and tested one level down. Only a pair that survives to the
    deepest level is evaluated directly. On the node sets measured every deferred pair resolves by level five
    and nothing reaches the deepest level. The test uses positions only, so the plan is built once and reused
    by every kernel and every sweep, and the target bounds are widened to the enclosing grid cells so that
    one plan stays valid while the iterates move inside their brackets.

    Returns (far, direct) where far[lv] is a list of (target box, source box) pairs admissible at level lv
    and direct is the list of pairs left at the deepest level."""
    levels = tree.levels
    far = {lv: [] for lv in range(levels + 1)}
    direct = []
    nb2 = 1 << 2
    cur = [(b, b2) for b in range(nb2) for b2 in range(nb2)
           if abs(b2 - b) > 1 and abs(b2 // 2 - b // 2) <= 1]
    for lv in range(2, levels + 1):
        e = tree.edges[lv]
        boxes = src.levels.get(lv)
        nxt = []
        for (b, b2) in cur:
            if b < 0 or b2 < 0 or b + 1 >= e.size or b2 + 1 >= e.size:
                continue
            i0, i1 = e[b], e[b + 1]
            j0, j1 = e[b2], e[b2 + 1]
            if i1 <= i0 or j1 <= j0:
                continue
            bx = None if boxes is None else boxes[b2]
            Tlo, Thi = tlo[i0], thi[i1 - 1]
            if Thi < Tlo:
                Tlo, Thi = Thi, Tlo
            if bx is not None and _admissible(bx, Tlo, Thi, b2 > b, eta):
                far[lv].append((b, b2))
            elif lv < levels:
                nxt.extend((cb, cs) for cb in (2 * b, 2 * b + 1) for cs in (2 * b2, 2 * b2 + 1))
            else:
                direct.append((b, b2))
        if lv < levels:
            nbox = 1 << (lv + 1)
            nxt.extend((b, b2) for b in range(nbox) for b2 in range(nbox)
                       if abs(b2 - b) > 1 and abs(b2 // 2 - b // 2) <= 1)
        cur = nxt
    return far, direct


def _admissible(src_box, tlo, thi, right, eta=ETA_GEOM):
    """Whether a source box may be replaced by its interpolant for targets in [tlo, thi].

    Index-balanced boxes are value-adaptive but not uniform: a wide box can sit next to a narrow one, so two
    boxes that are far apart in index can be close in value, and then the Chebyshev interpolation of
    1/(x - lambda) over the source interval does not converge at the target. Convergence is governed by the
    distance from the target to the source interval measured in that interval's own width, so that is what is
    tested. A pair that fails is evaluated directly. Without this test the method looks accurate on a random
    charge vector and loses three or four digits on a unit vector, which is the case that decides whether the
    eigenvector columns come out orthonormal."""
    dist = (src_box['lo'] - thi) if right else (tlo - src_box['hi'])
    return dist > 0.0 and dist >= eta * src_box['width']


class CauchyFmm:
    """y_i = sum_j q_j / (d_i - lambda_j), and the transpose, in O(K n log n).

    Parameters
    ----------
    d, lam  ascending node sets of equal length, lambda interlacing d
    delta   lambda - d, as the secular solver computes it, used for the near field
    gaps    d[i+1] - d[i]; supplied, the two cancelling differences are formed from it
    K       interpolation order
    nleaf   leaf size
    """

    def __init__(self, d, lam, delta=None, gaps=None, K=32, nleaf=128, near=None):
        self.d = np.asarray(d, float)
        self.lam = np.asarray(lam, float)
        self.n = self.d.size
        self.K = int(K)
        self.delta = None if delta is None else np.asarray(delta, float)
        self.gaps = None if gaps is None else np.asarray(gaps, float)
        self.tree = FmmTree(self.n, nleaf)
        # near = (base index, offset) of every root: lambda_j = d[base_j] + offset_j, the base being the grid
        # point the root is nearer. Every difference d_i - lambda_j is then (d_i - lb_j) - lo_j.
        self.lb = self.lo = None
        if near is not None:
            self.lb = self.d[np.asarray(near[0])]
            self.lo = np.asarray(near[1], float)
            self.src_lam = _SourceExpansion(self.tree, self.lam, K, base=self.lb, shift=self.lo)
        elif self.delta is not None:
            self.lb, self.lo = self.d, self.delta
            self.src_lam = _SourceExpansion(self.tree, self.lam, K, base=self.d, shift=self.delta)
        else:
            self.src_lam = _SourceExpansion(self.tree, self.lam, K)     # sources at lambda, targets at d
        self.src_d = _SourceExpansion(self.tree, self.d, K)         # sources at d, targets at lambda
        tl, th = _target_cells(self.d, self.lam)
        self.pairs_dl = build_pairs(self.tree, self.src_lam, self.d, self.d)
        self.pairs_ld = build_pairs(self.tree, self.src_d, tl, th)
        self.direct = 0
        self.work = self._count()

    def _count(self):
        n = 0
        for lv, lst in self.tree.inter:
            e = self.tree.edges[lv]
            for b, l in enumerate(lst):
                nt = e[b + 1] - e[b]
                n += nt * self.K * (len(l) + 1)
        e = self.tree.leaf
        for b in range(e.size - 1):
            for b2 in (b - 1, b, b + 1):
                if 0 <= b2 < e.size - 1:
                    n += (e[b + 1] - e[b]) * (e[b2 + 1] - e[b2])
        return n

    def _near_kernel(self, i0, i1, j0, j1, transpose):
        """1 / (d_i - lambda_j) on a near-field block, with the two cancelling cases taken from delta and the
        grid gaps instead of from a difference of nearly equal numbers."""
        di = self.d[i0:i1]
        if self.lb is not None:
            Kb = (di[:, None] - self.lb[j0:j1][None, :]) - self.lo[j0:j1][None, :]
        else:
            Kb = di[:, None] - self.lam[j0:j1][None, :]
        return 1.0 / Kb if not transpose else (1.0 / Kb)

    def _run(self, q, transpose, split=False):
        q = np.asarray(q)
        self.direct = 0
        dtype = q.dtype if np.iscomplexobj(q) else float
        lo = np.zeros(self.n, dtype)
        hi = np.zeros(self.n, dtype)
        src = self.src_d if transpose else self.src_lam
        far, direct = self.pairs_ld if transpose else self.pairs_dl
        tgt_pos = self.lam if transpose else self.d
        mom = src.moments(q)
        sgn = -1.0 if transpose else 1.0              # the kernel is 1/(d - lambda) either way
        for lv in range(2, self.tree.levels + 1):
            if not far[lv]:
                continue
            e = self.tree.edges[lv]
            boxes = src.levels[lv]
            mm = mom[lv]
            for (b, b2) in far[lv]:
                i0, i1 = e[b], e[b + 1]
                if not transpose:
                    D = src.diff(boxes[b2], self.d[i0:i1])
                elif self.lb is not None:
                    D = src.diff(boxes[b2], self.lb[i0:i1], self.lo[i0:i1])
                else:
                    D = src.diff(boxes[b2], tgt_pos[i0:i1])
                contrib = -sgn * ((1.0 / D) @ mm[b2])
                if b2 < b:
                    lo[i0:i1] += contrib
                else:
                    hi[i0:i1] += contrib
        e = self.tree.leaf
        for (b, b2) in direct:                        # pairs still not admissible at the deepest level
            i0, i1 = e[b], e[b + 1]
            j0, j1 = e[b2], e[b2 + 1]
            self.direct += 1
            Kb = self._near_kernel(j0, j1, i0, i1, False).T if transpose \
                else self._near_kernel(i0, i1, j0, j1, False)
            contrib = Kb @ q[j0:j1]
            if b2 < b:
                lo[i0:i1] += contrib
            else:
                hi[i0:i1] += contrib
        for b in range(e.size - 1):                   # near field, direct
            i0, i1 = e[b], e[b + 1]
            if i1 <= i0:
                continue
            for b2 in (b - 1, b, b + 1):
                if not (0 <= b2 < e.size - 1):
                    continue
                j0, j1 = e[b2], e[b2 + 1]
                if j1 <= j0:
                    continue
                if transpose:
                    Kb = self._near_kernel(j0, j1, i0, i1, False).T
                else:
                    Kb = self._near_kernel(i0, i1, j0, j1, False)
                contrib = Kb @ q[j0:j1]
                if b2 < b:
                    lo[i0:i1] += contrib
                else:
                    hi[i0:i1] += contrib
        return (lo, hi) if split else lo + hi

    def apply(self, q):
        """y_i = sum_j q_j / (d_i - lambda_j)."""
        return self._run(q, transpose=False)

    def apply_t(self, q):
        """y_j = sum_i q_i / (d_i - lambda_j), the transpose of the same matrix."""
        return self._run(q, transpose=True)

    def column_norms(self, zsq):
        """sum_i zsq_i / (d_i - lambda_j)^2 for every j, which is what normalizing the Cauchy columns needs.

        Same tree and same interaction plan as the transpose, kernel squared: the far field interpolates
        1/(t - lambda)^2 in the source variable and the near field squares the shifted differences."""
        zsq = np.asarray(zsq, float)
        out = np.zeros(self.n)
        src = self.src_d
        far, direct = self.pairs_ld
        mom = src.moments(zsq)
        for lv in range(2, self.tree.levels + 1):
            if not far[lv]:
                continue
            e = self.tree.edges[lv]
            boxes = src.levels[lv]
            mm = mom[lv]
            for (b, b2) in far[lv]:
                i0, i1 = e[b], e[b + 1]
                if self.lb is not None:
                    D = src.diff(boxes[b2], self.lb[i0:i1], self.lo[i0:i1])
                else:
                    D = src.diff(boxes[b2], self.lam[i0:i1])
                out[i0:i1] += (1.0 / D ** 2) @ mm[b2]
        e = self.tree.leaf
        for (b, b2) in direct:
            i0, i1 = e[b], e[b + 1]
            j0, j1 = e[b2], e[b2 + 1]
            Kb = self._near_kernel(j0, j1, i0, i1, False)
            out[i0:i1] += (Kb ** 2).T @ zsq[j0:j1]
        for b in range(e.size - 1):
            i0, i1 = e[b], e[b + 1]
            if i1 <= i0:
                continue
            for b2 in (b - 1, b, b + 1):
                if not (0 <= b2 < e.size - 1):
                    continue
                j0, j1 = e[b2], e[b2 + 1]
                if j1 <= j0:
                    continue
                Kb = self._near_kernel(j0, j1, i0, i1, False)      # 1/(d_source - lambda_target)
                out[i0:i1] += (Kb ** 2).T @ zsq[j0:j1]
        return out


class SecularFmm:
    """f(lambda) = 1 + rho sum_j w_j / (d_j - lambda) and f'(lambda), evaluated at all n iterates at once.

    The sum is returned as its two one-sided parts, which is the triangular split: psi over the sources below
    the target index and phi over those above it. They have opposite signs and cancel against each other, so
    the caller combines them once rather than accumulating a single running total. The near field uses the
    shifted differences, so the terms that would cancel are never formed as differences of nearly equal
    numbers."""

    def __init__(self, d, w, rho, gaps=None, K=32, nleaf=128):
        self.d = np.asarray(d, float)
        self.w = np.asarray(w, float)
        self.rho = float(rho)
        self.n = self.d.size
        self.K = int(K)
        self.gaps = None if gaps is None else np.asarray(gaps, float)
        self.tree = FmmTree(self.n, nleaf)
        self.src = _SourceExpansion(self.tree, self.d, K)
        self.mom = self.src.moments(self.w)
        self.lam0 = self.d + 0.0
        self.pairs = None

    def _plan(self, delta):
        if self.pairs is None:
            tl, th = _target_cells(self.d, self.d + np.asarray(delta, float))
            self.pairs = build_pairs(self.tree, self.src, tl, th)
        return self.pairs

    def eval(self, delta, split=False, tb=None, to=None):
        """With lambda_k = d_k + delta_k, return (psi, phi, dpsi, dphi) so that
        f = 1 + rho (psi + phi) and f' = rho (dpsi + dphi).

        With split=True the two terms whose poles bound the interval of root k, namely j = k and j = k + 1,
        are left out of every sum. The caller adds them in closed form from w and the shift. That is what
        makes a rational step on the secular equation stable, because those two terms dominate the sums near
        a root and a model fitted to the totals loses the rest of the function to cancellation."""
        delta = np.asarray(delta, float)
        # the targets are lambda_i = tb_i + to_i, tb a grid value and to the offset from it; by default each
        # is measured from its own grid point
        if tb is None:
            tb, to = self.d, delta
        psi = np.zeros(self.n)
        phi = np.zeros(self.n)
        dpsi = np.zeros(self.n)
        dphi = np.zeros(self.n)
        far, direct = self._plan(delta)
        for lv in range(2, self.tree.levels + 1):
            if not far[lv]:
                continue
            e = self.tree.edges[lv]
            boxes = self.src.levels[lv]
            mm = self.mom[lv]
            for (b, b2) in far[lv]:
                i0, i1 = e[b], e[b + 1]
                D = self.src.diff(boxes[b2], tb[i0:i1], to[i0:i1])
                c = (1.0 / D) @ mm[b2]
                dc = (1.0 / D ** 2) @ mm[b2]
                if b2 < b:
                    psi[i0:i1] += c
                    dpsi[i0:i1] += dc
                else:
                    phi[i0:i1] += c
                    dphi[i0:i1] += dc
        e = self.tree.leaf
        for (b, b2) in direct:               # pairs still not admissible at the deepest level
            i0, i1 = e[b], e[b + 1]
            j0, j1 = e[b2], e[b2 + 1]
            Dd = (self.d[j0:j1][None, :] - tb[i0:i1][:, None]) - to[i0:i1][:, None]
            G = self.w[j0:j1][None, :] / Dd
            c = G.sum(axis=1)
            dc = (G / Dd).sum(axis=1)
            if b2 < b:
                psi[i0:i1] += c
                dpsi[i0:i1] += dc
            else:
                phi[i0:i1] += c
                dphi[i0:i1] += dc
        e = self.tree.leaf
        for b in range(e.size - 1):
            i0, i1 = e[b], e[b + 1]
            if i1 <= i0:
                continue
            for b2 in (b - 1, b, b + 1):
                if not (0 <= b2 < e.size - 1):
                    continue
                j0, j1 = e[b2], e[b2 + 1]
                if j1 <= j0:
                    continue
                ii = np.arange(i0, i1)[:, None]
                jj = np.arange(j0, j1)[None, :]
                D = (self.d[j0:j1][None, :] - tb[i0:i1][:, None]) - to[i0:i1][:, None]
                G = self.w[j0:j1][None, :] / D
                GD = G / D
                if split:
                    keep = ~((jj == ii) | (jj == ii + 1))
                    G = np.where(keep, G, 0.0)
                    GD = np.where(keep, GD, 0.0)
                c = G.sum(axis=1)
                dc = GD.sum(axis=1)
                lower = jj <= ii
                cl = np.where(lower, G, 0.0).sum(axis=1)
                dcl = np.where(lower, GD, 0.0).sum(axis=1)
                if b2 < b:
                    psi[i0:i1] += c
                    dpsi[i0:i1] += dc
                elif b2 > b:
                    phi[i0:i1] += c
                    dphi[i0:i1] += dc
                else:
                    psi[i0:i1] += cl
                    dpsi[i0:i1] += dcl
                    phi[i0:i1] += c - cl
                    dphi[i0:i1] += dc - dcl
        return psi, phi, dpsi, dphi


TGT_SEP = 1.5     # separation, in target box widths, at which the target-side Loewner interpolation is used


def loewner_log_sums(d, delta, gaps=None, K=32, nleaf=128, terms=LOG_TERMS, eta=0.02, lb=None, lo=None):
    """sum_{j != i} log|1 + delta_j / (d_j - d_i)| for every i.

    Three evaluations of a far pair, chosen by how large the shifts are against the distance.

    While the largest shift in the source box is at most eta times the distance between the two boxes, log1p
    is expanded as sum_k (-1)^{k+1} x^k / k with x = delta_j / (d_j - d_i), each order a Cauchy-type sum on
    the tree. With ten terms that reaches rounding only for ratios of a few hundredths, hence eta = 0.02.

    Otherwise the function x -> sum_j log1p(delta_j / (d_j - x)) over the source box, which is analytic
    away from the source points and their roots, is evaluated exactly at the Chebyshev nodes of the target
    box and interpolated to the targets. That is accurate to the interpolation order whatever the size of
    the shifts. A target box too close for it is split into its two children, and a leaf that is still too
    close is summed directly.

    lb and lo, when given, hold each root as lambda_j = lb_j + lo_j with lb_j the grid value it is nearer. A
    root held from its own grid point gives its terms through log1p. A root held from the next one gives
    log|((lb_j - d_i) + lo_j) / (d_j - d_i)|, since 1 + delta_j / (d_j - d_i) cancels for the points just
    beyond the root."""
    d = np.asarray(d, float)
    delta = np.asarray(delta, float)
    n = d.size
    gaps = np.diff(d) if gaps is None else np.asarray(gaps, float)
    tree = FmmTree(n, nleaf)
    src = _SourceExpansion(tree, d, K)
    out = np.zeros(n)
    moms = [src.moments(delta, power=k) for k in range(1, terms + 1)]
    far, direct = build_pairs(tree, src, d, d)
    direct_pairs = 0
    upj = np.zeros(n, bool) if lb is None else (np.asarray(lb) != d)

    def terms_direct(i0, i1, j0, j1):
        Dd = d[j0:j1][None, :] - d[i0:i1][:, None]
        same = Dd == 0.0
        Ds = np.where(same, 1.0, Dd)
        t = np.log1p(np.where(same, 0.0, delta[j0:j1][None, :] / Ds))
        u = upj[j0:j1]
        if u.any():
            num = (lb[j0:j1][None, :] - d[i0:i1][:, None]) + lo[j0:j1][None, :]
            with np.errstate(divide='ignore'):
                t = np.where(u[None, :] & ~same, np.log(np.abs(num / Ds)), t)
        return np.where(same, 0.0, t).sum(axis=1)

    def target_side(lv, b, j0, j1, slo, shi, dmax):
        nonlocal direct_pairs
        e = tree.edges[lv]
        i0, i1 = e[b], e[b + 1]
        mt = i1 - i0
        if mt <= 0:
            return
        tlo, thi = d[i0], d[i1 - 1]
        dist = (slo - thi) if slo > thi else (tlo - shi)
        bx = src.levels[lv][b] if lv in src.levels else None
        if bx is not None and mt > K and dist > dmax and dist - dmax >= TGT_SEP * (thi - tlo):
            # node of the target box minus each source point, shape (sources, K)
            Dn = src.diff(bx, d[j0:j1])                       # x - d_j
            v = np.log1p(-delta[j0:j1][:, None] / Dn)
            u = upj[j0:j1]
            if u.any():
                num = lo[j0:j1][:, None] - src.diff(bx, lb[j0:j1])   # (lb_j - x) + lo_j
                v = np.where(u[:, None], np.log(np.abs(num / Dn)), v)
            val = v.sum(axis=0)
            out[i0:i1] += val @ bx['L']
        elif lv < tree.levels and mt > K:
            target_side(lv + 1, 2 * b, j0, j1, slo, shi, dmax)
            target_side(lv + 1, 2 * b + 1, j0, j1, slo, shi, dmax)
        else:
            direct_pairs += 1
            out[i0:i1] += terms_direct(i0, i1, j0, j1)

    for lv in range(2, tree.levels + 1):
        if not far[lv]:
            continue
        e = tree.edges[lv]
        boxes = src.levels[lv]
        for (b, b2) in far[lv]:
            i0, i1 = e[b], e[b + 1]
            j0, j1 = boxes[b2]['j0'], boxes[b2]['j1']
            di = d[i0:i1]
            tlo, thi = di[0], di[-1]
            slo, shi = d[j0], d[j1 - 1]
            dist = (slo - thi) if b2 > b else (tlo - shi)
            dmax = float(np.abs(delta[j0:j1]).max())
            if dist > 0.0 and dmax <= eta * dist:
                inv = 1.0 / src.diff(boxes[b2], di)
                pw = inv.copy()
                acc = np.zeros(i1 - i0)
                for k in range(1, terms + 1):
                    acc += ((-1.0) ** (k + 1) / k) * (pw @ moms[k - 1][lv][b2])
                    pw = pw * inv
                out[i0:i1] += acc
            else:
                target_side(lv, b, j0, j1, slo, shi, dmax)
    e = tree.leaf
    for (b, b2) in direct:
        i0, i1 = e[b], e[b + 1]
        j0, j1 = e[b2], e[b2 + 1]
        direct_pairs += 1
        out[i0:i1] += terms_direct(i0, i1, j0, j1)
    e = tree.leaf
    for b in range(e.size - 1):
        i0, i1 = e[b], e[b + 1]
        if i1 <= i0:
            continue
        for b2 in (b - 1, b, b + 1):
            if not (0 <= b2 < e.size - 1):
                continue
            j0, j1 = e[b2], e[b2 + 1]
            if j1 <= j0:
                continue
            out[i0:i1] += terms_direct(i0, i1, j0, j1)
    loewner_log_sums.direct_pairs = direct_pairs
    return out
