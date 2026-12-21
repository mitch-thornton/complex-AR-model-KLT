// ---- header:begin ----
// File: c/fmmcauchy.h
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C interface: fast multipole evaluation of Cauchy stages
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* fmmcauchy.h: fast multipole evaluation of the kernels the Cauchy stages need,  in the triangular form with
 * local shifting (docs/FAST-MULTIPOLE-STAGES.md).
 *
 * One tree over the sorted index range serves five evaluations, each O(K n log n) in place of O(n^2):
 *
 *   fmm_apply        y_i = sum_j q_j / (d_i - lambda_j)
 *   fmm_apply_t      y_j = sum_i q_i / (d_i - lambda_j)
 *   fmm_colnorms     y_j = sum_i zsq_i / (d_i - lambda_j)^2, which normalizes the Cauchy columns
 *   fmm_secular      the secular function and its derivative at all n iterates, returned as its two one-sided
 *                    parts so that the caller combines them once; that is the triangular split
 *   fmm_loewner      sum_{j != i} log|1 + delta_j / (d_j - d_i)|, by a log1p expansion whose orders are
 *                    Cauchy-type sums on the same tree, so the two large logarithm sums whose difference is
 *                    the known instability are never formed
 *
 * Two safeguards decide whether this is accurate or merely fast, and both were found by measurement:
 *
 *   Local shifting. The near field takes d_i - lambda_i from the shift delta_i and d_{i+1} - lambda_i from the
 *   grid gap minus the shift, so the differences that cancel are never formed by subtracting nearly equal
 *   numbers. With this the method is more accurate than a dense evaluation of the same sum.
 *
 *   Geometric admissibility. Index-balanced boxes are value-adaptive but not uniform, so two boxes far apart
 *   in index can be close in value, and there the interpolation does not converge. A source box is replaced by
 *   its interpolant only when the target is at least ETA_GEOM of that box's own value width away; a pair that
 *   fails is evaluated directly. Without this the method looks accurate on a random charge vector and loses
 *   three or four digits on a unit vector, which is the case that decides whether the eigenvector columns come
 *   out orthonormal.
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#ifndef ARPKLT_FMMCAUCHY_H
#define ARPKLT_FMMCAUCHY_H

#include <complex.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FMM_MAXLV   32
#define FMM_ETA     0.75    /* geometric admissibility: distance in units of the source box width. Set by measurement:
                             * raising it from 0.5 to 0.75 improved the transform round trip from 9.6e-12 to
                             * 6.4e-13 at the same work, and going further to 1.0 or 1.5 bought no further
                             * accuracy while costing 14 and 40 percent more kernel evaluations. */
#define FMM_LOGTERMS 10     /* orders of the log1p expansion in the Loewner far field */

typedef struct {
    int n, K, nleaf, levels;
    const double *pos;           /* source positions, ascending, not owned */
    const double *base;          /* the grid the positions are measured from, not owned */
    const double *shift;         /* position = base + shift, or NULL when the positions are the grid itself */
    int *edge[FMM_MAXLV + 1];    /* box boundaries per level */
    int nbox[FMM_MAXLV + 1];
    double *tnode[FMM_MAXLV + 1];/* K Chebyshev nodes per box, as offsets from the first point of the box.
                                  * A clustered grid has boxes far narrower than the spacing of doubles at
                                  * their own magnitude, so absolute node positions cannot be represented,
                                  * and every difference is formed from the grid and these offsets */
    double *blo[FMM_MAXLV + 1];  /* box value interval */
    double *bhi[FMM_MAXLV + 1];
    double *lag[FMM_MAXLV + 1];  /* K by (box size) Lagrange values, boxes concatenated */
    double *bw;                  /* K barycentric weights */
} fmm_src_t;

/* A precomputed interaction plan for one pairing of target positions with a source expansion.
 *
 * The level by level interaction list of a uniform tree assumes every box at a level is comparable in extent.
 * That holds for the symbol grid of a first order window and fails for the node sets the later stages of the
 * cascade act on, which are the eigenvalues the earlier stages produced and are clustered over many orders of
 * magnitude. There an index balanced box can span a large part of the value range, the geometric test fails,
 * and the pair falls back to a direct evaluation whose cost is the product of two coarse box sizes. Measured
 * on an AR(3) window at M = 16384 that fallback came to about ten times the cost of a dense evaluation of the
 * same sum, which is what made the cascade grow faster than M log M.
 *
 * The fix is the adaptive rule: a pair that is not admissible at its own level is not evaluated there, it is
 * deferred to the four pairs of children, which are tested in turn one level down. Only at the deepest level
 * is an unresolved pair evaluated directly. On the node sets measured every deferred pair resolves by level
 * five and nothing reaches the deepest level. The test depends only on positions, so the whole structure is
 * built once with the plan and reused by every kernel and every sweep. The target intervals are widened to
 * the enclosing grid cells so that a plan stays valid while the iterates move inside their brackets. */
typedef struct {
    int levels;
    int *cnt;                    /* admissible pairs at each level, 0 below level 2 */
    int **tb;                    /* target box of each pair, per level */
    int **sb;                    /* source box of each pair, per level */
    int ndir;                    /* pairs unresolved at the deepest level */
    int *dt, *ds;
} fmm_pairs_t;

typedef struct {
    int n, K, nleaf;
    const double *d, *lam, *gaps;           /* not owned; gaps may be NULL */
    const double *lb, *lo;                  /* not owned, may be NULL: lambda_j = lb[j] + lo[j], with lb[j] the
                                             * grid value nearer the root and lo[j] its offset from it as the
                                             * solver measured it. Every difference d_i - lambda_j is formed as
                                             * (d_i - lb[j]) - lo[j], a correctly rounded difference of grid
                                             * values less a small offset, so none is a cancelled difference */
    fmm_src_t src_lam;                      /* sources at lambda */
    fmm_src_t src_d;                        /* sources at d */
    double *mom;                            /* scratch for moments, K * n */
    double *mom2;                           /* scratch for a second moment set */
    double *momlog;                         /* moments of every log1p order, one level at a time */
    fmm_pairs_t pr_dl;                      /* targets at d, sources at lambda: the apply */
    fmm_pairs_t pr_ld;                      /* targets at lambda, sources at d: transpose, norms, secular */
    fmm_pairs_t pr_dd;                      /* targets at d, sources at d: the Loewner weights */
    long direct;                            /* box pairs evaluated directly in the last call */
} fmm_plan_t;

/* Kernel evaluation counters, for evidence of the cost law that does not depend on a timer. fmm_work_far
 * counts interpolation terms evaluated in the far field, fmm_work_near counts kernel terms evaluated
 * directly, in the leaf near field and in whatever stayed inadmissible at the deepest level. Both are
 * cumulative; call fmm_work_reset before a measurement. */
extern long fmm_work_far, fmm_work_near;
void fmm_work_reset(void);

int  fmm_init(fmm_plan_t *P, const double *d, const double *lam, const double *lb, const double *lo,
              const double *gaps, int n, int K, int nleaf);
void fmm_free(fmm_plan_t *P);

void fmm_apply(fmm_plan_t *P, const double *q, double *y);
void fmm_apply_t(fmm_plan_t *P, const double *q, double *y);
void fmm_apply_c(fmm_plan_t *P, const double complex *q, double complex *y);    /* real and imaginary parts */
void fmm_apply_tc(fmm_plan_t *P, const double complex *q, double complex *y);
void fmm_colnorms(fmm_plan_t *P, const double *zsq, double *out);

/* The secular function at the targets lambda_i = tb[i] + to[i], tb a grid value and to the offset from it, as psi (sources at or below the target index) and phi (above),
 * with their derivatives: f = 1 + rho (psi + phi), f' = rho (dpsi + dphi). */
void fmm_secular(fmm_plan_t *P, const double *w, double rho, const double *tb, const double *to,
                 double *psi, double *phi, double *dpsi, double *dphi);
void fmm_secular_split(fmm_plan_t *P, const double *w, double rho, const double *tb, const double *to,
                 double *psi, double *phi, double *dpsi, double *dphi);

void fmm_loewner(fmm_plan_t *P, const double *delta, double *out);

#ifdef __cplusplus
}
#endif
#endif
