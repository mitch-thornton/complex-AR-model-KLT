// ---- header:begin ----
// File: c/arpklt.h
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C interface: real AR(p) KLT
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpklt.h: the fast Karhunen-Loeve transform of an autoregressive window.
 *
 * Reference implementation of Proposition 5 of arXiv:2611.11624 (Thornton, "Karhunen-Loeve transforms of
 * autoregressive windows based on matched symmetry groups"). The transform of a window of even length M = 2L of
 * a stationary AR(p) process is a parity fold, a half-length cosine core (DCT-II on the even branch, DCT-IV on
 * the odd branch) and a cascade of at most p first-order Cauchy stages.
 *
 * Design cost O(p^2 L^2), application cost O(p L^2) with the dense Cauchy stages written here, against O(M^3)
 * for a dense eigendecomposition of the window covariance.
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#ifndef ARPKLT_H
#define ARPKLT_H

#include "fastdct.h"
#include "fmmcauchy.h"

#ifdef __cplusplus
extern "C" {
#endif

/* How the Cauchy stages are stored and applied. DENSE keeps the L by L matrix of v1 to v3. FMM keeps the
 * generators and evaluates the sums by the fast multipole method of fmmcauchy.h, which takes the stage from
 * O(L^2) to O(K L log L) in both the design and the application. AUTO picks FMM above a length where it wins. */
#define ARPKLT_STAGE_AUTO  0
#define ARPKLT_STAGE_DENSE 1
#define ARPKLT_STAGE_FMM   2
#define ARPKLT_STAGE_GENERATOR 3   /* generators only, O(L) memory, direct O(L^2) sums at dense accuracy */

/* One rank-one secular stage of the real transform, in generator form. */
typedef struct {
    int n, nact, nrot, form, have_fmm;
    int *order, *perm, *iperm, *iact, *inact, *ri, *rj;
    double *ru;             /* two entries per deflation rotation: cos, sin */
    double *d, *l, *nrm, *z, *gaps;
    double *dl;            /* l - d as the secular solver holds it, length nact (stable denominators) */
    int *bi;               /* for each root, the index of the grid point it is measured from: its own, or
                            * the next one toward which the update moves it when that is nearer */
    double *lo;            /* l_j - d[bi[j]] as the solver holds it, so d_k - l_j = (d_k - d[bi[j]]) - lo[j] */
    double *lbv;           /* d[bi[j]], for the fast multipole plan */
    double *V;              /* nact by nact dense block, or NULL in the fast form */
    double *lam;            /* n eigenvalues after the stage, ascending */
    fmm_plan_t fmm;
} arpklt_stage_t;

/* How the half-length cosine cores are applied. AUTO picks FAST above a short length, where the fast form wins.
 * EXPLICIT keeps the dense L by L matrices of v1 and v2, which the validation compares against. */
/* Length thresholds at which the fast forms are selected by the AUTO modes. Shared with the model-class
 * modules so that one option set means the same thing everywhere. */
#define ARPKLT_FMM_MIN  512     /* branch length at or above which a stage uses the fast multipole form */
#define ARPKLT_FAST_MIN 64      /* branch length at or above which the cores use the fast form */

#define ARPKLT_CORE_AUTO     0
#define ARPKLT_CORE_FAST     1
#define ARPKLT_CORE_EXPLICIT 2

/* Options. Defaults: cores and stages chosen by length, interpolation order 32, leaf size 128. */
/* polyphase: AUTO takes the part (e) route whenever a(z) = b(z^m) with m >= 2 dividing M, OFF never does. */
#define ARPKLT_POLY_AUTO 0
#define ARPKLT_POLY_OFF  1

/* The largest model order the transform carries. The stage array below is sized from it. */
#define ARPKLT_MAXP 64

typedef struct { int core_mode, stage_form, fmm_K, fmm_nleaf, polyphase; } arpklt_opts_t;
void arpklt_opts_default(arpklt_opts_t *o);

typedef struct arpklt_s {
    int M, L, p, ns[2], core_mode, stage_form;
    int odd;                /* 1 when M = 2L+1, which is part (f) of the proposition */
    int m_poly;             /* polyphase factor of part (e), 1 when the route is not taken */
    struct arpklt_s *sub;   /* the length M/m transform the phases share, when m_poly > 1 */
    int dim[2];             /* branch dimensions: L and L for even M, L+1 and L for odd M */
    double sigma2;
    double *lam;            /* 2L eigenvalues of sigma^2 Q, even branch then odd branch */
    double *mu;             /* 2L eigenvalues of the covariance, same order */
    double *grid;           /* 2L core grid values, sorted within each branch */
    double *core[2];        /* L*L DCT-II and DCT-IV, row index is the frequency; NULL in the fast mode */
    arpklt_dct_t fwd[2];    /* fast cores, analysis direction; used when core_mode resolves to FAST */
    arpklt_dct_t inv[2];    /* fast cores, synthesis direction */
    int fast;               /* the resolved mode: 1 if the fast cores are in use */
    arpklt_stage_t stage[2][ARPKLT_MAXP];   /* up to p stages per branch */
    arpklt_opts_t opts;
    double *work;           /* L scratch */
} arpklt_t;

/* The largest m >= 2 with a(z) = b(z^m) and m dividing M, else 1. The admissible m are the divisors of the
 * greatest common divisor of the support of phi, which is the condition of Theorem 1(c). */
int  arpklt_polyphase_order(const double *phi, int p, int M);

/* The stage machinery, shared with the model-class modules. A stage diagonalizes diag(d) + rho z z^T: build
 * it once, then apply it or its adjoint. stage_form is one of ARPKLT_STAGE_DENSE, ARPKLT_STAGE_FMM or
 * ARPKLT_STAGE_GENERATOR.
 * The scratch arrays y and tmp are n long. */
int  arpklt_stage_build(int n, const double *d, const double *z, double rho, int stage_form,
                        int fmm_K, int fmm_nleaf, arpklt_stage_t *out);
void arpklt_stage_apply(const arpklt_stage_t *S, const double *c, double *y, double *tmp);
void arpklt_stage_adjoint(const arpklt_stage_t *S, const double *x, double *y, double *tmp);
void arpklt_stage_free(arpklt_stage_t *S);
/* The p by p corner block D1 of an AR(p) model, row major: in the core coordinates each branch of
 * sigma^2 Q is Lambda - W D1 W^T, W the first p columns of the core. p <= ARPKLT_MAXP. */
void arpklt_corner_block(const double *phi, int p, double *D1);
/* Symmetric eigendecomposition of a small dense matrix, A = V diag(w) V^T; A is overwritten. */
void arpklt_jacobi_eigh(int n, double *A, double *w, double *V);

/* Build the transform. phi holds the p autoregressive coefficients of
 * x_t = phi_1 x_{t-1} + ... + phi_p x_{t-p} + e_t with var(e) = sigma2.
 * M may be even or odd. For odd M = 2L+1 the fold keeps the centre sample unscaled, so the symmetric branch
 * has dimension L+1 and the antisymmetric branch L, the cores become the DCT-VII and the DCT-VIII on the
 * grids c(2 pi k / M) and c(pi (2k+1) / M), and the departure from the class member is still border
 * supported on the first p rows with the same corner block, so the cascade is unchanged.
 * Returns 0 on success, -1 on a bad argument, -2 on allocation failure. */
int  arpklt_init(arpklt_t *T, const double *phi, int p, int M, double sigma2);
/* As arpklt_init, with the core mode chosen explicitly. */
int  arpklt_init_opt(arpklt_t *T, const double *phi, int p, int M, double sigma2, int core_mode);
/* As arpklt_init, with every option given. */
int  arpklt_init_with(arpklt_t *T, const double *phi, int p, int M, double sigma2, const arpklt_opts_t *o);

/* The sweep schedule of the fast secular solve, exposed for measurement; see the note in arpklt.c. */
extern int arpklt_nbisect, arpklt_nnewton, arpklt_nmiddle, arpklt_newton_used;
void arpklt_free(arpklt_t *T);

/* c = U^T x and x = U c, with U the KLT basis whose columns match T->mu. Both are length M. */
void arpklt_analysis(const arpklt_t *T, const double *x, double *c);
void arpklt_synthesis(const arpklt_t *T, const double *c, double *x);

/* Exact Gaussian log-likelihood of a zero-mean window. */
double arpklt_loglik(const arpklt_t *T, const double *x);

/* The autocovariance r_0 .. r_{M-1} and the symbol c(omega) = |a(e^{i omega})|^2, exposed for testing. */
void   arpklt_autocovariance(const double *phi, int p, int M, double sigma2, double *r);
double arpklt_symbol(const double *phi, int p, double omega);

/* Orthonormal DCT-II of length n applied to x, for the benchmark against the generic transform: the explicit
 * form with a precomputed matrix, and the fast form through a plan. */
void   arpklt_dct2(int n, const double *x, double *y, const double *core);
double *arpklt_core_dct2(int n);

/* Separable two-dimensional transform: the Kronecker product of two one-dimensional transforms. */
typedef struct { arpklt_t a0, a1; int M1, M2; double *buf; } arpklt2d_t;
int  arpklt2d_init(arpklt2d_t *T, const double *phi1, int p1, int M1,
                   const double *phi2, int p2, int M2, double sigma2);
int  arpklt2d_init_opt(arpklt2d_t *T, const double *phi1, int p1, int M1,
                       const double *phi2, int p2, int M2, double sigma2, int core_mode);
int  arpklt2d_init_with(arpklt2d_t *T, const double *phi1, int p1, int M1,
                        const double *phi2, int p2, int M2, double sigma2, const arpklt_opts_t *o);
void arpklt2d_free(arpklt2d_t *T);
void arpklt2d_analysis(arpklt2d_t *T, const double *x, double *c);
void arpklt2d_synthesis(arpklt2d_t *T, const double *c, double *x);

#ifdef __cplusplus
}
#endif
#endif
