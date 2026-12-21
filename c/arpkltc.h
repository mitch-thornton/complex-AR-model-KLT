// ---- header:begin ----
// File: c/arpkltc.h
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C interface: complex AR(p) KLT
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpkltc.h: the fast Karhunen-Loeve transform of a complex autoregressive window.
 *
 * Complex-data extension of Proposition 5 of arXiv:2611.11624 (proposition and theorem numbers refer to that paper).
 * For real coefficients the real construction of the paper is used on the real and imaginary parts. For
 * complex coefficients the window covariance is Hermitian Toeplitz but not real symmetric, the parity fold is
 * unavailable, and the transform is a DFT core followed by at most 2p Hermitian Cauchy stages.
 *
 * Design cost O(p^2 M^2), application cost O(p M^2) with the Cauchy stages written here, against O(M^3) for a
 * dense Hermitian eigendecomposition. The core alone is O(M log M).
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#ifndef ARPKLTC_H
#define ARPKLTC_H

#include <complex.h>

#include "arpklt.h"
#include "fmmcauchy.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ARPKLTC_DENSE     0    /* keep each Cauchy stage as a dense block: O(p M^2) memory */
#define ARPKLTC_GENERATOR 1    /* keep only the generators d, lambda, zhat: O(p M) memory, same flops */
#define ARPKLTC_FMM       2    /* generators plus a fast multipole plan: O(p M) memory, O(K M log M) flops */

/* One rank-one secular stage, held in generator form. */
typedef struct {
    int n;
    arpklt_stage_t r;              /* the real stage on |z| */
    double complex *ph;            /* n phases of the stage vector, 1 where it vanishes */
    double *lam;                   /* n eigenvalues after the stage, ascending (owned by r) */
    double *scr;                   /* 5 n doubles of scratch */
} arpkltc_stage_t;

/* The complex stage machinery, shared with the complex model-class module. A stage diagonalizes
 * diag(d) + rho z z^H with d real and rho real; form is one of ARPKLTC_DENSE, ARPKLTC_GENERATOR or
 * ARPKLTC_FMM. Since diag(d) + rho z z^H = Phi (diag(d) + rho |z| |z|^T) Phi^H with Phi the diagonal of the
 * phases of z, the stage is the real stage of arpklt.h on |z| together with the phases, and so shares its
 * secular solver, its deflation and its treatment of roots within rounding of a grid point. A stage holds
 * its own scratch, so one stage must not be applied from two threads at once. work is not used and may be
 * NULL; the argument is kept for source compatibility. */
int  arpkltc_stage_build(int n, const double *d, const double complex *z, double rho, int form,
                         arpkltc_stage_t *S);
void arpkltc_stage_apply(const arpkltc_stage_t *S, const double complex *c, double complex *y,
                         double complex *work);
void arpkltc_stage_adjoint(const arpkltc_stage_t *S, const double complex *x, double complex *y,
                           double complex *work);
void arpkltc_stage_free(arpkltc_stage_t *S);
/* Hermitian eigendecomposition of a small dense matrix, A = V diag(w) V^H; A is overwritten. */
void arpkltc_hermitian_eigh(int n, double complex *A, double *w, double complex *V);

typedef struct {
    int M, p, ns, mode, form, pow2;    /* mode 0 real fold, 1 general */
    double sigma2;
    double *lam, *mu, *grid;           /* M each */
    arpkltc_stage_t st[16];            /* at most 2p */
    arpklt_t real_t;                   /* used when mode is 0 */
    arpklt_fft_t fft;                  /* the core transform, length M */
    double complex *work;
    double *rbuf;
} arpkltc_t;

/* Build the transform. phi holds the p complex autoregressive coefficients of
 * x_t = phi_1 x_{t-1} + ... + phi_p x_{t-p} + e_t with E|e|^2 = sigma2.
 * force_general takes the DFT route even for real coefficients. form is ARPKLTC_DENSE or ARPKLTC_GENERATOR.
 * Returns 0 on success, -1 on a bad argument, -2 on allocation failure. */
int  arpkltc_init(arpkltc_t *T, const double complex *phi, int p, int M, double sigma2,
                  int force_general, int form);
void arpkltc_free(arpkltc_t *T);

/* c = U^H x and x = U c, with U the KLT basis whose columns match T->mu. Both are length M. */
void arpkltc_analysis(const arpkltc_t *T, const double complex *x, double complex *c);
void arpkltc_synthesis(const arpkltc_t *T, const double complex *c, double complex *x);

/* Exact log-likelihood of a zero-mean circularly symmetric complex Gaussian window. */
double arpkltc_loglik(const arpkltc_t *T, const double complex *x);

/* Exposed for testing and for the benchmark. */
void   arpkltc_autocovariance(const double complex *phi, int p, int M, double sigma2, double complex *r);
double arpkltc_symbol(const double complex *phi, int p, double omega);

/* Unitary DFT through a plan from fastdct.h, which is radix-2 at a power-of-two length and Bluestein
 * otherwise, so every length is covered. sign -1 is the forward transform, matching the transform's core.
 * work must hold at least arpklt_fft_work(F) complex elements. */
void   arpkltc_udft(const arpklt_fft_t *F, const double complex *x, double complex *y, int sign,
                    double complex *work);

/* Separable two-dimensional complex transform. */
typedef struct { arpkltc_t a0, a1; int M1, M2; double complex *buf; } arpkltc2d_t;
int  arpkltc2d_init(arpkltc2d_t *T, const double complex *phi1, int p1, int M1,
                    const double complex *phi2, int p2, int M2, double sigma2,
                    int force_general, int form);
void arpkltc2d_free(arpkltc2d_t *T);
void arpkltc2d_analysis(arpkltc2d_t *T, const double complex *x, double complex *c);
void arpkltc2d_synthesis(arpkltc2d_t *T, const double complex *c, double complex *x);

#ifdef __cplusplus
}
#endif
#endif
