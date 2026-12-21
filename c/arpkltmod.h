// ---- header:begin ----
// File: c/arpkltmod.h
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C interface: real model classes (MA, ARMA, integrated)
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpkltmod.h: the other real model classes, in C.
 *
 * Three constructions share one code path here, because all three are the same statement with a different
 * autocovariance sequence and a different rank bound.
 *
 *   ARMA(p, q) and MA(q), on the DCT-II class.  Corollary 2: for M > 2q the departure of the window
 *   covariance from its class member has rank at most 2 max(p, q), and Corollary 3 gives the MA case as
 *   Hankel corners of rank 2q.
 *
 *   Co-channel sums of uncorrelated components, on the same class. A sum of ARMA components is itself ARMA,
 *   so the bound is the one Corollary 2 gives for the ARMA representation the sum admits.
 *
 *   Integrated windows, on the DST-VII class, by arpkltarima_init. Proposition 1: the columns are
 *   proportional to sin(pi (n+1)(k+1/2) / (M+1/2)), and for a pinned start the departure sits on the first
 *   p+d-1 and last p+d rows with rank at most 2(p+d)-1.
 *
 * The construction is on the covariance side rather than the precision side, and it never forms anything of
 * size M by M. The branch block of the departure is applied as a Toeplitz product by circulant embedding,
 * folded, taken through the cosine core and then reduced by the diagonal the class member becomes in core
 * coordinates. Its range is found by randomized sampling at the rank bound, the small symmetric matrix that
 * comes out is diagonalized, and the result is the usual cascade of rank-one secular stages, so everything
 * from the fast multipole plan downwards is shared with the AR(p) path.
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#ifndef ARPKLT_MOD_H
#define ARPKLT_MOD_H

#include "arpklt.h"
#include "fastdct.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ARPKLTMOD_MAXR     64     /* most stages a branch may carry */
#define ARPKLTMOD_OVERSAMP 6      /* random vectors beyond the rank bound, for the range finder */

typedef struct {
    int M, L, rank_bound, fast, stage_form;
    int rank[2], ns[2];
    double sigma2;
    double *mu;                   /* M eigenvalues, branch 0 then branch 1, matching the coefficients */
    double *grid;                 /* the two branch grids, each sorted, for reporting */
    double *rseq;                 /* the autocovariance, r_0 to r_{M-1} */
    double *core[2];              /* explicit cores, or NULL in the fast mode */
    arpklt_dct_t fwd[2], inv[2];
    arpklt_stage_t stage[2][ARPKLTMOD_MAXR];
    arpklt_fft_t tf;              /* length 2M, for the Toeplitz apply */
    double *tbuf;                 /* the circulant symbol of the Toeplitz apply, length 2M */
    arpklt_opts_t opts;
    int dst_class;                /* 1 for the DST-VII class of an integrated window, 0 for the DCT-II class */
    int dim;                      /* branch dimension: L on the DCT-II class, M on the DST-VII class */
    int nbranch;                  /* 2 on the DCT-II class, 1 on the DST-VII class */
} arpkltma_t;

/* S(omega) = sigma^2 |b(e^{-i omega})|^2 / |a(e^{-i omega})|^2 at n frequencies. */
void arpkltma_spectrum(const double *phi, int p, const double *theta, int q, double sigma2,
                       const double *omega, int n, double *out);
/* r_0 to r_{M-1}. Exact and finite for a pure MA model, by refined quadrature of the density otherwise.
 * Returns 0, or -2 on allocation failure. */
int  arpkltma_autocov(const double *phi, int p, const double *theta, int q, int M, double sigma2, double *r);

/* An ARMA(p, q) window. theta may be NULL with q = 0, which is the AR(p) case on the covariance side. */
int  arpkltma_init(arpkltma_t *T, const double *phi, int p, const double *theta, int q,
                   int M, double sigma2, const arpklt_opts_t *o);
/* A co-channel sum of nparts uncorrelated components. phis[i] has ps[i] coefficients, thetas[i] has qs[i],
 * and s2s[i] is its innovation variance; thetas[i] may be NULL when qs[i] is 0. */
int  arpkltma_init_sum(arpkltma_t *T, int nparts, const double *const *phis, const int *ps,
                       const double *const *thetas, const int *qs, const double *s2s,
                       int M, const arpklt_opts_t *o);
/* The rank bound 2 max(p, q) of the ARMA representation a sum of these components admits. */
int  arpkltma_sum_rank_bound(int nparts, const int *ps, const int *qs);

/* An integrated window, ARIMA(p, d, 0) with a pinned start, on the DST-VII class. */
int  arpkltarima_init(arpkltma_t *T, const double *phi, int p, int d, int M, double sigma2,
                      const arpklt_opts_t *o);

/* An integrated window on the covariance side, ARIMA(p, 1, q), on the DST-VII class. The window of the
 * integrated process is the cumulative sum of the ARMA window, so its covariance is C R_y C^T, and the
 * class member carries S_y(omega_k) / (2 - 2 cos omega_k). The departure rank is found by sampling at the
 * bound 2 max(p, q) rather than assumed. theta may be NULL with q = 0. */
int  arpkltarimacov_init(arpkltma_t *T, const double *phi, int p, const double *theta, int q,
                         int M, double sigma2, const arpklt_opts_t *o);

void   arpkltma_free(arpkltma_t *T);
void   arpkltma_analysis(const arpkltma_t *T, const double *x, double *c);
void   arpkltma_synthesis(const arpkltma_t *T, const double *c, double *x);
double arpkltma_loglik(const arpkltma_t *T, const double *x);

/* Separable two dimensions, covariance R1 kron R2. */
typedef struct { arpkltma_t a0, a1; int M1, M2; double *buf; } arpkltma2d_t;
int  arpkltma2d_init(arpkltma2d_t *T, const double *phi1, int p1, const double *th1, int q1, int M1,
                     const double *phi2, int p2, const double *th2, int q2, int M2,
                     double sigma2, const arpklt_opts_t *o);
void arpkltma2d_free(arpkltma2d_t *T);
void arpkltma2d_analysis(const arpkltma2d_t *T, const double *x, double *c);
void arpkltma2d_synthesis(const arpkltma2d_t *T, const double *c, double *x);

#ifdef __cplusplus
}
#endif
#endif
