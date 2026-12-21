// ---- header:begin ----
// File: c/arpkltcmod.h
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C interface: complex model classes
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpkltcmod.h: the complex model classes composed with the cyclic class, in C.
 *
 * On complex data the conjugate reversal is antilinear, so the parity fold is unavailable and the matched
 * group is the cyclic Z_M, whose transform is the DFT. The class member is then the circulant of the sampled
 * density, with eigenvalues S(2 pi j / M) and the DFT columns as eigenvectors, and the departure of the
 * window covariance from it is what the cascade has to remove.
 *
 * Three constructions share the code path, differing only in the autocovariance and the rank bound:
 *
 *   complex ARMA(p, q) and MA(q): the departure has rank 2 max(p, q) for M > 2q.
 *   complex co-channel sums: the bound of the ARMA representation the sum admits.
 *   complex integrated windows: the real DST-VII class carries no low-rank departure for these, since it is
 *   real symmetric, while on the cyclic class the departure is exactly border-supported of rank 2(p+d).
 *
 * As in the real module the construction is on the covariance side and forms nothing of size M by M: the
 * departure is applied as a Hermitian Toeplitz product by circulant embedding minus a circulant product,
 * both by FFT, its range is found by randomized sampling at the bound, and the small Hermitian matrix that
 * comes out gives the rank-one Hermitian stages.
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#ifndef ARPKLT_CMOD_H
#define ARPKLT_CMOD_H

#include <complex.h>

#include "arpklt.h"
#include "arpkltc.h"
#include "fastdct.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ARPKLTCMOD_MAXR     64
#define ARPKLTCMOD_OVERSAMP 6

typedef struct {
    int M, rank_bound, rank, ns, form;
    double sigma2;
    double *mu;                      /* M eigenvalues of the covariance, matching the coefficients */
    double *grid;                    /* the sampled density, sorted, for reporting */
    double complex *rseq;            /* r_0 to r_{M-1}; the sequence is Hermitian, r_{-k} = conj(r_k) */
    double *csym;                    /* the circulant symbol of the class member, length M */
    arpklt_fft_t fft;                /* length M, the DFT core */
    arpklt_fft_t tf;                 /* length 2M, the Toeplitz apply */
    double complex *tbuf;            /* the circulant symbol of the Toeplitz apply, length 2M */
    arpkltc_stage_t st[ARPKLTCMOD_MAXR];
    double complex *work;
} arpkltcma_t;

/* S(omega) = sigma^2 |b(e^{-i omega})|^2 / |a(e^{-i omega})|^2 for complex coefficients. */
void arpkltcma_spectrum(const double complex *phi, int p, const double complex *theta, int q,
                        double sigma2, const double *omega, int n, double *out);
/* r_0 to r_{M-1} of a complex ARMA process. Exact and finite for a pure MA model, by refined quadrature
 * otherwise. The convention is r_k = E[x_{t+k} conj(x_t)]. */
int  arpkltcma_autocov(const double complex *phi, int p, const double complex *theta, int q,
                       int M, double sigma2, double complex *r);

int  arpkltcma_init(arpkltcma_t *T, const double complex *phi, int p, const double complex *theta, int q,
                    int M, double sigma2, int form);
int  arpkltcma_init_sum(arpkltcma_t *T, int nparts, const double complex *const *phis, const int *ps,
                        const double complex *const *thetas, const int *qs, const double *s2s,
                        int M, int form);
/* A complex integrated window, ARIMA(p, d, 0), on the cyclic class. */
int  arpkltcarima_init(arpkltcma_t *T, const double complex *phi, int p, int d, int M, double sigma2,
                       int form);

void   arpkltcma_free(arpkltcma_t *T);
void   arpkltcma_analysis(const arpkltcma_t *T, const double complex *x, double complex *c);
void   arpkltcma_synthesis(const arpkltcma_t *T, const double complex *c, double complex *x);
double arpkltcma_loglik(const arpkltcma_t *T, const double complex *x);

typedef struct { arpkltcma_t a0, a1; int M1, M2; double complex *buf; } arpkltcma2d_t;
int  arpkltcma2d_init(arpkltcma2d_t *T, const double complex *phi1, int p1, const double complex *th1,
                      int q1, int M1, const double complex *phi2, int p2, const double complex *th2,
                      int q2, int M2, double sigma2, int form);
void arpkltcma2d_free(arpkltcma2d_t *T);
void arpkltcma2d_analysis(const arpkltcma2d_t *T, const double complex *x, double complex *c);
void arpkltcma2d_synthesis(const arpkltcma2d_t *T, const double complex *c, double complex *x);

#ifdef __cplusplus
}
#endif
#endif
