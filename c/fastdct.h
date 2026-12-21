// ---- header:begin ----
// File: c/fastdct.h
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C interface: fast trigonometric cores
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* fastdct.h: general-length complex FFT, and the orthonormal cosine and sine transforms the construction needs,
 * built on it.
 *
 * The transforms here replace the explicit L by L core matrices of v1 and v2. Each costs O(L log L).
 *
 *   type 2   orthonormal DCT-II,  y_k = g_k sqrt(2/L) sum_n x_n cos(pi k (n + 1/2) / L), g_0 = 1/sqrt(2)
 *   type 3   its transpose, the orthonormal DCT-III
 *   type 4   orthonormal DCT-IV, which is its own inverse
 *   type 7   orthonormal DST-VII in the analysis direction, U^T x, with
 *            U[n][k] = sqrt(4/(2L+1)) sin(pi (n+1) (2k+1) / (2L+1))
 *   type 8   its transpose, U x
 *
 * Each is evaluated through one complex FFT with pre and post twiddles: length 2L for the cosine types, 4L+2 for
 * type 7 and 2L+1 for type 8. The FFT is radix-2 when its length is a power of two and Bluestein otherwise, so
 * every length is covered; the DST-VII lengths are never powers of two, which is why Bluestein is here.
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#ifndef ARPKLT_FASTDCT_H
#define ARPKLT_FASTDCT_H

#include <complex.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n;                      /* the DFT length */
    int nfft;                   /* the radix-2 length used: n itself, or the Bluestein length */
    int bluestein;
    double complex *tw;         /* nfft/2 radix-2 twiddles */
    double complex *chirp;      /* n entries, e^{-i pi k^2 / n}, Bluestein only */
    double complex *bfft;       /* nfft entries, the transform of the Bluestein kernel */
} arpklt_fft_t;

int    arpklt_fft_init(arpklt_fft_t *F, int n);
void   arpklt_fft_free(arpklt_fft_t *F);
size_t arpklt_fft_work(const arpklt_fft_t *F);     /* complex scratch elements arpklt_fft_exec needs */

/* Unnormalized DFT of length F->n. sign -1 is the forward transform, e^{-2 pi i j k / n}; +1 its conjugate.
 * x and y may not overlap. work must hold at least arpklt_fft_work(F) complex elements. */
void   arpklt_fft_exec(const arpklt_fft_t *F, const double complex *x, double complex *y, int sign,
                       double complex *work);

#define ARPKLT_DCT_II  2
#define ARPKLT_DCT_III 3
#define ARPKLT_DCT_IV  4
#define ARPKLT_DST_VII 7
#define ARPKLT_DST_VII_T 8
/* The odd-length cores of part (f), for a window of length M = 2L+1. The transform dimension is passed as the
 * length argument: L+1 for the symmetric branch, where M = 2(dim)-1, and L for the antisymmetric branch,
 * where M = 2(dim)+1. DCT_VIII is symmetric and serves both directions, as the DCT-IV does at even lengths. */
#define ARPKLT_DCT_VII   11
#define ARPKLT_DCT_VII_T 12
#define ARPKLT_DCT_VIII  13

typedef struct {
    int L, type;
    arpklt_fft_t fft;
    double complex *pre, *post;
    double scale;
} arpklt_dct_t;

int    arpklt_dct_init(arpklt_dct_t *P, int L, int type);
void   arpklt_dct_free(arpklt_dct_t *P);
size_t arpklt_dct_work(const arpklt_dct_t *P);     /* complex scratch elements arpklt_dct_exec needs */
void   arpklt_dct_exec(const arpklt_dct_t *P, const double *x, double *y, double complex *work);

/* The entry at row j, column m of the explicit core, for the few columns the design stage needs. */
double arpklt_core_entry(int type, int L, int j, int m);

#ifdef __cplusplus
}
#endif
#endif
