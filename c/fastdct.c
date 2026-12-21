// ---- header:begin ----
// File: c/fastdct.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: fast DCT, DST and DFT cores
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* fastdct.c: see fastdct.h.
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include "fastdct.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int is_pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

static int next_pow2(int n)
{
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

/* in-place forward radix-2 decimation in time, unnormalized, e^{-2 pi i j k / n} */
static void radix2(int n, double complex *a, const double complex *tw)
{
    int i, j, k, len, half, step;
    for (i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { double complex t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    for (len = 2; len <= n; len <<= 1) {
        half = len >> 1;
        step = n / len;
        for (i = 0; i < n; i += len)
            for (k = 0; k < half; k++) {
                double complex u = a[i + k];
                double complex v = a[i + k + half] * tw[(size_t)k * step];
                a[i + k] = u + v;
                a[i + k + half] = u - v;
            }
    }
}

int arpklt_fft_init(arpklt_fft_t *F, int n)
{
    int k;
    if (!F || n < 1) return -1;
    memset(F, 0, sizeof(*F));
    F->n = n;
    if (is_pow2(n)) {
        F->nfft = n;
        F->bluestein = 0;
    } else {
        F->nfft = next_pow2(2 * n - 1);
        F->bluestein = 1;
    }
    F->tw = (double complex *)malloc((size_t)(F->nfft / 2 > 0 ? F->nfft / 2 : 1) * sizeof(double complex));
    if (!F->tw) { arpklt_fft_free(F); return -2; }
    for (k = 0; k < F->nfft / 2; k++)
        F->tw[k] = cexp(-2.0 * M_PI * I * (double)k / (double)F->nfft);
    if (F->bluestein) {
        double complex *b;
        F->chirp = (double complex *)malloc((size_t)n * sizeof(double complex));
        F->bfft = (double complex *)malloc((size_t)F->nfft * sizeof(double complex));
        b = (double complex *)calloc((size_t)F->nfft, sizeof(double complex));
        if (!F->chirp || !F->bfft || !b) { free(b); arpklt_fft_free(F); return -2; }
        for (k = 0; k < n; k++) {
            /* k^2 mod 2n keeps the argument small, which matters for large n */
            long m = ((long)k * k) % (2L * n);
            F->chirp[k] = cexp(-M_PI * I * (double)m / (double)n);
        }
        b[0] = conj(F->chirp[0]);
        for (k = 1; k < n; k++) {
            b[k] = conj(F->chirp[k]);
            b[F->nfft - k] = conj(F->chirp[k]);
        }
        radix2(F->nfft, b, F->tw);
        memcpy(F->bfft, b, (size_t)F->nfft * sizeof(double complex));
        free(b);
    }
    return 0;
}

void arpklt_fft_free(arpklt_fft_t *F)
{
    if (!F) return;
    free(F->tw); free(F->chirp); free(F->bfft);
    memset(F, 0, sizeof(*F));
}

size_t arpklt_fft_work(const arpklt_fft_t *F)
{
    return (size_t)(F->bluestein ? F->nfft : F->n);
}

void arpklt_fft_exec(const arpklt_fft_t *F, const double complex *x, double complex *y, int sign,
                     double complex *work)
{
    int n = F->n, k;
    if (!F->bluestein) {
        for (k = 0; k < n; k++) y[k] = (sign > 0) ? conj(x[k]) : x[k];
        radix2(n, y, F->tw);
        if (sign > 0) for (k = 0; k < n; k++) y[k] = conj(y[k]);
        return;
    }
    {
        int nf = F->nfft;
        double complex *a = work;
        double inv = 1.0 / (double)nf;
        for (k = 0; k < n; k++) {
            double complex xk = (sign > 0) ? conj(x[k]) : x[k];
            a[k] = xk * F->chirp[k];
        }
        memset(a + n, 0, (size_t)(nf - n) * sizeof(double complex));
        radix2(nf, a, F->tw);
        for (k = 0; k < nf; k++) a[k] *= F->bfft[k];
        for (k = 0; k < nf; k++) a[k] = conj(a[k]);       /* inverse through the forward transform */
        radix2(nf, a, F->tw);
        for (k = 0; k < n; k++) {
            double complex v = conj(a[k]) * inv * F->chirp[k];
            y[k] = (sign > 0) ? conj(v) : v;
        }
    }
}

/* ------------------------------------------------------------------ the cosine and sine transforms */
double arpklt_core_entry(int type, int L, int j, int m)
{
    double sc = sqrt(2.0 / (double)L);
    switch (type) {
    case ARPKLT_DCT_II:
    case ARPKLT_DCT_III:
        return ((j == 0) ? sc / sqrt(2.0) : sc) * cos(M_PI * (double)j * ((double)m + 0.5) / (double)L);
    case ARPKLT_DCT_IV:
        return sc * cos(M_PI * (double)(2 * j + 1) * (double)(2 * m + 1) / (4.0 * (double)L));
    case ARPKLT_DST_VII:
    case ARPKLT_DST_VII_T:
        return sqrt(4.0 / (double)(2 * L + 1))
               * sin(M_PI * (double)(m + 1) * (double)(2 * j + 1) / (double)(2 * L + 1));
    case ARPKLT_DCT_VII:
    case ARPKLT_DCT_VII_T: {
        int Lh = L - 1, M = 2 * L - 1;             /* L is the branch dimension, Lh the half length */
        double v = (m == Lh)
                 ? sqrt(2.0 / (double)M) * cos(M_PI * (double)j)
                 : sqrt(4.0 / (double)M) * cos(2.0 * M_PI * ((double)m + 0.5) * (double)j / (double)M);
        return (j == 0) ? v / sqrt(2.0) : v;
    }
    case ARPKLT_DCT_VIII: {
        int M = 2 * L + 1;
        return sqrt(4.0 / (double)M)
               * cos(2.0 * M_PI * ((double)m + 0.5) * ((double)j + 0.5) / (double)M);
    }
    default:
        return 0.0;
    }
}

int arpklt_dct_init(arpklt_dct_t *P, int L, int type)
{
    int nfft, k, rc;
    if (!P || L < 1) return -1;
    memset(P, 0, sizeof(*P));
    P->L = L;
    P->type = type;
    switch (type) {
    case ARPKLT_DCT_II:
    case ARPKLT_DCT_III:
    case ARPKLT_DCT_IV:   nfft = 2 * L;     break;
    case ARPKLT_DST_VII:  nfft = 4 * L + 2; break;
    case ARPKLT_DST_VII_T: nfft = 2 * L + 1; break;
    case ARPKLT_DCT_VII:
    case ARPKLT_DCT_VII_T: nfft = 2 * L - 1; break;     /* M = 2(L+1-1)+1 for a branch dimension of L */
    case ARPKLT_DCT_VIII:  nfft = 2 * L + 1; break;
    default: return -1;
    }
    if ((rc = arpklt_fft_init(&P->fft, nfft)) != 0) return rc;
    P->scale = sqrt(2.0 / (double)L);
    P->post = (double complex *)malloc((size_t)L * sizeof(double complex));
    if (!P->post) { arpklt_dct_free(P); return -2; }
    switch (type) {
    case ARPKLT_DCT_II:
        for (k = 0; k < L; k++) P->post[k] = cexp(-M_PI * I * (double)k / (2.0 * (double)L));
        break;
    case ARPKLT_DCT_III:
        for (k = 0; k < L; k++) P->post[k] = cexp(M_PI * I * (double)k / (2.0 * (double)L));
        break;
    case ARPKLT_DCT_IV:
        P->pre = (double complex *)malloc((size_t)L * sizeof(double complex));
        if (!P->pre) { arpklt_dct_free(P); return -2; }
        for (k = 0; k < L; k++) {
            P->pre[k] = cexp(-M_PI * I * (double)k / (2.0 * (double)L));
            P->post[k] = cexp(-M_PI * I * (double)(2 * k + 1) / (4.0 * (double)L));
        }
        break;
    case ARPKLT_DST_VII:
        P->scale = sqrt(4.0 / (double)(2 * L + 1));
        for (k = 0; k < L; k++)
            P->post[k] = cexp(M_PI * I * (double)(2 * k + 1) / (double)(2 * L + 1));
        break;
    case ARPKLT_DST_VII_T:
        P->scale = sqrt(4.0 / (double)(2 * L + 1));
        for (k = 0; k < L; k++)
            P->post[k] = cexp(M_PI * I * (double)(k + 1) / (double)(2 * L + 1));
        break;
    case ARPKLT_DCT_VII:
        P->scale = sqrt(2.0 / (double)nfft);
        for (k = 0; k < L; k++) P->post[k] = cexp(M_PI * I * (double)k / (double)nfft);
        break;
    case ARPKLT_DCT_VII_T:
        P->scale = sqrt(4.0 / (double)nfft);
        P->pre = (double complex *)malloc((size_t)L * sizeof(double complex));
        if (!P->pre) { arpklt_dct_free(P); return -2; }
        for (k = 0; k < L; k++) P->pre[k] = cexp(M_PI * I * (double)k / (double)nfft);
        break;
    case ARPKLT_DCT_VIII:
        P->scale = sqrt(2.0 / (double)nfft);
        P->pre = (double complex *)malloc((size_t)nfft * sizeof(double complex));
        if (!P->pre) { arpklt_dct_free(P); return -2; }
        for (k = 0; k < nfft; k++) P->pre[k] = cexp(M_PI * I * (double)k / (double)nfft);
        for (k = 0; k < L; k++)
            P->post[k] = cexp(M_PI * I * ((double)k + 0.5) / (double)nfft);
        break;
    default: break;
    }
    return 0;
}

void arpklt_dct_free(arpklt_dct_t *P)
{
    if (!P) return;
    arpklt_fft_free(&P->fft);
    free(P->pre); free(P->post);
    memset(P, 0, sizeof(*P));
}

size_t arpklt_dct_work(const arpklt_dct_t *P)
{
    return (size_t)2 * P->fft.n + arpklt_fft_work(&P->fft);
}

void arpklt_dct_exec(const arpklt_dct_t *P, const double *x, double *y, double complex *work)
{
    int L = P->L, n = P->fft.n, k;
    double complex *in = work;                      /* n */
    double complex *out = work + n;                 /* n, must not overlap in */
    double complex *scratch = work + 2 * n;         /* arpklt_fft_work(&P->fft) */
    switch (P->type) {
    case ARPKLT_DCT_II:
        for (k = 0; k < L; k++) in[k] = x[k];
        memset(in + L, 0, (size_t)(n - L) * sizeof(double complex));
        arpklt_fft_exec(&P->fft, in, out, -1, scratch);
        for (k = 0; k < L; k++) y[k] = creal(out[k] * P->post[k]) * P->scale;
        y[0] /= sqrt(2.0);
        break;
    case ARPKLT_DCT_III:
        for (k = 0; k < L; k++) {
            double v = x[k] * P->scale;
            if (k == 0) v /= sqrt(2.0);
            in[k] = v * P->post[k];
        }
        memset(in + L, 0, (size_t)(n - L) * sizeof(double complex));
        arpklt_fft_exec(&P->fft, in, out, +1, scratch);
        for (k = 0; k < L; k++) y[k] = creal(out[k]);
        break;
    case ARPKLT_DCT_IV:
        for (k = 0; k < L; k++) in[k] = x[k] * P->pre[k];
        memset(in + L, 0, (size_t)(n - L) * sizeof(double complex));
        arpklt_fft_exec(&P->fft, in, out, -1, scratch);
        for (k = 0; k < L; k++) y[k] = creal(out[k] * P->post[k]) * P->scale;
        break;
    case ARPKLT_DST_VII:
        for (k = 0; k < L; k++) in[k] = x[k];
        memset(in + L, 0, (size_t)(n - L) * sizeof(double complex));
        arpklt_fft_exec(&P->fft, in, out, -1, scratch);
        for (k = 0; k < L; k++) y[k] = P->scale * cimag(P->post[k] * conj(out[2 * k + 1]));
        break;
    case ARPKLT_DST_VII_T:
        for (k = 0; k < L; k++) in[k] = x[k];
        memset(in + L, 0, (size_t)(n - L) * sizeof(double complex));
        arpklt_fft_exec(&P->fft, in, out, -1, scratch);
        for (k = 0; k < L; k++) y[k] = P->scale * cimag(P->post[k] * conj(out[k + 1]));
        break;
    case ARPKLT_DCT_VII: {
        /* Unfold to the J-symmetric vector of length M, where the sum is a half-sample-shifted transform of
         * the whole window, take one transform of length M and keep the real part. The centre sample is the
         * one that is not doubled by the fold, which is where the 1/sqrt2 on the other entries comes from. */
        int Lh = L - 1, m;
        for (m = 0; m < Lh; m++) in[m] = x[m] / sqrt(2.0);
        in[Lh] = x[Lh];
        for (m = Lh + 1; m < n; m++) in[m] = x[n - 1 - m] / sqrt(2.0);
        arpklt_fft_exec(&P->fft, in, out, +1, scratch);
        for (k = 0; k < L; k++) y[k] = P->scale * creal(out[k] * P->post[k]);
        y[0] /= sqrt(2.0);
        break;
    }
    case ARPKLT_DCT_VII_T: {
        /* As a function of the frequency index the kernel is anti-periodic with period M, so an even
         * extension in that index cancels the sum instead of doubling it. The sum is written directly as a
         * shifted transform of the zero-padded sequence, and the centre entry falls out of the same
         * transform because cos(2 pi (Lh + 1/2) k / M) is cos(pi k). */
        int Lh = L - 1;
        for (k = 0; k < L; k++) in[k] = x[k] * P->pre[k];
        in[0] /= sqrt(2.0);
        memset(in + L, 0, (size_t)(n - L) * sizeof(double complex));
        arpklt_fft_exec(&P->fft, in, out, +1, scratch);
        for (k = 0; k < Lh; k++) y[k] = P->scale * creal(out[k]);
        y[Lh] = P->scale / sqrt(2.0) * creal(out[Lh]);
        break;
    }
    case ARPKLT_DCT_VIII: {
        /* The J-antisymmetric family, which vanishes at the centre sample. Both indices carry the half
         * sample offset, so the core is symmetric and this serves both directions. */
        int m;
        for (m = 0; m < L; m++) in[m] = x[m] / sqrt(2.0) * P->pre[m];
        in[L] = 0.0;
        for (m = L + 1; m < n; m++) in[m] = -x[n - 1 - m] / sqrt(2.0) * P->pre[m];
        arpklt_fft_exec(&P->fft, in, out, +1, scratch);
        for (k = 0; k < L; k++) y[k] = P->scale * creal(out[k] * P->post[k]);
        break;
    }
    default: break;
    }
}
