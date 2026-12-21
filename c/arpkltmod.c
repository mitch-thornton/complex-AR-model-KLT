// ---- header:begin ----
// File: c/arpkltmod.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: real model classes (MA, ARMA, integrated)
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpkltmod.c: ARMA and MA windows, co-channel sums and integrated windows, in C.
 * See arpkltmod.h for what the three constructions share.
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>

#include "arpkltmod.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAXCOEF 64

/* ------------------------------------------------------------------ the model */
void arpkltma_spectrum(const double *phi, int p, const double *theta, int q, double sigma2,
                       const double *omega, int n, double *out)
{
    int i, k;
    for (i = 0; i < n; i++) {
        double complex A = 1.0, B = 1.0;
        double w = omega[i];
        for (k = 0; k < p; k++) A -= phi[k] * cexp(-I * w * (double)(k + 1));
        for (k = 0; k < q; k++) B += theta[k] * cexp(-I * w * (double)(k + 1));
        {
            double na = cabs(A), nb = cabs(B);
            out[i] = sigma2 * nb * nb / (na * na);
        }
    }
}

static int next_pow2(int n)
{
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

/* One quadrature pass: r_k = the kth Fourier coefficient of the density on N points. */
static int autocov_pass(const double *phi, int p, const double *theta, int q, int M, double sigma2,
                        int N, double *r)
{
    arpklt_fft_t F;
    double *w = NULL, *S = NULL;
    double complex *in = NULL, *out = NULL, *scr = NULL;
    int j, rc = 0;
    if (arpklt_fft_init(&F, N) != 0) return -2;
    w = (double *)calloc((size_t)N, sizeof(double));
    S = (double *)malloc((size_t)N * sizeof(double));
    in = (double complex *)malloc((size_t)N * sizeof(double complex));
    out = (double complex *)malloc((size_t)N * sizeof(double complex));
    scr = (double complex *)malloc((arpklt_fft_work(&F) + 1) * sizeof(double complex));
    if (!w || !S || !in || !out || !scr) { rc = -2; goto done; }
    for (j = 0; j < N; j++) w[j] = 2.0 * M_PI * (double)j / (double)N;
    arpkltma_spectrum(phi, p, theta, q, sigma2, w, N, S);
    for (j = 0; j < N; j++) in[j] = S[j];
    arpklt_fft_exec(&F, in, out, +1, scr);               /* sum_j S_j e^{+2 pi i j k / N} */
    for (j = 0; j < M && j < N; j++) r[j] = creal(out[j]) / (double)N;
    for (; j < M; j++) r[j] = 0.0;
done:
    arpklt_fft_free(&F);
    free(w); free(S); free(in); free(out); free(scr);
    return rc;
}

int arpkltma_autocov(const double *phi, int p, const double *theta, int q, int M, double sigma2, double *r)
{
    int N, k, rc;
    double *r2 = NULL;
    if (p == 0) {                                        /* a pure MA model: the sum is exact and finite */
        double b[MAXCOEF + 1];
        int i, s;
        if (q > MAXCOEF) return -1;
        b[0] = 1.0;
        for (i = 0; i < q; i++) b[i + 1] = theta[i];
        for (k = 0; k < M; k++) {
            double acc = 0.0;
            if (k <= q)
                for (s = 0; s + k <= q; s++) acc += b[s] * b[s + k];
            r[k] = sigma2 * acc;
        }
        return 0;
    }
    N = next_pow2(64 * M > 4096 ? 64 * M : 4096);
    r2 = (double *)malloc((size_t)M * sizeof(double));
    if (!r2) return -2;
    for (;;) {
        if ((rc = autocov_pass(phi, p, theta, q, M, sigma2, N, r)) != 0) { free(r2); return rc; }
        if ((rc = autocov_pass(phi, p, theta, q, M, sigma2, 2 * N, r2)) != 0) { free(r2); return rc; }
        {
            double worst = 0.0, sc = fabs(r2[0]) > 1e-300 ? fabs(r2[0]) : 1e-300;
            for (k = 0; k < M; k++) {
                double d = fabs(r[k] - r2[k]) / sc;
                if (d > worst) worst = d;
            }
            memcpy(r, r2, (size_t)M * sizeof(double));
            if (worst <= 1e-15 || N >= (1 << 21)) break;
        }
        N *= 2;
    }
    free(r2);
    return 0;
}

int arpkltma_sum_rank_bound(int nparts, const int *ps, const int *qs)
{
    /* A sum of uncorrelated ARMA components is ARMA with autoregressive order the sum of the p's and
     * moving-average order at most the largest of q_i + (sum of the other p's). Corollary 2 then bounds the
     * departure by twice the larger of the two. */
    int i, j, psum = 0, qmax = 0, r;
    for (i = 0; i < nparts; i++) psum += ps[i];
    for (i = 0; i < nparts; i++) {
        int oth = 0;
        for (j = 0; j < nparts; j++) if (j != i) oth += ps[j];
        if (qs[i] + oth > qmax) qmax = qs[i] + oth;
    }
    r = psum > qmax ? psum : qmax;
    return 2 * r;
}

/* ------------------------------------------------------------------ the branch operator */
static void fold_pair(int M, const double *x, double *s, double *a)
{
    int L = M / 2, j;
    for (j = 0; j < L; j++) {
        double u = x[j], w = x[M - 1 - j];
        s[j] = (u + w) / sqrt(2.0);
        a[j] = (u - w) / sqrt(2.0);
    }
}

static void unfold_one(int M, int which, const double *t, double *x)
{
    int L = M / 2, j;
    for (j = 0; j < L; j++) {
        double v = t[j] / sqrt(2.0);
        x[j] = v;
        x[M - 1 - j] = (which == 0) ? v : -v;
    }
}

/* y = R x with R the symmetric Toeplitz matrix of the autocovariance, by circulant embedding. */
static void toeplitz_apply(const arpkltma_t *T, const double *x, double *y,
                           double complex *in, double complex *out, double complex *scr)
{
    int M = T->M, n = 2 * M, j;
    for (j = 0; j < M; j++) in[j] = x[j];
    for (j = M; j < n; j++) in[j] = 0.0;
    arpklt_fft_exec(&T->tf, in, out, -1, scr);
    for (j = 0; j < n; j++) out[j] *= ((const double complex *)T->tbuf)[j];
    arpklt_fft_exec(&T->tf, out, in, +1, scr);
    for (j = 0; j < M; j++) y[j] = creal(in[j]) / (double)n;
}

typedef struct {
    const arpkltma_t *T;
    int which;
    const double *grid;
    double *t, *xf, *s, *a;
    double complex *in, *out, *scr;
} branchop_t;

/* out = (K E^T R E K^T - diag(grid)) v, the branch block of the departure in core coordinates. */
static void branch_matvec(branchop_t *B, const double *v, double *res)
{
    const arpkltma_t *T = B->T;
    int L = T->L, j;
    if (T->fast) arpklt_dct_exec(&T->inv[B->which], v, B->t, B->scr);
    else {
        int r;
        for (j = 0; j < L; j++) {
            double acc = 0.0;
            for (r = 0; r < L; r++) acc += T->core[B->which][(size_t)r * L + j] * v[r];
            B->t[j] = acc;
        }
    }
    unfold_one(T->M, B->which, B->t, B->xf);
    toeplitz_apply(T, B->xf, B->xf, B->in, B->out, B->scr);
    fold_pair(T->M, B->xf, B->s, B->a);
    {
        const double *yb = (B->which == 0) ? B->s : B->a;
        if (T->fast) arpklt_dct_exec(&T->fwd[B->which], yb, res, B->scr);
        else {
            int r;
            for (j = 0; j < L; j++) {
                const double *row = T->core[B->which] + (size_t)j * L;
                double acc = 0.0;
                for (r = 0; r < L; r++) acc += row[r] * yb[r];
                res[j] = acc;
            }
        }
    }
    for (j = 0; j < L; j++) res[j] -= B->grid[j] * v[j];
}

/* Modified Gram-Schmidt with one reorthogonalization pass, which is enough at these column counts. */
static int orthonormalize(int n, int k, double *Y, int *kept)
{
    int i, j, t, m = 0;
    for (i = 0; i < k; i++) {
        double *col = Y + (size_t)i * n;
        double nrm = 0.0;
        for (t = 0; t < 2; t++)
            for (j = 0; j < m; j++) {
                const double *q = Y + (size_t)j * n;
                double dot = 0.0;
                int u;
                for (u = 0; u < n; u++) dot += q[u] * col[u];
                for (u = 0; u < n; u++) col[u] -= dot * q[u];
            }
        for (j = 0; j < n; j++) nrm += col[j] * col[j];
        nrm = sqrt(nrm);
        if (nrm < 1e-12) continue;
        for (j = 0; j < n; j++) col[j] /= nrm;
        if (m != i) memcpy(Y + (size_t)m * n, col, (size_t)n * sizeof(double));
        m++;
    }
    *kept = m;
    return 0;
}

/* A deterministic generator, so a run reproduces: a 64-bit linear congruence and a Box-Muller pair. */
static double nrand(unsigned long long *st)
{
    double u1, u2;
    *st = *st * 6364136223846793005ULL + 1442695040888963407ULL;
    u1 = (double)((*st >> 11) + 1) / 9007199254740994.0;
    *st = *st * 6364136223846793005ULL + 1442695040888963407ULL;
    u2 = (double)((*st >> 11) + 1) / 9007199254740994.0;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* ------------------------------------------------------------------ the build */
static int build_dct2_class(arpkltma_t *T, const double *g0, const double *g1)
{
    int L = T->L, M = T->M, b, i, j, k, nsamp, rc = 0;
    int nmax = T->rank_bound + ARPKLTMOD_OVERSAMP;
    double *Y = NULL, *Z = NULL, *Bm = NULL, *sv = NULL, *G = NULL;
    double *z = NULL, *zt = NULL, *scratch = NULL, *lam = NULL;
    branchop_t B;
    unsigned long long st = 88172645463325252ULL;
    if (nmax > L) nmax = L;
    nsamp = nmax;
    Y = (double *)malloc((size_t)L * nsamp * sizeof(double));
    Z = (double *)malloc((size_t)L * nsamp * sizeof(double));
    Bm = (double *)malloc((size_t)nsamp * nsamp * sizeof(double));
    sv = (double *)malloc((size_t)nsamp * sizeof(double));
    G = (double *)malloc((size_t)nsamp * nsamp * sizeof(double));
    z = (double *)malloc((size_t)L * sizeof(double));
    zt = (double *)malloc((size_t)L * sizeof(double));
    scratch = (double *)malloc((size_t)L * sizeof(double));
    lam = (double *)malloc((size_t)L * sizeof(double));
    B.t = (double *)malloc((size_t)L * sizeof(double));
    B.xf = (double *)malloc((size_t)M * sizeof(double));
    B.s = (double *)malloc((size_t)L * sizeof(double));
    B.a = (double *)malloc((size_t)L * sizeof(double));
    B.in = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    B.out = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    {
        size_t wn = arpklt_fft_work(&T->tf) + 1;
        size_t dn = T->fast ? arpklt_dct_work(&T->fwd[0]) : 1;
        size_t dn1 = T->fast ? arpklt_dct_work(&T->fwd[1]) : 1;
        if (dn1 > dn) dn = dn1;
        if (dn > wn) wn = dn;
        B.scr = (double complex *)malloc(wn * sizeof(double complex));
    }
    if (!Y || !Z || !Bm || !sv || !G || !z || !zt || !scratch || !lam
        || !B.t || !B.xf || !B.s || !B.a || !B.in || !B.out || !B.scr) { rc = -2; goto done; }
    B.T = T;
    for (b = 0; b < 2; b++) {
        int kept = 0, nkeep;
        const double *grid = (b == 0) ? g0 : g1;
        B.which = b;
        B.grid = grid;
        for (i = 0; i < nsamp; i++)
            for (j = 0; j < L; j++) Y[(size_t)i * L + j] = nrand(&st);
        for (i = 0; i < nsamp; i++) branch_matvec(&B, Y + (size_t)i * L, Z + (size_t)i * L);
        memcpy(Y, Z, (size_t)L * nsamp * sizeof(double));
        orthonormalize(L, nsamp, Y, &kept);
        if (kept == 0) {                                 /* no departure at all: the class member is exact */
            T->rank[b] = 0;
            T->ns[b] = 0;
            for (j = 0; j < L; j++) {
                T->mu[(size_t)b * L + j] = grid[j];
                T->grid[(size_t)b * L + j] = grid[j];
            }
            continue;
        }
        for (i = 0; i < kept; i++) branch_matvec(&B, Y + (size_t)i * L, Z + (size_t)i * L);
        for (i = 0; i < kept; i++)
            for (j = 0; j < kept; j++) {
                double acc = 0.0;
                for (k = 0; k < L; k++) acc += Y[(size_t)i * L + k] * Z[(size_t)j * L + k];
                Bm[(size_t)i * kept + j] = acc;
            }
        for (i = 0; i < kept; i++)                       /* symmetrize, the departure is symmetric */
            for (j = i + 1; j < kept; j++) {
                double v = 0.5 * (Bm[(size_t)i * kept + j] + Bm[(size_t)j * kept + i]);
                Bm[(size_t)i * kept + j] = Bm[(size_t)j * kept + i] = v;
            }
        arpklt_jacobi_eigh(kept, Bm, sv, G);
        {
            double smax = 0.0;
            for (i = 0; i < kept; i++) if (fabs(sv[i]) > smax) smax = fabs(sv[i]);
            if (smax < 1e-300) smax = 1.0;
            nkeep = 0;
            for (j = 0; j < L; j++) lam[j] = grid[j];
            T->ns[b] = 0;
            for (i = 0; i < kept; i++) {
                if (fabs(sv[i]) < 1e-12 * smax) continue;
                if (T->ns[b] >= ARPKLTMOD_MAXR) { rc = -1; goto done; }
                for (j = 0; j < L; j++) {
                    double acc = 0.0;
                    for (k = 0; k < kept; k++) acc += Y[(size_t)k * L + j] * G[(size_t)k * kept + i];
                    z[j] = acc;
                }
                for (k = 0; k < T->ns[b]; k++) {
                    arpklt_stage_adjoint(&T->stage[b][k], z, zt, scratch);
                    memcpy(z, zt, (size_t)L * sizeof(double));
                }
                if (arpklt_stage_build(L, lam, z, sv[i], T->stage_form, T->opts.fmm_K,
                                       T->opts.fmm_nleaf, &T->stage[b][T->ns[b]]) != 0) { rc = -2; goto done; }
                memcpy(lam, T->stage[b][T->ns[b]].lam, (size_t)L * sizeof(double));
                T->ns[b]++;
                nkeep++;
            }
            T->rank[b] = nkeep;
            for (j = 0; j < L; j++) {
                T->mu[(size_t)b * L + j] = lam[j];
                T->grid[(size_t)b * L + j] = grid[j];
            }
        }
    }
done:
    free(Y); free(Z); free(Bm); free(sv); free(G); free(z); free(zt); free(scratch); free(lam);
    free(B.t); free(B.xf); free(B.s); free(B.a); free(B.in); free(B.out); free(B.scr);
    return rc;
}

static int dbl_cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static int setup_common(arpkltma_t *T, int M, double sigma2, const arpklt_opts_t *o, int rank_bound)
{
    int L = M / 2, b;
    arpklt_opts_t od;
    if (!T) return -1;
    if (!o) { arpklt_opts_default(&od); o = &od; }
    memset(T, 0, sizeof(*T));
    T->opts = *o;
    T->M = M; T->L = L; T->sigma2 = sigma2;
    T->rank_bound = rank_bound;
    T->dst_class = 0;
    T->dim = L;
    T->nbranch = 2;
    T->stage_form = (o->stage_form == ARPKLT_STAGE_AUTO)
                        ? ((L >= ARPKLT_FMM_MIN) ? ARPKLT_STAGE_FMM : ARPKLT_STAGE_DENSE)
                        : o->stage_form;
    T->fast = (o->core_mode == ARPKLT_CORE_FAST)
              || (o->core_mode == ARPKLT_CORE_AUTO && L >= ARPKLT_FAST_MIN);
    T->mu = (double *)malloc((size_t)M * sizeof(double));
    T->grid = (double *)malloc((size_t)M * sizeof(double));
    T->rseq = (double *)calloc((size_t)M, sizeof(double));   /* the sum path accumulates onto it */
    if (!T->mu || !T->grid || !T->rseq) return -2;
    if (arpklt_fft_init(&T->tf, 2 * M) != 0) return -2;
    T->tbuf = (double *)malloc((size_t)2 * M * sizeof(double complex));
    if (!T->tbuf) return -2;
    if (T->fast) {
        int tf2[2] = {ARPKLT_DCT_II, ARPKLT_DCT_IV};
        int tb2[2] = {ARPKLT_DCT_III, ARPKLT_DCT_IV};
        for (b = 0; b < 2; b++)
            if (arpklt_dct_init(&T->fwd[b], L, tf2[b]) != 0 || arpklt_dct_init(&T->inv[b], L, tb2[b]) != 0)
                return -2;
    } else {
        int j, m;
        for (b = 0; b < 2; b++) {
            T->core[b] = (double *)malloc((size_t)L * L * sizeof(double));
            if (!T->core[b]) return -2;
            for (j = 0; j < L; j++)
                for (m = 0; m < L; m++)
                    T->core[b][(size_t)j * L + m] =
                        arpklt_core_entry(b == 0 ? ARPKLT_DCT_II : ARPKLT_DCT_IV, L, j, m);
        }
    }
    return 0;
}

/* The circulant symbol of the Toeplitz apply, computed once. */
static int seed_toeplitz(arpkltma_t *T)
{
    int M = T->M, n = 2 * M, j, rc = 0;
    double complex *in = (double complex *)malloc((size_t)n * sizeof(double complex));
    double complex *scr = (double complex *)malloc((arpklt_fft_work(&T->tf) + 1) * sizeof(double complex));
    if (!in || !scr) { free(in); free(scr); return -2; }
    for (j = 0; j < M; j++) in[j] = T->rseq[j];
    in[M] = 0.0;
    for (j = M + 1; j < n; j++) in[j] = T->rseq[n - j];
    arpklt_fft_exec(&T->tf, in, (double complex *)T->tbuf, -1, scr);
    free(in); free(scr);
    return rc;
}

static int finish_dct2(arpkltma_t *T, const double *phi, int p, const double *theta, int q)
{
    int L = T->L, j, rc;
    double *w = NULL, *g0 = NULL, *g1 = NULL;
    w = (double *)calloc((size_t)L, sizeof(double));
    g0 = (double *)malloc((size_t)L * sizeof(double));
    g1 = (double *)malloc((size_t)L * sizeof(double));
    if (!w || !g0 || !g1) { free(w); free(g0); free(g1); return -2; }
    for (j = 0; j < L; j++) w[j] = M_PI * (double)j / (double)L;
    arpkltma_spectrum(phi, p, theta, q, T->sigma2, w, L, g0);
    for (j = 0; j < L; j++) w[j] = M_PI * (double)(2 * j + 1) / (2.0 * (double)L);
    arpkltma_spectrum(phi, p, theta, q, T->sigma2, w, L, g1);
    rc = build_dct2_class(T, g0, g1);
    if (rc == 0) {
        qsort(T->grid, (size_t)L, sizeof(double), dbl_cmp);
        qsort(T->grid + L, (size_t)L, sizeof(double), dbl_cmp);
    }
    free(w); free(g0); free(g1);
    return rc;
}

int arpkltma_init(arpkltma_t *T, const double *phi, int p, const double *theta, int q,
                  int M, double sigma2, const arpklt_opts_t *o)
{
    int r = p > q ? p : q, rc;
    if (!T || p < 0 || q < 0 || p + q < 1 || M % 2 || M <= 2 * q || sigma2 <= 0.0) return -1;
    if (r >= M / 2) return -1;
    if ((rc = setup_common(T, M, sigma2, o, 2 * r)) != 0) { arpkltma_free(T); return rc; }
    if ((rc = arpkltma_autocov(phi, p, theta, q, M, sigma2, T->rseq)) != 0) { arpkltma_free(T); return rc; }
    if ((rc = seed_toeplitz(T)) != 0) { arpkltma_free(T); return rc; }
    if ((rc = finish_dct2(T, phi, p, theta, q)) != 0) { arpkltma_free(T); return rc; }
    return 0;
}

int arpkltma_init_sum(arpkltma_t *T, int nparts, const double *const *phis, const int *ps,
                      const double *const *thetas, const int *qs, const double *s2s,
                      int M, const arpklt_opts_t *o)
{
    int i, j, L, rc, bound, qmax = 0;
    double *acc = NULL, *w = NULL, *g0 = NULL, *g1 = NULL, *one = NULL;
    if (!T || nparts < 1 || M % 2) return -1;
    for (i = 0; i < nparts; i++) if (qs[i] > qmax) qmax = qs[i];
    if (M <= 2 * qmax) return -1;
    bound = arpkltma_sum_rank_bound(nparts, ps, qs);
    if ((rc = setup_common(T, M, 1.0, o, bound)) != 0) { arpkltma_free(T); return rc; }
    L = T->L;
    acc = (double *)calloc((size_t)M, sizeof(double));
    w = (double *)calloc((size_t)L, sizeof(double));
    g0 = (double *)calloc((size_t)L, sizeof(double));
    g1 = (double *)calloc((size_t)L, sizeof(double));
    one = (double *)malloc((size_t)L * sizeof(double));
    if (!acc || !w || !g0 || !g1 || !one) { rc = -2; goto done; }
    for (i = 0; i < nparts; i++) {                       /* the autocovariance and the density both add */
        if ((rc = arpkltma_autocov(phis[i], ps[i], thetas ? thetas[i] : NULL, qs[i], M, s2s[i], acc)) != 0)
            goto done;
        for (j = 0; j < M; j++) T->rseq[j] += acc[j];
        for (j = 0; j < L; j++) w[j] = M_PI * (double)j / (double)L;
        arpkltma_spectrum(phis[i], ps[i], thetas ? thetas[i] : NULL, qs[i], s2s[i], w, L, one);
        for (j = 0; j < L; j++) g0[j] += one[j];
        for (j = 0; j < L; j++) w[j] = M_PI * (double)(2 * j + 1) / (2.0 * (double)L);
        arpkltma_spectrum(phis[i], ps[i], thetas ? thetas[i] : NULL, qs[i], s2s[i], w, L, one);
        for (j = 0; j < L; j++) g1[j] += one[j];
    }
    if ((rc = seed_toeplitz(T)) != 0) goto done;
    if ((rc = build_dct2_class(T, g0, g1)) != 0) goto done;
    qsort(T->grid, (size_t)L, sizeof(double), dbl_cmp);
    qsort(T->grid + L, (size_t)L, sizeof(double), dbl_cmp);
done:
    free(acc); free(w); free(g0); free(g1); free(one);
    if (rc != 0) arpkltma_free(T);
    return rc;
}

/* ------------------------------------------------------------------ integrated windows */
/* The even coefficient sequence of c(omega)(2 - 2 cos omega)^d, lags 0 to p+d. */
static void difference_symbol(const double *phi, int p, int d, double *g, int *ng)
{
    double full[4 * MAXCOEF + 8], nxt[4 * MAXCOEF + 8];
    double a[MAXCOEF + 1], c[MAXCOEF + 1];
    int i, k, s, half, n;
    a[0] = 1.0;
    for (i = 0; i < p; i++) a[i + 1] = -phi[i];
    for (k = 0; k <= p; k++) {
        double acc = 0.0;
        for (s = 0; s + k <= p; s++) acc += a[s] * a[s + k];
        c[k] = acc;
    }
    n = 2 * p + 1;                                       /* two-sided, lags -p to p */
    for (i = 0; i < n; i++) full[i] = c[abs(i - p)];
    for (k = 0; k < d; k++) {                            /* convolve with (-1, 2, -1) */
        int m = n + 2;
        for (i = 0; i < m; i++) {
            double acc = 0.0;
            int t;
            double kern[3] = {-1.0, 2.0, -1.0};
            for (t = 0; t < 3; t++) {
                int idx = i - t;
                if (idx >= 0 && idx < n) acc += full[idx] * kern[t];
            }
            nxt[i] = acc;
        }
        memcpy(full, nxt, (size_t)m * sizeof(double));
        n = m;
    }
    half = n / 2;
    *ng = n - half;
    for (i = 0; i < *ng; i++) g[i] = full[half + i];
}

static double gval(const double *g, int ng, int idx)
{
    if (idx < 0) idx = -idx;
    return (idx < ng) ? g[idx] : 0.0;
}

/* One entry of sigma^2 Q for an AR(p) window, the banded Toeplitz of the symbol with the corner blocks. */
static double prec_entry(const double *phi, int p, int M, int i, int j)
{
    double a[MAXCOEF + 1], v;
    int k, s, dlag = abs(i - j);
    if (p == 0) return (i == j) ? 1.0 : 0.0;
    a[0] = 1.0;
    for (k = 0; k < p; k++) a[k + 1] = -phi[k];
    if (dlag > p) return 0.0;
    v = 0.0;
    for (s = 0; s + dlag <= p; s++) v += a[s] * a[s + dlag];
    if (i < p && j < p) {                                /* the corner correction, from the tail of a */
        double cor = 0.0;
        int u = i, w = j, mx = u > w ? u : w;
        for (s = 0; s + mx + 1 <= p; s++) cor += a[u + 1 + s] * a[w + 1 + s];
        v -= cor;
    }
    if (i >= M - p && j >= M - p) {
        double cor = 0.0;
        int u = M - 1 - i, w = M - 1 - j, mx = u > w ? u : w;
        for (s = 0; s + mx + 1 <= p; s++) cor += a[u + 1 + s] * a[w + 1 + s];
        v -= cor;
    }
    return v;
}

/* One entry of sigma^2 Qx = (nabla^T)^d (sigma^2 Q) nabla^d, where nabla^d has band coefficients
 * (-1)^s binom(d, s) at row offset s. */
static double integ_prec_entry(const double *phi, int p, int d, int M, int i, int j)
{
    double bin[MAXCOEF + 1], acc = 0.0;
    int s, t;
    bin[0] = 1.0;
    for (s = 1; s <= d; s++) bin[s] = bin[s - 1] * (double)(d - s + 1) / (double)s;
    for (s = 0; s <= d; s++) {
        if (i + s >= M) break;
        for (t = 0; t <= d; t++) {
            double sg;
            if (j + t >= M) break;
            sg = ((s + t) % 2 ? -1.0 : 1.0) * bin[s] * bin[t];
            acc += sg * prec_entry(phi, p, M, i + s, j + t);
        }
    }
    return acc;
}

int arpkltarima_init(arpkltma_t *T, const double *phi, int p, int d, int M, double sigma2,
                     const arpklt_opts_t *o)
{
    double g[4 * MAXCOEF + 8];
    int ng, nb, i, j, k, rc = 0, lo, hi;
    int *Bidx = NULL;
    double *DB = NULL, *sv = NULL, *G = NULL, *z = NULL, *zt = NULL, *scratch = NULL, *lam = NULL;
    arpklt_opts_t od;
    if (!T || p < 0 || d < 1 || M <= 2 * (p + d) || sigma2 <= 0.0) return -1;
    if (!o) { arpklt_opts_default(&od); o = &od; }
    memset(T, 0, sizeof(*T));
    T->opts = *o;
    T->M = M; T->L = M / 2; T->sigma2 = sigma2;
    T->dst_class = 1;
    T->dim = M;
    T->nbranch = 1;
    T->stage_form = (o->stage_form == ARPKLT_STAGE_AUTO)
                        ? ((M >= ARPKLT_FMM_MIN) ? ARPKLT_STAGE_FMM : ARPKLT_STAGE_DENSE)
                        : o->stage_form;
    T->fast = (o->core_mode != ARPKLT_CORE_EXPLICIT);
    T->mu = (double *)malloc((size_t)M * sizeof(double));
    T->grid = (double *)malloc((size_t)M * sizeof(double));
    if (!T->mu || !T->grid) { arpkltma_free(T); return -2; }
    if (T->fast) {
        if (arpklt_dct_init(&T->fwd[0], M, ARPKLT_DST_VII) != 0
            || arpklt_dct_init(&T->inv[0], M, ARPKLT_DST_VII_T) != 0) { arpkltma_free(T); return -2; }
    } else {
        T->core[0] = (double *)malloc((size_t)M * M * sizeof(double));
        if (!T->core[0]) { arpkltma_free(T); return -2; }
        for (j = 0; j < M; j++)
            for (i = 0; i < M; i++)
                T->core[0][(size_t)j * M + i] = arpklt_core_entry(ARPKLT_DST_VII, M, j, i);
    }
    difference_symbol(phi, p, d, g, &ng);
    {   /* The symbol in factored form, c(omega) (4 sin^2(omega/2))^d, rather than as the sum over the
         * differenced sequence. The two agree in exact arithmetic, but the sum cancels to zero at omega = 0
         * and leaves rounding noise of the size of its own terms there, while the factored form is exact at
         * omega = 0 and keeps full relative accuracy near it. That matters because for d >= 2 the smallest
         * eigenvalues of the integrated precision are of order M^{-2d}, so the top covariance eigenvalues
         * are read off the part of the grid where the cancellation would otherwise dominate. */
        double ca[MAXCOEF + 1];
        int nc = p;
        if (p) {
            double a[MAXCOEF + 1];
            int s2;
            a[0] = 1.0;
            for (i = 0; i < p; i++) a[i + 1] = -phi[i];
            for (k = 0; k <= p; k++) {
                double acc = 0.0;
                for (s2 = 0; s2 + k <= p; s2++) acc += a[s2] * a[s2 + k];
                ca[k] = acc;
            }
        } else {
            ca[0] = 1.0;
            nc = 0;
        }
        for (j = 0; j < M; j++) {
            double w = M_PI * ((double)j + 0.5) / ((double)M + 0.5);
            double cs = ca[0], sh = sin(0.5 * w), fac = 4.0 * sh * sh, pw = 1.0;
            for (k = 1; k <= nc; k++) cs += 2.0 * ca[k] * cos((double)k * w);
            for (k = 0; k < d; k++) pw *= fac;
            T->grid[j] = cs * pw;
        }
    }
    lo = p + d - 1 > 0 ? p + d - 1 : 0;
    hi = p + d;
    nb = lo + hi;
    Bidx = (int *)malloc((size_t)nb * sizeof(int));
    DB = (double *)malloc((size_t)nb * nb * sizeof(double));
    sv = (double *)malloc((size_t)nb * sizeof(double));
    G = (double *)malloc((size_t)nb * nb * sizeof(double));
    z = (double *)malloc((size_t)M * sizeof(double));
    zt = (double *)malloc((size_t)M * sizeof(double));
    scratch = (double *)malloc((size_t)M * sizeof(double));
    lam = (double *)malloc((size_t)M * sizeof(double));
    if (!Bidx || !DB || !sv || !G || !z || !zt || !scratch || !lam) { rc = -2; goto done; }
    for (i = 0; i < lo; i++) Bidx[i] = i;
    for (i = 0; i < hi; i++) Bidx[lo + i] = M - hi + i;
    for (i = 0; i < nb; i++)
        for (j = 0; j < nb; j++) {
            int bi = Bidx[i], bj = Bidx[j];
            double cls = gval(g, ng, bi - bj) - gval(g, ng, bi + bj + 2)
                         + gval(g, ng, 2 * M - 1 - bi - bj);
            DB[(size_t)i * nb + j] = integ_prec_entry(phi, p, d, M, bi, bj) - cls;
        }
    for (i = 0; i < nb; i++)
        for (j = i + 1; j < nb; j++) {
            double v = 0.5 * (DB[(size_t)i * nb + j] + DB[(size_t)j * nb + i]);
            DB[(size_t)i * nb + j] = DB[(size_t)j * nb + i] = v;
        }
    {
        double smax = 0.0;
        arpklt_jacobi_eigh(nb, DB, sv, G);
        for (i = 0; i < nb; i++) if (fabs(sv[i]) > smax) smax = fabs(sv[i]);
        if (smax < 1e-300) smax = 1.0;
        for (j = 0; j < M; j++) lam[j] = T->grid[j];
        T->ns[0] = 0;
        T->rank[0] = 0;
        for (i = 0; i < nb; i++) {
            if (fabs(sv[i]) < 1e-12 * smax) continue;
            if (T->ns[0] >= ARPKLTMOD_MAXR) { rc = -1; goto done; }
            for (j = 0; j < M; j++) {                    /* z = U_B^T g_i, the border rows of the core */
                double acc = 0.0;
                for (k = 0; k < nb; k++)
                    acc += arpklt_core_entry(ARPKLT_DST_VII, M, j, Bidx[k]) * G[(size_t)k * nb + i];
                z[j] = acc;
            }
            for (k = 0; k < T->ns[0]; k++) {
                arpklt_stage_adjoint(&T->stage[0][k], z, zt, scratch);
                memcpy(z, zt, (size_t)M * sizeof(double));
            }
            if (arpklt_stage_build(M, lam, z, sv[i], T->stage_form, T->opts.fmm_K,
                                   T->opts.fmm_nleaf, &T->stage[0][T->ns[0]]) != 0) { rc = -2; goto done; }
            memcpy(lam, T->stage[0][T->ns[0]].lam, (size_t)M * sizeof(double));
            T->ns[0]++;
            T->rank[0]++;
        }
        for (j = 0; j < M; j++) T->mu[j] = sigma2 / lam[j];
        qsort(T->grid, (size_t)M, sizeof(double), dbl_cmp);
    }
done:
    free(Bidx); free(DB); free(sv); free(G); free(z); free(zt); free(scratch); free(lam);
    if (rc != 0) arpkltma_free(T);
    return rc;
}

/* ------------------------------------------------------- the covariance side of an integrated window */

/* out = (U^T C R_y C^T U - diag(grid)) v on the DST-VII class.
 *
 * The window of the once integrated process is the cumulative sum of the ARMA window, x = C y, so its
 * covariance is C R_y C^T. Nothing of size M by M is formed: C^T is a reverse cumulative sum, C a forward
 * one, R_y is applied as a Toeplitz product by circulant embedding, and the core is the fast DST-VII. */
static void cov_matvec(branchop_t *B, const double *v, double *res)
{
    const arpkltma_t *T = B->T;
    int M = T->M, j, r;
    double acc;
    if (T->fast) arpklt_dct_exec(&T->inv[0], v, B->t, B->scr);
    else
        for (j = 0; j < M; j++) {
            acc = 0.0;
            for (r = 0; r < M; r++) acc += T->core[0][(size_t)r * M + j] * v[r];
            B->t[j] = acc;
        }
    acc = 0.0;
    for (j = M - 1; j >= 0; j--) { acc += B->t[j]; B->xf[j] = acc; }   /* C^T */
    toeplitz_apply(T, B->xf, B->xf, B->in, B->out, B->scr);            /* R_y */
    acc = 0.0;
    for (j = 0; j < M; j++) { acc += B->xf[j]; B->t[j] = acc; }        /* C */
    if (T->fast) arpklt_dct_exec(&T->fwd[0], B->t, res, B->scr);
    else
        for (j = 0; j < M; j++) {
            const double *row = T->core[0] + (size_t)j * M;
            acc = 0.0;
            for (r = 0; r < M; r++) acc += row[r] * B->t[r];
            res[j] = acc;
        }
    for (j = 0; j < M; j++) res[j] -= B->grid[j] * v[j];
}

int arpkltarimacov_init(arpkltma_t *T, const double *phi, int p, const double *theta, int q,
                        int M, double sigma2, const arpklt_opts_t *o)
{
    int r = p > q ? p : q, nmax, nsamp, i, j, k, rc = 0, kept = 0, nkeep;
    double *Y = NULL, *Z = NULL, *Bm = NULL, *sv = NULL, *G = NULL;
    double *z = NULL, *zt = NULL, *scratch = NULL, *lam = NULL, *w = NULL, *Sy = NULL;
    branchop_t B;
    unsigned long long st = 88172645463325252ULL;
    arpklt_opts_t od;
    if (!T || p < 0 || q < 0 || p + q < 1 || M <= 2 * q || M < 4 || sigma2 <= 0.0) return -1;
    if (!o) { arpklt_opts_default(&od); o = &od; }
    memset(T, 0, sizeof(*T));
    memset(&B, 0, sizeof(B));
    T->opts = *o;
    T->M = M; T->L = M / 2; T->sigma2 = sigma2;
    T->rank_bound = 2 * r;
    T->dst_class = 1;
    T->dim = M;
    T->nbranch = 1;
    T->stage_form = (o->stage_form == ARPKLT_STAGE_AUTO)
                        ? ((M >= ARPKLT_FMM_MIN) ? ARPKLT_STAGE_FMM : ARPKLT_STAGE_DENSE)
                        : o->stage_form;
    T->fast = (o->core_mode != ARPKLT_CORE_EXPLICIT);
    T->mu = (double *)malloc((size_t)M * sizeof(double));
    T->grid = (double *)malloc((size_t)M * sizeof(double));
    T->rseq = (double *)calloc((size_t)M, sizeof(double));
    if (!T->mu || !T->grid || !T->rseq) { arpkltma_free(T); return -2; }
    if (arpklt_fft_init(&T->tf, 2 * M) != 0) { arpkltma_free(T); return -2; }
    T->tbuf = (double *)malloc((size_t)2 * M * sizeof(double complex));
    if (!T->tbuf) { arpkltma_free(T); return -2; }
    if (T->fast) {
        if (arpklt_dct_init(&T->fwd[0], M, ARPKLT_DST_VII) != 0
            || arpklt_dct_init(&T->inv[0], M, ARPKLT_DST_VII_T) != 0) { arpkltma_free(T); return -2; }
    } else {
        T->core[0] = (double *)malloc((size_t)M * M * sizeof(double));
        if (!T->core[0]) { arpkltma_free(T); return -2; }
        for (j = 0; j < M; j++)
            for (i = 0; i < M; i++)
                T->core[0][(size_t)j * M + i] = arpklt_core_entry(ARPKLT_DST_VII, M, j, i);
    }
    if ((rc = arpkltma_autocov(phi, p, theta, q, M, sigma2, T->rseq)) != 0) { arpkltma_free(T); return rc; }
    if ((rc = seed_toeplitz(T)) != 0) { arpkltma_free(T); return rc; }

    /* The class member carries S_y(omega) / (2 - 2 cos omega), the coefficient variances the integration
     * leaves on the DST-VII grid. The grid never reaches omega = 0, so the division is finite throughout. */
    w = (double *)malloc((size_t)M * sizeof(double));
    Sy = (double *)malloc((size_t)M * sizeof(double));
    if (!w || !Sy) { rc = -2; goto done; }
    for (j = 0; j < M; j++) w[j] = M_PI * ((double)j + 0.5) / ((double)M + 0.5);
    arpkltma_spectrum(phi, p, theta, q, sigma2, w, M, Sy);
    for (j = 0; j < M; j++) T->grid[j] = Sy[j] / (2.0 - 2.0 * cos(w[j]));

    nmax = T->rank_bound + ARPKLTMOD_OVERSAMP;
    if (nmax > M) nmax = M;
    nsamp = nmax;
    Y = (double *)malloc((size_t)M * nsamp * sizeof(double));
    Z = (double *)malloc((size_t)M * nsamp * sizeof(double));
    Bm = (double *)malloc((size_t)nsamp * nsamp * sizeof(double));
    sv = (double *)malloc((size_t)nsamp * sizeof(double));
    G = (double *)malloc((size_t)nsamp * nsamp * sizeof(double));
    z = (double *)malloc((size_t)M * sizeof(double));
    zt = (double *)malloc((size_t)M * sizeof(double));
    scratch = (double *)malloc((size_t)M * sizeof(double));
    lam = (double *)malloc((size_t)M * sizeof(double));
    B.t = (double *)malloc((size_t)M * sizeof(double));
    B.xf = (double *)malloc((size_t)M * sizeof(double));
    B.in = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    B.out = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    {
        size_t wn = arpklt_fft_work(&T->tf) + 1;
        size_t dn = T->fast ? arpklt_dct_work(&T->fwd[0]) : 1;
        if (dn > wn) wn = dn;
        B.scr = (double complex *)malloc(wn * sizeof(double complex));
    }
    if (!Y || !Z || !Bm || !sv || !G || !z || !zt || !scratch || !lam
        || !B.t || !B.xf || !B.in || !B.out || !B.scr) { rc = -2; goto done; }
    B.T = T;
    B.which = 0;
    B.grid = T->grid;
    for (i = 0; i < nsamp; i++)
        for (j = 0; j < M; j++) Y[(size_t)i * M + j] = nrand(&st);
    for (i = 0; i < nsamp; i++) cov_matvec(&B, Y + (size_t)i * M, Z + (size_t)i * M);
    memcpy(Y, Z, (size_t)M * nsamp * sizeof(double));
    orthonormalize(M, nsamp, Y, &kept);
    for (j = 0; j < M; j++) lam[j] = T->grid[j];
    T->ns[0] = 0;
    T->rank[0] = 0;
    if (kept > 0) {
        for (i = 0; i < kept; i++) cov_matvec(&B, Y + (size_t)i * M, Z + (size_t)i * M);
        for (i = 0; i < kept; i++)
            for (j = 0; j < kept; j++) {
                double acc = 0.0;
                for (k = 0; k < M; k++) acc += Y[(size_t)i * M + k] * Z[(size_t)j * M + k];
                Bm[(size_t)i * kept + j] = acc;
            }
        for (i = 0; i < kept; i++)
            for (j = i + 1; j < kept; j++) {
                double v = 0.5 * (Bm[(size_t)i * kept + j] + Bm[(size_t)j * kept + i]);
                Bm[(size_t)i * kept + j] = Bm[(size_t)j * kept + i] = v;
            }
        arpklt_jacobi_eigh(kept, Bm, sv, G);
        {
            double smax = 0.0;
            for (i = 0; i < kept; i++) if (fabs(sv[i]) > smax) smax = fabs(sv[i]);
            if (smax < 1e-300) smax = 1.0;
            nkeep = 0;
            for (i = 0; i < kept; i++) {
                /* The threshold the Python reference uses on this path. A direction below it is sampling
                 * noise rather than departure, and admitting one puts a shift of the size of the rounding
                 * error into the cascade, where the secular denominators collide on it. */
                if (fabs(sv[i]) < 1e-11 * smax) continue;
                if (T->ns[0] >= ARPKLTMOD_MAXR) { rc = -1; goto done; }
                for (j = 0; j < M; j++) {
                    double acc = 0.0;
                    for (k = 0; k < kept; k++) acc += Y[(size_t)k * M + j] * G[(size_t)k * kept + i];
                    z[j] = acc;
                }
                for (k = 0; k < T->ns[0]; k++) {
                    arpklt_stage_adjoint(&T->stage[0][k], z, zt, scratch);
                    memcpy(z, zt, (size_t)M * sizeof(double));
                }
                if (arpklt_stage_build(M, lam, z, sv[i], T->stage_form, T->opts.fmm_K,
                                       T->opts.fmm_nleaf, &T->stage[0][T->ns[0]]) != 0) { rc = -2; goto done; }
                memcpy(lam, T->stage[0][T->ns[0]].lam, (size_t)M * sizeof(double));
                T->ns[0]++;
                nkeep++;
            }
            T->rank[0] = nkeep;
        }
    }
    /* The construction is on the covariance side, so the cascade carries the eigenvalues themselves. */
    for (j = 0; j < M; j++) T->mu[j] = lam[j];
    qsort(T->grid, (size_t)M, sizeof(double), dbl_cmp);
done:
    free(Y); free(Z); free(Bm); free(sv); free(G); free(z); free(zt); free(scratch); free(lam);
    free(w); free(Sy);
    free(B.t); free(B.xf); free(B.in); free(B.out); free(B.scr);
    if (rc != 0) arpkltma_free(T);
    return rc;
}

/* ------------------------------------------------------------------ application */
void arpkltma_analysis(const arpkltma_t *T, const double *x, double *c)
{
    int b, k, j, off, n = T->dim;
    double *part = (double *)malloc((size_t)n * sizeof(double));
    double *s = (double *)malloc((size_t)T->L * sizeof(double));
    double *a = (double *)malloc((size_t)T->L * sizeof(double));
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    double *scr = (double *)malloc((size_t)n * sizeof(double));
    double complex *cw = NULL;
    if (!part || !s || !a || !tmp || !scr) { free(part); free(s); free(a); free(tmp); free(scr); return; }
    if (T->fast) {
        size_t wn = arpklt_dct_work(&T->fwd[0]);
        if (T->nbranch > 1 && arpklt_dct_work(&T->fwd[1]) > wn) wn = arpklt_dct_work(&T->fwd[1]);
        cw = (double complex *)malloc(wn * sizeof(double complex));
    }
    if (T->dst_class) {
        if (T->fast) arpklt_dct_exec(&T->fwd[0], x, c, cw);
        else {
            int r;
            for (j = 0; j < n; j++) {
                const double *row = T->core[0] + (size_t)j * n;
                double acc = 0.0;
                for (r = 0; r < n; r++) acc += row[r] * x[r];
                c[j] = acc;
            }
        }
        for (k = 0; k < T->ns[0]; k++) {
            arpklt_stage_adjoint(&T->stage[0][k], c, tmp, scr);
            memcpy(c, tmp, (size_t)n * sizeof(double));
        }
    } else {
        fold_pair(T->M, x, s, a);
        for (b = 0, off = 0; b < 2; off += T->L, b++) {
            const double *src = (b == 0) ? s : a;
            if (T->fast) arpklt_dct_exec(&T->fwd[b], src, c + off, cw);
            else {
                int r;
                for (j = 0; j < T->L; j++) {
                    const double *row = T->core[b] + (size_t)j * T->L;
                    double acc = 0.0;
                    for (r = 0; r < T->L; r++) acc += row[r] * src[r];
                    c[off + j] = acc;
                }
            }
            for (k = 0; k < T->ns[b]; k++) {
                arpklt_stage_adjoint(&T->stage[b][k], c + off, tmp, scr);
                memcpy(c + off, tmp, (size_t)T->L * sizeof(double));
            }
        }
    }
    free(part); free(s); free(a); free(tmp); free(scr); free(cw);
}

void arpkltma_synthesis(const arpkltma_t *T, const double *c, double *x)
{
    int b, k, j, off, n = T->dim;
    double *y = (double *)malloc((size_t)n * sizeof(double));
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    double *s = (double *)malloc((size_t)T->L * sizeof(double));
    double *a = (double *)malloc((size_t)T->L * sizeof(double));
    double *scr = (double *)malloc((size_t)n * sizeof(double));
    double complex *cw = NULL;
    if (!y || !tmp || !s || !a || !scr) { free(y); free(tmp); free(s); free(a); free(scr); return; }
    if (T->fast) {
        size_t wn = arpklt_dct_work(&T->inv[0]);
        if (T->nbranch > 1 && arpklt_dct_work(&T->inv[1]) > wn) wn = arpklt_dct_work(&T->inv[1]);
        cw = (double complex *)malloc(wn * sizeof(double complex));
    }
    if (T->dst_class) {
        memcpy(y, c, (size_t)n * sizeof(double));
        for (k = T->ns[0] - 1; k >= 0; k--) {
            arpklt_stage_apply(&T->stage[0][k], y, tmp, scr);
            memcpy(y, tmp, (size_t)n * sizeof(double));
        }
        if (T->fast) arpklt_dct_exec(&T->inv[0], y, x, cw);
        else {
            int r;
            for (j = 0; j < n; j++) {
                double acc = 0.0;
                for (r = 0; r < n; r++) acc += T->core[0][(size_t)r * n + j] * y[r];
                x[j] = acc;
            }
        }
    } else {
        for (b = 0, off = 0; b < 2; off += T->L, b++) {
            double *dst = (b == 0) ? s : a;
            memcpy(y, c + off, (size_t)T->L * sizeof(double));
            for (k = T->ns[b] - 1; k >= 0; k--) {
                arpklt_stage_apply(&T->stage[b][k], y, tmp, scr);
                memcpy(y, tmp, (size_t)T->L * sizeof(double));
            }
            if (T->fast) arpklt_dct_exec(&T->inv[b], y, dst, cw);
            else {
                int r;
                for (j = 0; j < T->L; j++) {
                    double acc = 0.0;
                    for (r = 0; r < T->L; r++) acc += T->core[b][(size_t)r * T->L + j] * y[r];
                    dst[j] = acc;
                }
            }
        }
        for (j = 0; j < T->L; j++) {
            x[j] = (s[j] + a[j]) / sqrt(2.0);
            x[T->M - 1 - j] = (s[j] - a[j]) / sqrt(2.0);
        }
    }
    free(y); free(tmp); free(s); free(a); free(scr); free(cw);
}

double arpkltma_loglik(const arpkltma_t *T, const double *x)
{
    int i;
    double ll = 0.0;
    double *c = (double *)malloc((size_t)T->M * sizeof(double));
    if (!c) return 0.0;
    arpkltma_analysis(T, x, c);
    for (i = 0; i < T->M; i++) ll += log(2.0 * M_PI * T->mu[i]) + c[i] * c[i] / T->mu[i];
    free(c);
    return -0.5 * ll;
}

void arpkltma_free(arpkltma_t *T)
{
    int b, k;
    if (!T) return;
    free(T->mu); free(T->grid); free(T->rseq); free(T->tbuf);
    for (b = 0; b < 2; b++) {
        free(T->core[b]);
        arpklt_dct_free(&T->fwd[b]);
        arpklt_dct_free(&T->inv[b]);
        for (k = 0; k < T->ns[b]; k++) arpklt_stage_free(&T->stage[b][k]);
    }
    arpklt_fft_free(&T->tf);
    memset(T, 0, sizeof(*T));
}

/* ------------------------------------------------------------------ two dimensions */
int arpkltma2d_init(arpkltma2d_t *T, const double *phi1, int p1, const double *th1, int q1, int M1,
                    const double *phi2, int p2, const double *th2, int q2, int M2,
                    double sigma2, const arpklt_opts_t *o)
{
    int rc;
    if (!T) return -1;
    memset(T, 0, sizeof(*T));
    T->M1 = M1; T->M2 = M2;
    if ((rc = arpkltma_init(&T->a0, phi1, p1, th1, q1, M1, sigma2, o)) != 0) return rc;
    if ((rc = arpkltma_init(&T->a1, phi2, p2, th2, q2, M2, 1.0, o)) != 0) {
        arpkltma_free(&T->a0);
        return rc;
    }
    T->buf = (double *)malloc((size_t)M1 * M2 * sizeof(double));
    return T->buf ? 0 : -2;
}

void arpkltma2d_free(arpkltma2d_t *T)
{
    if (!T) return;
    arpkltma_free(&T->a0);
    arpkltma_free(&T->a1);
    free(T->buf);
    memset(T, 0, sizeof(*T));
}

void arpkltma2d_analysis(const arpkltma2d_t *T, const double *x, double *c)
{
    int M1 = T->M1, M2 = T->M2, i, j;
    double *row = (double *)malloc((size_t)M2 * sizeof(double));
    double *col = (double *)malloc((size_t)M1 * sizeof(double));
    double *out = (double *)malloc((size_t)M1 * sizeof(double));
    if (!row || !col || !out) { free(row); free(col); free(out); return; }
    for (i = 0; i < M1; i++) arpkltma_analysis(&T->a1, x + (size_t)i * M2, T->buf + (size_t)i * M2);
    for (j = 0; j < M2; j++) {
        for (i = 0; i < M1; i++) col[i] = T->buf[(size_t)i * M2 + j];
        arpkltma_analysis(&T->a0, col, out);
        for (i = 0; i < M1; i++) c[(size_t)i * M2 + j] = out[i];
    }
    free(row); free(col); free(out);
}

void arpkltma2d_synthesis(const arpkltma2d_t *T, const double *c, double *x)
{
    int M1 = T->M1, M2 = T->M2, i, j;
    double *col = (double *)malloc((size_t)M1 * sizeof(double));
    double *out = (double *)malloc((size_t)M1 * sizeof(double));
    if (!col || !out) { free(col); free(out); return; }
    for (j = 0; j < M2; j++) {
        for (i = 0; i < M1; i++) col[i] = c[(size_t)i * M2 + j];
        arpkltma_synthesis(&T->a0, col, out);
        for (i = 0; i < M1; i++) T->buf[(size_t)i * M2 + j] = out[i];
    }
    for (i = 0; i < M1; i++) arpkltma_synthesis(&T->a1, T->buf + (size_t)i * M2, x + (size_t)i * M2);
    free(col); free(out);
}
