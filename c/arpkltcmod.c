// ---- header:begin ----
// File: c/arpkltcmod.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: complex model classes
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpkltcmod.c: the complex model classes on the cyclic class, in C.
 * See arpkltcmod.h for what the three constructions share.
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "arpkltcmod.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAXCOEF 32

void arpkltcma_spectrum(const double complex *phi, int p, const double complex *theta, int q,
                        double sigma2, const double *omega, int n, double *out)
{
    int i, k;
    for (i = 0; i < n; i++) {
        double complex A = 1.0, B = 1.0;
        double w = omega[i], na, nb;
        for (k = 0; k < p; k++) A -= phi[k] * cexp(-I * w * (double)(k + 1));
        for (k = 0; k < q; k++) B += theta[k] * cexp(-I * w * (double)(k + 1));
        na = cabs(A);
        nb = cabs(B);
        out[i] = sigma2 * nb * nb / (na * na);
    }
}

static int next_pow2(int n)
{
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

static int cautocov_pass(const double complex *phi, int p, const double complex *theta, int q,
                         int M, double sigma2, int N, double complex *r)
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
    arpkltcma_spectrum(phi, p, theta, q, sigma2, w, N, S);
    for (j = 0; j < N; j++) in[j] = S[j];
    arpklt_fft_exec(&F, in, out, +1, scr);               /* the inverse transform, unnormalized */
    for (j = 0; j < M && j < N; j++) r[j] = out[j] / (double)N;
    for (; j < M; j++) r[j] = 0.0;
done:
    arpklt_fft_free(&F);
    free(w); free(S); free(in); free(out); free(scr);
    return rc;
}

int arpkltcma_autocov(const double complex *phi, int p, const double complex *theta, int q,
                      int M, double sigma2, double complex *r)
{
    int N, k, rc;
    double complex *r2 = NULL;
    if (p == 0) {                                        /* r_k = sigma^2 sum_j conj(b_j) b_{j+k} */
        double complex b[MAXCOEF + 1];
        int i, s;
        if (q > MAXCOEF) return -1;
        b[0] = 1.0;
        for (i = 0; i < q; i++) b[i + 1] = theta[i];
        for (k = 0; k < M; k++) {
            double complex acc = 0.0;
            if (k <= q)
                for (s = 0; s + k <= q; s++) acc += conj(b[s]) * b[s + k];
            r[k] = sigma2 * acc;
        }
        return 0;
    }
    N = next_pow2(64 * M > 4096 ? 64 * M : 4096);
    r2 = (double complex *)malloc((size_t)M * sizeof(double complex));
    if (!r2) return -2;
    for (;;) {
        if ((rc = cautocov_pass(phi, p, theta, q, M, sigma2, N, r)) != 0) { free(r2); return rc; }
        if ((rc = cautocov_pass(phi, p, theta, q, M, sigma2, 2 * N, r2)) != 0) { free(r2); return rc; }
        {
            double worst = 0.0, sc = cabs(r2[0]) > 1e-300 ? cabs(r2[0]) : 1e-300;
            for (k = 0; k < M; k++) {
                double d = cabs(r[k] - r2[k]) / sc;
                if (d > worst) worst = d;
            }
            memcpy(r, r2, (size_t)M * sizeof(double complex));
            if (worst <= 1e-15 || N >= (1 << 21)) break;
        }
        N *= 2;
    }
    free(r2);
    return 0;
}

/* ------------------------------------------------------------------ the departure operator */
typedef struct {
    const arpkltcma_t *T;
    double complex *t, *y, *in, *out, *scr, *m2;
} cbranch_t;

/* res = F (R - C) F^H v, with v and res in core coordinates. */
static void cbranch_matvec(cbranch_t *B, const double complex *v, double complex *res)
{
    const arpkltcma_t *T = B->T;
    int M = T->M, n = 2 * M, j;
    double rs = 1.0 / sqrt((double)M);
    arpklt_fft_exec(&T->fft, v, B->t, +1, B->scr);       /* t = F^H v */
    for (j = 0; j < M; j++) B->t[j] *= rs;
    for (j = 0; j < M; j++) B->in[j] = B->t[j];          /* the Hermitian Toeplitz product */
    for (j = M; j < n; j++) B->in[j] = 0.0;
    arpklt_fft_exec(&T->tf, B->in, B->out, -1, B->scr);
    for (j = 0; j < n; j++) B->out[j] *= T->tbuf[j];
    arpklt_fft_exec(&T->tf, B->out, B->in, +1, B->scr);
    for (j = 0; j < M; j++) B->y[j] = B->in[j] / (double)n;
    arpklt_fft_exec(&T->fft, B->t, B->m2, -1, B->scr);   /* minus the circulant of the class member */
    for (j = 0; j < M; j++) B->m2[j] *= T->csym[j];
    arpklt_fft_exec(&T->fft, B->m2, B->in, +1, B->scr);
    for (j = 0; j < M; j++) B->y[j] -= B->in[j] / (double)M;
    arpklt_fft_exec(&T->fft, B->y, res, -1, B->scr);     /* back to core coordinates */
    for (j = 0; j < M; j++) res[j] *= rs;
}

static int corthonormalize(int n, int k, double complex *Y, int *kept)
{
    int i, j, t, u, m = 0;
    for (i = 0; i < k; i++) {
        double complex *col = Y + (size_t)i * n;
        double nrm = 0.0;
        for (t = 0; t < 2; t++)
            for (j = 0; j < m; j++) {
                const double complex *qv = Y + (size_t)j * n;
                double complex dot = 0.0;
                for (u = 0; u < n; u++) dot += conj(qv[u]) * col[u];
                for (u = 0; u < n; u++) col[u] -= dot * qv[u];
            }
        for (j = 0; j < n; j++) nrm += creal(col[j]) * creal(col[j]) + cimag(col[j]) * cimag(col[j]);
        nrm = sqrt(nrm);
        if (nrm < 1e-12) continue;
        for (j = 0; j < n; j++) col[j] /= nrm;
        if (m != i) memcpy(Y + (size_t)m * n, col, (size_t)n * sizeof(double complex));
        m++;
    }
    *kept = m;
    return 0;
}

static double nrand(unsigned long long *st)
{
    double u1, u2;
    *st = *st * 6364136223846793005ULL + 1442695040888963407ULL;
    u1 = (double)((*st >> 11) + 1) / 9007199254740994.0;
    *st = *st * 6364136223846793005ULL + 1442695040888963407ULL;
    u2 = (double)((*st >> 11) + 1) / 9007199254740994.0;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static int dbl_cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

/* ------------------------------------------------------------------ setup and the randomized build */
static int csetup(arpkltcma_t *T, int M, double sigma2, int form, int rank_bound)
{
    if (!T || M < 8) return -1;
    if (form != ARPKLTC_DENSE && form != ARPKLTC_GENERATOR && form != ARPKLTC_FMM) return -1;
    memset(T, 0, sizeof(*T));
    T->M = M; T->sigma2 = sigma2; T->form = form; T->rank_bound = rank_bound;
    T->mu = (double *)malloc((size_t)M * sizeof(double));
    T->grid = (double *)malloc((size_t)M * sizeof(double));
    T->csym = (double *)calloc((size_t)M, sizeof(double));
    T->rseq = (double complex *)calloc((size_t)M, sizeof(double complex));
    if (!T->mu || !T->grid || !T->csym || !T->rseq) return -2;
    if (arpklt_fft_init(&T->fft, M) != 0) return -2;
    if (arpklt_fft_init(&T->tf, 2 * M) != 0) return -2;
    T->tbuf = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    {
        size_t wn = arpklt_fft_work(&T->fft) + 1, w2 = arpklt_fft_work(&T->tf) + 1;
        if (w2 > wn) wn = w2;
        T->work = (double complex *)malloc(wn * sizeof(double complex));
    }
    if (!T->tbuf || !T->work) return -2;
    return 0;
}

static int cseed_toeplitz(arpkltcma_t *T)
{
    int M = T->M, n = 2 * M, j;
    double complex *in = (double complex *)malloc((size_t)n * sizeof(double complex));
    if (!in) return -2;
    for (j = 0; j < M; j++) in[j] = T->rseq[j];
    in[M] = 0.0;
    for (j = M + 1; j < n; j++) in[j] = conj(T->rseq[n - j]);
    arpklt_fft_exec(&T->tf, in, T->tbuf, -1, T->work);
    free(in);
    return 0;
}

static int cbuild_random(arpkltcma_t *T)
{
    int M = T->M, i, j, k, nsamp, kept = 0, rc = 0;
    double complex *Y = NULL, *Z = NULL, *Bm = NULL, *G = NULL, *z = NULL, *zt = NULL;
    double *sv = NULL, *lam = NULL;
    cbranch_t B;
    unsigned long long st = 88172645463325252ULL;
    nsamp = T->rank_bound + ARPKLTCMOD_OVERSAMP;
    if (nsamp > M) nsamp = M;
    Y = (double complex *)malloc((size_t)M * nsamp * sizeof(double complex));
    Z = (double complex *)malloc((size_t)M * nsamp * sizeof(double complex));
    Bm = (double complex *)malloc((size_t)nsamp * nsamp * sizeof(double complex));
    G = (double complex *)malloc((size_t)nsamp * nsamp * sizeof(double complex));
    sv = (double *)malloc((size_t)nsamp * sizeof(double));
    z = (double complex *)malloc((size_t)M * sizeof(double complex));
    zt = (double complex *)malloc((size_t)M * sizeof(double complex));
    lam = (double *)malloc((size_t)M * sizeof(double));
    B.t = (double complex *)malloc((size_t)M * sizeof(double complex));
    B.y = (double complex *)malloc((size_t)M * sizeof(double complex));
    B.m2 = (double complex *)malloc((size_t)M * sizeof(double complex));
    B.in = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    B.out = (double complex *)malloc((size_t)2 * M * sizeof(double complex));
    {
        size_t wn = arpklt_fft_work(&T->fft) + 1, w2 = arpklt_fft_work(&T->tf) + 1;
        if (w2 > wn) wn = w2;
        B.scr = (double complex *)malloc(wn * sizeof(double complex));
    }
    if (!Y || !Z || !Bm || !G || !sv || !z || !zt || !lam || !B.t || !B.y || !B.m2 || !B.in || !B.out
        || !B.scr) { rc = -2; goto done; }
    B.T = T;
    for (i = 0; i < nsamp; i++)
        for (j = 0; j < M; j++) Y[(size_t)i * M + j] = nrand(&st) + I * nrand(&st);
    for (i = 0; i < nsamp; i++) cbranch_matvec(&B, Y + (size_t)i * M, Z + (size_t)i * M);
    memcpy(Y, Z, (size_t)M * nsamp * sizeof(double complex));
    corthonormalize(M, nsamp, Y, &kept);
    for (j = 0; j < M; j++) lam[j] = T->grid[j];
    T->ns = 0;
    T->rank = 0;
    if (kept > 0) {
        for (i = 0; i < kept; i++) cbranch_matvec(&B, Y + (size_t)i * M, Z + (size_t)i * M);
        for (i = 0; i < kept; i++)
            for (j = 0; j < kept; j++) {
                double complex acc = 0.0;
                for (k = 0; k < M; k++) acc += conj(Y[(size_t)i * M + k]) * Z[(size_t)j * M + k];
                Bm[(size_t)i * kept + j] = acc;
            }
        for (i = 0; i < kept; i++)                       /* Hermitian symmetrize */
            for (j = i; j < kept; j++) {
                double complex v = 0.5 * (Bm[(size_t)i * kept + j] + conj(Bm[(size_t)j * kept + i]));
                Bm[(size_t)i * kept + j] = v;
                Bm[(size_t)j * kept + i] = conj(v);
            }
        arpkltc_hermitian_eigh(kept, Bm, sv, G);
        {
            double smax = 0.0;
            for (i = 0; i < kept; i++) if (fabs(sv[i]) > smax) smax = fabs(sv[i]);
            if (smax < 1e-300) smax = 1.0;
            for (i = 0; i < kept; i++) {
                if (fabs(sv[i]) < 1e-11 * smax) continue;
                if (T->ns >= ARPKLTCMOD_MAXR) { rc = -1; goto done; }
                for (j = 0; j < M; j++) {
                    double complex acc = 0.0;
                    for (k = 0; k < kept; k++) acc += Y[(size_t)k * M + j] * G[(size_t)k * kept + i];
                    z[j] = acc;
                }
                for (k = 0; k < T->ns; k++) {
                    arpkltc_stage_adjoint(&T->st[k], z, zt, T->work);
                    memcpy(z, zt, (size_t)M * sizeof(double complex));
                }
                if (arpkltc_stage_build(M, lam, z, sv[i], T->form, &T->st[T->ns]) != 0) { rc = -2; goto done; }
                memcpy(lam, T->st[T->ns].lam, (size_t)M * sizeof(double));
                T->ns++;
                T->rank++;
            }
        }
    }
    for (j = 0; j < M; j++) T->mu[j] = lam[j];
    qsort(T->grid, (size_t)M, sizeof(double), dbl_cmp);
done:
    free(Y); free(Z); free(Bm); free(G); free(sv); free(z); free(zt); free(lam);
    free(B.t); free(B.y); free(B.m2); free(B.in); free(B.out); free(B.scr);
    return rc;
}

int arpkltcma_init(arpkltcma_t *T, const double complex *phi, int p, const double complex *theta, int q,
                   int M, double sigma2, int form)
{
    int r = p > q ? p : q, rc, j;
    double *w = NULL;
    if (!T || p < 0 || q < 0 || p + q < 1 || M <= 2 * q || sigma2 <= 0.0) return -1;
    if (2 * r >= M) return -1;
    if ((rc = csetup(T, M, sigma2, form, 2 * r)) != 0) { arpkltcma_free(T); return rc; }
    w = (double *)calloc((size_t)M, sizeof(double));
    if (!w) { arpkltcma_free(T); return -2; }
    for (j = 0; j < M; j++) w[j] = 2.0 * M_PI * (double)j / (double)M;
    arpkltcma_spectrum(phi, p, theta, q, sigma2, w, M, T->grid);
    memcpy(T->csym, T->grid, (size_t)M * sizeof(double));
    free(w);
    if ((rc = arpkltcma_autocov(phi, p, theta, q, M, sigma2, T->rseq)) != 0) { arpkltcma_free(T); return rc; }
    if ((rc = cseed_toeplitz(T)) != 0) { arpkltcma_free(T); return rc; }
    if ((rc = cbuild_random(T)) != 0) { arpkltcma_free(T); return rc; }
    return 0;
}

int arpkltcma_init_sum(arpkltcma_t *T, int nparts, const double complex *const *phis, const int *ps,
                       const double complex *const *thetas, const int *qs, const double *s2s,
                       int M, int form)
{
    int i, j, rc, bound, qmax = 0, psum = 0;
    double *w = NULL, *one = NULL;
    double complex *acc = NULL;
    if (!T || nparts < 1) return -1;
    for (i = 0; i < nparts; i++) { if (qs[i] > qmax) qmax = qs[i]; psum += ps[i]; }
    if (M <= 2 * qmax) return -1;
    {   /* the bound of the ARMA representation the sum admits, as in the real module */
        int qm = 0;
        for (i = 0; i < nparts; i++) {
            int oth = 0;
            for (j = 0; j < nparts; j++) if (j != i) oth += ps[j];
            if (qs[i] + oth > qm) qm = qs[i] + oth;
        }
        bound = 2 * (psum > qm ? psum : qm);
    }
    if ((rc = csetup(T, M, 1.0, form, bound)) != 0) { arpkltcma_free(T); return rc; }
    w = (double *)calloc((size_t)M, sizeof(double));
    one = (double *)malloc((size_t)M * sizeof(double));
    acc = (double complex *)malloc((size_t)M * sizeof(double complex));
    if (!w || !one || !acc) { rc = -2; goto done; }
    for (j = 0; j < M; j++) w[j] = 2.0 * M_PI * (double)j / (double)M;
    for (j = 0; j < M; j++) T->grid[j] = 0.0;
    for (i = 0; i < nparts; i++) {
        if ((rc = arpkltcma_autocov(phis[i], ps[i], thetas ? thetas[i] : NULL, qs[i], M, s2s[i], acc)) != 0)
            goto done;
        for (j = 0; j < M; j++) T->rseq[j] += acc[j];
        arpkltcma_spectrum(phis[i], ps[i], thetas ? thetas[i] : NULL, qs[i], s2s[i], w, M, one);
        for (j = 0; j < M; j++) T->grid[j] += one[j];
    }
    memcpy(T->csym, T->grid, (size_t)M * sizeof(double));
    if ((rc = cseed_toeplitz(T)) != 0) goto done;
    rc = cbuild_random(T);
done:
    free(w); free(one); free(acc);
    if (rc != 0) arpkltcma_free(T);
    return rc;
}

/* ------------------------------------------------------------------ complex integrated windows */
/* The two-sided coefficient sequence of c(omega) |1 - e^{i omega}|^{2d}, lags -(p+d) to p+d, stored with
 * offset p+d. The real DST-VII class is real symmetric and so carries no low-rank departure for these; the
 * cyclic class does, with the departure exactly border-supported of rank 2(p+d). */
static void cdifference_symbol(const double complex *phi, int p, int d, double complex *g, int *half)
{
    double complex a[MAXCOEF + 1], cur[4 * MAXCOEF + 8], nxt[4 * MAXCOEF + 8];
    int i, k, m, n, h;
    a[0] = 1.0;
    for (i = 0; i < p; i++) a[i + 1] = -phi[i];
    if (p) {
        n = 2 * p + 1;
        h = p;
        for (k = -p; k <= p; k++) {
            double complex s = 0.0;
            int lo = (0 > -k) ? 0 : -k, hi = (p < p - k) ? p : p - k;
            for (m = lo; m <= hi; m++) s += conj(a[m]) * a[m + k];
            cur[k + h] = s;
        }
    } else {
        n = 1; h = 0; cur[0] = 1.0;
    }
    for (i = 0; i < d; i++) {
        double kern[3] = {-1.0, 2.0, -1.0};
        int nn = n + 2;
        for (k = 0; k < nn; k++) {
            double complex s = 0.0;
            int t;
            for (t = 0; t < 3; t++) {
                int idx = k - t;
                if (idx >= 0 && idx < n) s += cur[idx] * kern[t];
            }
            nxt[k] = s;
        }
        memcpy(cur, nxt, (size_t)nn * sizeof(double complex));
        n = nn;
        h += 1;
    }
    *half = h;
    for (i = 0; i < n; i++) g[i] = cur[i];
}

/* (sigma^2 Q) v for a complex AR(p) window, from the closed form of Theorem 1 with the corner blocks. */
static void cqapply(const double complex *phi, int p, int M, const double complex *v, double complex *out)
{
    double complex a[MAXCOEF + 1], c[MAXCOEF + 1], corner[MAXCOEF * MAXCOEF];
    int i, k, s, u, w;
    if (p == 0) { memcpy(out, v, (size_t)M * sizeof(double complex)); return; }
    a[0] = 1.0;
    for (i = 0; i < p; i++) a[i + 1] = -phi[i];
    for (k = 0; k <= p; k++) {
        double complex acc = 0.0;
        for (s = 0; s + k <= p; s++) acc += conj(a[s]) * a[s + k];
        c[k] = acc;
    }
    for (u = 0; u < p; u++)
        for (w = 0; w < p; w++) {
            double complex acc = 0.0;
            int mn = u < w ? u : w;
            for (s = 0; s <= mn; s++) acc += a[u - s] * conj(a[w - s]);
            corner[(size_t)u * p + w] = acc;
        }
    for (i = 0; i < M; i++) out[i] = 0.0;
    for (k = -p; k <= p; k++) {
        double complex cv = (k >= 0) ? c[k] : conj(c[-k]);
        if (k >= 0) for (i = k; i < M; i++) out[i] += cv * v[i - k];
        else        for (i = 0; i < M + k; i++) out[i] += cv * v[i - k];
    }
    for (u = 0; u < p; u++) {                            /* replace the two corner blocks */
        double complex acc = 0.0, row = 0.0;
        for (w = 0; w < p; w++) {
            acc += corner[(size_t)u * p + w] * v[w];
            row += (u - w >= 0) ? c[u - w] * v[w] : conj(c[w - u]) * v[w];
        }
        out[u] += acc - row;
        acc = 0.0; row = 0.0;
        for (w = 0; w < p; w++) {
            acc += conj(corner[(size_t)(p - 1 - u) * p + (p - 1 - w)]) * v[M - p + w];
            row += (u - w >= 0) ? c[u - w] * v[M - p + w] : conj(c[w - u]) * v[M - p + w];
        }
        out[M - p + u] += acc - row;
    }
}

int arpkltcarima_init(arpkltcma_t *T, const double complex *phi, int p, int d, int M, double sigma2,
                      int form)
{
    double complex g[4 * MAXCOEF + 8];
    int half, nb, i, j, k, rc = 0;
    int *Bidx = NULL;
    double complex *Qcols = NULL, *DB = NULL, *G = NULL, *z = NULL, *zt = NULL, *tv = NULL, *tw = NULL;
    double complex *cc = NULL;
    double *sv = NULL, *lam = NULL;
    if (!T || p < 0 || d < 1 || M <= 4 * (p + d) || sigma2 <= 0.0) return -1;
    nb = p + d;
    if ((rc = csetup(T, M, sigma2, form, 2 * nb)) != 0) { arpkltcma_free(T); return rc; }
    cdifference_symbol(phi, p, d, g, &half);
    cc = (double complex *)calloc((size_t)M, sizeof(double complex));
    Bidx = (int *)malloc((size_t)(2 * nb) * sizeof(int));
    Qcols = (double complex *)malloc((size_t)M * (2 * nb) * sizeof(double complex));
    DB = (double complex *)malloc((size_t)(2 * nb) * (2 * nb) * sizeof(double complex));
    G = (double complex *)malloc((size_t)(2 * nb) * (2 * nb) * sizeof(double complex));
    sv = (double *)malloc((size_t)(2 * nb) * sizeof(double));
    z = (double complex *)malloc((size_t)M * sizeof(double complex));
    zt = (double complex *)malloc((size_t)M * sizeof(double complex));
    tv = (double complex *)malloc((size_t)M * sizeof(double complex));
    tw = (double complex *)malloc((size_t)M * sizeof(double complex));
    lam = (double *)malloc((size_t)M * sizeof(double));
    if (!cc || !Bidx || !Qcols || !DB || !G || !sv || !z || !zt || !tv || !tw || !lam) { rc = -2; goto done; }
    for (k = 0; k <= 2 * half; k++) cc[((k - half) % M + M) % M] += g[k];
    {   /* The symbol in factored form, c(omega) (4 sin^2(omega/2))^d, rather than as the sum over the
         * differenced sequence. The sum cancels to zero at omega = 0 and leaves rounding noise the size of
         * its own terms there; the factored form is exact there and keeps full relative accuracy near it.
         * For d >= 2 the smallest eigenvalues of the integrated precision are of order M^{-2d}, so the top
         * covariance eigenvalues come from exactly that part of the grid. */
        double complex ca[2 * MAXCOEF + 1], a[MAXCOEF + 1];
        int m2;
        a[0] = 1.0;
        for (i = 0; i < p; i++) a[i + 1] = -phi[i];
        for (k = -p; k <= p; k++) {
            double complex s = 0.0;
            int lo = (0 > -k) ? 0 : -k, hi = (p < p - k) ? p : p - k;
            for (m2 = lo; m2 <= hi; m2++) s += conj(a[m2]) * a[m2 + k];
            ca[k + p] = s;
        }
        if (!p) ca[0] = 1.0;
        for (j = 0; j < M; j++) {
            double w = 2.0 * M_PI * (double)j / (double)M;
            double sh = sin(0.5 * w), fac = 4.0 * sh * sh, pw = 1.0;
            double complex cs = 0.0;
            for (k = -p; k <= p; k++) cs += ca[k + p] * cexp(-I * (double)k * w);
            if (!p) cs = 1.0;
            for (k = 0; k < d; k++) pw *= fac;
            T->grid[j] = creal(cs) * pw;
        }
    }
    for (i = 0; i < nb; i++) { Bidx[i] = i; Bidx[nb + i] = M - nb + i; }
    for (i = 0; i < 2 * nb; i++) {                       /* the border columns of sigma^2 Qx */
        for (j = 0; j < M; j++) tv[j] = 0.0;
        tv[Bidx[i]] = 1.0;
        for (k = 0; k < d; k++) {                        /* nabla^d */
            for (j = M - 1; j > 0; j--) tv[j] -= tv[j - 1];
        }
        cqapply(phi, p, M, tv, tw);
        for (k = 0; k < d; k++) {                        /* the adjoint of nabla^d */
            for (j = 0; j < M - 1; j++) tw[j] -= tw[j + 1];
        }
        for (j = 0; j < M; j++) Qcols[(size_t)j * (2 * nb) + i] = tw[j];
    }
    for (i = 0; i < 2 * nb; i++)
        for (j = 0; j < 2 * nb; j++) {
            int bi = Bidx[i], bj = Bidx[j];
            DB[(size_t)i * (2 * nb) + j] = Qcols[(size_t)bi * (2 * nb) + j] - cc[((bi - bj) % M + M) % M];
        }
    for (i = 0; i < 2 * nb; i++)
        for (j = i; j < 2 * nb; j++) {
            double complex v = 0.5 * (DB[(size_t)i * (2 * nb) + j] + conj(DB[(size_t)j * (2 * nb) + i]));
            DB[(size_t)i * (2 * nb) + j] = v;
            DB[(size_t)j * (2 * nb) + i] = conj(v);
        }
    arpkltc_hermitian_eigh(2 * nb, DB, sv, G);
    {
        double smax = 0.0, rs = 1.0 / sqrt((double)M);
        for (i = 0; i < 2 * nb; i++) if (fabs(sv[i]) > smax) smax = fabs(sv[i]);
        if (smax < 1e-300) smax = 1.0;
        for (j = 0; j < M; j++) lam[j] = T->grid[j];
        T->ns = 0;
        T->rank = 0;
        for (i = 0; i < 2 * nb; i++) {
            if (fabs(sv[i]) < 1e-12 * smax) continue;
            if (T->ns >= ARPKLTCMOD_MAXR) { rc = -1; goto done; }
            for (j = 0; j < M; j++) {                    /* z = F^H restricted to the border columns */
                double complex acc = 0.0;
                for (k = 0; k < 2 * nb; k++)
                    acc += cexp(-I * 2.0 * M_PI * (double)((long)Bidx[k] * j % M) / (double)M) * rs
                           * G[(size_t)k * (2 * nb) + i];
                z[j] = acc;
            }
            for (k = 0; k < T->ns; k++) {
                arpkltc_stage_adjoint(&T->st[k], z, zt, T->work);
                memcpy(z, zt, (size_t)M * sizeof(double complex));
            }
            if (arpkltc_stage_build(M, lam, z, sv[i], T->form, &T->st[T->ns]) != 0) { rc = -2; goto done; }
            memcpy(lam, T->st[T->ns].lam, (size_t)M * sizeof(double));
            T->ns++;
            T->rank++;
        }
        for (j = 0; j < M; j++) T->mu[j] = sigma2 / lam[j];
        qsort(T->grid, (size_t)M, sizeof(double), dbl_cmp);
    }
done:
    free(cc); free(Bidx); free(Qcols); free(DB); free(G); free(sv); free(z); free(zt);
    free(tv); free(tw); free(lam);
    if (rc != 0) arpkltcma_free(T);
    return rc;
}

/* ------------------------------------------------------------------ application */
void arpkltcma_analysis(const arpkltcma_t *T, const double complex *x, double complex *c)
{
    int M = T->M, j, k;
    double rs = 1.0 / sqrt((double)M);
    double complex *tmp = (double complex *)malloc((size_t)M * sizeof(double complex));
    double complex *scr = (double complex *)malloc((arpklt_fft_work(&T->fft) + 1) * sizeof(double complex));
    if (!tmp || !scr) { free(tmp); free(scr); return; }
    arpklt_fft_exec(&T->fft, x, c, -1, scr);
    for (j = 0; j < M; j++) c[j] *= rs;
    for (k = 0; k < T->ns; k++) {
        arpkltc_stage_adjoint(&T->st[k], c, tmp, scr);
        memcpy(c, tmp, (size_t)M * sizeof(double complex));
    }
    free(tmp); free(scr);
}

void arpkltcma_synthesis(const arpkltcma_t *T, const double complex *c, double complex *x)
{
    int M = T->M, j, k;
    double rs = 1.0 / sqrt((double)M);
    double complex *y = (double complex *)malloc((size_t)M * sizeof(double complex));
    double complex *tmp = (double complex *)malloc((size_t)M * sizeof(double complex));
    double complex *scr = (double complex *)malloc((arpklt_fft_work(&T->fft) + 1) * sizeof(double complex));
    if (!y || !tmp || !scr) { free(y); free(tmp); free(scr); return; }
    memcpy(y, c, (size_t)M * sizeof(double complex));
    for (k = T->ns - 1; k >= 0; k--) {
        arpkltc_stage_apply(&T->st[k], y, tmp, scr);
        memcpy(y, tmp, (size_t)M * sizeof(double complex));
    }
    arpklt_fft_exec(&T->fft, y, x, +1, scr);
    for (j = 0; j < M; j++) x[j] *= rs;
    free(y); free(tmp); free(scr);
}

double arpkltcma_loglik(const arpkltcma_t *T, const double complex *x)
{
    int i;
    double ll = 0.0;
    double complex *c = (double complex *)malloc((size_t)T->M * sizeof(double complex));
    if (!c) return 0.0;
    arpkltcma_analysis(T, x, c);
    for (i = 0; i < T->M; i++) {
        double a2 = creal(c[i]) * creal(c[i]) + cimag(c[i]) * cimag(c[i]);
        ll += log(M_PI * T->mu[i]) + a2 / T->mu[i];
    }
    free(c);
    return -ll;
}

void arpkltcma_free(arpkltcma_t *T)
{
    int k;
    if (!T) return;
    for (k = 0; k < T->ns; k++) arpkltc_stage_free(&T->st[k]);
    free(T->mu); free(T->grid); free(T->csym); free(T->rseq); free(T->tbuf); free(T->work);
    arpklt_fft_free(&T->fft);
    arpklt_fft_free(&T->tf);
    memset(T, 0, sizeof(*T));
}

/* ------------------------------------------------------------------ two dimensions */
int arpkltcma2d_init(arpkltcma2d_t *T, const double complex *phi1, int p1, const double complex *th1,
                     int q1, int M1, const double complex *phi2, int p2, const double complex *th2,
                     int q2, int M2, double sigma2, int form)
{
    int rc;
    if (!T) return -1;
    memset(T, 0, sizeof(*T));
    T->M1 = M1; T->M2 = M2;
    if ((rc = arpkltcma_init(&T->a0, phi1, p1, th1, q1, M1, sigma2, form)) != 0) return rc;
    if ((rc = arpkltcma_init(&T->a1, phi2, p2, th2, q2, M2, 1.0, form)) != 0) {
        arpkltcma_free(&T->a0);
        return rc;
    }
    T->buf = (double complex *)malloc((size_t)M1 * M2 * sizeof(double complex));
    return T->buf ? 0 : -2;
}

void arpkltcma2d_free(arpkltcma2d_t *T)
{
    if (!T) return;
    arpkltcma_free(&T->a0);
    arpkltcma_free(&T->a1);
    free(T->buf);
    memset(T, 0, sizeof(*T));
}

void arpkltcma2d_analysis(const arpkltcma2d_t *T, const double complex *x, double complex *c)
{
    int M1 = T->M1, M2 = T->M2, i, j;
    double complex *col = (double complex *)malloc((size_t)M1 * sizeof(double complex));
    double complex *out = (double complex *)malloc((size_t)M1 * sizeof(double complex));
    if (!col || !out) { free(col); free(out); return; }
    for (i = 0; i < M1; i++) arpkltcma_analysis(&T->a1, x + (size_t)i * M2, T->buf + (size_t)i * M2);
    for (j = 0; j < M2; j++) {
        for (i = 0; i < M1; i++) col[i] = T->buf[(size_t)i * M2 + j];
        arpkltcma_analysis(&T->a0, col, out);
        for (i = 0; i < M1; i++) c[(size_t)i * M2 + j] = out[i];
    }
    free(col); free(out);
}

void arpkltcma2d_synthesis(const arpkltcma2d_t *T, const double complex *c, double complex *x)
{
    int M1 = T->M1, M2 = T->M2, i, j;
    double complex *col = (double complex *)malloc((size_t)M1 * sizeof(double complex));
    double complex *out = (double complex *)malloc((size_t)M1 * sizeof(double complex));
    if (!col || !out) { free(col); free(out); return; }
    for (j = 0; j < M2; j++) {
        for (i = 0; i < M1; i++) col[i] = c[(size_t)i * M2 + j];
        arpkltcma_synthesis(&T->a0, col, out);
        for (i = 0; i < M1; i++) T->buf[(size_t)i * M2 + j] = out[i];
    }
    for (i = 0; i < M1; i++) arpkltcma_synthesis(&T->a1, T->buf + (size_t)i * M2, x + (size_t)i * M2);
    free(col); free(out);
}
