// ---- header:begin ----
// File: c/arpkltc.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: complex AR(p) KLT
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpkltc.c: the fast KLT of a complex autoregressive window. See arpkltc.h and docs/MANUAL.md.
 *
 * The secular solver here is a complex counterpart of the one in arpklt.c rather than a shared routine, so that
 * the real path validated in v1 is left exactly as it was.
 *
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include "arpkltc.h"

/* Middle-way steps in the fast branch and the scaled secular residual counted as converged. */
#define ARPKLTC_NMIDDLE 8
#define ARPKLTC_SEC_TOL 2.0e-15
#include "fastdct.h"
#include "fmmcauchy.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAXP  64    /* the largest model order; raised from 8 in v8.3 */
#define FMM_K      16    /* see the note in arpklt.c on the measured choice */
#define FMM_NLEAF  32
#define TOL   1e-12

/* ------------------------------------------------------------------ model */
static void coef_vector(const double complex *phi, int p, double complex *a)
{
    int k;
    a[0] = 1.0;
    for (k = 0; k < p; k++) a[k + 1] = -phi[k];
}

/* c_d = sum_k conj(a_k) a_{k+d}, d = 0 .. p; c_{-d} = conj(c_d) */
static void symbol_coefficients(const double complex *phi, int p, double complex *c)
{
    double complex a[MAXP + 1];
    int d, k;
    coef_vector(phi, p, a);
    for (d = 0; d <= p; d++) {
        double complex s = 0.0;
        for (k = 0; k + d <= p; k++) s += conj(a[k]) * a[k + d];
        c[d] = s;
    }
}

double arpkltc_symbol(const double complex *phi, int p, double omega)
{
    double complex a[MAXP + 1], A = 0.0;
    int k;
    coef_vector(phi, p, a);
    for (k = 0; k <= p; k++) A += a[k] * cexp(-I * omega * (double)k);
    return creal(A) * creal(A) + cimag(A) * cimag(A);
}

/* r_k = E[x_t conj(x_{t-k})]. The p by p state covariance of the companion form solves
 * P - A P A^H = sigma2 e_1 e_1^H, a linear system of size p^2; the rest follows from the recursion. */
void arpkltc_autocovariance(const double complex *phi, int p, int M, double sigma2, double complex *r)
{
    int n = p * p, i, j, k, l, row, col, piv;
    double complex *S = (double complex *)calloc((size_t)n * n, sizeof(double complex));
    double complex *b = (double complex *)calloc((size_t)n, sizeof(double complex));
    double complex A[MAXP][MAXP];
    if (!S || !b) { free(S); free(b); return; }
    for (i = 0; i < p; i++) for (j = 0; j < p; j++) A[i][j] = 0.0;
    for (j = 0; j < p; j++) A[0][j] = phi[j];
    for (i = 1; i < p; i++) A[i][i - 1] = 1.0;
    /* row index (i, j) of P; (A P A^H)_{ij} = sum_{k,l} A_ik P_kl conj(A_jl) */
    for (i = 0; i < p; i++)
        for (j = 0; j < p; j++) {
            row = i * p + j;
            S[(size_t)row * n + row] += 1.0;
            for (k = 0; k < p; k++)
                for (l = 0; l < p; l++) {
                    col = k * p + l;
                    S[(size_t)row * n + col] -= A[i][k] * conj(A[j][l]);
                }
        }
    b[0] = sigma2;
    for (col = 0; col < n; col++) {                 /* Gaussian elimination with partial pivoting */
        double best = -1.0;
        piv = col;
        for (row = col; row < n; row++) {
            double v = cabs(S[(size_t)row * n + col]);
            if (v > best) { best = v; piv = row; }
        }
        if (piv != col) {
            for (k = 0; k < n; k++) {
                double complex t = S[(size_t)col * n + k];
                S[(size_t)col * n + k] = S[(size_t)piv * n + k];
                S[(size_t)piv * n + k] = t;
            }
            { double complex t = b[col]; b[col] = b[piv]; b[piv] = t; }
        }
        for (row = col + 1; row < n; row++) {
            double complex f = S[(size_t)row * n + col] / S[(size_t)col * n + col];
            if (f == 0.0) continue;
            for (k = col; k < n; k++) S[(size_t)row * n + k] -= f * S[(size_t)col * n + k];
            b[row] -= f * b[col];
        }
    }
    for (row = n - 1; row >= 0; row--) {
        double complex s = b[row];
        for (k = row + 1; k < n; k++) s -= S[(size_t)row * n + k] * b[k];
        b[row] = s / S[(size_t)row * n + row];
    }
    for (k = 0; k < p && k < M; k++) r[k] = b[k];   /* r_k = P[0][k] */
    for (k = p; k < M; k++) {
        double complex s = 0.0;
        for (j = 0; j < p; j++) s += phi[j] * r[k - 1 - j];
        r[k] = s;
    }
    free(S); free(b);
}

/* The 2p by 2p border block of (circulant of the symbol) - sigma^2 Q, built entrywise so that the M by M
 * precision is never formed. Needs M > 3p, so that the two corner regions do not interact. */
static void border_block(const double complex *phi, int p, int M, const int *B, int nb,
                         double complex *WB)
{
    double complex c[MAXP + 1], a[MAXP + 1], corner[MAXP][MAXP];
    int i, j, u, v, s_;
    symbol_coefficients(phi, p, c);
    coef_vector(phi, p, a);
    for (u = 0; u < p; u++)
        for (v = 0; v < p; v++) {
            double complex t = 0.0;
            int mn = u < v ? u : v;
            for (s_ = 0; s_ <= mn; s_++) t += a[u - s_] * conj(a[v - s_]);
            corner[u][v] = t;
        }
    for (i = 0; i < nb; i++)
        for (j = 0; j < nb; j++) {
            int bi = B[i], bj = B[j], d = bi - bj, dm = ((d % M) + M) % M;
            double complex qv = 0.0, cv = 0.0;
            if (bi < p && bj < p)                 qv = corner[bi][bj];
            else if (bi >= M - p && bj >= M - p)  qv = conj(corner[p - 1 - (bi - (M - p))][p - 1 - (bj - (M - p))]);
            else if (d >= 0 && d <= p)            qv = c[d];
            else if (d < 0 && -d <= p)            qv = conj(c[-d]);
            if (dm <= p)                          cv = c[dm];
            else if (M - dm <= p)                 cv = conj(c[M - dm]);
            WB[(size_t)i * nb + j] = cv - qv;
        }
}

/* ------------------------------------------------------------------ small dense helpers */
/* Cyclic Jacobi for a small Hermitian matrix: A = V diag(w) V^H. A is overwritten. */
void arpkltc_hermitian_eigh(int n, double complex *A, double *w, double complex *V)
{
    int sweep, p_, q_, i, j, k;
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) V[(size_t)i * n + j] = (i == j) ? 1.0 : 0.0;
    for (sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) off += cabs(A[(size_t)i * n + j]);
        if (off < 1e-16) break;
        for (p_ = 0; p_ < n; p_++)
            for (q_ = p_ + 1; q_ < n; q_++) {
                double complex apq = A[(size_t)p_ * n + q_];
                double app = creal(A[(size_t)p_ * n + p_]), aqq = creal(A[(size_t)q_ * n + q_]);
                double b = cabs(apq), tau, t, c, s;
                double complex ph, g[4];
                if (b < 1e-18) continue;
                ph = apq / b;                                /* phase, so that the block becomes real */
                tau = (aqq - app) / (2.0 * b);
                t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                c = 1.0 / sqrt(1.0 + t * t);
                s = t * c;
                /* G acts on columns p_, q_: column p_ gets (c, -s conj(ph)), column q_ gets (s ph, c) */
                g[0] = c;  g[1] = s * ph;
                g[2] = -s * conj(ph); g[3] = c;
                for (i = 0; i < n; i++) {                    /* A <- A G */
                    double complex ap = A[(size_t)i * n + p_], aq = A[(size_t)i * n + q_];
                    A[(size_t)i * n + p_] = g[0] * ap + g[2] * aq;
                    A[(size_t)i * n + q_] = g[1] * ap + g[3] * aq;
                }
                for (j = 0; j < n; j++) {                    /* A <- G^H A */
                    double complex ap = A[(size_t)p_ * n + j], aq = A[(size_t)q_ * n + j];
                    A[(size_t)p_ * n + j] = conj(g[0]) * ap + conj(g[2]) * aq;
                    A[(size_t)q_ * n + j] = conj(g[1]) * ap + conj(g[3]) * aq;
                }
                for (i = 0; i < n; i++) {                    /* V <- V G */
                    double complex vp = V[(size_t)i * n + p_], vq = V[(size_t)i * n + q_];
                    V[(size_t)i * n + p_] = g[0] * vp + g[2] * vq;
                    V[(size_t)i * n + q_] = g[1] * vp + g[3] * vq;
                }
            }
    }
    for (i = 0; i < n; i++) w[i] = creal(A[(size_t)i * n + i]);
    for (i = 0; i < n; i++)                                  /* ascending, by selection */
        for (j = i + 1; j < n; j++)
            if (w[j] < w[i]) {
                double tw_ = w[i]; w[i] = w[j]; w[j] = tw_;
                for (k = 0; k < n; k++) {
                    double complex t2 = V[(size_t)k * n + i];
                    V[(size_t)k * n + i] = V[(size_t)k * n + j];
                    V[(size_t)k * n + j] = t2;
                }
            }
}

/* ------------------------------------------------------------------ the core transform */
void arpkltc_udft(const arpklt_fft_t *F, const double complex *x, double complex *y, int sign,
                  double complex *work)
{
    int k, n = F->n;
    double scale = 1.0 / sqrt((double)n);
    arpklt_fft_exec(F, x, y, sign, work);
    for (k = 0; k < n; k++) y[k] *= scale;
}

/* ------------------------------------------------------------------ the secular stage */
static int dbl_cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* The stage is the real stage of arpklt.c on |z| with a phase vector; see arpkltc.h. */
void arpkltc_stage_free(arpkltc_stage_t *S)
{
    if (!S) return;
    if (S->ph) arpklt_stage_free(&S->r);
    free(S->ph); free(S->scr);
    memset(S, 0, sizeof(*S));
}

int arpkltc_stage_build(int n, const double *d_in, const double complex *z_in, double rho, int form,
                          arpkltc_stage_t *S)
{
    int i, rc, rform;
    arpklt_opts_t o;
    double *a;
    memset(S, 0, sizeof(*S));
    if (form == ARPKLTC_DENSE) rform = ARPKLT_STAGE_DENSE;
    else if (form == ARPKLTC_GENERATOR) rform = ARPKLT_STAGE_GENERATOR;
    else if (form == ARPKLTC_FMM) rform = ARPKLT_STAGE_FMM;
    else return -1;
    a = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    S->ph = (double complex *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double complex));
    S->scr = (double *)malloc((size_t)5 * (n > 0 ? n : 1) * sizeof(double));
    if (!a || !S->ph || !S->scr) { free(a); free(S->ph); free(S->scr); memset(S, 0, sizeof(*S)); return -2; }
    for (i = 0; i < n; i++) { a[i] = cabs(z_in[i]); S->ph[i] = (a[i] > 0.0) ? z_in[i] / a[i] : 1.0; }
    arpklt_opts_default(&o);
    rc = arpklt_stage_build(n, d_in, a, rho, rform, o.fmm_K, o.fmm_nleaf, &S->r);
    free(a);
    if (rc != 0) { free(S->ph); free(S->scr); memset(S, 0, sizeof(*S)); return rc; }
    S->n = n;
    S->lam = S->r.lam;
    return 0;
}

/* y = V^H x = Vr^T (conj(ph) x) */
void arpkltc_stage_adjoint(const arpkltc_stage_t *S, const double complex *x, double complex *y,
                           double complex *work)
{
    int i, n = S->n;
    double *xr = S->scr, *xi = xr + n, *yr = xi + n, *yi = yr + n, *tmp = yi + n;
    (void)work;
    for (i = 0; i < n; i++) { double complex t = conj(S->ph[i]) * x[i]; xr[i] = creal(t); xi[i] = cimag(t); }
    arpklt_stage_adjoint(&S->r, xr, yr, tmp);
    arpklt_stage_adjoint(&S->r, xi, yi, tmp);
    for (i = 0; i < n; i++) y[i] = yr[i] + I * yi[i];
}

/* y = V c = ph (Vr c) */
void arpkltc_stage_apply(const arpkltc_stage_t *S, const double complex *c, double complex *y,
                         double complex *work)
{
    int i, n = S->n;
    double *xr = S->scr, *xi = xr + n, *yr = xi + n, *yi = yr + n, *tmp = yi + n;
    (void)work;
    for (i = 0; i < n; i++) { xr[i] = creal(c[i]); xi[i] = cimag(c[i]); }
    arpklt_stage_apply(&S->r, xr, yr, tmp);
    arpklt_stage_apply(&S->r, xi, yi, tmp);
    for (i = 0; i < n; i++) y[i] = S->ph[i] * (yr[i] + I * yi[i]);
}

/* ------------------------------------------------------------------ the transform */
int arpkltc_init(arpkltc_t *T, const double complex *phi, int p, int M, double sigma2,
                 int force_general, int form)
{
    int i, j, k, nb, real_phi = 1, rc;
    double complex *WB = NULL, *G = NULL, *cols = NULL, *z = NULL, *tmp = NULL;
    double *s = NULL, *lam = NULL;
    int *B = NULL;
    if (!T || !phi || p < 1 || p > MAXP || M <= 3 * p || sigma2 <= 0.0) return -1;
    if (form != ARPKLTC_DENSE && form != ARPKLTC_GENERATOR && form != ARPKLTC_FMM) return -1;
    memset(T, 0, sizeof(*T));
    T->M = M; T->p = p; T->sigma2 = sigma2; T->form = form; T->pow2 = 1;
    for (i = 0; i < p; i++) if (cimag(phi[i]) != 0.0) real_phi = 0;
    /* Real coefficients on complex data split into two independent real transforms, which is the cheaper
     * route. Odd M used to be excluded here because the real fold required an even length; part (f) removed
     * that restriction, so the fast path now serves any length. */
    if (real_phi && !force_general) {
        double rphi[MAXP];
        for (i = 0; i < p; i++) rphi[i] = creal(phi[i]);
        rc = arpklt_init(&T->real_t, rphi, p, M, sigma2);
        if (rc != 0) return rc;
        T->mode = 0;
        T->lam = T->real_t.lam;
        T->mu = T->real_t.mu;
        T->grid = T->real_t.grid;
        T->rbuf = (double *)malloc((size_t)4 * M * sizeof(double));
        if (!T->rbuf) { arpklt_free(&T->real_t); return -2; }
        return 0;
    }
    T->mode = 1;
    nb = 2 * p;
    if (arpklt_fft_init(&T->fft, M) != 0) return -2;        /* before any allocation, so nothing to unwind */
    T->work = (double complex *)malloc(((size_t)3 * M + arpklt_fft_work(&T->fft))
                                       * sizeof(double complex));
    T->grid = (double *)malloc((size_t)M * sizeof(double));
    T->mu = (double *)malloc((size_t)M * sizeof(double));
    WB = (double complex *)malloc((size_t)nb * nb * sizeof(double complex));
    G = (double complex *)malloc((size_t)nb * nb * sizeof(double complex));
    cols = (double complex *)malloc((size_t)M * nb * sizeof(double complex));
    z = (double complex *)malloc((size_t)M * sizeof(double complex));
    tmp = (double complex *)malloc((size_t)M * sizeof(double complex));
    s = (double *)malloc((size_t)nb * sizeof(double));
    lam = (double *)malloc((size_t)M * sizeof(double));
    B = (int *)calloc((size_t)nb, sizeof(int));
    if (!T->work || !T->grid || !T->mu || !WB || !G || !cols || !z || !tmp || !s || !lam || !B) {
        rc = -2; goto done;
    }
    for (j = 0; j < M; j++) T->grid[j] = arpkltc_symbol(phi, p, 2.0 * M_PI * (double)j / (double)M);
    for (i = 0; i < p; i++) { B[i] = i; B[p + i] = M - p + i; }
    border_block(phi, p, M, B, nb, WB);
    arpkltc_hermitian_eigh(nb, WB, s, G);
    for (j = 0; j < M; j++) lam[j] = T->grid[j];
    {   /* F^H restricted to the border columns: entry (j, i) is e^{-2 pi i B_i j / M} / sqrt(M) */
        double rs = 1.0 / sqrt((double)M);
        for (i = 0; i < nb; i++)
            for (j = 0; j < M; j++)
                cols[(size_t)j * nb + i] =
                    cexp(-2.0 * M_PI * I * (double)((long)B[i] * j % M) / (double)M) * rs;
    }
    T->ns = 0;
    {
        double smax = 0.0;
        for (i = 0; i < nb; i++) if (fabs(s[i]) > smax) smax = fabs(s[i]);
        if (smax < 1e-300) smax = 1.0;
        for (i = 0; i < nb; i++) {
            if (fabs(s[i]) < 1e-15 * smax) continue;
            for (j = 0; j < M; j++) {
                double complex acc = 0.0;
                for (k = 0; k < nb; k++) acc += cols[(size_t)j * nb + k] * G[(size_t)k * nb + i];
                z[j] = acc;
            }
            for (k = 0; k < T->ns; k++) {
                arpkltc_stage_adjoint(&T->st[k], z, tmp, T->work);
                memcpy(z, tmp, (size_t)M * sizeof(double complex));
            }
            rc = arpkltc_stage_build(M, lam, z, -s[i], form, &T->st[T->ns]);
            if (rc != 0) goto done;
            memcpy(lam, T->st[T->ns].lam, (size_t)M * sizeof(double));
            T->ns++;
        }
    }
    T->lam = (double *)malloc((size_t)M * sizeof(double));
    if (!T->lam) { rc = -2; goto done; }
    memcpy(T->lam, lam, (size_t)M * sizeof(double));
    for (j = 0; j < M; j++) T->mu[j] = sigma2 / T->lam[j];
    qsort(T->grid, (size_t)M, sizeof(double), dbl_cmp);      /* sorted, for reporting */
    rc = 0;
done:
    free(WB); free(G); free(cols); free(z); free(tmp); free(s); free(lam); free(B);
    if (rc != 0) arpkltc_free(T);
    return rc;
}

void arpkltc_free(arpkltc_t *T)
{
    int k;
    if (!T) return;
    if (T->mode == 0) {
        arpklt_free(&T->real_t);
        free(T->rbuf);
        memset(T, 0, sizeof(*T));
        return;
    }
    for (k = 0; k < T->ns; k++) arpkltc_stage_free(&T->st[k]);
    free(T->lam); free(T->mu); free(T->grid); free(T->work);
    arpklt_fft_free(&T->fft);
    memset(T, 0, sizeof(*T));
}

void arpkltc_analysis(const arpkltc_t *T, const double complex *x, double complex *c)
{
    int i, k, M = T->M;
    double complex *w = T->work, *w2 = T->work + M, *w3 = T->work + 2 * M;
    if (T->mode == 0) {
        double *re = T->rbuf, *im = T->rbuf + M, *cr = T->rbuf + 2 * M, *ci = T->rbuf + 3 * M;
        for (i = 0; i < M; i++) { re[i] = creal(x[i]); im[i] = cimag(x[i]); }
        arpklt_analysis(&T->real_t, re, cr);
        arpklt_analysis(&T->real_t, im, ci);
        for (i = 0; i < M; i++) c[i] = cr[i] + I * ci[i];
        return;
    }
    arpkltc_udft(&T->fft, x, w2, -1, T->work + 3 * M);
    for (k = 0; k < T->ns; k++) {
        arpkltc_stage_adjoint(&T->st[k], w2, w3, w);
        memcpy(w2, w3, (size_t)M * sizeof(double complex));
    }
    memcpy(c, w2, (size_t)M * sizeof(double complex));
}

void arpkltc_synthesis(const arpkltc_t *T, const double complex *c, double complex *x)
{
    int i, k, M = T->M;
    double complex *w = T->work, *w2 = T->work + M, *w3 = T->work + 2 * M;
    if (T->mode == 0) {
        double *re = T->rbuf, *im = T->rbuf + M, *cr = T->rbuf + 2 * M, *ci = T->rbuf + 3 * M;
        for (i = 0; i < M; i++) { cr[i] = creal(c[i]); ci[i] = cimag(c[i]); }
        arpklt_synthesis(&T->real_t, cr, re);
        arpklt_synthesis(&T->real_t, ci, im);
        for (i = 0; i < M; i++) x[i] = re[i] + I * im[i];
        return;
    }
    memcpy(w2, c, (size_t)M * sizeof(double complex));
    for (k = T->ns - 1; k >= 0; k--) {
        arpkltc_stage_apply(&T->st[k], w2, w3, w);
        memcpy(w2, w3, (size_t)M * sizeof(double complex));
    }
    arpkltc_udft(&T->fft, w2, x, +1, T->work + 3 * M);
}

double arpkltc_loglik(const arpkltc_t *T, const double complex *x)
{
    int i, M = T->M;
    double complex *c = (double complex *)malloc((size_t)M * sizeof(double complex));
    double s = 0.0;
    if (!c) return 0.0;
    arpkltc_analysis(T, x, c);
    for (i = 0; i < M; i++) {
        double a = cabs(c[i]);
        s += log(M_PI * T->mu[i]) + a * a / T->mu[i];
    }
    free(c);
    return -s;
}

/* ------------------------------------------------------------------ separable two dimensions */
int arpkltc2d_init(arpkltc2d_t *T, const double complex *phi1, int p1, int M1,
                   const double complex *phi2, int p2, int M2, double sigma2,
                   int force_general, int form)
{
    int rc;
    if (!T) return -1;
    memset(T, 0, sizeof(*T));
    rc = arpkltc_init(&T->a0, phi1, p1, M1, sigma2, force_general, form);
    if (rc != 0) return rc;
    rc = arpkltc_init(&T->a1, phi2, p2, M2, 1.0, force_general, form);
    if (rc != 0) { arpkltc_free(&T->a0); return rc; }
    T->M1 = M1; T->M2 = M2;
    T->buf = (double complex *)malloc((size_t)M1 * M2 * sizeof(double complex)
                                      + (size_t)4 * (M1 + M2) * sizeof(double complex));
    if (!T->buf) { arpkltc_free(&T->a0); arpkltc_free(&T->a1); return -2; }
    return 0;
}

void arpkltc2d_free(arpkltc2d_t *T)
{
    if (!T) return;
    arpkltc_free(&T->a0);
    arpkltc_free(&T->a1);
    free(T->buf);
    memset(T, 0, sizeof(*T));
}

void arpkltc2d_analysis(arpkltc2d_t *T, const double complex *x, double complex *c)
{
    int i, j, M1 = T->M1, M2 = T->M2;
    double complex *mid = T->buf;
    for (i = 0; i < M1; i++) arpkltc_analysis(&T->a1, x + (size_t)i * M2, mid + (size_t)i * M2);
    {
        double complex *col = T->buf + (size_t)M1 * M2;
        for (j = 0; j < M2; j++) {
            for (i = 0; i < M1; i++) col[i] = mid[(size_t)i * M2 + j];
            arpkltc_analysis(&T->a0, col, col + M1);
            for (i = 0; i < M1; i++) c[(size_t)i * M2 + j] = col[M1 + i];
        }
    }
}

void arpkltc2d_synthesis(arpkltc2d_t *T, const double complex *c, double complex *x)
{
    int i, j, M1 = T->M1, M2 = T->M2;
    double complex *mid = T->buf;
    {
        double complex *col = T->buf + (size_t)M1 * M2;
        for (j = 0; j < M2; j++) {
            for (i = 0; i < M1; i++) col[i] = c[(size_t)i * M2 + j];
            arpkltc_synthesis(&T->a0, col, col + M1);
            for (i = 0; i < M1; i++) mid[(size_t)i * M2 + j] = col[M1 + i];
        }
    }
    for (i = 0; i < M1; i++) arpkltc_synthesis(&T->a1, mid + (size_t)i * M2, x + (size_t)i * M2);
}
