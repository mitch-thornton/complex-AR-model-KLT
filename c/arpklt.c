// ---- header:begin ----
// File: c/arpklt.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: real AR(p) KLT
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpklt.c: the fast Karhunen-Loeve transform of an autoregressive window.
 * See arpklt.h for the interface and arXiv:2611.11624, Proposition 5, for the construction.
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include "arpklt.h"
#include "fmmcauchy.h"

#include <math.h>
#include <stdlib.h>
#include <stdio.h>

/* A scaled secular residual at or below this is the evaluation floor, so the root is treated as solved. */
#define ARPKLT_SEC_TOL 2.0e-15
#define ARPKLT_STRAGGLER 1.0e-13   /* scaled residual above which a root of the fast solver is finished directly */
long arpklt_stragglers = 0;         /* roots finished directly since the program started, for the benchmarks */
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAXP ARPKLT_MAXP
#define TOL  1e-12

/* ------------------------------------------------------------------ model */
static void coef_vector(const double *phi, int p, double *a)
{
    int k;
    a[0] = 1.0;
    for (k = 0; k < p; k++) a[k + 1] = -phi[k];
}

static void symbol_coefficients(const double *phi, int p, double *c)
{
    double a[MAXP + 1];
    int k, m;
    coef_vector(phi, p, a);
    for (k = 0; k <= p; k++) {
        double s = 0.0;
        for (m = 0; m + k <= p; m++) s += a[m] * a[m + k];
        c[k] = s;
    }
}

double arpklt_symbol(const double *phi, int p, double omega)
{
    double c[MAXP + 1] = {0.0}, s;
    int k;
    symbol_coefficients(phi, p, c);
    s = c[0];
    for (k = 1; k <= p; k++) s += 2.0 * c[k] * cos(k * omega);
    return s;
}

void arpklt_autocovariance(const double *phi, int p, int M, double sigma2, double *r)
{
    /* Yule-Walker for r_0 .. r_p by Gaussian elimination, then the recursion. */
    int n = p + 1, i, j, k, piv;
    double *A = (double *)calloc((size_t)n * n, sizeof(double));
    double *b = (double *)calloc((size_t)n, sizeof(double));
    if (!A || !b) { free(A); free(b); return; }
    b[0] = sigma2;
    for (k = 0; k < n; k++) {
        A[(size_t)k * n + k] += 1.0;
        for (j = 1; j <= p; j++) A[(size_t)k * n + abs(k - j)] -= phi[j - 1];
    }
    for (i = 0; i < n; i++) {                                    /* partial pivoting */
        piv = i;
        for (k = i + 1; k < n; k++)
            if (fabs(A[(size_t)k * n + i]) > fabs(A[(size_t)piv * n + i])) piv = k;
        if (piv != i) {
            for (j = 0; j < n; j++) { double t = A[(size_t)i * n + j]; A[(size_t)i * n + j] = A[(size_t)piv * n + j]; A[(size_t)piv * n + j] = t; }
            { double t = b[i]; b[i] = b[piv]; b[piv] = t; }
        }
        for (k = i + 1; k < n; k++) {
            double f = A[(size_t)k * n + i] / A[(size_t)i * n + i];
            for (j = i; j < n; j++) A[(size_t)k * n + j] -= f * A[(size_t)i * n + j];
            b[k] -= f * b[i];
        }
    }
    for (i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (j = i + 1; j < n; j++) s -= A[(size_t)i * n + j] * r[j];
        r[i] = s / A[(size_t)i * n + i];
    }
    for (k = p + 1; k < M; k++) {
        double s = 0.0;
        for (j = 1; j <= p; j++) s += phi[j - 1] * r[k - j];
        r[k] = s;
    }
    free(A); free(b);
}

/* sigma^2 Q on a window of length Mw: banded Toeplitz of the symbol with the two corner blocks. */
static void precision_symbol_matrix(const double *phi, int p, int Mw, double *Q)
{
    double a[MAXP + 1] = {0.0}, c[MAXP + 1] = {0.0};
    int i, j, u, v, s;
    coef_vector(phi, p, a);
    symbol_coefficients(phi, p, c);
    for (i = 0; i < Mw; i++)
        for (j = 0; j < Mw; j++) {
            int d = abs(i - j);
            Q[(size_t)i * Mw + j] = (d <= p) ? c[d] : 0.0;
        }
    for (u = 0; u < p; u++)
        for (v = 0; v < p; v++) {
            double t = 0.0;
            for (s = 0; s <= (u < v ? u : v); s++) t += a[u - s] * a[v - s];
            Q[(size_t)u * Mw + v] = t;
            Q[(size_t)(Mw - 1 - u) * Mw + (Mw - 1 - v)] = t;
        }
}

/* T_c + H_c on a window of length Mw. */
static void class_matrix(const double *phi, int p, int Mw, double *G)
{
    double c[MAXP + 1] = {0.0};
    int two = 2 * Mw, k, i, j;
    double *cc = (double *)calloc((size_t)two, sizeof(double));
    symbol_coefficients(phi, p, c);
    for (k = 0; k <= p && k < two; k++) {
        cc[k] = c[k];
        if (k > 0 && k != Mw) cc[two - k] += c[k];
    }
    for (i = 0; i < Mw; i++)
        for (j = 0; j < Mw; j++)
            G[(size_t)i * Mw + j] = cc[((i - j) % two + two) % two] + cc[(i + j + 1) % two];
    free(cc);
}

/* D1, the p by p corner block of (T_c + H_c) - sigma^2 Q. Independent of the window for Mw > 2p. */
static void corner_block(const double *phi, int p, double *D1)
{
    int Mw = 4 * p + 8, i, j;
    double *Q = (double *)malloc((size_t)Mw * Mw * sizeof(double));
    double *G = (double *)malloc((size_t)Mw * Mw * sizeof(double));
    precision_symbol_matrix(phi, p, Mw, Q);
    class_matrix(phi, p, Mw, G);
    for (i = 0; i < p; i++)
        for (j = 0; j < p; j++) D1[i * p + j] = G[(size_t)i * Mw + j] - Q[(size_t)i * Mw + j];
    free(Q); free(G);
}

/* Jacobi eigendecomposition of a small symmetric matrix: A = V diag(w) V^T. */
/* The corner block D1 of an AR(p) model, p by p, row major: the public form of corner_block, for the
 * modules that build on the same class member (arpkltpencil.c). */
void arpklt_corner_block(const double *phi, int p, double *D1) { corner_block(phi, p, D1); }

void arpklt_jacobi_eigh(int n, double *A, double *w, double *V)
{
    int i, j, k, sweep;
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) V[i * n + j] = (i == j) ? 1.0 : 0.0;
    for (sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        for (i = 0; i < n; i++) for (j = i + 1; j < n; j++) off += A[i * n + j] * A[i * n + j];
        if (off <= 1e-30) break;
        for (i = 0; i < n; i++)
            for (j = i + 1; j < n; j++) {
                double aij = A[i * n + j], theta, t, c, s;
                if (fabs(aij) < 1e-300) continue;
                theta = (A[j * n + j] - A[i * n + i]) / (2.0 * aij);
                t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                c = 1.0 / sqrt(t * t + 1.0);
                s = t * c;
                for (k = 0; k < n; k++) {
                    double aki = A[k * n + i], akj = A[k * n + j];
                    A[k * n + i] = c * aki - s * akj;
                    A[k * n + j] = s * aki + c * akj;
                }
                for (k = 0; k < n; k++) {
                    double aik = A[i * n + k], ajk = A[j * n + k];
                    A[i * n + k] = c * aik - s * ajk;
                    A[j * n + k] = s * aik + c * ajk;
                }
                for (k = 0; k < n; k++) {
                    double vki = V[k * n + i], vkj = V[k * n + j];
                    V[k * n + i] = c * vki - s * vkj;
                    V[k * n + j] = s * vki + c * vkj;
                }
            }
    }
    for (i = 0; i < n; i++) w[i] = A[i * n + i];
}

/* ------------------------------------------------------------------ cores */
double *arpklt_core_dct2(int n)
{
    double *K = (double *)malloc((size_t)n * n * sizeof(double));
    double sc = sqrt(2.0 / n);
    int j, m;
    if (!K) return NULL;
    for (j = 0; j < n; j++) {
        double g = (j == 0) ? sc / sqrt(2.0) : sc;
        for (m = 0; m < n; m++) K[(size_t)j * n + m] = g * cos(M_PI * j * (m + 0.5) / n);
    }
    return K;
}

static double *core_dct4(int n)
{
    double *K = (double *)malloc((size_t)n * n * sizeof(double));
    double sc = sqrt(2.0 / n);
    int j, m;
    if (!K) return NULL;
    for (j = 0; j < n; j++)
        for (m = 0; m < n; m++)
            K[(size_t)j * n + m] = sc * cos(M_PI * (2 * j + 1) * (2 * m + 1) / (4.0 * n));
    return K;
}

/* The explicit odd-length cores, built from the same entry function the design stage uses, so the two can
 * never drift apart. n is the branch dimension. */
static double *core_explicit(int type, int n)
{
    double *K = (double *)malloc((size_t)n * n * sizeof(double));
    int j, m;
    if (!K) return NULL;
    for (j = 0; j < n; j++)
        for (m = 0; m < n; m++) K[(size_t)j * n + m] = arpklt_core_entry(type, n, j, m);
    return K;
}

void arpklt_dct2(int n, const double *x, double *y, const double *core)
{
    int j, m;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(m)
#endif
    for (j = 0; j < n; j++) {
        const double *row = core + (size_t)j * n;
        double s = 0.0;
        for (m = 0; m < n; m++) s += row[m] * x[m];
        y[j] = s;
    }
}

/* ------------------------------------------------------------------ secular stage */
typedef struct { double v; int i; } kv_t;
static int kv_cmp(const void *a, const void *b)
{
    double x = ((const kv_t *)a)->v, y = ((const kv_t *)b)->v;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* ------------------------------------------------------------------ stages in generator form */
/* The sweep schedule of the fast secular solve. Each sweep is one fast multipole pass over all m iterates, so
 * the total, not the split, sets the design cost. Measured at M = 4096: any split summing to 46 reaches
 * 3e-16 to 1e-15 on the eigenvalues, and cutting the total to 24 costs eight digits. The reason is that
 * safeguarded Newton degenerates to bisection on this function, because the root often sits close to one pole
 * and the Newton step is rejected; going below 46 sweeps needs a hybrid rational solver of the kind LAPACK's
 * secular routine uses, which is the remaining inefficiency in the design stage and is noted as such.
 * These are exposed so the schedule can be measured rather than assumed. */
int arpklt_newton_used = 0;   /* diagnostic: Newton sweeps the last fast solve performed */
int arpklt_nbisect = 36;      /* the dense branch's schedule */
int arpklt_nnewton = 10;
int arpklt_nmiddle = 12;      /* middle-way steps in the fast branch; 4 to 5 are used, measured */     /* middle-way steps in the fast branch, after two halvings */          /* below this active size the dense stage is faster */

int arpklt_polyphase_order(const double *phi, int p, int M)
{
    int k, g = 0, m;
    for (k = 0; k < p; k++)
        if (phi[k] != 0.0) {
            int a = k + 1, b = g;
            while (b) { int t = a % b; a = b; b = t; }   /* gcd of the support, one element at a time */
            g = a;
        }
    if (g < 2) return 1;
    for (m = g; m >= 2; m--)
        if (g % m == 0 && M % m == 0) return m;
    return 1;
}

void arpklt_opts_default(arpklt_opts_t *o)
{
    o->core_mode = ARPKLT_CORE_AUTO;
    o->stage_form = ARPKLT_STAGE_AUTO;
    o->polyphase = ARPKLT_POLY_AUTO;
    /* Interpolation order and leaf size. Measured at M = 8192 over K in {12, 16, 24, 32} and nleaf in
     * {16, 32, 64, 128}: K = 16 reaches the same accuracy as K = 32, eigenvalues 4e-16 to 1e-14 and
     * coefficients 6e-14 to 4e-13, while K = 12 loses three digits on the coefficients; and the smaller leaf
     * is faster because the near field is the larger of the two linear terms. The pair below is 2.3 times
     * faster on one application and 2.0 times faster on the design stage than K = 32 with nleaf = 128, at
     * equal accuracy. */
    o->fmm_K = 16;
    o->fmm_nleaf = 32;
}

void arpklt_stage_free(arpklt_stage_t *S)
{
    if (!S) return;
    if (S->have_fmm) fmm_free(&S->fmm);
    free(S->order); free(S->perm); free(S->iperm); free(S->iact); free(S->inact);
    free(S->ri); free(S->rj); free(S->ru);
    free(S->d); free(S->l); free(S->dl); free(S->bi); free(S->lo); free(S->lbv); free(S->nrm); free(S->z); free(S->gaps); free(S->V); free(S->lam);
    memset(S, 0, sizeof(*S));
}

/* One root of the secular equation, in the gap above d_k, from the bracket [a, b] for its shift. Returns the
 * shift and writes the distance below the next grid point, each measured without cancellation. O(m). */
static double root_refine(int m, const double *d, const double *w, double rho, int k, double a, double b, double *etk)
{
    int it, j;
    double mid, F, Fp, g, den, cand;
            for (it = 0; it < 36; it++) {
                mid = 0.5 * (a + b);
                F = 1.0;
                for (j = 0; j < m; j++) F += rho * w[j] / ((d[j] - d[k]) - mid);
                if (F < 0.0) a = mid; else b = mid;
            }
            /* Each root is refined to relative convergence in the variable measured from the nearer of
             * its two grid points: the shift del = lambda - d_k when it lies in the left half of its gap,
             * and et = d_{k+1} - lambda when it lies in the right half. A root measured from the left
             * point alone cannot be represented within rounding of the right one, which would limit
             * the affected eigenvector to about 1e-9. A Newton step that leaves its bracket
             * falls back on halving, or on a geometric step while the bracket still starts at zero. */
            {
                double gapk = (k + 1 < m) ? d[k + 1] - d[k] : 0.0, prev, x, et = HUGE_VAL;
                int right = (k + 1 < m) && (a >= 0.5 * gapk);
                if (!right) {
                    x = 0.5 * (a + b);
                    for (it = 0; it < 200; it++) {
                        F = 1.0; Fp = 0.0;
                        for (j = 0; j < m; j++) { den = (d[j] - d[k]) - x; g = w[j] / den; F += rho * g; Fp += rho * g / den; }
                        if (F < 0.0) a = x; else b = x;
                        cand = (Fp != 0.0) ? x - F / Fp : 0.5 * (a + b);
                        prev = x;
                        x = (!(cand > a && cand < b) || cand != cand) ? ((a > 0.0) ? 0.5 * (a + b) : b * (1.0 / 256.0)) : cand;
                        if (it >= 2 && (fabs(x - prev) <= 8.881784197001252e-16 * fabs(x) || b - a <= 8.881784197001252e-16 * b)) break;
                    }
                    mid = x;
                    if (k + 1 < m) et = gapk - x;
                } else {
                    double ea = gapk - b, eb = gapk - a;        /* bracket for et, the root's distance below d_{k+1} */
                    if (ea < 0.0) ea = 0.0;
                    x = 0.5 * (ea + eb);
                    for (it = 0; it < 200; it++) {
                        F = 1.0; Fp = 0.0;
                        for (j = 0; j < m; j++) { den = (d[j] - d[k + 1]) + x; g = w[j] / den; F += rho * g; Fp -= rho * g / den; }
                        if (F > 0.0) ea = x; else eb = x;
                        cand = (Fp != 0.0) ? x - F / Fp : 0.5 * (ea + eb);
                        prev = x;
                        x = (!(cand > ea && cand < eb) || cand != cand) ? ((ea > 0.0) ? 0.5 * (ea + eb) : eb * (1.0 / 256.0)) : cand;
                        if (it >= 2 && (fabs(x - prev) <= 8.881784197001252e-16 * fabs(x) || eb - ea <= 8.881784197001252e-16 * eb)) break;
                    }
                    et = x;
                    mid = gapk - x;
                }
                if (etk) *etk = et;
            }
    return mid;
}

/* Eigenvalues and Loewner weight magnitudes of diag(d) + rho z z^T for ascending distinct d and rho > 0.
 * Same bisection and safeguarded Newton as the dense path; with use_fmm each sweep is one fast multipole pass
 * over all m iterates instead of an m by m traversal, and the weights come from the log1p expansion. */
static int secular_mag(int m, const double *d, const double *w, double rho, const double *gaps,
                       int use_fmm, int K, int nleaf, double *lam, double *mag, double *dlt, int *bix, double *off)
{
    double *lo = (double *)malloc((size_t)m * sizeof(double));
    double *hi = (double *)malloc((size_t)m * sizeof(double));
    double *del = (double *)malloc((size_t)m * sizeof(double));
    double nz = 0.0;
    int k, j, it, rc = 0;
    if (!lo || !hi || !del) { free(lo); free(hi); free(del); return -2; }
    for (k = 0; k < m; k++) nz += w[k];
    nz *= rho;
    for (k = 0; k < m; k++) { lo[k] = 0.0; hi[k] = (k + 1 < m) ? d[k + 1] - d[k] : nz; }
    if (!use_fmm) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (k = 0; k < m; k++) {
            double et1;
            del[k] = root_refine(m, d, w, rho, k, lo[k], hi[k], &et1);
            /* held from the nearer grid point: its own, or the one above when the root is in the upper half */
            if (k + 1 < m && et1 < del[k]) { bix[k] = k + 1; off[k] = -et1; } else { bix[k] = k; off[k] = del[k]; }
        }
        for (k = 0; k < m; k++) lam[k] = d[k] + del[k];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(j)
#endif
        for (k = 0; k < m; k++) {
            double prod = fabs(del[k] / rho);
            for (j = 0; j < m; j++) {
                if (j == k) continue;
                /* |1 + del_j / (d_j - d_k)| = |lambda_j - d_k| / |d_j - d_k|, the numerator from the grid
                 * point root j is held from, which is free of cancellation for every k */
                prod *= fabs(((d[k] - d[bix[j]]) - off[j]) / (d[j] - d[k]));
            }
            mag[k] = sqrt(fabs(prod));
        }
    } else {
        /* The fast branch. Each sweep costs one fast multipole pass over all m iterates, so the sweep COUNT is
         * what sets the design cost, not the root count. The dense branch above uses a fixed 36 bisections and
         * 10 Newton steps because there a sweep is cheap per root; here the same schedule made the 46 sweeps
         * 81 percent of the design stage, measured. The schedule is therefore adaptive: bisect only until
         * every bracket is narrow enough to start Newton safely, then take safeguarded Newton steps until the
         * correction stops moving. On the windows measured this converges in 14 to 18 sweeps rather than 46,
         * at the same accuracy, which the validation checks against the dense branch. */
        fmm_plan_t P;
        double *psi = (double *)malloc((size_t)m * sizeof(double));
        double *phi = (double *)malloc((size_t)m * sizeof(double));
        double *dps = (double *)malloc((size_t)m * sizeof(double));
        double *dph = (double *)malloc((size_t)m * sizeof(double));
        double *lg = (double *)malloc((size_t)m * sizeof(double));
        double *prev = (double *)malloc((size_t)m * sizeof(double));
        double *best = (double *)malloc((size_t)m * sizeof(double));
        double *bres = (double *)malloc((size_t)m * sizeof(double));
        double *un = (double *)malloc((size_t)m * sizeof(double));
        double *tbv = (double *)malloc((size_t)m * sizeof(double));
        double *tov = (double *)malloc((size_t)m * sizeof(double));
        int *up = (int *)calloc((size_t)m, sizeof(int));
        if (!psi || !phi || !dps || !dph || !lg || !prev || !best || !bres || !un || !tbv || !tov || !up) rc = -2;
        /* The largest root is bracketed only by rho times the sum of the weights, which can be orders of
         * magnitude wider than its own shift, so a fixed number of halvings does not place it well. One root
         * costs O(m) to solve directly, which is negligible, so it is solved that way and then held fixed
         * while the fast schedule handles the rest. Leaving it in the fast schedule cost eight digits. */
        {
            int kk = m - 1;
            double a = lo[kk], b = hi[kk], mid = 0.0, F, Fp, g, den, cand;
            for (it = 0; it < 60; it++) {
                mid = 0.5 * (a + b);
                F = 1.0;
                for (j = 0; j < m; j++) F += rho * w[j] / ((d[j] - d[kk]) - mid);
                if (F < 0.0) a = mid; else b = mid;
            }
            mid = 0.5 * (a + b);
            for (it = 0; it < 12; it++) {
                F = 1.0; Fp = 0.0;
                for (j = 0; j < m; j++) {
                    den = (d[j] - d[kk]) - mid;
                    g = w[j] / den;
                    F += rho * g;
                    Fp += rho * g / den;
                }
                if (F < 0.0) a = mid; else b = mid;
                cand = (Fp != 0.0) ? mid - F / Fp : 0.5 * (a + b);
                mid = (!(cand > a && cand < b) || cand != cand) ? 0.5 * (a + b) : cand;
            }
            lo[kk] = hi[kk] = mid;
        }
        for (k = 0; k < m && rc == 0; k++) { del[k] = 0.5 * (lo[k] + hi[k]); lam[k] = d[k] + del[k]; }
        if (rc == 0 && fmm_init(&P, d, lam, NULL, NULL, gaps, m, K, nleaf) != 0) rc = -2;
        if (rc == 0) {
            /* The middle way, with the two poles that bound each interval kept in closed form. For root k
             * the function is
             *   f(tau) = h(tau) - rho w_k / tau + rho w_{k+1} / (g - tau),   g = d_{k+1} - d_k,
             * where h = 1 + rho (psi + phi) collects every other term and has no pole in the interval, so it
             * varies slowly across it. Freezing h at the current iterate and solving the rest exactly gives
             *   h tau^2 - (h g + rho w_k + rho w_{k+1}) tau + rho w_k g = 0,
             * and the root of that in the current bracket is the next iterate. Plain safeguarded Newton
             * degenerates to bisection here, measured at 46 sweeps for machine precision, because the root
             * often sits very close to one of the two bounding poles and the Newton step overshoots past it.
             * Carrying those two poles exactly is what fixes that, and it is why the sums arrive from
             * fmm_secular_split with those terms omitted: taking the totals and subtracting the poles back
             * would cancel away the digits the step is built from.
             *
             * Two guards matter as much as the step. A root is frozen once its scaled residual reaches the
             * evaluation floor, because the bracket's far end can be several iterates stale and a midpoint
             * fallback would then throw a converged iterate away, which is what the oscillating residual in
             * the first version of this loop was. And the best iterate seen is kept per root, so the result
             * is never worse than the best point visited whatever the last step did. */
            for (it = 0; it < 2; it++) {
                for (k = 0; k < m - 1; k++) del[k] = 0.5 * (lo[k] + hi[k]);
                fmm_secular(&P, w, rho, d, del, psi, phi, dps, dph);
                for (k = 0; k < m - 1; k++) {
                    double F = 1.0 + rho * (psi[k] + phi[k]);
                    if (F < 0.0) lo[k] = del[k]; else hi[k] = del[k];
                }
            }
            /* From here each root is held in the variable measured from the nearer of its two grid points:
             * u = tau = lambda - d_k in the lower half of its gap, u = d_{k+1} - lambda in the upper half.
             * The two halvings above have placed every bracket in one quarter of its gap, so the half is
             * known. Holding the small quantity as the unknown is what keeps a root within rounding of its
             * upper grid point accurate; measured from below, its distance to that point is a difference of
             * two numbers that agree in nearly all their digits. */
            for (k = 0; k < m - 1; k++) {
                double g = gaps ? gaps[k] : d[k + 1] - d[k];
                up[k] = (lo[k] >= 0.5 * g);
                if (up[k]) { double a2 = g - hi[k], b2 = g - lo[k]; lo[k] = (a2 > 0.0) ? a2 : 0.0; hi[k] = b2; }
                un[k] = 0.5 * (lo[k] + hi[k]);
                del[k] = up[k] ? g - un[k] : un[k];
            }
            up[m - 1] = 0; un[m - 1] = del[m - 1];
            for (k = 0; k < m; k++) { tbv[k] = (up[k]) ? d[k + 1] : d[k]; tov[k] = up[k] ? -un[k] : un[k]; }
            for (k = 0; k < m; k++) { best[k] = un[k]; bres[k] = 1.0 / 0.0; }
            for (it = 0; it < arpklt_nmiddle; it++) {
                double resid = 0.0;
                int live = 0;
                fmm_secular_split(&P, w, rho, tbv, tov, psi, phi, dps, dph);
                for (k = 0; k < m - 1; k++) {
                    double g, tau, rt, pk, pk1, h, F, sc, r, bq, cq, cand, disc, sq, qq, t1, t2, Acf, Ccf, Ecf;
                    if (bres[k] <= ARPKLT_SEC_TOL) continue;         /* frozen at the evaluation floor */
                    live++;
                    g = gaps ? gaps[k] : d[k + 1] - d[k];
                    if (up[k]) { rt = un[k]; tau = g - rt; } else { tau = un[k]; rt = g - tau; }
                    pk = rho * w[k] / tau; pk1 = rho * w[k + 1] / rt;
                    h = 1.0 + rho * (psi[k] + phi[k]);
                    F = h - pk + pk1;
                    /* Each one-sided sum gets its own pole as well, at the end of the interval it faces,
                     * fitted to the sum and its derivative. Written on the totals these coefficients are all
                     * cancellation, which is what the first version of this step foundered on; written on the
                     * split sums with the bounding poles carried exactly they come out clean, because the
                     * pole's own contribution to the fit is exactly the weight that was held back:
                     *   A = rho psi' tau^2 + rho w_k,        B = rho (psi + psi' tau),
                     *   C = rho phi' (g - tau)^2 + rho w_{k+1},  D = rho (phi - phi' (g - tau)),
                     * and E = 1 + B + D. Freezing the remainder instead (E = h, A = rho w_k, C = rho w_{k+1})
                     * converges linearly at about a factor five a sweep, measured; carrying the derivatives
                     * is what makes it better than linear. */
                    Acf = rho * (dps[k] * tau * tau + w[k]);
                    Ccf = rho * (dph[k] * rt * rt + w[k + 1]);
                    Ecf = 1.0 + rho * (psi[k] + dps[k] * tau) + rho * (phi[k] - dph[k] * rt);
                    sc = 1.0 + rho * (fabs(psi[k]) + fabs(phi[k])) + pk + pk1;
                    r = fabs(F) / sc;
                    if (r < bres[k]) { bres[k] = r; best[k] = un[k]; }
                    if (r > resid) resid = r;
                    if (r <= ARPKLT_SEC_TOL) continue;
                    if (up[k]) {
                        /* in u = g - tau the model E - A / (g - u) + C / u = 0 is
                         * E u^2 - (E g - A - C) u - C g = 0, and f decreases in u */
                        if (F < 0.0) hi[k] = un[k]; else lo[k] = un[k];
                        cand = (lo[k] > 0.0) ? 0.5 * (lo[k] + hi[k]) : hi[k] * (1.0 / 256.0);
                        bq = Ecf * g - Acf - Ccf;
                        if (fabs(Ecf) > 1e-300) {
                            disc = bq * bq + 4.0 * Ecf * Ccf * g;
                            if (disc >= 0.0) {
                                sq = sqrt(disc);
                                qq = (bq >= 0.0) ? (bq + sq) : (bq - sq);
                                if (qq != 0.0) {
                                    t2 = qq / (2.0 * Ecf);
                                    t1 = -2.0 * Ccf * g / qq;
                                    if (t1 > lo[k] && t1 < hi[k])      cand = t1;
                                    else if (t2 > lo[k] && t2 < hi[k]) cand = t2;
                                }
                            }
                        } else if (fabs(bq) > 1e-300) {
                            t1 = -Ccf * g / bq;
                            if (t1 > lo[k] && t1 < hi[k]) cand = t1;
                        }
                        un[k] = (cand != cand) ? 0.5 * (lo[k] + hi[k]) : cand;
                        del[k] = g - un[k]; tov[k] = -un[k];
                        continue;
                    }
                    if (F < 0.0) lo[k] = tau; else hi[k] = tau;
                    cand = (lo[k] > 0.0) ? 0.5 * (lo[k] + hi[k]) : hi[k] * (1.0 / 256.0);
                    bq = Ecf * g + Acf + Ccf;
                    cq = Acf * g;
                    if (fabs(Ecf) > 1e-300) {
                        disc = bq * bq - 4.0 * Ecf * cq;
                        if (disc >= 0.0) {
                            /* The stable pair. A root glued to the left pole makes 4 h cq negligible beside
                             * bq squared, so (bq - sqrt(disc)) / 2h is all cancellation and returns noise,
                             * which lands outside the bracket and is rejected, leaving bisection to do the
                             * work. That was the whole of the residual halving in the first version of this
                             * loop. The larger root is taken from the non-cancelling sum and the smaller from
                             * the product of the roots, cq / h. */
                            sq = sqrt(disc);
                            qq = (bq >= 0.0) ? (bq + sq) : (bq - sq);
                            if (qq != 0.0) {
                                t2 = qq / (2.0 * Ecf);
                                t1 = 2.0 * cq / qq;
                                if (t1 > lo[k] && t1 < hi[k])      cand = t1;
                                else if (t2 > lo[k] && t2 < hi[k]) cand = t2;
                            }
                        }
                    } else if (fabs(bq) > 1e-300) {
                        t1 = cq / bq;
                        if (t1 > lo[k] && t1 < hi[k]) cand = t1;
                    }
                    un[k] = (cand != cand) ? 0.5 * (lo[k] + hi[k]) : cand;
                    del[k] = un[k]; tov[k] = un[k];
                }
                arpklt_newton_used = it + 1;
                if (live == 0 || resid <= ARPKLT_SEC_TOL) break;
            }
            for (k = 0; k < m - 1; k++) {
                double g = gaps ? gaps[k] : d[k + 1] - d[k], dk, ek;
                if (!(bres[k] <= ARPKLT_STRAGGLER)) {
                    /* A root the sweeps did not bring to the evaluation floor is finished on its own, at
                     * O(m). The sweeps converge better than linearly for nearly every root and fall back on
                     * halving for a few, and those few would otherwise set the accuracy of the stage. */
                    dk = root_refine(m, d, w, rho, k, 0.0, g, &ek);
                    arpklt_stragglers++;
                } else if (up[k]) { ek = best[k]; dk = g - ek; }
                else { dk = best[k]; ek = g - dk; }
                del[k] = dk;
                if (ek < dk) { bix[k] = k + 1; off[k] = -ek; } else { bix[k] = k; off[k] = dk; }
            }
            bix[m - 1] = m - 1; off[m - 1] = del[m - 1];
            for (k = 0; k < m; k++) tbv[k] = d[bix[k]];
            P.lb = tbv; P.lo = off;
            if (getenv("ARPKLT_TRACE")) fprintf(stderr, "      m=%6d middle sweeps=%d\n", m, arpklt_newton_used);
            for (k = 0; k < m; k++) lam[k] = d[k] + del[k];
            fmm_loewner(&P, del, lg);
            for (k = 0; k < m; k++) mag[k] = sqrt(fabs(del[k] / rho) * exp(lg[k]));
            fmm_free(&P);
        }
        free(psi); free(phi); free(dps); free(dph); free(lg); free(prev); free(best); free(bres); free(un); free(tbv); free(tov); free(up);
    }
    /* The shifts themselves, lam - d as the solver holds them. A caller that forms lam[k] - d[k] again
     * loses the significance the shifted variable exists to keep, in proportion to how close a root sits
     * to its node, which is what a clustered grid produces. */
    if (dlt && rc == 0) memcpy(dlt, del, (size_t)m * sizeof(double));
    free(lo); free(hi); free(del);
    return rc;
}

/* Build a stage for diag(d) + rho z z^T, any sign of rho, with deflation. */
int arpklt_stage_build(int n, const double *d_in, const double *z_in, double rho,
                       int form, int K, int nleaf, arpklt_stage_t *S)
{
    kv_t *ord = (kv_t *)malloc((size_t)n * sizeof(kv_t));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *z = (double *)malloc((size_t)n * sizeof(double));
    double *lamf = (double *)malloc((size_t)n * sizeof(double));
    int *act = (int *)calloc((size_t)n, sizeof(int));
    int i, j, k, nact = 0, nrot = 0, rc = 0, use_fmm;
    double zmax = 0.0;
    memset(S, 0, sizeof(*S));
    if (!ord || !d || !z || !lamf || !act) { rc = -2; goto done; }
    S->n = n;
    S->order = (int *)malloc((size_t)n * sizeof(int));
    S->perm = (int *)malloc((size_t)n * sizeof(int));
    S->iperm = (int *)malloc((size_t)n * sizeof(int));
    S->lam = (double *)malloc((size_t)n * sizeof(double));
    S->ri = (int *)malloc((size_t)n * sizeof(int));
    S->rj = (int *)malloc((size_t)n * sizeof(int));
    S->ru = (double *)malloc((size_t)2 * n * sizeof(double));
    if (!S->order || !S->perm || !S->iperm || !S->lam || !S->ri || !S->rj || !S->ru) { rc = -2; goto done; }
    for (i = 0; i < n; i++) { ord[i].v = d_in[i]; ord[i].i = i; }
    qsort(ord, (size_t)n, sizeof(kv_t), kv_cmp);
    for (i = 0; i < n; i++) { S->order[i] = ord[i].i; d[i] = d_in[ord[i].i]; z[i] = z_in[ord[i].i]; }
    for (i = 0; i < n; i++) if (fabs(z[i]) > zmax) zmax = fabs(z[i]);
    if (zmax <= 0.0) zmax = 1.0;
    i = 0;
    while (i < n - 1) {                                  /* rotate each tied group onto one component */
        j = i + 1;
        while (j < n && d[j] - d[i] <= TOL * fmax(fmax(fabs(d[i]), fabs(d[j])), 1e-300)) {
            double r = hypot(z[i], z[j]);
            if (r > 0.0) {
                S->ri[nrot] = i; S->rj[nrot] = j;
                S->ru[2 * nrot] = z[i] / r;
                S->ru[2 * nrot + 1] = z[j] / r;
                nrot++;
                z[i] = r; z[j] = 0.0;
            }
            j++;
        }
        i = (j > i + 1) ? j : i + 1;
    }
    S->nrot = nrot;
    for (i = 0; i < n; i++) { act[i] = fabs(z[i]) > TOL * zmax; if (act[i]) nact++; }
    S->nact = nact;
    S->iact = (int *)malloc((size_t)(nact > 0 ? nact : 1) * sizeof(int));
    S->inact = (int *)malloc((size_t)(n - nact > 0 ? n - nact : 1) * sizeof(int));
    if (!S->iact || !S->inact) { rc = -2; goto done; }
    { int ia = 0, ib = 0;
      for (i = 0; i < n; i++) { if (act[i]) S->iact[ia++] = i; else S->inact[ib++] = i; } }
    for (i = 0; i < n; i++) lamf[i] = d[i];
    use_fmm = (form == ARPKLT_STAGE_FMM) && nact >= ARPKLT_FMM_MIN && nact > 2 * nleaf;
    S->form = use_fmm ? ARPKLT_STAGE_FMM : (form == ARPKLT_STAGE_GENERATOR ? ARPKLT_STAGE_GENERATOR : ARPKLT_STAGE_DENSE);
    if (nact > 0) {
        double *da = (double *)malloc((size_t)nact * sizeof(double));
        double *wa = (double *)malloc((size_t)nact * sizeof(double));
        double *la = (double *)malloc((size_t)nact * sizeof(double));
        double *dla = (double *)malloc((size_t)nact * sizeof(double));
        double *nbv = (double *)malloc((size_t)nact * sizeof(double));   /* the solver's offsets, in its own orientation */
        int *bxv = (int *)malloc((size_t)nact * sizeof(int));           /* and the grid index each is measured from */
        double *ma = (double *)malloc((size_t)nact * sizeof(double));
        double *gp = (double *)malloc((size_t)(nact > 1 ? nact - 1 : 1) * sizeof(double));
        S->d = (double *)malloc((size_t)nact * sizeof(double));
        S->l = (double *)malloc((size_t)nact * sizeof(double));
        S->dl = (double *)malloc((size_t)nact * sizeof(double));
        S->bi = (int *)malloc((size_t)nact * sizeof(int));
        S->lo = (double *)malloc((size_t)nact * sizeof(double));
        S->lbv = (double *)malloc((size_t)nact * sizeof(double));
        S->nrm = (double *)malloc((size_t)nact * sizeof(double));
        S->z = (double *)malloc((size_t)nact * sizeof(double));
        S->gaps = (double *)malloc((size_t)(nact > 1 ? nact - 1 : 1) * sizeof(double));
        if (!da || !wa || !la || !dla || !nbv || !bxv || !ma || !gp || !S->d || !S->l || !S->dl || !S->bi || !S->lo || !S->lbv || !S->nrm || !S->z || !S->gaps) {
            free(da); free(wa); free(la); free(dla); free(nbv); free(bxv); free(ma); free(gp); rc = -2; goto done;
        }
        for (k = 0; k < nact; k++) { da[k] = d[S->iact[k]]; wa[k] = z[S->iact[k]] * z[S->iact[k]]; }
        for (k = 0; k + 1 < nact; k++) gp[k] = da[k + 1] - da[k];
        if (rho > 0.0) {
            rc = secular_mag(nact, da, wa, rho, gp, use_fmm, K, nleaf, la, ma, dla, bxv, nbv);
            if (rc == 0) for (k = 0; k < nact; k++) { S->bi[k] = bxv[k]; S->lo[k] = nbv[k]; }
        } else {
            double *db = (double *)malloc((size_t)nact * sizeof(double));
            double *wb = (double *)malloc((size_t)nact * sizeof(double));
            double *lb = (double *)malloc((size_t)nact * sizeof(double));
            double *mb = (double *)malloc((size_t)nact * sizeof(double));
            double *eb = (double *)malloc((size_t)nact * sizeof(double));
            double *gb = (double *)malloc((size_t)(nact > 1 ? nact - 1 : 1) * sizeof(double));
            if (!db || !wb || !lb || !mb || !eb || !gb) rc = -2;
            if (rc == 0) {
                for (k = 0; k < nact; k++) { db[k] = -da[nact - 1 - k]; wb[k] = wa[nact - 1 - k]; }
                for (k = 0; k + 1 < nact; k++) gb[k] = db[k + 1] - db[k];
                rc = secular_mag(nact, db, wb, -rho, gb, use_fmm, K, nleaf, lb, mb, eb, bxv, nbv);
                /* the reflected problem measures each root's other neighbour from above, so it reflects with a sign */
                /* the reflected problem holds root k from a reflected grid point, so index and offset reflect */
                if (rc == 0) for (k = 0; k < nact; k++) { S->bi[nact - 1 - k] = nact - 1 - bxv[k]; S->lo[nact - 1 - k] = -nbv[k]; }
                for (k = 0; k < nact; k++) { la[k] = -lb[nact - 1 - k]; ma[k] = mb[nact - 1 - k]; dla[k] = -eb[nact - 1 - k]; }
            }
            free(db); free(wb); free(lb); free(mb); free(eb); free(gb);
        }
        if (rc == 0) {
            for (k = 0; k < nact; k++) {
                /* A root the solver returns exactly equal to its own d leaves a zero denominator in the
                 * column norms and in the apply, where it reads first as an infinity and then as a NaN.
                 * The shift is below the rounding of d there, so the eigenvector is the unit vector e_k,
                 * and moving the root to the next representable value on the side the interlacing puts it
                 * is that unit vector to full precision. */
                if (la[k] == da[k]) la[k] = nextafter(da[k], rho > 0.0 ? HUGE_VAL : -HUGE_VAL);
                /* The shift is kept as the solver found it. Where it is exactly zero the guarded root
                 * supplies the smallest representable one, of the sign the interlacing fixes. */
                if (dla[k] == 0.0) dla[k] = la[k] - da[k];
                S->dl[k] = dla[k];
                /* an offset of exactly zero would put a zero in a denominator: the smallest number of the sign
                 * the interlacing fixes stands for it */
                if (S->lo[k] == 0.0) S->lo[k] = ((rho > 0.0) == (S->bi[k] == k)) ? 4.9406564584124654e-324 : -4.9406564584124654e-324;
                S->lbv[k] = da[S->bi[k]];
                S->d[k] = da[k];
                S->l[k] = la[k];
                S->z[k] = (z[S->iact[k]] >= 0.0 ? 1.0 : -1.0) * ma[k];
                lamf[S->iact[k]] = la[k];
            }
            for (k = 0; k + 1 < nact; k++) S->gaps[k] = gp[k];
            if (use_fmm) {
                double *zsq = (double *)malloc((size_t)nact * sizeof(double));
                if (!zsq) rc = -2;
                if (rc == 0 && fmm_init(&S->fmm, S->d, S->l, S->lbv, S->lo, S->gaps, nact, K, nleaf) != 0) rc = -2;
                if (rc == 0) {
                    S->have_fmm = 1;
                    for (k = 0; k < nact; k++) zsq[k] = S->z[k] * S->z[k];
                    fmm_colnorms(&S->fmm, zsq, S->nrm);
                    for (k = 0; k < nact; k++) S->nrm[k] = sqrt(S->nrm[k]);
                }
                free(zsq);
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(k)
#endif
                for (j = 0; j < nact; j++) {
                    double s = 0.0;
                    for (k = 0; k < nact; k++) {
                        double v = S->z[k] / ((S->d[k] - S->lbv[j]) - S->lo[j]);
                        s += v * v;
                    }
                    S->nrm[j] = sqrt(s);
                }
                if (S->form == ARPKLT_STAGE_GENERATOR) {
                    /* the generators are kept as they are */
                } else if (!(S->V = (double *)malloc((size_t)nact * nact * sizeof(double)))) rc = -2;
                else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(j)
#endif
                    for (k = 0; k < nact; k++)
                        for (j = 0; j < nact; j++)
                            S->V[(size_t)k * nact + j] = S->z[k] / (((S->d[k] - S->lbv[j]) - S->lo[j]) * S->nrm[j]);
                }
            }
        }
        free(da); free(wa); free(la); free(dla); free(nbv); free(bxv); free(ma); free(gp);
    }
    if (rc != 0) goto done;
    for (i = 0; i < n; i++) { ord[i].v = lamf[i]; ord[i].i = i; }
    qsort(ord, (size_t)n, sizeof(kv_t), kv_cmp);
    for (i = 0; i < n; i++) { S->perm[i] = ord[i].i; S->lam[i] = lamf[ord[i].i]; }
    for (i = 0; i < n; i++) S->iperm[S->perm[i]] = i;
done:
    free(ord); free(d); free(z); free(lamf); free(act);
    if (rc != 0) arpklt_stage_free(S);
    return rc;
}

/* y = V^T x, with tmp of length n */
void arpklt_stage_adjoint(const arpklt_stage_t *Sc, const double *x, double *y, double *tmp)
{
    arpklt_stage_t *S = (arpklt_stage_t *)Sc;
    int i, j, k, n = S->n, nact = S->nact;
    for (i = 0; i < n; i++) tmp[i] = x[S->order[i]];
    for (k = 0; k < S->nrot; k++) {
        int a = S->ri[k], b = S->rj[k];
        double c = S->ru[2 * k], s = S->ru[2 * k + 1], u = tmp[a], v = tmp[b];
        tmp[a] = c * u + s * v;
        tmp[b] = -s * u + c * v;
    }
    for (i = 0; i < n - nact; i++) y[S->inact[i]] = tmp[S->inact[i]];
    if (nact > 0) {
        if (S->have_fmm) {
            double *xa = (double *)malloc((size_t)2 * nact * sizeof(double));
            double *ya = xa + nact;
            for (k = 0; k < nact; k++) xa[k] = S->z[k] * tmp[S->iact[k]];
            fmm_apply_t(&S->fmm, xa, ya);
            for (j = 0; j < nact; j++) y[S->iact[j]] = ya[j] / S->nrm[j];
            free(xa);
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(k) if (nact > 256)
#endif
            for (j = 0; j < nact; j++) {
                double s = 0.0;
                if (S->V) for (k = 0; k < nact; k++) s += S->V[(size_t)k * nact + j] * tmp[S->iact[k]];
                else {
                    for (k = 0; k < nact; k++)
                        s += S->z[k] * tmp[S->iact[k]] / ((S->d[k] - S->lbv[j]) - S->lo[j]);
                    s /= S->nrm[j];
                }
                y[S->iact[j]] = s;
            }
        }
    }
    for (i = 0; i < n; i++) tmp[i] = y[S->perm[i]];
    for (i = 0; i < n; i++) y[i] = tmp[i];
}

/* y = V c */
void arpklt_stage_apply(const arpklt_stage_t *Sc, const double *c, double *y, double *tmp)
{
    arpklt_stage_t *S = (arpklt_stage_t *)Sc;
    int i, j, k, n = S->n, nact = S->nact;
    for (i = 0; i < n; i++) tmp[i] = c[S->iperm[i]];
    for (i = 0; i < n - nact; i++) y[S->inact[i]] = tmp[S->inact[i]];
    if (nact > 0) {
        if (S->have_fmm) {
            double *ya = (double *)malloc((size_t)2 * nact * sizeof(double));
            double *xa = ya + nact;
            for (j = 0; j < nact; j++) ya[j] = tmp[S->iact[j]] / S->nrm[j];
            fmm_apply(&S->fmm, ya, xa);
            for (k = 0; k < nact; k++) y[S->iact[k]] = S->z[k] * xa[k];
            free(ya);
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(j) if (nact > 256)
#endif
            for (k = 0; k < nact; k++) {
                double s = 0.0;
                if (S->V) for (j = 0; j < nact; j++) s += S->V[(size_t)k * nact + j] * tmp[S->iact[j]];
                else {
                    for (j = 0; j < nact; j++)
                        s += tmp[S->iact[j]] / (((S->d[k] - S->lbv[j]) - S->lo[j]) * S->nrm[j]);
                    s *= S->z[k];
                }
                y[S->iact[k]] = s;
            }
        }
    }
    for (i = 0; i < n; i++) tmp[i] = y[i];
    for (k = S->nrot - 1; k >= 0; k--) {
        int a = S->ri[k], b = S->rj[k];
        double cc = S->ru[2 * k], s = S->ru[2 * k + 1], u = tmp[a], v = tmp[b];
        tmp[a] = cc * u - s * v;
        tmp[b] = s * u + cc * v;
    }
    for (i = 0; i < n; i++) y[S->order[i]] = tmp[i];
}

/* The length above which the fast cores are faster than the explicit matrices. Below it the matrix product is
 * one tight loop over contiguous memory and wins on the constant. */

int arpklt_init(arpklt_t *T, const double *phi, int p, int M, double sigma2)
{
    arpklt_opts_t o;
    arpklt_opts_default(&o);
    return arpklt_init_with(T, phi, p, M, sigma2, &o);
}

int arpklt_init_opt(arpklt_t *T, const double *phi, int p, int M, double sigma2, int core_mode)
{
    arpklt_opts_t o;
    arpklt_opts_default(&o);
    o.core_mode = core_mode;
    return arpklt_init_with(T, phi, p, M, sigma2, &o);
}

int arpklt_init_with(arpklt_t *T, const double *phi, int p, int M, double sigma2, const arpklt_opts_t *o)
{
    int odd = M & 1, L = odd ? (M - 1) / 2 : M / 2, b, i, j, k, ns, core_mode, sform;
    int dmax, dim[2], off;
    double D1[MAXP * MAXP], s[MAXP], Gv[MAXP * MAXP];
    double *grid = NULL, *lam = NULL, *z = NULL, *zt = NULL, *scratch = NULL;
    if (!T || !o || p < 1 || p > MAXP || p >= L) return -1;
    if (o->polyphase != ARPKLT_POLY_AUTO && o->polyphase != ARPKLT_POLY_OFF) return -1;
    /* Part (e). When a(z) = b(z^m) with m >= 2 dividing M, the polyphase permutation precedes the fold and
     * the transform becomes m independent copies of the transform of length M/m and order p/m. By Theorem
     * 1(c) the phases are uncorrelated and identical at second order, so the permuted covariance is
     * I_m kron R_b and no mixing of the phases is needed: every eigenvalue carries multiplicity m, so the
     * identity is as valid a KLT as any other orthonormal mixing. Measured at M = 4096, the design is 3.1
     * to 33.5 times faster and one application 3.5 to 18.6 times, against the same transform with the route
     * switched off, with the eigenvalues agreeing to 2e-14. */
    if (o->polyphase == ARPKLT_POLY_AUTO) {
        int mp = arpklt_polyphase_order(phi, p, M);
        if (mp >= 2) {
            double bphi[MAXP];
            int nb2 = p / mp, i2, j2;
            for (i2 = 0; i2 < nb2; i2++) bphi[i2] = phi[(i2 + 1) * mp - 1];
            memset(T, 0, sizeof(*T));
            T->opts = *o;
            T->M = M; T->L = M / 2; T->p = p; T->sigma2 = sigma2;
            T->odd = M & 1;
            T->m_poly = mp;
            T->sub = (struct arpklt_s *)malloc(sizeof(arpklt_t));
            if (!T->sub) return -2;
            if (arpklt_init_with((arpklt_t *)T->sub, bphi, nb2, M / mp, sigma2, o) != 0) {
                free(T->sub); T->sub = NULL; return -2;
            }
            T->core_mode = ((arpklt_t *)T->sub)->core_mode;
            T->stage_form = ((arpklt_t *)T->sub)->stage_form;
            T->fast = ((arpklt_t *)T->sub)->fast;
            T->dim[0] = M / mp; T->dim[1] = 0;
            T->lam  = (double *)malloc((size_t)M * sizeof(double));
            T->mu   = (double *)malloc((size_t)M * sizeof(double));
            T->grid = (double *)malloc((size_t)M * sizeof(double));
            T->work = (double *)malloc((size_t)(M / mp) * sizeof(double));
            if (!T->lam || !T->mu || !T->grid || !T->work) { arpklt_free(T); return -2; }
            for (j2 = 0; j2 < mp; j2++)
                for (i2 = 0; i2 < M / mp; i2++) {
                    size_t o2 = (size_t)j2 * (M / mp) + i2;
                    T->lam[o2]  = ((arpklt_t *)T->sub)->lam[i2];
                    T->mu[o2]   = ((arpklt_t *)T->sub)->mu[i2];
                    T->grid[o2] = ((arpklt_t *)T->sub)->grid[i2];
                }
            return 0;
        }
    }
    dim[0] = odd ? L + 1 : L;
    dim[1] = L;
    dmax = dim[0] > dim[1] ? dim[0] : dim[1];
    core_mode = o->core_mode;
    if (core_mode != ARPKLT_CORE_AUTO && core_mode != ARPKLT_CORE_FAST && core_mode != ARPKLT_CORE_EXPLICIT)
        return -1;
    if (o->stage_form != ARPKLT_STAGE_AUTO && o->stage_form != ARPKLT_STAGE_DENSE
        && o->stage_form != ARPKLT_STAGE_FMM && o->stage_form != ARPKLT_STAGE_GENERATOR) return -1;
    sform = (o->stage_form == ARPKLT_STAGE_AUTO)
                ? ((L >= ARPKLT_FMM_MIN) ? ARPKLT_STAGE_FMM : ARPKLT_STAGE_DENSE)
                : o->stage_form;
    memset(T, 0, sizeof(*T));
    T->opts = *o;
    T->stage_form = sform;
    T->M = M; T->L = L; T->p = p; T->sigma2 = sigma2;
    T->odd = odd;
    T->m_poly = 1;
    T->sub = NULL;
    T->dim[0] = dim[0]; T->dim[1] = dim[1];
    T->core_mode = core_mode;
    T->fast = (core_mode == ARPKLT_CORE_FAST)
              || (core_mode == ARPKLT_CORE_AUTO && L >= ARPKLT_FAST_MIN);
    T->lam  = (double *)malloc((size_t)M * sizeof(double));
    T->mu   = (double *)malloc((size_t)M * sizeof(double));
    T->grid = (double *)malloc((size_t)M * sizeof(double));
    T->work = (double *)malloc((size_t)dmax * sizeof(double));
    if (!T->lam || !T->mu || !T->grid || !T->work) { arpklt_free(T); return -2; }
    if (T->fast) {
        int tf_e[2] = {ARPKLT_DCT_II, ARPKLT_DCT_IV};
        int tb_e[2] = {ARPKLT_DCT_III, ARPKLT_DCT_IV};      /* the DCT-IV is its own transpose */
        int tf_o[2] = {ARPKLT_DCT_VII, ARPKLT_DCT_VIII};
        int tb_o[2] = {ARPKLT_DCT_VII_T, ARPKLT_DCT_VIII};  /* the DCT-VIII is its own transpose */
        for (b = 0; b < 2; b++)
            if (arpklt_dct_init(&T->fwd[b], dim[b], odd ? tf_o[b] : tf_e[b]) != 0
                || arpklt_dct_init(&T->inv[b], dim[b], odd ? tb_o[b] : tb_e[b]) != 0) {
                arpklt_free(T);
                return -2;
            }
    } else if (odd) {
        T->core[0] = core_explicit(ARPKLT_DCT_VII, dim[0]);
        T->core[1] = core_explicit(ARPKLT_DCT_VIII, dim[1]);
        if (!T->core[0] || !T->core[1]) { arpklt_free(T); return -2; }
    } else {
        T->core[0] = arpklt_core_dct2(L);
        T->core[1] = core_dct4(L);
        if (!T->core[0] || !T->core[1]) { arpklt_free(T); return -2; }
    }
    corner_block(phi, p, D1);
    arpklt_jacobi_eigh(p, D1, s, Gv);                                   /* D1 = Gv diag(s) Gv^T, D1 is overwritten */
    grid = (double *)malloc((size_t)dmax * sizeof(double));
    lam  = (double *)malloc((size_t)dmax * sizeof(double));
    z    = (double *)malloc((size_t)dmax * sizeof(double));
    zt   = (double *)malloc((size_t)dmax * sizeof(double));
    scratch = (double *)malloc((size_t)dmax * sizeof(double));
    if (!grid || !lam || !z || !zt || !scratch) {
        free(grid); free(lam); free(z); free(zt); free(scratch); arpklt_free(T); return -2;
    }
    for (b = 0, off = 0; b < 2; off += dim[b], b++) {
        int nb = dim[b];
        int ct = odd ? ((b == 0) ? ARPKLT_DCT_VII : ARPKLT_DCT_VIII)
                     : ((b == 0) ? ARPKLT_DCT_II  : ARPKLT_DCT_IV);
        for (j = 0; j < nb; j++) {
            double w;
            if (odd) w = (b == 0) ? 2.0 * M_PI * j / M : M_PI * (2 * j + 1) / M;
            else     w = (b == 0) ? M_PI * j / L : M_PI * (2 * j + 1) / (2.0 * L);
            grid[j] = arpklt_symbol(phi, p, w);
        }
        memcpy(lam, grid, (size_t)nb * sizeof(double));
        ns = 0;
        for (i = 0; i < p; i++) {
            if (fabs(s[i]) < 1e-15) continue;
            for (j = 0; j < nb; j++) {                           /* z = W g_i, W the first p columns of the core */
                double acc = 0.0;
                for (k = 0; k < p; k++) acc += arpklt_core_entry(ct, nb, j, k) * Gv[k * p + i];
                z[j] = acc;
            }
            for (k = 0; k < ns; k++) {                           /* carry z through the earlier stages */
                arpklt_stage_adjoint(&T->stage[b][k], z, zt, scratch);
                memcpy(z, zt, (size_t)nb * sizeof(double));
            }
            if (arpklt_stage_build(nb, lam, z, -s[i], sform, T->opts.fmm_K, T->opts.fmm_nleaf,
                            &T->stage[b][ns]) != 0) {
                free(grid); free(lam); free(z); free(zt); free(scratch); arpklt_free(T); return -2;
            }
            memcpy(lam, T->stage[b][ns].lam, (size_t)nb * sizeof(double));
            ns++;
        }
        T->ns[b] = ns;
        for (j = 0; j < nb; j++) {
            T->lam[off + j] = lam[j];
            T->mu[off + j] = sigma2 / lam[j];
            T->grid[off + j] = grid[j];
        }
        { kv_t *g2 = (kv_t *)malloc((size_t)nb * sizeof(kv_t));
          for (j = 0; j < nb; j++) { g2[j].v = grid[j]; g2[j].i = j; }
          qsort(g2, (size_t)nb, sizeof(kv_t), kv_cmp);
          for (j = 0; j < nb; j++) T->grid[off + j] = g2[j].v;
          free(g2); }
    }
    free(grid); free(lam); free(z); free(zt); free(scratch);
    return 0;
}

void arpklt_free(arpklt_t *T)
{
    int b, k;
    if (!T) return;
    free(T->lam); free(T->mu); free(T->grid); free(T->work);
    if (T->sub) { arpklt_free((arpklt_t *)T->sub); free(T->sub); T->sub = NULL; }
    for (b = 0; b < 2; b++) {
        free(T->core[b]);
        arpklt_dct_free(&T->fwd[b]);
        arpklt_dct_free(&T->inv[b]);
        for (k = 0; k < T->ns[b]; k++) arpklt_stage_free(&T->stage[b][k]);
    }
    memset(T, 0, sizeof(*T));
}

static void matvec_T(int L, const double *A, const double *x, double *y)   /* y = A^T x */
{
    int j, r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(r)
#endif
    for (j = 0; j < L; j++) {
        double acc = 0.0;
        for (r = 0; r < L; r++) acc += A[(size_t)r * L + j] * x[r];
        y[j] = acc;
    }
}

static void matvec(int L, const double *A, const double *x, double *y)     /* y = A x */
{
    int j, r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(r)
#endif
    for (j = 0; j < L; j++) {
        const double *row = A + (size_t)j * L;
        double acc = 0.0;
        for (r = 0; r < L; r++) acc += row[r] * x[r];
        y[j] = acc;
    }
}

void arpklt_analysis(const arpklt_t *T, const double *x, double *c)
{
    int L = T->L, b, k, j, off, dmax;
    double *part;
    if (T->m_poly > 1) {                       /* part (e): the phases, each through the shorter transform */
        const arpklt_t *S2 = (const arpklt_t *)T->sub;
        int mp = T->m_poly, nb2 = T->M / mp, s2, i2;
        double *ph = (double *)malloc((size_t)nb2 * sizeof(double));
        if (!ph) return;
        for (s2 = 0; s2 < mp; s2++) {
            for (i2 = 0; i2 < nb2; i2++) ph[i2] = x[s2 + (size_t)i2 * mp];
            arpklt_analysis(S2, ph, c + (size_t)s2 * nb2);
        }
        free(ph);
        return;
    }
    dmax = T->dim[0] > T->dim[1] ? T->dim[0] : T->dim[1];
    part = (double *)malloc((size_t)dmax * sizeof(double));
    double *tmp  = (double *)malloc((size_t)dmax * sizeof(double));
    double *scr  = (double *)malloc((size_t)dmax * sizeof(double));
    size_t wn = 0;
    double complex *cw = NULL;
    if (T->fast) {
        wn = arpklt_dct_work(&T->fwd[0]);
        if (arpklt_dct_work(&T->fwd[1]) > wn) wn = arpklt_dct_work(&T->fwd[1]);
        cw = (double complex *)malloc(wn * sizeof(double complex));
    }
    for (b = 0, off = 0; b < 2; off += T->dim[b], b++) {
        int nb = T->dim[b];
        for (j = 0; j < L; j++) {
            double u = x[j], w = x[T->M - 1 - j];
            part[j] = (b == 0 ? (u + w) : (u - w)) / sqrt(2.0);
        }
        if (T->odd && b == 0) part[L] = x[L];      /* the centre sample is not doubled by the fold */
        if (T->fast) arpklt_dct_exec(&T->fwd[b], part, c + off, cw);
        else         matvec(nb, T->core[b], part, c + off);
        for (k = 0; k < T->ns[b]; k++) {
            arpklt_stage_adjoint(&T->stage[b][k], c + off, tmp, scr);
            memcpy(c + off, tmp, (size_t)nb * sizeof(double));
        }
    }
    free(part); free(tmp); free(scr); free(cw);
}

void arpklt_synthesis(const arpklt_t *T, const double *c, double *x)
{
    int L = T->L, b, k, j, off, dmax;
    double *y;
    if (T->m_poly > 1) {
        const arpklt_t *S2 = (const arpklt_t *)T->sub;
        int mp = T->m_poly, nb2 = T->M / mp, s2, i2;
        double *ph = (double *)malloc((size_t)nb2 * sizeof(double));
        if (!ph) return;
        for (s2 = 0; s2 < mp; s2++) {
            arpklt_synthesis(S2, c + (size_t)s2 * nb2, ph);
            for (i2 = 0; i2 < nb2; i2++) x[s2 + (size_t)i2 * mp] = ph[i2];
        }
        free(ph);
        return;
    }
    dmax = T->dim[0] > T->dim[1] ? T->dim[0] : T->dim[1];
    y = (double *)malloc((size_t)dmax * sizeof(double));
    double *tmp = (double *)malloc((size_t)dmax * sizeof(double));
    double *s = (double *)malloc((size_t)dmax * sizeof(double));
    double *a = (double *)malloc((size_t)dmax * sizeof(double));
    double *scr = (double *)malloc((size_t)dmax * sizeof(double));
    size_t wn = 0;
    double complex *cw = NULL;
    if (T->fast) {
        wn = arpklt_dct_work(&T->inv[0]);
        if (arpklt_dct_work(&T->inv[1]) > wn) wn = arpklt_dct_work(&T->inv[1]);
        cw = (double complex *)malloc(wn * sizeof(double complex));
    }
    for (b = 0, off = 0; b < 2; off += T->dim[b], b++) {
        int nb = T->dim[b];
        memcpy(y, c + off, (size_t)nb * sizeof(double));
        for (k = T->ns[b] - 1; k >= 0; k--) {
            arpklt_stage_apply(&T->stage[b][k], y, tmp, scr);
            memcpy(y, tmp, (size_t)nb * sizeof(double));
        }
        if (T->fast) arpklt_dct_exec(&T->inv[b], y, b == 0 ? s : a, cw);
        else          matvec_T(nb, T->core[b], y, b == 0 ? s : a);
    }
    for (j = 0; j < L; j++) {
        x[j] = (s[j] + a[j]) / sqrt(2.0);
        x[T->M - 1 - j] = (s[j] - a[j]) / sqrt(2.0);
    }
    if (T->odd) x[L] = s[L];
    free(y); free(tmp); free(s); free(a); free(scr); free(cw);
}

double arpklt_loglik(const arpklt_t *T, const double *x)
{
    int i;
    double ll = 0.0;
    double *c = (double *)malloc((size_t)T->M * sizeof(double));
    arpklt_analysis(T, x, c);
    for (i = 0; i < T->M; i++) ll += log(2.0 * M_PI * T->mu[i]) + c[i] * c[i] / T->mu[i];
    free(c);
    return -0.5 * ll;
}
