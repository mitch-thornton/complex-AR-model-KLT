// ---- header:begin ----
// File: c/fmmcauchy.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: fast multipole evaluation of Cauchy stages
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* fmmcauchy.c: see fmmcauchy.h.
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include "fmmcauchy.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------ the source expansion */
static void bary_weights(int K, double *w)
{
    int k;
    for (k = 0; k < K; k++) w[k] = (k % 2) ? -1.0 : 1.0;
    w[0] *= 0.5;
    w[K - 1] *= 0.5;
}

/* L[k * m + i] = l_k(x_i), barycentric form */
static void lagrange(int K, const double *t, const double *w, const double *x, int m, double *L)
{
    int i, k;
    for (i = 0; i < m; i++) {
        double den = 0.0;
        int hit = -1;
        for (k = 0; k < K; k++) {
            double dd = x[i] - t[k];
            if (fabs(dd) < 1e-300) { hit = k; break; }
            den += w[k] / dd;
        }
        if (hit >= 0) {
            for (k = 0; k < K; k++) L[(size_t)k * m + i] = (k == hit) ? 1.0 : 0.0;
            continue;
        }
        for (k = 0; k < K; k++) L[(size_t)k * m + i] = (w[k] / (x[i] - t[k])) / den;
    }
}

static void src_free(fmm_src_t *S)
{
    int lv;
    for (lv = 0; lv <= FMM_MAXLV; lv++) {
        free(S->edge[lv]); free(S->tnode[lv]); free(S->blo[lv]); free(S->bhi[lv]); free(S->lag[lv]);
        S->edge[lv] = NULL; S->tnode[lv] = NULL; S->blo[lv] = NULL; S->bhi[lv] = NULL; S->lag[lv] = NULL;
    }
    free(S->bw);
    S->bw = NULL;
}

static int src_init(fmm_src_t *S, const double *base, const double *shift, const double *pos, int n, int K,
                    int nleaf, int levels)
{
    int lv, b;
    double *xl = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!xl) return -2;
    memset(S, 0, sizeof(*S));
    S->n = n; S->K = K; S->nleaf = nleaf; S->levels = levels; S->pos = pos; S->base = base; S->shift = shift;
    S->bw = (double *)malloc((size_t)K * sizeof(double));
    if (!S->bw) { free(xl); return -2; }
    bary_weights(K, S->bw);
    for (lv = 0; lv <= levels; lv++) {
        int nb = 1 << lv;
        S->nbox[lv] = nb;
        S->edge[lv] = (int *)malloc((size_t)(nb + 1) * sizeof(int));
        if (!S->edge[lv]) { free(xl); return -2; }
        for (b = 0; b <= nb; b++) S->edge[lv][b] = (int)((double)n * b / nb + 0.5);
        if (lv < 2) continue;                             /* levels 0 and 1 have empty interaction lists */
        S->tnode[lv] = (double *)malloc((size_t)nb * K * sizeof(double));
        S->blo[lv] = (double *)malloc((size_t)nb * sizeof(double));
        S->bhi[lv] = (double *)malloc((size_t)nb * sizeof(double));
        S->lag[lv] = (double *)malloc((size_t)K * n * sizeof(double));
        if (!S->tnode[lv] || !S->blo[lv] || !S->bhi[lv] || !S->lag[lv]) { free(xl); return -2; }
        for (b = 0; b < nb; b++) {
            int j0 = S->edge[lv][b], j1 = S->edge[lv][b + 1], m = j1 - j0, k;
            double a, c;
            if (m <= 0) { S->blo[lv][b] = 0.0; S->bhi[lv][b] = 0.0; continue; }
            a = pos[j0];
            c = pos[j1 - 1];
            S->blo[lv][b] = a;
            S->bhi[lv][b] = (c > a) ? c : a + (fabs(a) > 0 ? fabs(a) : 1.0) * 1e-300;
            /* positions and nodes relative to the first point of the box */
            for (k = 0; k < m; k++)
                xl[k] = (base[j0 + k] - base[j0]) + (shift ? shift[j0 + k] - shift[j0] : 0.0);
            c = xl[m - 1];
            if (!(c > 0.0)) c = (fabs(a) > 0 ? fabs(a) : 1.0) * 1e-300;
            for (k = 0; k < K; k++)
                S->tnode[lv][(size_t)b * K + k] = 0.5 * c * (1.0 + cos(M_PI * k / (K - 1.0)));
            lagrange(K, S->tnode[lv] + (size_t)b * K, S->bw, xl, m, S->lag[lv] + (size_t)K * j0);
        }
    }
    free(xl);
    return 0;
}

/* The first node position of box b2 minus a target at td + tsh, td a grid value and tsh its shift. Node k
 * of the box minus the target is this plus tnode[k]. Each difference is one of grid values, which is
 * rounded correctly, or of shifts. */
static double node_ref(const fmm_src_t *S, int lv, int b2, double td, double tsh)
{
    int j0 = S->edge[lv][b2];
    return (S->base[j0] - td) + ((S->shift ? S->shift[j0] : 0.0) - tsh);
}

/* moments of the charges q in every box at level lv, written to mom[b*K + k]; power>1 raises the charges */
static void src_moments(const fmm_src_t *S, int lv, const double *q, int power, double *mom)
{
    int nb = S->nbox[lv], b, k, i;
    memset(mom, 0, (size_t)nb * S->K * sizeof(double));
    for (b = 0; b < nb; b++) {
        int j0 = S->edge[lv][b], j1 = S->edge[lv][b + 1], m = j1 - j0;
        const double *L = S->lag[lv] + (size_t)S->K * j0;
        if (m <= 0) continue;
        for (k = 0; k < S->K; k++) {
            double acc = 0.0;
            const double *Lk = L + (size_t)k * m;
            if (power == 1) {
                for (i = 0; i < m; i++) acc += Lk[i] * q[j0 + i];
            } else {
                for (i = 0; i < m; i++) {
                    double v = q[j0 + i], p = v;
                    int e;
                    for (e = 1; e < power; e++) p *= v;
                    acc += Lk[i] * p;
                }
            }
            mom[(size_t)b * S->K + k] = acc;
        }
    }
}

static int admissible(const fmm_src_t *S, int lv, int b2, double tlo, double thi, int right)
{
    double lo = S->blo[lv][b2], hi = S->bhi[lv][b2];
    double dist = right ? (lo - thi) : (tlo - hi);
    return dist > 0.0 && dist >= FMM_ETA * (hi - lo);
}

/* the interaction list of box b at level lv: at most six boxes, not adjacent, parents adjacent */
static int inter_list(int nb, int b, int *out)
{
    int cnt = 0, pb = b / 2, b2;
    for (b2 = 2 * pb - 2; b2 <= 2 * pb + 3; b2++) {
        if (b2 < 0 || b2 >= nb) continue;
        if (b2 >= b - 1 && b2 <= b + 1) continue;
        out[cnt++] = b2;
    }
    return cnt;
}

long fmm_work_far = 0, fmm_work_near = 0;
void fmm_work_reset(void) { fmm_work_far = 0; fmm_work_near = 0; }

/* ------------------------------------------------------------------ interaction plans */
typedef struct { int *tb, *sb; int n, cap; } pairvec_t;

static int pv_push(pairvec_t *v, int b, int b2)
{
    if (v->n == v->cap) {
        int nc = v->cap ? 2 * v->cap : 64;
        int *a = (int *)realloc(v->tb, (size_t)nc * sizeof(int));
        int *c = (int *)realloc(v->sb, (size_t)nc * sizeof(int));
        if (a) v->tb = a;
        if (c) v->sb = c;
        if (!a || !c) return -2;
        v->cap = nc;
    }
    v->tb[v->n] = b;
    v->sb[v->n] = b2;
    v->n++;
    return 0;
}

static void pv_free(pairvec_t *v) { free(v->tb); free(v->sb); v->tb = v->sb = NULL; v->n = v->cap = 0; }

static void pairs_free(fmm_pairs_t *Q)
{
    int lv;
    if (!Q) return;
    if (Q->tb) for (lv = 0; lv <= Q->levels; lv++) free(Q->tb[lv]);
    if (Q->sb) for (lv = 0; lv <= Q->levels; lv++) free(Q->sb[lv]);
    free(Q->tb); free(Q->sb); free(Q->cnt); free(Q->dt); free(Q->ds);
    memset(Q, 0, sizeof(*Q));
}

/* Build the plan for targets bounded by [tlo_i, thi_i] against the source expansion S. A pair is kept at its
 * own level when the source box is far enough from the whole target box, deferred to its four child pairs
 * when it is not, and evaluated directly only if it survives to the deepest level. */
static int pairs_build(fmm_pairs_t *Q, const fmm_src_t *S, const double *tlo, const double *thi)
{
    int lv, levels = S->levels, b, b2, t, nl, list[8], rc = 0;
    pairvec_t cur, nxt, dir;
    memset(Q, 0, sizeof(*Q));
    memset(&cur, 0, sizeof(cur)); memset(&nxt, 0, sizeof(nxt)); memset(&dir, 0, sizeof(dir));
    Q->levels = levels;
    Q->cnt = (int *)calloc((size_t)levels + 1, sizeof(int));
    Q->tb = (int **)calloc((size_t)levels + 1, sizeof(int *));
    Q->sb = (int **)calloc((size_t)levels + 1, sizeof(int *));
    if (!Q->cnt || !Q->tb || !Q->sb) { pairs_free(Q); return -2; }
    for (b = 0; b < S->nbox[2] && rc == 0; b++) {
        nl = inter_list(S->nbox[2], b, list);
        for (t = 0; t < nl && rc == 0; t++) rc = pv_push(&cur, b, list[t]);
    }
    for (lv = 2; lv <= levels && rc == 0; lv++) {
        pairvec_t keep;
        memset(&keep, 0, sizeof(keep));
        nxt.n = 0;
        for (t = 0; t < cur.n && rc == 0; t++) {
            int i0, i1, j0, j1, cb, cs;
            double Tlo, Thi;
            b = cur.tb[t]; b2 = cur.sb[t];
            i0 = S->edge[lv][b]; i1 = S->edge[lv][b + 1];
            j0 = S->edge[lv][b2]; j1 = S->edge[lv][b2 + 1];
            if (i1 <= i0 || j1 <= j0) continue;
            Tlo = tlo[i0]; Thi = thi[i1 - 1];
            if (Tlo > Thi) { double tt = Tlo; Tlo = Thi; Thi = tt; }
            if (admissible(S, lv, b2, Tlo, Thi, b2 > b)) {
                rc = pv_push(&keep, b, b2);
            } else if (lv < levels) {
                for (cb = 2 * b; cb <= 2 * b + 1 && rc == 0; cb++)
                    for (cs = 2 * b2; cs <= 2 * b2 + 1 && rc == 0; cs++) rc = pv_push(&nxt, cb, cs);
            } else {
                rc = pv_push(&dir, b, b2);
            }
        }
        Q->cnt[lv] = keep.n;
        Q->tb[lv] = keep.tb;
        Q->sb[lv] = keep.sb;
        if (lv < levels) {                      /* the fresh interaction list of the next level, disjoint
                                                 * from the deferrals, which are its parents' own list */
            for (b = 0; b < S->nbox[lv + 1] && rc == 0; b++) {
                nl = inter_list(S->nbox[lv + 1], b, list);
                for (t = 0; t < nl && rc == 0; t++) rc = pv_push(&nxt, b, list[t]);
            }
        }
        cur.n = 0;
        for (t = 0; t < nxt.n && rc == 0; t++) rc = pv_push(&cur, nxt.tb[t], nxt.sb[t]);
    }
    pv_free(&cur); pv_free(&nxt);
    Q->ndir = dir.n; Q->dt = dir.tb; Q->ds = dir.sb;
    if (rc != 0) { pairs_free(Q); return rc; }
    return 0;
}

/* ------------------------------------------------------------------ the plan */
int fmm_init(fmm_plan_t *P, const double *d, const double *lam, const double *lb, const double *lo,
             const double *gaps, int n, int K, int nleaf)
{
    int nb, levels;
    if (!P || !d || !lam || n < 4 || K < 4 || nleaf < 4) return -1;
    memset(P, 0, sizeof(*P));
    P->n = n; P->K = K; P->nleaf = nleaf;
    P->d = d; P->lam = lam; P->gaps = gaps; P->lb = lb; P->lo = lo;
    nb = (n + nleaf - 1) / nleaf;
    levels = 1;
    while ((1 << levels) < nb) levels++;
    levels += 1;
    if (levels > FMM_MAXLV) levels = FMM_MAXLV;
    if (src_init(&P->src_lam, lb ? lb : lam, lb ? lo : NULL, lam, n, K, nleaf, levels) != 0 ||
        src_init(&P->src_d, d, NULL, d, n, K, nleaf, levels) != 0) {
        fmm_free(P);
        return -2;
    }
    {   /* Target bounds. A target at d is a point. A target at lambda moves inside its own grid cell while
         * the roots are being found, so it is bounded by the cell, which keeps one plan valid for every
         * sweep; the top cell is bounded by the extreme root, which is solved before the plan is built. */
        double *la = (double *)malloc((size_t)n * sizeof(double));
        double *lb = (double *)malloc((size_t)n * sizeof(double));
        int i, bad = 0;
        if (!la || !lb) bad = 1;
        if (!bad) {
            for (i = 0; i < n; i++) {
                la[i] = d[i] < lam[i] ? d[i] : lam[i];
                lb[i] = (i + 1 < n) ? (d[i + 1] > lam[i] ? d[i + 1] : lam[i]) : lam[i];
                if (lb[i] < la[i]) lb[i] = la[i];
            }
            if (pairs_build(&P->pr_dl, &P->src_lam, d, d) != 0 ||
                pairs_build(&P->pr_ld, &P->src_d, la, lb) != 0 ||
                pairs_build(&P->pr_dd, &P->src_d, d, d) != 0) bad = 1;
        }
        free(la); free(lb);
        if (bad) { fmm_free(P); return -2; }
    }
    P->mom = (double *)malloc((size_t)K * ((size_t)(1 << levels) + 1) * sizeof(double));
    P->mom2 = (double *)malloc((size_t)K * ((size_t)(1 << levels) + 1) * sizeof(double));
    P->momlog = (double *)malloc((size_t)FMM_LOGTERMS * K * ((size_t)(1 << levels) + 1) * sizeof(double));
    if (!P->mom || !P->mom2 || !P->momlog) { fmm_free(P); return -2; }
    return 0;
}

void fmm_free(fmm_plan_t *P)
{
    if (!P) return;
    src_free(&P->src_lam);
    src_free(&P->src_d);
    pairs_free(&P->pr_dl);
    pairs_free(&P->pr_ld);
    pairs_free(&P->pr_dd);
    free(P->mom); free(P->mom2); free(P->momlog);
    memset(P, 0, sizeof(*P));
}

/* 1 / (d_i - lambda_j), with the two cancelling cases taken from the shifts */
static double near_kernel(const fmm_plan_t *P, int i, int j)
{
    double den = P->lb ? (P->d[i] - P->lb[j]) - P->lo[j] : P->d[i] - P->lam[j];
    return 1.0 / den;
}

/* ------------------------------------------------------------------ the apply */
static void apply_core(fmm_plan_t *P, const double *q, double *y, int transpose)
{
    const fmm_src_t *S = transpose ? &P->src_d : &P->src_lam;
    const fmm_pairs_t *Q = transpose ? &P->pr_ld : &P->pr_dl;
    const double *tgt = transpose ? P->lam : P->d;
    double sgn = transpose ? -1.0 : 1.0;
    int lv, b, k, i, j, t;
    memset(y, 0, (size_t)P->n * sizeof(double));
    P->direct = 0;
    for (lv = 2; lv <= S->levels; lv++) {
        if (Q->cnt[lv] == 0) continue;
        src_moments(S, lv, q, 1, P->mom);
        for (t = 0; t < Q->cnt[lv]; t++) {
            int b2 = Q->sb[lv][t], i0, i1;
            const double *tn, *mm;
            b = Q->tb[lv][t];
            i0 = S->edge[lv][b]; i1 = S->edge[lv][b + 1];
            tn = S->tnode[lv] + (size_t)b2 * S->K;
            mm = P->mom + (size_t)b2 * S->K;
            fmm_work_far += (long)(i1 - i0) * S->K;
            for (i = i0; i < i1; i++) {
                double acc = 0.0, ref;
                if (!transpose)      ref = node_ref(S, lv, b2, P->d[i], 0.0);
                else if (P->lb)      ref = node_ref(S, lv, b2, P->lb[i], P->lo[i]);
                else                 ref = node_ref(S, lv, b2, tgt[i], 0.0);
                for (k = 0; k < S->K; k++) acc -= mm[k] / (ref + tn[k]);
                y[i] += sgn * acc;
            }
        }
    }
    for (t = 0; t < Q->ndir; t++) {     /* pairs still not admissible at the deepest level */
        int lv2 = S->levels, b2 = Q->ds[t], i0, i1, j0, j1;
        b = Q->dt[t];
        i0 = S->edge[lv2][b]; i1 = S->edge[lv2][b + 1];
        j0 = S->edge[lv2][b2]; j1 = S->edge[lv2][b2 + 1];
        P->direct++;
        fmm_work_near += (long)(i1 - i0) * (j1 - j0);
        for (i = i0; i < i1; i++) {
            double acc = 0.0;
            if (transpose) for (j = j0; j < j1; j++) acc += near_kernel(P, j, i) * q[j];
            else           for (j = j0; j < j1; j++) acc += near_kernel(P, i, j) * q[j];
            y[i] += acc;
        }
    }
    {   /* near field at the leaves */
        int lv2 = S->levels, nb = S->nbox[lv2];
        for (b = 0; b < nb; b++) {
            int i0 = S->edge[lv2][b], i1 = S->edge[lv2][b + 1], bb;
            if (i1 <= i0) continue;
            for (bb = b - 1; bb <= b + 1; bb++) {
                int j0, j1;
                if (bb < 0 || bb >= nb) continue;
                j0 = S->edge[lv2][bb];
                j1 = S->edge[lv2][bb + 1];
                if (j1 <= j0) continue;
                fmm_work_near += (long)(i1 - i0) * (j1 - j0);
                for (i = i0; i < i1; i++) {
                    double acc = 0.0;
                    if (transpose) for (j = j0; j < j1; j++) acc += near_kernel(P, j, i) * q[j];
                    else           for (j = j0; j < j1; j++) acc += near_kernel(P, i, j) * q[j];
                    y[i] += acc;
                }
            }
        }
    }
}

void fmm_apply(fmm_plan_t *P, const double *q, double *y)   { apply_core(P, q, y, 0); }
void fmm_apply_t(fmm_plan_t *P, const double *q, double *y) { apply_core(P, q, y, 1); }

static void apply_complex(fmm_plan_t *P, const double complex *q, double complex *y, int transpose)
{
    int n = P->n, i;
    double *re = (double *)calloc((size_t)4 * n, sizeof(double));
    double *im, *yr, *yi;
    if (!re) return;
    im = re + n; yr = re + 2 * n; yi = re + 3 * n;
    for (i = 0; i < n; i++) { re[i] = creal(q[i]); im[i] = cimag(q[i]); }
    apply_core(P, re, yr, transpose);
    apply_core(P, im, yi, transpose);
    for (i = 0; i < n; i++) y[i] = yr[i] + I * yi[i];
    free(re);
}

void fmm_apply_c(fmm_plan_t *P, const double complex *q, double complex *y)  { apply_complex(P, q, y, 0); }
void fmm_apply_tc(fmm_plan_t *P, const double complex *q, double complex *y) { apply_complex(P, q, y, 1); }

void fmm_colnorms(fmm_plan_t *P, const double *zsq, double *out)
{
    const fmm_src_t *S = &P->src_d;
    const fmm_pairs_t *Q = &P->pr_ld;
    int lv, b, k, i, j, t;
    memset(out, 0, (size_t)P->n * sizeof(double));
    for (lv = 2; lv <= S->levels; lv++) {
        if (Q->cnt[lv] == 0) continue;
        src_moments(S, lv, zsq, 1, P->mom);
        for (t = 0; t < Q->cnt[lv]; t++) {
            int b2 = Q->sb[lv][t], i0, i1;
            const double *tn, *mm;
            b = Q->tb[lv][t];
            i0 = S->edge[lv][b]; i1 = S->edge[lv][b + 1];
            tn = S->tnode[lv] + (size_t)b2 * S->K;
            mm = P->mom + (size_t)b2 * S->K;
            fmm_work_far += (long)(i1 - i0) * S->K;
            for (i = i0; i < i1; i++) {
                double acc = 0.0;
                double ref = P->lb ? node_ref(S, lv, b2, P->lb[i], P->lo[i]) : node_ref(S, lv, b2, P->lam[i], 0.0);
                for (k = 0; k < S->K; k++) {
                    double dd = ref + tn[k];
                    acc += mm[k] / (dd * dd);
                }
                out[i] += acc;
            }
        }
    }
    for (t = 0; t < Q->ndir; t++) {
        int lv2 = S->levels, b2 = Q->ds[t], i0, i1, j0, j1;
        b = Q->dt[t];
        i0 = S->edge[lv2][b]; i1 = S->edge[lv2][b + 1];
        j0 = S->edge[lv2][b2]; j1 = S->edge[lv2][b2 + 1];
        fmm_work_near += (long)(i1 - i0) * (j1 - j0);
        for (i = i0; i < i1; i++) {
            double acc = 0.0;
            for (j = j0; j < j1; j++) {
                double v = near_kernel(P, j, i);
                acc += zsq[j] * v * v;
            }
            out[i] += acc;
        }
    }
{
        int lv2 = S->levels, nb = S->nbox[lv2];
        for (b = 0; b < nb; b++) {
            int i0 = S->edge[lv2][b], i1 = S->edge[lv2][b + 1], bb;
            if (i1 <= i0) continue;
            for (bb = b - 1; bb <= b + 1; bb++) {
                int j0, j1;
                if (bb < 0 || bb >= nb) continue;
                j0 = S->edge[lv2][bb];
                j1 = S->edge[lv2][bb + 1];
                fmm_work_near += (long)(i1 - i0) * (j1 - j0);
                for (i = i0; i < i1; i++) {
                    double acc = 0.0;
                    for (j = j0; j < j1; j++) {
                        double v = near_kernel(P, j, i);
                        acc += zsq[j] * v * v;
                    }
                    out[i] += acc;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ the secular function */
void fmm_secular(fmm_plan_t *P, const double *w, double rho, const double *tb, const double *to,
                 double *psi, double *phi, double *dpsi, double *dphi)
{
    const fmm_src_t *S = &P->src_d;
    const fmm_pairs_t *Q = &P->pr_ld;
    int n = P->n, lv, b, k, i, j, t;
    double *lam = (double *)malloc((size_t)n * sizeof(double));
    (void)rho;
    if (!lam) return;
    for (i = 0; i < n; i++) lam[i] = tb[i] + to[i];
    memset(psi, 0, (size_t)n * sizeof(double));
    memset(phi, 0, (size_t)n * sizeof(double));
    memset(dpsi, 0, (size_t)n * sizeof(double));
    memset(dphi, 0, (size_t)n * sizeof(double));
    for (lv = 2; lv <= S->levels; lv++) {
        int nb = S->nbox[lv];
        if (Q->cnt[lv] == 0) continue;
        (void)nb;
        src_moments(S, lv, w, 1, P->mom);
        for (t = 0; t < Q->cnt[lv]; t++) {
            int b2 = Q->sb[lv][t], i0, i1, left;
            const double *tn, *mm;
            b = Q->tb[lv][t];
            left = b2 < b;
            i0 = S->edge[lv][b]; i1 = S->edge[lv][b + 1];
            tn = S->tnode[lv] + (size_t)b2 * S->K;
            mm = P->mom + (size_t)b2 * S->K;
            fmm_work_far += (long)(i1 - i0) * S->K;
            for (i = i0; i < i1; i++) {
                double c = 0.0, dc = 0.0, ref = node_ref(S, lv, b2, tb[i], to[i]);
                for (k = 0; k < S->K; k++) {
                    double dd = ref + tn[k];
                    c += mm[k] / dd;
                    dc += mm[k] / (dd * dd);
                }
                if (left) { psi[i] += c; dpsi[i] += dc; } else { phi[i] += c; dphi[i] += dc; }
            }
        }
    }
    for (t = 0; t < Q->ndir; t++) {
        int lv2 = S->levels, b2 = Q->ds[t], i0, i1, j0, j1, left;
        b = Q->dt[t];
        left = b2 < b;
        i0 = S->edge[lv2][b]; i1 = S->edge[lv2][b + 1];
        j0 = S->edge[lv2][b2]; j1 = S->edge[lv2][b2 + 1];
        fmm_work_near += (long)(i1 - i0) * (j1 - j0);
        for (i = i0; i < i1; i++) {
            double c = 0.0, dc = 0.0;
            for (j = j0; j < j1; j++) {
                double dd = (P->d[j] - tb[i]) - to[i];
                c += w[j] / dd;
                dc += w[j] / (dd * dd);
            }
            if (left) { psi[i] += c; dpsi[i] += dc; } else { phi[i] += c; dphi[i] += dc; }
        }
    }
{   /* near field, with the shifted differences and the index-wise split inside the diagonal block */
        int lv2 = S->levels, nb = S->nbox[lv2];
        for (b = 0; b < nb; b++) {
            int i0 = S->edge[lv2][b], i1 = S->edge[lv2][b + 1], bb;
            if (i1 <= i0) continue;
            for (bb = b - 1; bb <= b + 1; bb++) {
                int j0, j1;
                if (bb < 0 || bb >= nb) continue;
                j0 = S->edge[lv2][bb];
                j1 = S->edge[lv2][bb + 1];
                fmm_work_near += (long)(i1 - i0) * (j1 - j0);
                for (i = i0; i < i1; i++)
                    for (j = j0; j < j1; j++) {
                        double dd, g, c, dc;
                        dd = (P->d[j] - tb[i]) - to[i];
                        g = w[j] / dd;
                        c = g;
                        dc = g / dd;
                        if (j <= i) { psi[i] += c; dpsi[i] += dc; } else { phi[i] += c; dphi[i] += dc; }
                    }
            }
        }
    }
    free(lam);
}

/* As fmm_secular, but the two terms whose poles bound the interval of root i, namely j = i and j = i + 1,
 * are left out of every sum. The caller adds them in closed form from w and the shift, which is what makes a
 * rational step on the secular equation stable: those two terms dominate the sums near a root, so a model
 * fitted to the totals loses them to cancellation. */
void fmm_secular_split(fmm_plan_t *P, const double *w, double rho, const double *tb, const double *to,
                 double *psi, double *phi, double *dpsi, double *dphi)
{
    const fmm_src_t *S = &P->src_d;
    const fmm_pairs_t *Q = &P->pr_ld;
    int n = P->n, lv, b, k, i, j, t;
    double *lam = (double *)malloc((size_t)n * sizeof(double));
    (void)rho;
    if (!lam) return;
    for (i = 0; i < n; i++) lam[i] = tb[i] + to[i];
    memset(psi, 0, (size_t)n * sizeof(double));
    memset(phi, 0, (size_t)n * sizeof(double));
    memset(dpsi, 0, (size_t)n * sizeof(double));
    memset(dphi, 0, (size_t)n * sizeof(double));
    for (lv = 2; lv <= S->levels; lv++) {
        int nb = S->nbox[lv];
        if (Q->cnt[lv] == 0) continue;
        (void)nb;
        src_moments(S, lv, w, 1, P->mom);
        for (t = 0; t < Q->cnt[lv]; t++) {
            int b2 = Q->sb[lv][t], i0, i1, left;
            const double *tn, *mm;
            b = Q->tb[lv][t];
            left = b2 < b;
            i0 = S->edge[lv][b]; i1 = S->edge[lv][b + 1];
            tn = S->tnode[lv] + (size_t)b2 * S->K;
            mm = P->mom + (size_t)b2 * S->K;
            fmm_work_far += (long)(i1 - i0) * S->K;
            for (i = i0; i < i1; i++) {
                double c = 0.0, dc = 0.0, ref = node_ref(S, lv, b2, tb[i], to[i]);
                for (k = 0; k < S->K; k++) {
                    double dd = ref + tn[k];
                    c += mm[k] / dd;
                    dc += mm[k] / (dd * dd);
                }
                if (left) { psi[i] += c; dpsi[i] += dc; } else { phi[i] += c; dphi[i] += dc; }
            }
        }
    }
    for (t = 0; t < Q->ndir; t++) {
        int lv2 = S->levels, b2 = Q->ds[t], i0, i1, j0, j1, left;
        b = Q->dt[t];
        left = b2 < b;
        i0 = S->edge[lv2][b]; i1 = S->edge[lv2][b + 1];
        j0 = S->edge[lv2][b2]; j1 = S->edge[lv2][b2 + 1];
        fmm_work_near += (long)(i1 - i0) * (j1 - j0);
        for (i = i0; i < i1; i++) {
            double c = 0.0, dc = 0.0;
            for (j = j0; j < j1; j++) {
                double dd = (P->d[j] - tb[i]) - to[i];
                c += w[j] / dd;
                dc += w[j] / (dd * dd);
            }
            if (left) { psi[i] += c; dpsi[i] += dc; } else { phi[i] += c; dphi[i] += dc; }
        }
    }
{   /* near field, with the shifted differences and the index-wise split inside the diagonal block */
        int lv2 = S->levels, nb = S->nbox[lv2];
        for (b = 0; b < nb; b++) {
            int i0 = S->edge[lv2][b], i1 = S->edge[lv2][b + 1], bb;
            if (i1 <= i0) continue;
            for (bb = b - 1; bb <= b + 1; bb++) {
                int j0, j1;
                if (bb < 0 || bb >= nb) continue;
                j0 = S->edge[lv2][bb];
                j1 = S->edge[lv2][bb + 1];
                fmm_work_near += (long)(i1 - i0) * (j1 - j0);
                for (i = i0; i < i1; i++)
                    for (j = j0; j < j1; j++) {
                        double dd, g, c, dc;
                        dd = (P->d[j] - tb[i]) - to[i];
                        g = w[j] / dd;
                        c = g;
                        dc = g / dd;
                        if (j == i || j == i + 1) continue;   /* the two poles bounding the interval are
                                                               * kept exact by the caller: including them here
                                                               * and subtracting them back would cancel away
                                                               * the digits the rational step is built from */
                        if (j < i) { psi[i] += c; dpsi[i] += dc; } else { phi[i] += c; dphi[i] += dc; }
                    }
            }
        }
    }
    free(lam);
}

/* ------------------------------------------------------------------ the Loewner weights */
/* log|1 + delta_j / (d_j - d_i)| = log|(lambda_j - d_i) / (d_j - d_i)|. A root held from its own grid point
 * gives it through log1p. A root held from the next grid point has lambda_j - d_i = (lb_j - d_i) + lo_j,
 * which is taken as it stands, since 1 + delta_j / (d_j - d_i) would cancel for the points just beyond. */
static double lw_term(const fmm_plan_t *P, const double *delta, int j, int i)
{
    double dji = P->d[j] - P->d[i];
    if (P->lb && P->lb[j] != P->d[j]) return log(fabs(((P->lb[j] - P->d[i]) + P->lo[j]) / dji));
    return log1p(delta[j] / dji);
}

/* One far pair of the Loewner sum, by interpolation on the target side. The function
 *   x -> sum over the source box of log1p(delta_j / (d_j - x))
 * is analytic in x away from the source points and their roots. It is evaluated exactly at the Chebyshev
 * nodes of the target box and interpolated to the targets, which is accurate to the interpolation order
 * whatever the size of the shifts, where the expansion in powers of delta_j / (d_j - x) needs the shifts
 * small against the distance. A target box too close for that is split into its two children, and a leaf
 * that is still too close is summed directly. */
#define FMM_TGT_SEP 1.5
static void loewner_target(const fmm_plan_t *P, const double *delta, int lv, int b, int j0, int j1,
                           double slo, double shi, double dmax, double *out)
{
    const fmm_src_t *S = &P->src_d;
    int i0 = S->edge[lv][b], i1 = S->edge[lv][b + 1], mt = i1 - i0, i, j, k;
    double tlo, thi, dist;
    if (mt <= 0) return;
    tlo = P->d[i0]; thi = P->d[i1 - 1];
    dist = (slo > thi) ? (slo - thi) : (tlo - shi);
    if (mt > S->K && lv >= 2 && dist - dmax >= FMM_TGT_SEP * (thi - tlo) && dist > dmax) {
        const double *tn = S->tnode[lv] + (size_t)b * S->K;
        const double *L = S->lag[lv] + (size_t)S->K * i0;
        fmm_work_far += (long)(j1 - j0) * S->K + (long)mt * S->K;
        for (k = 0; k < S->K; k++) {
            double val = 0.0;
            const double *Lk = L + (size_t)k * mt;
            for (j = j0; j < j1; j++) {
                double dx = -(node_ref(S, lv, b, P->d[j], 0.0) + tn[k]);          /* d_j - x */
                if (P->lb && P->lb[j] != P->d[j])
                    val += log(fabs((P->lo[j] - (node_ref(S, lv, b, P->lb[j], 0.0) + tn[k])) / dx));
                else val += log1p(delta[j] / dx);
            }
            for (i = 0; i < mt; i++) out[i0 + i] += Lk[i] * val;
        }
    } else if (lv < S->levels && mt > S->K) {
        loewner_target(P, delta, lv + 1, 2 * b, j0, j1, slo, shi, dmax, out);
        loewner_target(P, delta, lv + 1, 2 * b + 1, j0, j1, slo, shi, dmax, out);
    } else {
        fmm_work_near += (long)mt * (j1 - j0);
        for (i = i0; i < i1; i++) {
            double acc = 0.0;
            for (j = j0; j < j1; j++) acc += lw_term(P, delta, j, i);
            out[i] += acc;
        }
    }
}

void fmm_loewner(fmm_plan_t *P, const double *delta, double *out)
{
    const fmm_src_t *S = &P->src_d;
    const fmm_pairs_t *Q = &P->pr_dd;
    int n = P->n, lv, b, k, i, j, t, ord;
    memset(out, 0, (size_t)n * sizeof(double));
    for (lv = 2; lv <= S->levels; lv++) {
        size_t stride = (size_t)S->nbox[lv] * S->K;
        if (Q->cnt[lv] == 0) continue;
        for (ord = 1; ord <= FMM_LOGTERMS; ord++)          /* all orders once per level */
            src_moments(S, lv, delta, ord, P->momlog + (size_t)(ord - 1) * stride);
        for (t = 0; t < Q->cnt[lv]; t++) {
            int b2 = Q->sb[lv][t], i0, i1, j0, j1;
            double tlo, thi, dmax = 0.0, dist;
            b = Q->tb[lv][t];
            i0 = S->edge[lv][b]; i1 = S->edge[lv][b + 1];
            j0 = S->edge[lv][b2]; j1 = S->edge[lv][b2 + 1];
            tlo = P->d[i0]; thi = P->d[i1 - 1];
            for (j = j0; j < j1; j++) if (fabs(delta[j]) > dmax) dmax = fabs(delta[j]);
            dist = (b2 > b) ? (S->blo[lv][b2] - thi) : (tlo - S->bhi[lv][b2]);
            /* The geometric part of the test is already in the plan. What is left depends on the shifts, so
             * it is checked here: the log1p expansion converges only while the largest shift in the source
             * box is well inside the distance to the target box, and the largest root's shift is bounded
             * only by rho times the sum of the weights, so it can exceed that. */
            /* ten terms of the expansion reach rounding only while the ratio is a few hundredths */
            if (dist > 0.0 && dmax <= 0.02 * dist) {
                const double *tn = S->tnode[lv] + (size_t)b2 * S->K;
                fmm_work_far += (long)(i1 - i0) * S->K * FMM_LOGTERMS;
                for (i = i0; i < i1; i++) {
                    double acc = 0.0, ref = node_ref(S, lv, b2, P->d[i], 0.0);
                    for (k = 0; k < S->K; k++) {
                        double dd = ref + tn[k], pw = dd, term;
                        for (ord = 1; ord <= FMM_LOGTERMS; ord++) {
                            term = P->momlog[(size_t)(ord - 1) * stride + (size_t)b2 * S->K + k] / pw;
                            acc += ((ord % 2) ? 1.0 : -1.0) / ord * term;
                            pw *= dd;
                        }
                    }
                    out[i] += acc;
                }
            } else {
                loewner_target(P, delta, lv, b, j0, j1, P->d[j0], P->d[j1 - 1], dmax, out);
            }
        }
    }
    for (t = 0; t < Q->ndir; t++) {
        int lv2 = S->levels, b2 = Q->ds[t], i0, i1, j0, j1;
        b = Q->dt[t];
        i0 = S->edge[lv2][b]; i1 = S->edge[lv2][b + 1];
        j0 = S->edge[lv2][b2]; j1 = S->edge[lv2][b2 + 1];
        fmm_work_near += (long)(i1 - i0) * (j1 - j0);
        for (i = i0; i < i1; i++) {
            double acc = 0.0;
            for (j = j0; j < j1; j++) if (j != i) acc += lw_term(P, delta, j, i);
            out[i] += acc;
        }
    }
{
        int lv2 = S->levels, nb = S->nbox[lv2];
        for (b = 0; b < nb; b++) {
            int i0 = S->edge[lv2][b], i1 = S->edge[lv2][b + 1], bb;
            if (i1 <= i0) continue;
            for (bb = b - 1; bb <= b + 1; bb++) {
                int j0, j1;
                if (bb < 0 || bb >= nb) continue;
                j0 = S->edge[lv2][bb];
                j1 = S->edge[lv2][bb + 1];
                fmm_work_near += (long)(i1 - i0) * (j1 - j0);
                for (i = i0; i < i1; i++)
                    for (j = j0; j < j1; j++) {
                        if (j == i) continue;
                        out[i] += lw_term(P, delta, j, i);
                    }
            }
        }
    }
}
