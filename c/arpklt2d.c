// ---- header:begin ----
// File: c/arpklt2d.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: C implementation: separable two-dimensional real KLT
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* arpklt2d.c: the separable two-dimensional transform, the Kronecker product of two one-dimensional
 * transforms. The axes are independent, so each pass parallelizes over the lines it transforms.
 * Copyright (c) 2026 Mitchell A. Thornton. SPDX-License-Identifier: MIT. */
#include "arpklt.h"

#include <stdlib.h>
#include <string.h>

int arpklt2d_init(arpklt2d_t *T, const double *phi1, int p1, int M1,
                  const double *phi2, int p2, int M2, double sigma2)
{
    return arpklt2d_init_opt(T, phi1, p1, M1, phi2, p2, M2, sigma2, ARPKLT_CORE_AUTO);
}

int arpklt2d_init_opt(arpklt2d_t *T, const double *phi1, int p1, int M1,
                      const double *phi2, int p2, int M2, double sigma2, int core_mode)
{
    arpklt_opts_t o;
    arpklt_opts_default(&o);
    o.core_mode = core_mode;
    return arpklt2d_init_with(T, phi1, p1, M1, phi2, p2, M2, sigma2, &o);
}

int arpklt2d_init_with(arpklt2d_t *T, const double *phi1, int p1, int M1,
                       const double *phi2, int p2, int M2, double sigma2, const arpklt_opts_t *o)
{
    int rc;
    memset(T, 0, sizeof(*T));
    T->M1 = M1; T->M2 = M2;
    if ((rc = arpklt_init_with(&T->a0, phi1, p1, M1, sigma2, o)) != 0) return rc;
    if ((rc = arpklt_init_with(&T->a1, phi2, p2, M2, 1.0, o)) != 0) { arpklt_free(&T->a0); return rc; }
    T->buf = (double *)malloc((size_t)M1 * M2 * sizeof(double));
    return T->buf ? 0 : -2;
}

void arpklt2d_free(arpklt2d_t *T)
{
    if (!T) return;
    arpklt_free(&T->a0);
    arpklt_free(&T->a1);
    free(T->buf);
    memset(T, 0, sizeof(*T));
}

/* Rows first with the second axis, then columns with the first, matching the Python reference. */
void arpklt2d_analysis(arpklt2d_t *T, const double *x, double *c)
{
    int M1 = T->M1, M2 = T->M2, i, j;
    double *y = T->buf;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i = 0; i < M1; i++) arpklt_analysis(&T->a1, x + (size_t)i * M2, y + (size_t)i * M2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(i)
#endif
    for (j = 0; j < M2; j++) {
        double *col = (double *)malloc((size_t)2 * M1 * sizeof(double));
        double *out = col + M1;
        for (i = 0; i < M1; i++) col[i] = y[(size_t)i * M2 + j];
        arpklt_analysis(&T->a0, col, out);
        for (i = 0; i < M1; i++) c[(size_t)i * M2 + j] = out[i];
        free(col);
    }
}

void arpklt2d_synthesis(arpklt2d_t *T, const double *c, double *x)
{
    int M1 = T->M1, M2 = T->M2, i, j;
    double *y = T->buf;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) private(i)
#endif
    for (j = 0; j < M2; j++) {
        double *col = (double *)malloc((size_t)2 * M1 * sizeof(double));
        double *out = col + M1;
        for (i = 0; i < M1; i++) col[i] = c[(size_t)i * M2 + j];
        arpklt_synthesis(&T->a0, col, out);
        for (i = 0; i < M1; i++) y[(size_t)i * M2 + j] = out[i];
        free(col);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (i = 0; i < M1; i++) arpklt_synthesis(&T->a1, y + (size_t)i * M2, x + (size_t)i * M2);
}
