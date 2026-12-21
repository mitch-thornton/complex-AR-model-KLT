// ---- header:begin ----
// File: c/klt_check.c
// Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
// Brief: Command-line check program for the C complex KLT
// Method: M. A. Thornton, arXiv:2611.11624.
// Version: 1.2.3 (2026-12-21)
// Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
// License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
// Copyright: Copyright (c) 2026 Mitchell A. Thornton
// ---- header:end ----
/* klt_check.c: build the exact KLT of a complex AR(p) window and print its eigenvalues and the log-likelihood
 * of a fixed test window, for comparison with the Python implementation (python/compare_c_python.py).
 * Usage: ./klt_check M sigma2 re_1 im_1 [re_2 im_2 ...]   for x_t = sum_k phi_k x_{t-k} + e_t, E|e|^2 = sigma2
 * Output: line 1 the log-likelihood of x_n = exp(i (0.3 n + 0.002 n^2)) + 0.5 exp(-0.7 i n), then the M
 * eigenvalues of the window covariance in ascending order, one per line. */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "arpkltc.h"

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    if (argc < 5 || (argc - 3) % 2) {
        fprintf(stderr, "usage: %s M sigma2 re_1 im_1 [re_2 im_2 ...]\n", argv[0]);
        return 2;
    }
    int M = atoi(argv[1]);
    double s2 = atof(argv[2]);
    int p = (argc - 3) / 2;
    double complex phi[64];
    for (int k = 0; k < p; k++) phi[k] = atof(argv[3 + 2 * k]) + I * atof(argv[4 + 2 * k]);
    arpkltc_t T;
    if (arpkltc_init(&T, phi, p, M, s2, 0, ARPKLTC_GENERATOR) != 0) {
        fprintf(stderr, "arpkltc_init failed\n");
        return 1;
    }
    double complex *x = malloc((size_t)M * sizeof(double complex));
    for (int n = 0; n < M; n++) x[n] = cexp(I * (0.3 * n + 0.002 * n * n)) + 0.5 * cexp(-0.7 * I * n);
    printf("%.17g\n", arpkltc_loglik(&T, x));
    double *mu = malloc((size_t)M * sizeof(double));
    for (int k = 0; k < M; k++) mu[k] = T.mu[k];
    qsort(mu, (size_t)M, sizeof(double), cmp);
    for (int k = 0; k < M; k++) printf("%.17g\n", mu[k]);
    free(mu);
    free(x);
    arpkltc_free(&T);
    return 0;
}
