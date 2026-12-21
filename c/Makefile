# ---- header:begin ----
# File: c/Makefile
# Project: complex-AR-model-KLT: exact Karhunen-Loeve transforms of complex autoregressive windows
# Brief: Build of the C library check program and the C/Python cross-check
# Method: M. A. Thornton, arXiv:2611.11624.
# Version: 1.2.3 (2026-12-21)
# Author: Mitchell A. Thornton <mitch@smu.edu>, ORCID 0000-0003-3559-9511
# License: SPDX-License-Identifier: MIT. Covers copyright only and grants no patent rights; see PATENTS.md.
# Copyright: Copyright (c) 2026 Mitchell A. Thornton
# ---- header:end ----
# Build the C implementation of the complex (and real) exact KLT and the cross-check program.
#   make            build klt_check (optimized, single threaded)
#   make check      compare klt_check with the Python implementation (needs python3 and NumPy)
#   make clean
CC     ?= cc
CFLAGS ?= -O3 -ffp-contract=off -Wall -Wextra
LDLIBS  = -lm
SRC     = arpklt.c arpklt2d.c fastdct.c fmmcauchy.c arpkltmod.c arpkltc.c arpkltcmod.c

all: klt_check

klt_check: klt_check.c $(SRC) *.h
	$(CC) $(CFLAGS) -o $@ klt_check.c $(SRC) $(LDLIBS)

check: klt_check
	cd .. && python3 python/compare_c_python.py

clean:
	rm -f klt_check

.PHONY: all check clean
