# complex-AR-model-KLT manual

This manual covers installation, the library in Python and C, every experiment script with its inputs and outputs,
the figure scripts, the result files, and the cross-check between the two implementations. The theory is in
M. A. Thornton, "Karhunen-Loeve Transforms of Autoregressive Windows Based on Matched Symmetry Groups,"
arXiv:2611.11624 (2026); theorem and proposition numbers in the source comments refer to that paper.

## 1. Installation

Python 3.10 or later with NumPy, SciPy and Matplotlib:

```bash
python3 -m pip install -r python/requirements.txt
```

The results in `results/` were produced with Python 3.13.12 and NumPy 2.5.1 on an Apple M3 Max (macOS 15.3). The C
code needs a C99 compiler with complex arithmetic and links only against libm:

```bash
make -C c            # builds c/klt_check
make -C c check      # compares the C and Python implementations (section 6)
```

All commands below are run from the repository root.

## 2. Conventions

- **Model.** A window x = (x_0, ..., x_{M-1}) of the stationary process x_t = phi_1 x_{t-1} + ... + phi_p x_{t-p} + e_t,
  with e_t circular complex white Gaussian noise of variance sigma^2. The library takes the coefficients phi. The
  experiment scripts fit and store the coefficients a of A(z) = 1 + a_1 z^{-1} + ... + a_p z^{-p}, so phi = -a.
- **Basis.** For a unitary basis U with the basis vectors as rows, the analysis is c = U x. The library returns the
  coefficients and their variances `mu` in the same order.
- **Margins.** A margin is a difference of mean held-out log-likelihood per sample, in nats, between the Gaussian
  model of the exact KLT and the diagonal model a fixed basis induces (Fourier or DCT-II). Its prediction is
  D(R || K_U) / M for the fitted covariance R, where K_U is the moment-matched diagonal model of basis U.
- **Coding.** At high resolution a margin of delta nats per sample is an excess distortion of 4.34 delta dB at equal
  rate, or delta / ln 2 bits per complex sample at equal distortion. "Empirical" coder values use the coefficient
  variances measured on held-out windows in the Gaussian high-resolution formula; "coder" values come from coding the
  held-out windows (reverse water-filling on the model variances, uniform quantizers on the real and imaginary parts,
  empirical entropy of the quantizer indices with the Miller-Madow correction). Negative values mean less distortion
  than the Fourier coder.

## 3. The library

### 3.1 Python

`python/arpkltc.py`, complex windows:

```python
import arpkltc
T = arpkltc.FastKLTC(phi, M, sigma2=1.0, force_general=False, stage_form='dense', design='dense')
c = T.analysis(x)          # U^H x, ordered as T.mu
x = T.synthesis(c)         # U c
ll = T.loglik(x)           # exact log-likelihood of a circular complex Gaussian window
U = T.basis()              # the basis as a matrix (for checks; O(M^2))
T.mu, T.lam                # covariance eigenvalues; eigenvalues of sigma^2 Q in the same order
```

For real coefficients the real construction (parity fold, DCT-II and DCT-IV cores, p Cauchy stages per branch) is used
on the real and imaginary parts; `force_general=True` takes the complex route instead. For complex coefficients the
transform is a DFT core followed by at most 2p Hermitian rank-one (Cauchy) stages. `stage_form` selects how the stages
are held: `'dense'` (O(pM^2) memory), `'generator'` (O(pM) memory, same arithmetic) or `'fmm'` (generators with a fast
multipole evaluation, O(KM log M) per stage). Helpers: `covariance(phi, M, sigma2)`, `autocovariance`, `dft_grid`,
`symbol_range`, `accuracy_estimate`, and `FastKLTC2D` for separable two-dimensional windows. The constructor requires
M > 2p.

`python/arpklt.py` is the real-window transform (`FastKLT(phi, M, sigma2, core='fast', stage_form=...)`); `cauchy.py`
holds the rank-one stages in generator form and `fmm.py` their fast multipole evaluation.

### 3.2 C

`c/arpkltc.h` declares the complex transform:

```c
arpkltc_t T;
arpkltc_init(&T, phi, p, M, sigma2, /*force_general=*/0, ARPKLTC_GENERATOR);   /* 0 on success */
arpkltc_analysis(&T, x, c);     /* c = U^H x, ordered as T.mu */
arpkltc_synthesis(&T, c, x);    /* x = U c */
double ll = arpkltc_loglik(&T, x);
arpkltc_free(&T);
```

`form` is `ARPKLTC_DENSE`, `ARPKLTC_GENERATOR` or `ARPKLTC_FMM`; orders up to 64 are supported. `c/arpklt.h` declares
the real transform, and `arpkltcmod.h` and `arpkltmod.h` the model classes built on the same machinery (moving-average,
ARMA and integrated windows). `c/klt_check.c` is a minimal program that builds a transform from coefficients given on
the command line and prints the log-likelihood of a fixed test window and the eigenvalues.

The C sources are the same library version as the Python modules. The experiments in section 4 call the Python
implementation; section 6 shows that the two agree to rounding on the models used.

## 4. Experiments

Run times are those of the runs in `results/` on the machine of section 1.

### 4.1 Checks of the border structure (no data)

`python/check_props_v1.py [--quick] [--out results]` checks on exact model covariances, for a complex AR(3), a complex
AR(1) and a real AR(2) model at M from 16 to 512: that the precision departs from its circulant counterpart only on the
four p x p corner blocks with rank 2p; that the divergence of the circulant model equals the sum over the 2p border
eigenvalues, with the closed form at p = 1; the floor log det Re R - log det R that every real orthogonal basis concedes
on complex data, its limit J and the excess of the DCT-II over it; and the DCT-II diagonalization of a symmetric
Toeplitz matrix plus its Hankel partner. Writes `synthetic_checks_v1.json` (about 1 s).

`python/make_structure_figure_v1.py` draws the corner support and singular values of the departure for a complex AR(3)
window of length 48 (`figures/fig_structure.pdf`, `results/structure_v1.json`).

### 4.2 RADIal fast-time windows

All four scripts read one RADIal sequence in place (`--zip`, see `docs/DATA.md`), take the first 8 frames, every 8th
fast-time window of 512 samples, and fit on frames 1 to 4 and score on frames 5 to 8. `--library python` points them
at the Python library; the exact KLT built by the library is checked against a dense eigendecomposition, which is used
instead where the library's eigenvalues fall outside a tolerance of 1e-6.

| script | what it measures | output | time |
|---|---|---|---|
| `run_radar_orders_v1.py` | margins over the Fourier basis and the DCT-II, measured and predicted, for AR orders 1 to 64; the real-basis floor and J at each order; the order selected by held-out likelihood | `radar_orders_v1.json` | 71 s |
| `run_radar_window_v1.py` | the same at window lengths 16 to 512, with the model refitted and the order reselected at each length | `radar_window_v1.json` | 81 s |
| `run_radar_rd_v2.py` | transform coders (exact KLT of the fitted model, DFT, DCT-II, sample-covariance eigenbasis) at the selected order: rate and distortion curves, gaps against the KLT and the Fourier coder, empirical and model predictions; the fitted spectrum, its mirror and their average | `radar_rd_v2.json` | 5 s |
| `diagnose_rd_v1.py` | why the model-KLT coder trails the Fourier coder on these windows: fit on the held-out windows, receiver means removed, 8 or 16 samples trimmed at each end, orders 1 to 16; impropriety, power of the mean window, edge power profile, distance between the halves, sorted coefficient variances, Hann periodogram | `rd_diag_v1.json` | 34 s |

```bash
python3 python/run_radar_orders_v1.py --zip "$RADIAL_ZIP" --library python --out results
python3 python/run_radar_window_v1.py --zip "$RADIAL_ZIP" --library python --out results
python3 python/run_radar_rd_v2.py     --zip "$RADIAL_ZIP" --library python --out results
python3 python/diagnose_rd_v1.py      --zip "$RADIAL_ZIP" --out results/rd_diag_v1.json
```

`run_radar_rd_v2.py --synthetic` runs the coding experiment on a synthetic complex AR(3) source instead, as a check of
the high-resolution prediction where the model is exact.

### 4.3 Synthetic radar scenes

`python/synth_radial_v1.py [--psd results/rd_diag_v1.json] [--rows 2048] [--seed 7] [--orders ...] [--variants ...]`
generates fast-time windows of point scatterers (a generic radar scene, and with `--psd` a clean stationary scene with
the periodogram of the RADIal windows), clean and with one impairment at a time (scene moving between the fitting and
held-out windows, fixed-phase leakage, a start-of-window transient, I/Q imbalance, per-frame mean removal) and all
together, selects the order by held-out likelihood and compares the coders as in 4.2. Writes `synth_rd_v1.json`
(149 s). `python/report_rd_diag_v1.py` writes `results/RD_DIAGNOSIS.md` from `rd_diag_v1.json` and `synth_rd_v1.json`.

### 4.4 IPIX sea clutter, slow time

`python/run_ipix_v1.py --dir "$IPIX_DIR" [--Ms 64,128,256,512] [--orders ...] [--coder-M 256]` reads the fourteen
Dartmouth staring files (`docs/DATA.md`), keeps the clutter cells of the HH and VV channels, cuts the slow-time
sequence of each cell into windows of M pulses alternating between fitting and held-out use, selects the order by
held-out likelihood (orders up to 64 and below M/4), and measures the margins over the Fourier basis and the DCT-II
(measured and predicted), the empirical coder values, the measured coders at `--coder-M`, and at that length a
first-half/second-half split. Writes `ipix_v1.json` (207 s for 14 files, 2 polarizations, 4 window lengths).

`python/make_ipix_figure_v2.py` then draws the per-case figure `figures/fig_ipix.pdf` from `ipix_v1.json`: at the coder
window length (M = 256), one point per file and polarization, (a) the measured margin over the Fourier basis against
its prediction, with two standard errors, and (b) the measured coder on the exact KLT relative to the Fourier coder
(median over 2, 3 and 4 bits per complex sample) against the model value. It also writes `ipix_figure_stats_v1.json`
(counts above the diagonal and below zero, medians, and correlations of measured against predicted values) and prints
its contents. In the reference run: 24 of 28 margins above their predictions, 23 of 28 coders below the Fourier coder,
median -0.59 dB, correlations 0.998 (log margins) and 0.908 (coder).

### 4.5 Everything at once

`reproduce.sh` runs 4.1 to 4.4 and redraws the figures. Steps can be chosen: `bash reproduce.sh checks`, `radial`,
`ipix`, `figures`, or `all` (default). The RADIal and IPIX steps need `RADIAL_ZIP` and `IPIX_DIR`.

## 5. Figures

Figures by experiment: 4.1 `fig_structure.pdf`; 4.2 `fig_spectrum_gap.pdf`, `fig_window_law.pdf` and
`fig_rate_distortion.pdf`; 4.4 `fig_ipix.pdf`. Each is drawn from the result files alone, so the figures can be redrawn
without the data.

| script | input | output |
|---|---|---|
| `make_window_figure_v1.py` | `radar_window_v1.json` | `fig_window_law.pdf`: margins over the Fourier basis and the DCT-II against window length, measured with two standard errors and predicted |
| `make_rd_figures_v3.py` | `radar_rd_v2.json` | `fig_spectrum_gap.pdf`: fitted spectrum, mirror and even part, with the Jensen integrand whose area is 2J; `fig_rate_distortion.pdf`: the DCT-II coder over the Fourier coder against rate, with the model value (the model-KLT coder is in the result file but not drawn) |
| `make_structure_figure_v1.py` | none | `fig_structure.pdf` |
| `make_ipix_figure_v2.py` | `ipix_v1.json` | `fig_ipix.pdf`: at the coder window length (M = 256), one point per file and polarization; (a) measured against predicted margin over the Fourier basis with two standard errors, log axes; (b) measured exact-KLT coder over the Fourier coder (median over 2 to 4 bits) against the model value, dB. Also writes `ipix_figure_stats_v1.json` and prints its contents |

Legends are drawn below the axes.

## 6. Cross-check of the C and Python implementations

```bash
make -C c check     # runs python/compare_c_python.py
```

For a complex AR(1) and AR(2) model and the AR(3) model fitted to the RADIal windows (read from `results/radar_rd_v2.json`),
at M = 64 and 512, the script compares the eigenvalues and the exact log-likelihood of a fixed test window between
`c/klt_check` and `arpkltc.FastKLTC`, and both against a dense eigendecomposition. In the reference environment the
largest relative difference between C and Python was 8.0e-15.

## 7. Result files

Every file holds a `meta` block (script, date, run time, NumPy version, host type) and the settings used.

| file | main fields |
|---|---|
| `radar_orders_v1.json` | `rows`: per order, measured and predicted margins over DFT and DCT-II with standard errors, real-basis floor and J; `best_order` |
| `radar_window_v1.json` | per window length, the same at the selected order |
| `radar_rd_v2.json` | `curves` (rate, distortion in dB) per coder; `gaps_db`, `gaps_vs_dft_db` at 1 to 4 bits; `highrate_bits`; `empirical_gm_db`; `predicted`; `spectrum`; fitted `coef_re`, `coef_im`, `var` |
| `rd_diag_v1.json` | `checks` (baseline, in_sample, mean_removed, trim8, trim16), `orders`, `improper`, `mean_share`, `edge_profile`, `halves_lsd_db`, `profile`, `psd` |
| `synth_rd_v1.json` | `variants`: per scene and impairment, selected order, coder comparison at that order and at p = 3, variance profile |
| `ipix_v1.json` | `rows`: per file, polarization and window length, clutter cells, phase imbalance removed, selected order, `margins`, `emp_db`, `model_db`, `coder_db` (at `coder_M`), `halves_emp_db` |
| `synthetic_checks_v1.json`, `structure_v1.json` | the checks of 4.1 |
| `ipix_figure_stats_v1.json` | per-case statistics behind `fig_ipix.pdf`: counts above the diagonal and below zero, medians, correlations of measured against predicted values |

## 8. Notes

- The complex Cauchy cascade loses eigenvalue accuracy as the order grows; the RADIal scripts check the library basis
  against a dense eigendecomposition at every order and use the dense basis where the tolerance is exceeded. The
  result files record which was used.
- The radar's own range transform applies a Hamming taper, which is not orthonormal and so does not enter the
  likelihood comparison; the unitary DFT stands in for it.
- The RADIal and IPIX scripts read the data in place and write only into the output folder.
