# complex-AR-model-KLT

Exact Karhunen-Loeve transform (KLT) of a window of a stationary complex autoregressive (AR) process, built from the
discrete Fourier transform and a correction of rank 2p on the border coordinates, together with the experiments that
measure how much likelihood and coding performance a Fourier basis and a real (cosine) basis give up on complex
windows, on synthetic models and on two recorded radar data sets.

The method is described in

> M. A. Thornton, "Karhunen-Loeve Transforms of Autoregressive Windows Based on Matched Symmetry Groups,"
> arXiv:2611.11624, 2026. https://arxiv.org/abs/2611.11624

## What is here

| folder | contents |
|---|---|
| `python/` | the transform (`arpkltc.py` for complex windows, `arpklt.py` for real windows, with `cauchy.py` and `fmm.py` for the rank-one stages), the experiments, and the scripts that draw the figures |
| `c/` | the C implementation of the same library version, with a cross-check program against the Python implementation |
| `results/` | the result files of the runs reported in `docs/MANUAL.md` (JSON), from which every figure can be redrawn without the data |
| `figures/` | the figures drawn from those result files |
| `docs/` | `MANUAL.md` (installation, library use, every experiment, result files) and `DATA.md` (where to obtain the two recorded data sets) |

## Quick start

```bash
git clone https://github.com/mitch-thornton/complex-AR-model-KLT.git
cd complex-AR-model-KLT
python3 -m pip install -r python/requirements.txt
python3 python/check_props_v1.py --quick --out out    # checks of the border structure, a few seconds
python3 python/make_window_figure_v1.py               # redraw the figures from results/
python3 python/make_rd_figures_v3.py
python3 python/make_structure_figure_v1.py
python3 python/make_ipix_figure_v2.py
make -C c && make -C c check                          # build the C library and compare it with Python
```

A transform in three lines of Python:

```python
import numpy as np, sys; sys.path.insert(0, 'python')
import arpkltc
T = arpkltc.FastKLTC(np.array([0.9 * np.exp(0.5j)]), 256)    # x_t = phi_1 x_{t-1} + e_t, window of 256
c = T.analysis(np.random.randn(256) + 1j * np.random.randn(256))   # coefficients; T.mu holds their variances
```

To rerun the experiments on the recorded data, obtain the data as described in `docs/DATA.md` and run

```bash
RADIAL_ZIP=/path/to/RECORD@2020-11-21_13.42.18.zip IPIX_DIR=/path/to/Dartmouth-1993/data bash reproduce.sh
```

## Citing

If you use this code, please cite the paper above. `CITATION.cff` gives the citation in machine-readable form. If you
use the recorded data, cite the data sets as `docs/DATA.md` describes.

## License and patents

The code is released under the MIT license (`LICENSE`). The license covers copyright only. Portions of the methods are
protected by patents held by Clearpoint Research, LLC; see `PATENTS.md`.

## Contact

Mitchell A. Thornton, mitch@smu.edu, ORCID 0000-0003-3559-9511
