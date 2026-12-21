# Recorded data sets

The experiments on recorded data use two public radar data sets. Neither is redistributed here. The result files in
`results/` hold only statistics computed from them (fitted model coefficients, likelihoods, variances, spectra), from
which the figures can be redrawn without the data.

## RADIal: 77 GHz automotive radar, fast time

- **What it is.** Two hours of raw data from synchronized automotive sensors (camera, laser scanner and a
  high-definition FMCW radar with 12 transmitting and 16 receiving antennas), recorded in city, highway and countryside
  driving, with the radar stored as raw analog-to-digital (ADC) samples.
- **Where.** https://github.com/valeoai/RADIal (dataset description, download link and the DBReader library). Access
  to the raw data has changed over time; the repository's news section gives the current download route.
- **Citation.** J. Rebut, A. Ouaknine, W. Malik and P. Perez, "Raw High-Definition Radar for Multi-Task Learning," in
  *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 17021-17030,
  doi:10.1109/CVPR52688.2022.01651. Preprint: https://arxiv.org/abs/2112.10646

```bibtex
@inproceedings{rebut2022radial,
  title     = {Raw High-Definition Radar for Multi-Task Learning},
  author    = {Rebut, Julien and Ouaknine, Arthur and Malik, Waqas and P{\'e}rez, Patrick},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {17021--17030},
  year      = {2022},
  doi       = {10.1109/CVPR52688.2022.01651}
}
```

- **File used.** One raw sequence, `RECORD@2020-11-21_13.42.18.zip`, read in place from the zip archive (the scripts
  read the four `radar_ch*.bin` streams inside it). The first 8 frames are used: frames 1 to 4 to fit, frames 5 to 8
  held out, every 8th fast-time window (one window per chirp and receiver, 512 samples).
- **How the scripts find it.** Pass `--zip /path/to/RECORD@2020-11-21_13.42.18.zip` to the RADIal scripts, or set
  `RADIAL_ZIP` for `reproduce.sh`.

## IPIX: X-band sea clutter, slow time

- **What it is.** Coherent sea-clutter recordings of the McMaster University IPIX radar (X band, 9.39 GHz, pulse rate
  1 kHz, dual polarization), recorded at Osborne Head, Nova Scotia, in November 1993 (the Dartmouth database). Each
  staring file holds 131072 pulses at each of 14 range cells, in HH, HV, VH and VV, in netCDF classic format.
- **Where.** https://soma.ece.mcmaster.ca/ipix/ (home page), and
  https://soma.ece.mcmaster.ca/ipix/dartmouth/datasets.html (the downloadable files, about 16 MB each, with the range
  cells that hold the floating target in each file).
- **Terms.** The database asks that publications based on the data reference the website and that its maintainers be
  informed of results.
- **Citation.** The IPIX radar sea clutter database, Adaptive Systems Laboratory, McMaster University,
  https://soma.ece.mcmaster.ca/ipix/ (Dartmouth database, Osborne Head, Nova Scotia, November 1993).

```bibtex
@misc{ipixdb,
  author       = {{Adaptive Systems Laboratory, McMaster University}},
  title        = {The {IPIX} Radar Sea Clutter Database},
  howpublished = {\url{https://soma.ece.mcmaster.ca/ipix/}},
  note         = {Dartmouth database, Osborne Head, Nova Scotia, November 1993}
}
```

- **Files used.** The fourteen staring files listed on the download page:

| file number | file name | target cells (primary; secondary) |
|---|---|---|
| 17 | 19931107_135603_starea.cdf | 9; 8 to 11 |
| 18 | 19931107_141630_starea.cdf | 9; 8 to 11 |
| 19 | 19931107_145028_starea.cdf | 8; 7 to 9 |
| 25 | 19931108_213827_starea.cdf | 7; 6 to 8 |
| 26 | 19931108_220902_starea.cdf | 7; 6 to 8 |
| 30 | 19931109_191449_starea.cdf | 7; 6 to 8 |
| 31 | 19931109_202217_starea.cdf | 7; 6 to 9 |
| 40 | 19931110_001635_starea.cdf | 7; 5 to 8 |
| 54 | 19931111_163625_starea.cdf | 8; 7 to 10 |
| 280 | 19931118_023604_stareC0000.cdf | 8; 7 to 10 |
| 283 | 19931118_035737_stareC0000.cdf | 10; 8 to 12 |
| 310 | 19931118_162155_stareC0000.cdf | 7; 6 to 9 |
| 311 | 19931118_162658_stareC0000.cdf | 7; 6 to 9 |
| 320 | 19931118_174259_stareC0000.cdf | 7; 6 to 9 |

  The experiment uses the like-polarized channels (HH, VV) of the cells outside the target cells and one guard cell on
  either side, read as the database's MATLAB loader `ipixload.m` does in its `auto` mode (unsigned samples; I and Q
  centred and scaled; phase imbalance removed).
- **How the scripts find them.** Put the files in one folder and pass `--dir /path/to/folder` to
  `python/run_ipix_v1.py`, or set `IPIX_DIR` for `reproduce.sh`. The files are read with `scipy.io.netcdf_file`; no
  netCDF library is needed.
