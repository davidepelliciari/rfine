# Changelog

## 0.1 (development)

- Step 1: optional level-stability criterion for the channel mask (`--mask-level`, off by default):
  masks channels whose level jumps between 0.2-s windows more than the rest of the band, after removing the
  part common to all channels. It finds gated or bursty interference that is weak in each channel (a few
  tenths of sigma) and invisible to the noise, kurtosis and outlier criteria. Per-channel level
  variability saved in the diagnostic `.npz` (`level_var`).
- Parallel execution: `--nproc N` in `rfi_pipeline.py` and in every step; the output does not depend on N.
  The random numbers (replacement noise, dithering) are now drawn per block (from the seed, the step and the
  block index), so the output differs from earlier versions only in the noise realisation.
- Faster serial code (about 2.3x on L-band data), with unchanged results: cache-sized element-wise passes,
  exact integer medians and sums for 8-bit data, no full-block copies in the step-3 veto, output spectrum of
  step 2 computed while writing.
- Renamed to **RFINE** (Radio-Frequency INterference Excision): repository `rfine`, Python
  package `rfine` (the old `frbclean` package is kept as a deprecated alias).
- Step 1: optional multi-pass channel mask (`--mask-passes`) and intermittent-RFI criterion
  (`--mask-pct`), both off by default; block statistics saved in the diagnostic `.npz`.
- Completeness campaigns: comparison searches with `rfifind` and IQRM (`STEPS=... presto iqrm ...`).
- `plot_dynspec.py`: `--lang en` for English labels.
- Step 4: level of each channel from the block mean, interpolated between blocks (no block steps).
- Step 3: peeling of disjoint impulses in a group, two-stage dispersion veto, region growing, local
  replacement level.
- `rfi_pipeline.py`: the whole pipeline with one command.
- First versions of steps 1–4, RFI survey, injector, completeness tools.
