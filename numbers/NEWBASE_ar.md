# AR baseline (Table 1 rows "AR", in-house)

- Model: an in-house self-supervised Retinex-style enhancer with 691 parameters. Its definition and weights
  are not distributed with this release.
- Training: zero-reference (self-supervised) on natural images; no paired low-light data was used, so it is
  listed with the reference-free methods in Table 1.
- Code path: `code/enhancers.py::ARArm` (input BGR uint8 -> RGB float [0,1], output clamped); `code/compare_methods.py`
  scores the float output with the same scorer as every other row (8-bit by rounding). Without the model files
  the arm is skipped and its rows are carried over from the recorded per-frame outputs in
  `numbers/compare_methods.json`, which is what the manuscript's table is generated from.
- No rectification, full frames on both benchmarks.
