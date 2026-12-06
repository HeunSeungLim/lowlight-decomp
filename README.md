Measurement code and per-frame numbers for the paper
"Pricing the Protocol and Decomposing the Residual in Extreme-Dark Image Enhancement".

code/            measurement, reproduction and audit scripts (numpy/torch; see docstrings)
numbers/         per-frame dumps every table and number in the paper is generated from
paper_tables/    the manuscript sources, the generators that turn numbers/ into the LaTeX rows and prose
                 macros, and the audit that checks every number printed in the compiled PDF against numbers/
figures/         generators of the figures (see figures/README.md)
additional_analyses/  analyses run after submission, with their own README, result files and checks;
                 nothing printed in the manuscript is generated there

The working reports under numbers/ (`*.md`), the log files and many code comments are written in Korean. Some
generators parse those reports, so they are kept as recorded.

Data: Sony sRGB SID in the processed form released with Retinexformer; LOL v1 eval15;
LOL v2 real and synthetic test sets. Weights: the authors' released checkpoints.
Metrics: PSNR/SSIM implemented independently in code/repro_measure.py; agreement with the
authors' implementations and scikit-image is reported in the paper. TF32 was disabled for
the multi-frame comparisons (it moves single-frame PSNR by about 0.004 dB).

The in-house model (row "AR (in-house)" of Table 1) is not distributed, and that row is reproduced only from
the recorded outputs in numbers/compare_methods.json. With the model files absent, code/compare_methods.py
leaves the arm out of the measurement and carries its recorded rows over into the dump it writes
(numbers/NEWBASE_ar.md).

## Added after the reviews (December 2026)

`additional_analyses/` holds the analyses run after the reviews. Its README gives every table and the script that
rebuilds it; the short version:

| Question | Result | Section in its README |
|---|---|---|
| Does the correction's precondition predict its effect on benchmarks with other saturation statistics? | On five further benchmarks (LOLv2-real largely re-splits LOL-v1) the precondition fails (training-reference saturation 20-54%, against 100% on Sony) and PSNR falls in all nine model-benchmark pairs (0.1-5.8 dB; seven with a 95% interval that excludes zero, the two Zero-DCE++ pairs not), as the sign rule predicts. The gain side of the sign rule still rests on Sony alone, and in the manuscript the sign was right in 7 of 10 pairs (the exceptions: Zero-DCE++ +3.0 dB and LightenDiffusion +0.2 dB on LOL-v1, where the precondition fails, and Zero-DCE++ -0.02 dB on Sony, where it holds). Of the other predictions written down beforehand, three of the first plan failed as stated (T2b: no loss where the reference saturates and a loss elsewhere; T3: multiplier ranked with the oracle gain; T5: training dispersion below test dispersion), and in the second plan T5 failed on SMID and T2 could not be decided on SDSD-outdoor; on SDSD-indoor even the five folders whose reference saturates lose 2.5 dB on average (interval -4.2 to -0.8). | (a), (d), (j) |
| How does the block fit change the error in each frequency band, per method? | With one gain per 16-pixel block, fitted to the reference as an oracle, it removes 23-66% of the low-frequency error energy in all 18 method-benchmark pairs of Table 1. High-frequency error energy falls in four pairs (by up to 5.3%) and rises in fourteen: by 9.9-49.7% for the four LOL-v1 methods with the lowest PSNR and by less than 5% in the other ten. With a bilinearly interpolated gain it falls in nine pairs, and for those four methods it still rises by 6.1-47.7%. | (b) |
| Is the global term a generalisation gap? | The test dispersion of the oracle global gain is at least twice the training dispersion in 5 of 11 model-benchmark pairs and not in the other 6 (a threshold set after the results had been seen); in four of those six the training dispersion is the larger (point estimates; of these four, a test of equal variances rejects only for CIDNet on LOLv2-real, p = 0.038 unadjusted, and it was not run for SMID). | (c), (j) |
| Does the prescribed multiplier follow the oracle gain? | On Sony, by frame counts without an interval, 70-82% of the frames the rule changes need brightening for Retinexformer, SNR-Net and LightenDiffusion, against about 50% of all frames; for Zero-DCE++ the share is at its base rate (21%), so about four in five frames the rule changes would need darkening. Scene by scene it is not shown for Retinexformer, the only Sony model given a scene-level interval: the rank correlation of multiplier and oracle gain is 0.33 with an interval that includes zero. Outside Sony the rule brightens more than the oracle in most changed frames for 12 of the 14 pairs of (d); over those 14 and the three pairs of (j), the rank correlations on changed frames run from -0.47 to +0.61. | (d), (j) |
| Is the short-exposure input less correlated with the reference than the output, in every band and exposure? | In all 33 band-exposure cells for Retinexformer and SNR-Net, in 31 of 33 for LightenDiffusion and in 7 of 33 for Zero-DCE++. | (e) |
| What does reference-mean rectification do to rankings? | It changes the order of 8 of 55 pairs of methods on LOL-v1 and 2 of 21 on Sony. On LOL-v1 the rectified score stays within 0.6 dB of the score after the oracle global gain and orders the eleven methods in the same way as that score; on Sony it is below that score for every method (by 0.12-1.39 dB) and orders one pair of methods differently. This comparison was made after the rankings had been seen. | (f) |
| The price of each protocol choice, pair by pair | A table for the 18 pairs: `additional_analyses/tab_protocol.txt`. | (f) |
| Do the error shares separate by how a method was trained? | Not in these data: on both benchmarks the global-share ranges of the paired-supervised group and of the unpaired, zero-reference or self-supervised group overlap (LOL-v1: 41.4-80.9% and 62.7-86.5%), and training type is confounded with PSNR level. Each of the seven methods run on both benchmarks has a larger global share on LOL-v1 than on Sony. | (g), `additional_analyses/tab_shares.txt` |

Terms are defined under "Definitions used throughout" in that README, and section (h) lists the corrections to the
manuscript. The plan for (a), which also covers T5 of (c), and the plan for (j) were written down before any result
of the correction on their new benchmarks had been seen; the amendment of the plan for (j) was appended while its
test runs were already under way, as (j) states. The record is our own (file hashes and local times). The plans
state what they cover, and everything else in that README was added without a plan written in advance. A third
benchmark of the first plan was dropped at its harness check, before any result of the correction. Section (i) and
the end of (j) state which results were recomputed by separately written scripts. A script rebuilds every table of
that README, though not this summary, from the result files and compares it cell by cell.

## Environment

The audit below was run, and exits with status 0, under Python 3.11.15 with NumPy 2.4.4. It needs `pdftotext`
(poppler; 24.02 here). The measurement and inference scripts were run with PyTorch 2.11.0 (cu128 build),
SciPy 1.17.1, OpenCV 5.0.0, Pillow 12.2.0 and Matplotlib 3.11.0.

The audit compares `paper_tables/evidence.json` with its regeneration byte for byte, and the last digit of a
floating-point sum is not the same in every Python/NumPy build. Under Python 3.13.9 with NumPy 2.2.6 three entries
of that file (`ceiling_margin0` at 0.04 s, `ceiling_margin0_unstable` at 0.04 s and `raw_unident_json` at 0.033 s)
differ in the last digit, and the audit exits with status 1 on that file while every macro and every table row
still matches. Use the versions above to reproduce the pass.

## Paths and environment variables

Run every script from the release root unless its docstring says otherwise.

    LLDATA              benchmark root; default `data`. The layout below it is the one Retinexformer's release
                        uses: `lowlight_model/data/...` and `lowlight_model/weights/...`
    LLCACHE             cached model outputs of Retinexformer on Sony (598 frames); default `cache`
    LLROOT              this release root; defaults to the root resolved from the script's own location
    LLMETHOD            receipts of the correction; default `numbers/method_260909`
    RETINEXFORMER_REPO  clone of the Retinexformer repository; default `third_party/Retinexformer`
    AR_INHOUSE_DIR      location of the in-house model, which is not distributed; default `weights`

Every path a script resolves is one of those variables or is relative to the script itself. Other third-party
repositories are expected under `third_party/<name>` at the release root. Path strings stored inside the receipts
are written with a literal `$LLDATA` prefix.

## Baselines run from released checkpoints

- code/newbase_{snrnet,llformer,gsad,lightendiff,uretinex,zerodcepp}.py run the released checkpoints (sources and
  settings in numbers/NEWBASE_*.md) and write float32 CHW RGB [0,1] caches that compare_methods.py reads
  (numbers/cache_<key>/<bench>/<id>.npy).
- The caches are not tracked here: the 15 LOL-v1 test outputs per method regenerate from the same scripts in a few
  minutes each, and the Sony caches (598 frames, about 3.4 GB per method) are regenerated by the same scripts as well.
  The intermediate `.npz` feature and control caches are not tracked either: each is rebuilt by the script that
  names it, from the benchmark and the model caches.

## The correction and its controls

code/method_260909/    the highlight-anchored correction, its controls and the diagnostics behind them
numbers/method_260909/ every JSON the paper's final-section numbers are generated from, with the `.log`
                       transcript of the run that produced it where one was kept

Key entries. `final_rule.py` applies the rule at q=99.9 to four Sony models and six LOL models with
scene bootstrap and Holm adjustment. `controls_v58.py` fits the oracle constant on the acting frames,
permutes the multipliers across those frames, and pairs the two by scene. `affine_oracle.py` fits the
whole-frame affine colour map that contains the global and per-channel gains. `concentration.py`
reports how the pooled gain falls when the best scenes are removed. `exposure_frame_means.py`,
`precond_transfer.py`, `qsweep_rule.py`, `robust_acting.py` and `shares.py` produce the remaining
final-section dumps. `tost_equivalence.json` records the equivalence resolution the paired comparison
supports.

Scale of the rule. The code holds images as floating point in [0,1] and multiplies each output by
`clip(1 / Q_q(y), 0.5, 2)` with q = 99.9, then rounds to 8 bits for scoring (`final_rule.py`). On the [0,255]
scale on which the manuscript defines its images, the same multiplier reads `255 / Q_q(y)`: the anchor is the
8-bit ceiling in both.

## Definitions behind the diagnostics

Structureless target (the control subtracted from every block oracle). For a frame with output y and reference
g, let p = a* y be the output after its oracle global gain and e = p - g its residual. A white Gaussian field of
the frame's size is drawn per colour channel from a generator seeded with 20260905, rescaled per channel to the
standard deviation of e, and subtracted from p to give the target g' = p - noise. The block fit of the same family
is then run on (y, g'), and its PSNR gain over the whole-frame fit on (y, g') is subtracted from the gain measured
on (y, g). The construction is in `code/compare_methods.py` (measure_bench), `code/diag_sid_lowfreq.py`
(the `white` control) and `code/diag_lolv1.py`.

Convolutional predictor of the block gain (`code/predict_gainfield.py`; recorded configuration and results in
`numbers/predict_gainfield.json`, report in `numbers/PREDICT_GAINFIELD.md`).
- Target: the 16-pixel block least-squares gain of the model output (one scalar per block, shared by the three
  channels), centred within each frame with the block weights, so that a zero prediction is exactly the
  whole-frame oracle gain. The frame is 512x960 and the target grid 32x60.
- Input: 12 channels, the short-exposure input frame (3) and the model output (3), each together with
  `log1p(255 x) / 5.545` of itself, standardised with channel statistics taken from training scenes only.
- Architecture: six stride-2 stages of two 3x3 convolution blocks (convolution, GroupNorm with 8 groups, SiLU)
  with 32, 48, 64, 96, 128 and 160 channels, down to 1/64; a two-layer global-context MLP on the pooled 1/64
  features, added back to them; two fusion blocks (nearest-neighbour upsampling and concatenation with the
  1/32 and 1/16 features); a 3x3 block to 64 channels and a zero-initialised 1x1 convolution to one channel at
  1/16. 1.558 M parameters.
- Training: AdamW, learning rate 3e-4 on a one-cycle schedule, weight decay 1e-4, 40 epochs, batch 8, squared
  error weighted by each block's output energy, random horizontal and vertical flips, bfloat16 autocast,
  seed 20260905. The epoch is chosen on the inner-validation scenes.
- Split by scene: training on the scenes with prefix 0 (161 scenes, 1865 frames), model selection on prefix 2
  (20 scenes, 234 frames), evaluation on prefix 1 (50 scenes, 598 frames, the test split of the paper).
- Criterion fixed before the run: failure if R^2 < 0.10 or the gain on the output is below 0.15 dB.
  Controls: the same training with labels reassigned across scenes, and a single-batch overfit (R^2 0.87 after
  400 iterations).

Controlled validation and reanalysis.
- `code/audit_diagnostic_controls.py` writes `paper_tables/evidence/diagnostic_controls.json`: known
  perturbations (global gain, channel gains, a smooth spatial gain, high-band attenuation, a reversible circular
  shift) applied to the 50 Sony test references, CPU only. Run it from the release root with `LLDATA` set.
- `code/audit_v45_reanalysis.py --root <stage> --stage all` is the reanalysis runner. It expects a staged
  directory with `data/short_sid2`, `data/long_sid2`, `code/RetinexFormer_arch.py`, `code/SID.pth` and writes
  `cache/` and `evidence/{inference,frame_stats,control_rows,summary}.json` there. Its outputs are shipped as
  `paper_tables/evidence/reanalysis/{frame_stats,control_rows,summary}.json`; `donor_summary.json` is the
  controls section of `summary.json`.
- `code/audit_v45_reanalysis_validity.py --frame-stats paper_tables/evidence/reanalysis/frame_stats.json
  --output <file>` reproduces `summary_validity.json` from the shipped frame statistics.
- `code/audit_v45_reanalysis_check.py --root <stage>` rechecks the reduction on real frames (it needs the staged
  cache), and `code/refute_v45_reanalysis_math.py` runs synthetic tests of the same mathematics and an
  arithmetic audit of the shipped statistics.
- `python paper_tables/audit_current_claims.py` recomputes the claim-linked quantities from those statistics.

`diagnostic_controls.json` records the SHA-256 of the script that wrote it, of `code/diag_sid_failure.py` and of
`numbers/diag_sid_failure.json`. The shipped file was written by the released script in the environment above, and
the three hashes are those of the released files.

## Audit and manuscript

`paper_tables/` carries the compiled `main.pdf` together with the sources that build it, so the audit runs with
no further inputs:

    python paper_tables/audit_paper_numbers.py

It extracts every number printed in the PDF and matches it against the receipts, and reports how wide
its own acceptance windows are, so a reader can judge how much a match is worth. It separates values matched
against measurement dumps from values that match only a generated LaTeX file, and reports the second count,
because a printed value cross-checked against its own generated copy is not independently verified. Beyond that
pool check it re-runs the six generators in a copy and compares, with no tolerance, every macro the manuscript
uses and every generated table row, so a printed number that the generators do not produce from the receipts
fails; it verifies the dump hash a receipt records, so editing that dump and its printed value together fails
unless the recorded hash is updated with them; and a missing receipt or a generator that cannot run is a failure
rather than a skip.

What the audit does not establish. It compares what is printed with what the generators produce from the
receipts. It does not check that a generator computes the right quantity, and a change applied consistently to
a receipt, its generator and every value derived from it passes. `paper_tables/_isolation_test.py` is a stricter
check written for a self-contained bundle in which every receipt sits beside the audit in one directory; run in
this release it reports the receipts it reaches through `numbers/`, which is the layout documented above, so it
is that bundle's test and not this release's. Four channels are outside the isolation test as well: os.open,
os.stat, os.listdir and non-Python child processes, which is recorded in the test file itself.

Rebuilding the PDF needs `pdflatex` and `bibtex` and nothing else:

    cd paper_tables && pdflatex main && bibtex main && pdflatex main && pdflatex main

## Third-party material

`figures/P1_input.png`, `P2_output.png` and `P3_gt.png` are derived from one frame of the SID dataset (Chen et
al., "Learning to See in the Dark", CVPR 2018) in the processed form released with Retinexformer, and the figure
PDFs show frames of SID and of LOL (Wei et al., "Deep Retinex Decomposition for Low-Light Enhancement", BMVC
2018). They are included to make the figures reproducible; the datasets themselves are not redistributed.
`paper_tables/spconf.sty` and `paper_tables/IEEEbib.bst` are the conference's LaTeX template files.
