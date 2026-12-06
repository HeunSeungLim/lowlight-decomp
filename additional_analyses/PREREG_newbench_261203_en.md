# Anchor precondition check on new benchmarks: pre-registration

Translation; the Korean file `PREREG_newbench_261203.md` is the frozen original. The copy of it in this folder
carries seven bracketed placeholders in five lines (see "The plan." in section (a) of the README of this folder), and the translation
follows that copy line by line. Directory names such as `repro/` and `method_260909` are those of the working
tree at the time; in this release they are `numbers/` and `numbers/method_260909`.

Written: 2026-12-03, before seeing a single anchor result on the benchmarks below.
Comments addressed: [comment A] (an independent benchmark whose references saturate differently), [comment B] (predictive power of the precondition), [comment C] (train-versus-test dispersion of the gain, on other models).

## 1. Scope (fixed)

Three benchmarks:
- LOLv2-real: 689 training references, 100 test pairs.
- LOLv2-syn: 900 training references, 100 test pairs.
- Sony-Total-Dark (the Sony rendition on the CIDNet side, an sRGB conversion without gamma): 161 training scenes, 50 test scenes with 598 frames.

Why these: they are sets the manuscript already names (the two LOL v2 sets, the other rendition of Sony), and the data and the authors' released weights are at hand locally.
There is no record of the anchor having been run on these three (checked by grep: in method_260909 and code, v2 is mentioned only in the citation receipts and the reproduction scripts).

Models: every one whose released weights are still at hand locally.
- Retinexformer: LOL_v2_real.pth, LOL_v2_synthetic.pth.
- CIDNet: for real, best_PSNR (alpha 0.80, the authors' recommended setting) is the main setting; for syn, wo_perc is the main setting; for Sony-Total-Dark, SID.pth.
  The remaining released variants (best_SSIM and w_perc for real, and the runs at alpha 1.0; w_perc for syn) are all reported as secondary.
- Zero-DCE++: Epoch99 (independent of the benchmark, all three benchmarks).
- SNR-Net, LLFormer, GSAD and LightenDiffusion are excluded because their weights are not at hand locally. They are not downloaded anew for this check.

Eight main pairs: LOLv2-real x {Retinexformer, CIDNet, Zero-DCE++}, LOLv2-syn x {the same three}, Sony-Total-Dark x {CIDNet, Zero-DCE++}.

## 2. Rule (as in the manuscript, not changed)

The output y is on the [0,1] scale. p = clip(1 / Q_99.9(y), 0.5, 2), the percentile computed over the values of all channels pooled. The corrected output is p·y.
Scoring: 8-bit rounding, no rectification, mean of the per-frame PSNR.

## 3. Precondition statistic

s_B = share (%) of the training references of benchmark B with Q_99.9(g) >= 0.999.
In the LOL family one reference image is one unit; in Sony-Total-Dark one reference per scene (the first file of the folder).

## 4. Predictions

T1 (the sign rule of the manuscript). If s_B >= 99 the precondition holds -> the pooled gain of that benchmark's pairs is predicted to be >= 0. Otherwise it does not hold -> the gain is predicted to be < 0.
   The number of correct pairs out of 8 is counted. On the 10 pairs of the manuscript it was 7/10.

T2 (image-level mechanism). In each pair the test images are split in two by whether their own reference has Q_99.9 >= 0.999.
   The reference is used only for the stratification, not by the rule.
   Prediction (a): mean gain of the saturated group > mean gain of the unsaturated group (in each of the 8 pairs).
   Prediction (b): in the 5 pairs of models trained with references (Retinexformer, CIDNet), the mean gain of the saturated group is >= 0 and the mean gain of the unsaturated group is < 0.
   If a group has fewer than 5 images, the pair is recorded as not decidable.

T3 ([comment B]). On the frames the rule changes (p != 1), the Spearman correlation of log p and log a* is > 0 (per pair, reported with a bootstrap 95% interval).

T4 (grading, descriptive). Does the benchmark-mean gain of the models trained with references increase monotonically in s_B?
   Five points, the existing two (Sony, LOL) together with the new three. With five points no test is run.

T5 ([comment C], train-versus-test dispersion of the gain). The standard deviation of the oracle global gain a* = <y,g>/<y,y> is measured on the training frames and on the test frames.
   Pairs: Retinexformer x {LOLv1, LOLv2-real, LOLv2-syn} (for Sony the manuscript values 0.013 / 0.104), CIDNet x {LOLv1 wo_perc, LOLv2-real, LOLv2-syn, Sony-Total-Dark},
   URetinex-Net x {LOLv1}. The training frames of the Sony family follow the same rule as the manuscript (the first 4 frames of each scene).
   Prediction: training standard deviation < test standard deviation in all eight pairs.

## 5. Decision and reporting

- Whatever the result, all 8 main pairs and all secondary variants are reported. No pair is left out.
- If a prediction is wrong it is recorded as wrong, and the claims of [the response] and of the manuscript are fitted to that result.
- The thresholds (99 %, 0.999, q) and the list of models are not changed after the results are seen. Analyses added after the results are seen are marked post hoc.

## 6. Harness checks (to be passed before the results are interpreted)

- The 8-bit rounded PSNR of the cached LOLv2 outputs (repro_out/*.npy) agrees with psnr_round of repro/measure_LOLv2.json within 0.01 dB.
- CIDNet on Sony-Total-Dark is compared with the 22.904 dB its authors report, and the difference in scoring convention (truncation, rounding) is noted alongside.
- My implementation of the anchor reproduces the existing values of the manuscript (Sony Retinexformer +0.206, the six LOL models).

## 7. Uncertainty

Image bootstrap for the LOL family, scene bootstrap for the Sony family. 20000 resamples, seed 20261203, 95 % intervals.

## Amendment 1 (2026-12-03, before seeing the anchor results, at the harness-check stage)

Sony-Total-Dark is dropped. It was caught by the harness check of section 6: the local `Sony_total_dark/` folder was not the release of the CIDNet authors but
a conversion of our own Sony rendition into the CIDNet folder layout (repro/SID_DATA_NOTE.md; the mean pixel value of the references equals that of our npy).
There the released SID.pth gives 5 to 6 dB on the first 3 frames and does not reproduce the reported 22.904 dB. Only the base PSNR of these three frames was seen; no anchor result was seen.
Unless the authors' release is downloaded anew, this benchmark cannot be checked.

Six main pairs remain: LOLv2-real x {Retinexformer, CIDNet, Zero-DCE++}, LOLv2-syn x {the same three}.
The pairs of reference-trained models in T2 (b) are 4, the points of T4 are four (Sony, LOL, LOLv2-real, LOLv2-syn), and the pairs of T5 are seven (CIDNet x Sony-Total-Dark excluded).
For the Retinexformer architecture file, another local copy ([local path]) is used in place of the broken link. It is checked by strict weight loading and by the PSNR comparison of section 6.
