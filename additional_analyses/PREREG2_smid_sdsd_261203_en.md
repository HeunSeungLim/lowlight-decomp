# Anchor precondition check on SMID and SDSD: pre-registration 2

Translation; the Korean file `PREREG2_smid_sdsd_261203.md` is the frozen original. The copy of it in this folder
carries eight bracketed placeholders in six lines (see section (j) of the README of this folder), and the
translation follows that copy line by line. `stats2/` is the name the statistics directory had in the working
tree at the time; in this release it is `stats_smid_sdsd/`.

Written: the morning of 2026-12-03, with none of the three datasets downloaded yet (waiting on a Google Drive quota). No image, no output and no result had been seen.
Purpose: to see whether there is a second piece of evidence on the side where the correction gains. The two sets of the first pre-registration (`PREREG_newbench_261203.md`) both fell on the side where the condition does not hold, and the evidence of a gain was Sony alone.

## 1. Scope (fixed)

- SMID, SDSD-indoor, SDSD-outdoor, in the processed form distributed by the authors of Retinexformer and SNR-Net (npy, read at 960x512).
- The split is that of the official Retinexformer loader:
  - SMID: test = the scenes listed in `test_list.txt`, training = the rest. Each scene has one reference, the first file of SMID_Long_np (.ARW and half excluded), and the inputs are all frames of that scene.
  - SDSD-indoor: test folders pair11, pair21, pair1, pair19, pair4, pair9 (a folder whose name before `_2` is among these is test as well), training = the rest. Every frame has its paired reference.
  - SDSD-outdoor: test folders MVI_0898, MVI_0928, MVI_0906, MVI_0975, MVI_1001, MVI_0997, MVI_1003, MVI_1026, MVI_1030, MVI_1032.
- Model: the weights released by the Retinexformer authors, SMID.pth, SDSD_indoor.pth, SDSD_outdoor.pth (at hand locally). Other models are not included because their weights are not at hand locally.
- Three pairs. A set that cannot be downloaded is recorded as "not obtained" and only the others are reported.

## 2. Rule and scoring (as in the first pre-registration)

p = clip(1 / Q_99.9(y), 0.5, 2), the percentile over the values of all channels pooled, on the [0,1] scale. Scoring is 8-bit rounding, no rectification, per-frame PSNR.
The pooled gain is reported as the mean over frames; intervals and tests are at the level of the scene (folder).

## 3. Precondition statistic

s_B = share (%) of the training references with Q_99.9(g) >= 0.999.
Unit: for SMID one reference per training scene. For SDSD the reference of the first frame of each training folder (the share over all frames is noted alongside).

## 4. Predictions

T1. If s_B >= 99 the precondition holds -> a pooled gain >= 0 is predicted. Otherwise it does not hold -> a pooled gain < 0 is predicted.
T2. The test scenes (folders) are split by whether their own reference saturates. If each of the two groups has at least 5 units: mean gain of the saturated group > mean gain of the unsaturated group.
T3. Only on a benchmark where the precondition holds: the rank correlation of log p and log a* on the frames the rule changes is > 0. (In the first pre-registration this prediction was wrong on the sets where the condition does not hold. For that reason no prediction is made for such sets.)
T5. The standard deviation of the oracle global gain a* is smaller on the training frames than on the test frames. The training side uses the first 4 frames of each training scene (folder).

## 5. Link to [the response] (settled before seeing the results)

- The sentence of [the response] that "the evidence of a gain is Sony" is changed only if one of the new sets has s_B >= 99 and the pooled gain there is positive with a scene-level 95 % interval above 0.
- If a set with s_B >= 99 has a negative gain or an interval that includes 0, that is written as it is (the condition held and there was still no gain).
- If all three sets have s_B < 99, the gain side remains unverified and [the response] is left as it is.
- In every case the results of all three pairs are entered in [the per-comment table].

## 6. Harness check (before the results are interpreted)

- The test frames are run in the same way as the official loader (read at 960x512, BGR->RGB, reflection padding to a multiple of 4), and the mean of the official score (float [0,1] PSNR) is checked to agree with the value reported in the Retinexformer paper within 0.05 dB. The reported values are looked up in the table of the paper and written at the end of this document (looked up before the download).
- The numbers of frames and of scenes are recorded.

## 7. Uncertainty

Bootstrap at the level of the scene (folder), 20000 resamples, seed 20261204, 95 % intervals.

## Reported values for the harness check (looked up and written down before the data were obtained)

Retinexformer row of Table 1 of the Retinexformer paper (arXiv 2303.06705): SMID 29.15 dB / 0.815, SDSD-indoor 29.77 / 0.896, SDSD-outdoor 29.84 / 0.877.
Section 4.1 of the same paper: SMID has 15763 of its 20809 pairs for training and the rest for testing; SDSD has training:test video pairs of 62:6 indoor and 116:10 outdoor.
Sizes of the archives (Drive metadata): smid.zip 1.03 GB, indoor_static_np.zip 4.09 GB, outdoor_static_np.zip 4.20 GB (each the last of several parts).

## Amendment 1 (2026-12-03 11:37 KST, before seeing the results on the test frames)

What had been seen at this point: only the split sizes of the three sets and the statistics of the training references. No model output, PSNR or gain on a test or training frame had been computed yet (`stats2/` holds only the three `*__trainref.npz`).

- Split sizes (official loader as it is): SMID training 153 scenes with 15763 frames and test 49 scenes with 5046 frames (the same as the 15763 and 5046 of Section 4.1 of the paper), SDSD-indoor training 56 folders with 1655 frames and test 12 folders with 308 frames, SDSD-outdoor training 106 folders with 2650 frames and test 20 folders with 500 frames. For SDSD the `_2` folders enter the test set with the others, by the rule of the loader.
- Precondition statistic s_B: SMID 44.4 % (68 of 153), SDSD-indoor 32.1 % (35.7 % over all frames), SDSD-outdoor 53.8 % (53.1 % over all frames). All three are below 99 %, so T1 predicts "pooled gain < 0" for all three and T3 is applied to none of them. By section 5 the sentence of [the response] that "the benchmark on which the condition holds is Sony alone" is left as it is.
- Additional reporting (the decision rules are unchanged): the two group means of T2 are given with a unit-level bootstrap 95 % interval, and the difference of the two group means with its interval as well. A group with fewer than 5 units is left undecidable.
- Computing environment: SMID is run on the GPU of [machine A], the two SDSD sets on the CPU of [machine B] (because the GPU of [machine B] is in use by another training run). Same script, same weights.
