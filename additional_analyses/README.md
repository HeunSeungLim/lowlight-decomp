# Additional analyses

These analyses were run after submission, in response to review comments. They add to the receipts of the
manuscript under `numbers/`. No file outside this folder was changed for them and no number printed in the
manuscript is generated here; where an analysis bears on a sentence of the manuscript, section (h) states the
correction.

Every table below is rebuilt from the JSON files of this folder by `check_readme_numbers.py`, which compares
the result with this text cell by cell and also checks the numbers in the running text:

    python additional_analyses/check_readme_numbers.py

## Summary

- (a) The precondition of the highlight-anchored correction fails on both LOL-v2 benchmarks, and the rule
  lowers PSNR in all six model-benchmark pairs, in four of them with a 95% interval that excludes zero. This is
  what the sign rule of the manuscript predicts. Three of the predictions written down beforehand failed as
  stated (T2b, T3, T5). With the three benchmarks of (j), five benchmarks were added to the two of the
  manuscript. The precondition holds on none of the five, and the rule lowers PSNR in all nine model-benchmark
  pairs, in seven of them with an interval that excludes zero. No further benchmark on which the precondition
  holds was found, so the side of the rule that predicts a gain still rests on Sony alone.
- (b) In the eighteen method pairs of Table 1 the 16-pixel block fit removes between 23.4 and 66.0 percent of
  the low-frequency error energy. High-frequency error energy falls in four pairs and rises in fourteen.
- (c) The standard deviation of the oracle global gain is at least twice as large on test frames as on
  training frames in four of eight pairs, and not in the other four. With the three pairs of (j) it is five
  of eleven.
- (d) For Retinexformer on Sony, the only model given a scene-level interval, the data do not show that the
  prescribed multiplier follows the oracle gain scene by scene: the scene-level Pearson correlation rests on one
  scene, and the rank correlation has an interval that includes zero.
- (e) The statement that the short-exposure input correlates with the reference less than the output does, in
  every band and exposure, holds for Retinexformer and SNR-Net, in 31 of 33 cells for LightenDiffusion, and not
  for Zero-DCE++.
- (f) Reference-mean rectification alone changes the order of 8 of 55 method pairs on LOL and 2 of 21 on Sony.
  On LOL the rectification gain of a method ranks with the share of its error that a global gain removes
  (Spearman +0.955 over the eleven methods); on Sony it does not (+0.143). On LOL the rectified score stays
  within -0.56 to +0.29 dB of the score after the oracle global gain and orders the methods in the same way; on
  Sony rectification falls short of that gain for every method.
- (g) The error shares of Table 1 do not separate by how a method was trained.
- (j) On SMID, SDSD-indoor and SDSD-outdoor, with the Retinexformer checkpoint released for each, the
  precondition fails (s_B of 44.4, 32.1 and 53.8 percent) and the pooled gains of the rule are -5.364, -5.779
  and -4.463 dB, each with a unit-level 95% interval that excludes zero. Every test unit whose reference does
  not saturate loses. Most units whose reference saturates are left unchanged; on SDSD-indoor the changed ones
  lose as well. One prediction of the plan failed (T5, on SMID) and one could not be decided on SDSD-outdoor
  (T2).

## Files

    README.md                          this file
    check_readme_numbers.py            checks the numbers of this file against the result files
    PREREG_newbench_261203.md          plan of analysis (a) written before its results, Korean (public copy, see (a))
    PREREG_newbench_261203_en.md       translation of the plan
    PREREG_newbench_261203.sha256      hashes recorded when the plan was written, and the hash of the public copy
    newbench_infer.py                  (a) (c) inference on LOL-v1, LOLv2-real, LOLv2-syn    -> stats/*.npz
    newbench_anchor.py                 (a) (c) the analysis of the plan                      -> newbench_anchor.json
    newbench_posthoc.py                (a) summaries added after the results were seen       -> newbench_posthoc.json
    band_blockfit_per_method.py        (b) band energies with and without the block fit      -> band_blockfit_per_method.json, band_blockfit_per_method_frames.npz
    multiplier_vs_oracle_all.py        (d) multiplier and oracle gain, pairs of the manuscript -> multiplier_vs_oracle_all.json, multiplier_vs_oracle_all_frames.npz
    multiplier_ratio_all.py            (d) the same quantities for all eighteen pairs        -> multiplier_ratio_all.json
    scene_level_robustness.py          (d) scene-level correlation, Retinexformer on Sony    -> scene_level_robustness.json
    band_corr_sony_models.py           (e) band-wise reference correlation, four Sony models -> band_corr_sony_models.json
    make_protocol_tables.py            (f) (g) protocol prices, shares by training type      -> protocol_tables.json, tab_protocol.txt, tab_shares.txt, tab_*_rows.tex
    rank_under_protocol.py             (f) order of the methods under each protocol          -> rank_under_protocol.json
    rect_vs_global_share.py            (f) rectification against global share and oracle gain -> rect_vs_global_share.json
    audit/audit_newbench_recompute.py  (i) independent recomputation of (a) and (c)          -> audit/audit_newbench_recompute.json, audit_newbench_compare.json, audit_newbench_extras.json
    audit/audit_train_spotcheck.py     (i) re-inference of a sample of training frames       -> audit/audit_train_spotcheck.json
    stats/                             per-frame statistics written by newbench_infer.py
    PREREG2_smid_sdsd_261203.md        plan of analysis (j) written before its data were at hand, Korean (public copy, see (j))
    PREREG2_smid_sdsd_261203_en.md     translation of the plan
    PREREG2_smid_sdsd_261203.sha256    hashes recorded when the plan was written and amended, and the hash of the public copy
    smid_sdsd_run.py                   (j) inference on SMID, SDSD-indoor, SDSD-outdoor      -> stats_smid_sdsd/*.npz
    smid_sdsd_analyze.py               (j) the analysis of the plan                          -> smid_sdsd_anchor.json
    smid_sdsd_units.py                 (j) per-unit summary added after the results were seen -> smid_sdsd_units.json
    sdsd_pair_similarity.py            (j) an SDSD test folder against its partner folder    -> sdsd_pair_similarity.json
    smid_sdsd_multiplier.py            (j) multiplier against the oracle gain, changed frames -> smid_sdsd_multiplier.json
    audit/audit_smid_sdsd.py           (j) independent recomputation                         -> audit/audit_smid_sdsd.json
    stats_smid_sdsd/                   per-frame statistics written by smid_sdsd_run.py

`stats/<checkpoint>__<set>.npz` holds, per frame, `ids`, `A` (oracle global gain), `PSNR` (8-bit rounding), and
the percentiles `QY` of the output and `QG` of the reference at `QL = [50, 90, 99, 99.5, 99.9]`; `outdir` is the
name of the directory of float outputs.

`stats_smid_sdsd/<benchmark>__test.npz` and `<benchmark>__train4.npz` hold, per frame, `unit` (scene or folder),
`frame`, `a` (oracle global gain), `p` (multiplier of the rule), `psnr_float` (the score of the official test
script), `psnr8`, `anc8` and `ora8` (PSNR after 8-bit rounding: of the output, after the rule, after the oracle
gain), and the percentiles `qy` of the output and `qg` of the reference at `QL`. `<benchmark>__trainref.npz`
holds `qg` for every training reference and the flag `first`, which marks the first reference of a unit. No
image is stored.

## Running

Paths follow the top-level README (`LLDATA`, `LLCACHE`, `LLROOT`, `RETINEXFORMER_REPO`, `AR_INHOUSE_DIR`), with
one addition: `LLNEW`, the directory of the float outputs written by `newbench_infer.py`, by default
`$LLDATA/lowlight_model/repro_out/newbench`. The scripts of this folder find the release root from their own
location, and a relative value of one of these variables is taken from the release root, so they can be started
from any directory.

    receipts only           check_readme_numbers.py, make_protocol_tables.py, rank_under_protocol.py,
                            rect_vs_global_share.py, scene_level_robustness.py, smid_sdsd_analyze.py,
                            smid_sdsd_units.py, smid_sdsd_multiplier.py,
                            audit/audit_newbench_recompute.py compare | extras, audit/audit_smid_sdsd.py compare
    benchmarks and caches   multiplier_vs_oracle_all.py, band_corr_sony_models.py, band_blockfit_per_method.py:
                            the Sony and LOL-v1 frames, the Retinexformer Sony cache ($LLCACHE) and the output
                            caches numbers/cache_<method>/ and numbers/LOLv1_woperc/ of the top-level README;
                            band_blockfit_per_method.py also runs SCI, Retinexformer and the in-house model on the CPU
    float outputs ($LLNEW)  newbench_anchor.py [--selfcheck], newbench_posthoc.py, multiplier_ratio_all.py,
                            audit/audit_newbench_recompute.py compute, audit/audit_train_spotcheck.py;
                            newbench_anchor.py and the audit also read the LOL-v2 outputs of code/repro_lolv2.py
    a CUDA device           newbench_infer.py --job rf | cid | zdce | uret
    SMID and SDSD           smid_sdsd_run.py --bench ... --phase trainref | train4 | test (a CUDA device, or
                            --device cpu), audit/audit_smid_sdsd.py full (CPU), sdsd_pair_similarity.py (CPU):
                            the processed SMID and SDSD sets under $LLDATA/lowlight_model/data/SMID and
                            .../SDSD, the Retinexformer checkpoints SMID.pth, SDSD_indoor.pth and
                            SDSD_outdoor.pth, and the Retinexformer checkout

The float outputs and the per-pair parts written by `band_blockfit_per_method.py` are not shipped; the scripts
rebuild them. The in-house model (rows "AR (in-house)") is not distributed: without its files
`band_blockfit_per_method.py` leaves its two pairs out of the measurement and carries their recorded rows over,
marked `recorded_only`.

Before release every script except `newbench_infer.py` was run again from a copy laid out like this release,
with the in-house model supplied, and its output was compared with the recorded file. All numbers were
reproduced to the last digit; the only differences were timing fields and the `prereg_sha256` string explained
in (a). `newbench_infer.py` needs a GPU and was not run again; its outputs are covered by the harness checks of
(a) and by the recomputation of (i). The rerun used the following versions.

    Python 3.13.9, NumPy 2.2.6, SciPy 1.16.3, Pillow 12.3.0, OpenCV 5.0.0, PyTorch 2.10.0 (CPU)

The scripts added later for (f) and (j) were checked in the same way, from a copy laid out like this release.
`rect_vs_global_share.py`, `smid_sdsd_units.py`, `smid_sdsd_multiplier.py`, `sdsd_pair_similarity.py` and both
stages of `audit/audit_smid_sdsd.py` reproduced their recorded files exactly. `smid_sdsd_analyze.py` reproduced every
number and differs only in the `prereg_sha256` string explained in (j). `smid_sdsd_run.py` was not run again;
its path resolution and its listing of the units were checked against the recorded counts. These reruns used
the following versions.

    Python 3.13.9, NumPy 2.2.6, SciPy 1.16.3, OpenCV 4.13.0, PyTorch 2.10.0 (CPU)

## Definitions used throughout

The rule multiplies an output y on the [0,1] scale by p = clip(1 / Q_q(y), 0.5, 2), where Q_q is the q-th
percentile over the values of all three channels together. Scores are PSNR after rounding to 8 bits, without
rectification, averaged over images. The oracle global gain of an output y with reference g is
a* = <y,g>/<y,y>. The precondition statistic s_B of a benchmark B is the share of its training references whose
Q_q reaches the saturation threshold; the manuscript predicts a pooled gain that is not negative where the
precondition holds and a negative one elsewhere. An image is called changed when the rule alters it. The LOL
of the manuscript is LOL-v1: tables that also contain a LOL-v2 benchmark write LOL-v1, and the others keep the
name used in Table 1. The constants are these.

<!-- table: constants -->
| quantity | value | read from |
| --- | --- | --- |
| percentile q of the rule | 99.9 | newbench_anchor.json |
| a reference counts as saturated when its Q_q is at least | 0.999 | newbench_anchor.json |
| the precondition holds when s_B (%) is at least | 99 | newbench_anchor.json |
| bootstrap resamples | 20000 | newbench_anchor.json |
| bootstrap seed | 20261203 | newbench_anchor.json |
| a frame counts as changed when abs(p - 1) exceeds | 0.0001 | multiplier_vs_oracle_all.json |
| side of the blocks of the block fit (pixels) | 16 | band_blockfit_per_method.json |
| split between low and high frequency (cycles per pixel) | 0.10 | band_blockfit_per_method.json |
| seed of the structureless control | 20261203 | band_blockfit_per_method.json |

## (a) Precondition of the correction on the two LOL-v2 benchmarks

What was measured. The correction was applied to the outputs of released checkpoints on LOLv2-real and
LOLv2-syn: Retinexformer and CIDNet with the checkpoint released for each benchmark, and Zero-DCE++, whose one
checkpoint is trained without references. For every test image the script records PSNR before and after the
rule, p, a* and whether the image's own reference saturates. That last flag is used only to form two groups of
images and is never seen by the rule.

The plan. The predictions, the models and the thresholds were written down in `PREREG_newbench_261203.md` on
3 December 2026, before the rule had been run on these benchmarks; `PREREG_newbench_261203_en.md` is a
translation. The record is the authors' own: the hash of the file and the local time were noted when it was
written (`PREREG_newbench_261203.sha256`) and there is no external timestamp. The copy in this folder differs
from that file in five lines, in which the identifiers of the comments being answered, the name of the reply
document and one local directory path are replaced by bracketed placeholders; apart from a particle of the
Korean text next to a placeholder in one line, every other byte is unchanged.
Its hash therefore is not the recorded one. The field `prereg_sha256` of `newbench_anchor.json` is the second
recorded hash, that of the unredacted file with its amendment, and running `newbench_anchor.py` again writes
the hash of the copy in its place.

Amendment 1 was appended while the harness checks were being run and before any result of the rule was seen.
The plan named a third benchmark, the other rendition of Sony, with CIDNet and Zero-DCE++. It was dropped
because the folder at hand turned out to be a conversion of the Sony rendition of this release into the layout
of the other one, on which the released CIDNet checkpoint does not reproduce the score its authors report (it
gave 5 to 6 dB on the first three frames). The check therefore covers two benchmarks and six main pairs.
SNR-Net, LLFormer, GSAD and LightenDiffusion are not part of it because their checkpoints were not at hand; the
plan fixed that exclusion in advance.

<!-- table: precondition -->
| benchmark | training references | of which saturated | s_B (%) | test references | saturated among the test references (%) |
| --- | --- | --- | --- | --- | --- |
| LOLv2-real | 689 | 137 | 19.88 | 100 | 41.0 |
| LOL-v1 (the LOL of the manuscript) | 485 | 122 | 25.15 | 15 | 33.3 |
| LOLv2-syn | 900 | 302 | 33.56 | 100 | 35.0 |
| Sony (value of the manuscript) |  |  | 100.00 |  |  |

The precondition fails on both new benchmarks, so the sign rule predicts a loss in each of the six pairs.

<!-- table: predictions -->
| prediction | stated for | holds in | outcome |
| --- | --- | --- | --- |
| T1: sign of the pooled gain follows the precondition | every main pair | 6 of 6 | held |
| T2a: images whose reference saturates gain more than the others | every main pair | 6 of 6 | held |
| T2b: mean gain >= 0 where the reference saturates and < 0 elsewhere | every pair of a reference-trained model | 3 of 4 | failed as stated |
| T3: Spearman(log p, log a*) > 0 on the changed frames | every main pair | 1 of 6 | failed as stated |
| T4: benchmark-mean gain increases with s_B (descriptive, no test) | 4 benchmarks | monotone | held nominally |
| T5: SD of a* on training frames below SD on test frames | every pair | 4 of 7 new pairs (5 of 8 with the Sony pair of the manuscript) | failed as stated |

T2b, T3 and T5 were stated for every pair and none of them holds in every pair. T2b fails for CIDNet on
LOLv2-real, where the images whose reference saturates have a mean gain of -0.296 dB. T3 holds for one pair
only, and in two pairs the rank correlation is negative with an interval that excludes zero. T5 is the subject
of (c).

<!-- table: main_pairs -->
| benchmark | model | images | PSNR before | PSNR after | gain (dB) | 95% interval | changed images | reference saturates: images | mean gain | reference does not saturate: images | mean gain | difference of the two means | 95% interval | Spearman on changed images | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LOLv2-real | Retinexformer | 100 | 22.794 | 20.056 | -2.738 | [-3.60, -1.90] | 84 | 41 | +0.054 | 59 | -4.677 | +4.73 | [+3.37, +6.06] | -0.396 | [-0.57, -0.19] |
| LOLv2-real | CIDNet | 100 | 23.888 | 18.364 | -5.525 | [-7.01, -3.97] | 100 | 41 | -0.296 | 59 | -9.158 | +8.86 | [+6.14, +11.67] | -0.078 | [-0.30, +0.13] |
| LOLv2-real | Zero-DCE++ | 100 | 18.491 | 17.667 | -0.824 | [-1.80, +0.11] | 98 | 41 | +1.148 | 59 | -2.194 | +3.34 | [+1.81, +4.94] | +0.263 | [+0.06, +0.45] |
| LOLv2-syn | Retinexformer | 100 | 25.668 | 25.039 | -0.630 | [-1.08, -0.22] | 82 | 35 | +0.130 | 65 | -1.039 | +1.17 | [+0.51, +1.84] | -0.114 | [-0.33, +0.12] |
| LOLv2-syn | CIDNet | 100 | 25.716 | 25.048 | -0.668 | [-1.31, -0.06] | 70 | 35 | +0.181 | 65 | -1.125 | +1.31 | [+0.34, +2.31] | -0.147 | [-0.39, +0.09] |
| LOLv2-syn | Zero-DCE++ | 100 | 17.576 | 17.454 | -0.123 | [-0.30, +0.02] | 69 | 35 | +0.008 | 65 | -0.193 | +0.20 | [-0.02, +0.47] | -0.466 | [-0.66, -0.22] |

All six pooled gains are negative; four intervals exclude zero and the two Zero-DCE++ intervals include it.
In every pair the images whose reference does not saturate lose more than the others: the difference of the two
group means is at least 1.17 dB in five pairs and 0.20 dB in the sixth, where its interval includes zero.

The other released CIDNet variants, which the plan lists as secondary:

<!-- table: secondary -->
| benchmark | released variant | PSNR before | PSNR after | gain (dB) | 95% interval | changed images | mean gain, reference saturates | mean gain, reference does not saturate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LOLv2-real | CIDNet best_PSNR alpha 1.00 | 20.564 | 18.353 | -2.210 | [-2.90, -1.57] | 65 | +0.202 | -3.886 |
| LOLv2-real | CIDNet best_SSIM alpha 0.82 | 23.888 | 18.753 | -5.135 | [-6.42, -3.79] | 100 | -1.144 | -7.909 |
| LOLv2-real | CIDNet best_SSIM alpha 1.00 | 20.774 | 18.753 | -2.020 | [-2.56, -1.50] | 62 | +0.039 | -3.452 |
| LOLv2-real | CIDNet w_perc alpha 0.84 | 23.222 | 18.212 | -5.010 | [-6.21, -3.78] | 100 | -1.942 | -7.141 |
| LOLv2-real | CIDNet w_perc alpha 1.00 | 20.284 | 18.212 | -2.071 | [-2.66, -1.50] | 70 | +0.300 | -3.719 |
| LOLv2-syn | CIDNet w_perc | 25.162 | 24.829 | -0.332 | [-0.80, +0.12] | 76 | -0.043 | -0.488 |

CIDNet on LOLv2-real. The setting its authors recommend multiplies the output by alpha = 0.80, so no output
value exceeds 0.80 and the rule first undoes that scaling. The next table splits the loss of the main setting.
The two parts do not add exactly to the total, because the rule applied to the two outputs does not give
identical images.
The split was added after the results had been seen; the run without that scaling is one of the secondary
variants of the plan.

<!-- table: alpha_split -->
| quantity | dB |
| --- | --- |
| PSNR of the output at alpha = 0.80 (the authors' setting), before the rule | 23.888 |
| PSNR of the output at alpha = 1.00, before the rule | 20.564 |
| PSNR of the output at alpha = 0.80, after the rule | 18.364 |
| alpha = 1.00 minus alpha = 0.80, both before the rule | -3.325 |
| gain of the rule on the alpha = 1.00 output | -2.210 |
| total: alpha = 0.80 after the rule minus before | -5.525 |

T4 was descriptive. The four benchmark means increase with s_B, but the points are not like for like: the two
points of the manuscript average other models than the two new ones, and the LOLv2-real mean contains the
alpha effect above.

<!-- table: t4 -->
| benchmark | s_B (%) | reference-trained models and their gain (dB) | mean gain (dB) | source |
| --- | --- | --- | --- | --- |
| LOLv2-real | 19.88 | Retinexformer -2.738; CIDNet -5.525 | -4.131 | new |
| LOL-v1 | 25.15 | SNR-Net -2.880; LLFormer -2.517; GSAD -1.230; URetinex-Net -1.175 | -1.950 | manuscript |
| LOLv2-syn | 33.56 | Retinexformer -0.630; CIDNet -0.668 | -0.649 | new |
| Sony | 100.00 | Retinexformer +0.206; SNR-Net +0.054 | +0.130 | manuscript |

Not part of the plan: the next three tables come from the audit of (i), run after the results had been seen.
With the same two models on the three LOL-family benchmarks (LOL-v1 from the post hoc table below), the audit
of (i) resampled images, and distinct references on LOLv2-real, and counted how often the order of the three
benchmark means agrees with the order of s_B. For Retinexformer alone the order of LOLv2-real and LOL-v1 is
undecided.

<!-- table: t4_order -->
| gains averaged over | P(LOLv2-real below LOL-v1) | P(LOL-v1 below LOLv2-syn) | P(both) |
| --- | --- | --- | --- |
| Retinexformer | 0.52 | 0.96 | 0.48 |
| CIDNet | 0.99 | 0.70 | 0.69 |
| mean of the two | 0.93 | 0.89 | 0.83 |
| mean of the two, CIDNet at alpha = 1.00 on LOLv2-real | 0.66 | 0.89 | 0.55 |

LOLv2-real is a re-split of the LOL of the manuscript, not an independent benchmark. Most of its test
references are training references of LOL-v1, and its test images share a small number of distinct reference
images.

<!-- table: resplit -->
| quantity | value |
| --- | --- |
| LOLv2-real test references that are pixel-identical to a LOL-v1 training reference | 91 of 100 |
| LOLv2-real test references that are pixel-identical to a LOL-v1 test reference | 0 |
| LOLv2-real test references whose thumbnail correlates above 0.98 with a LOL-v1 test reference | 8 |
| LOLv2-real test references that are pixel-identical to a LOLv2-real training reference | 0 |
| LOL-v1 training references found among the LOLv2-real training references | 398 of 485 |
| distinct reference images among the LOLv2-real test references | 43 of 100 |
| test images per distinct reference | 2 to 6 |
| LOL-v1 references, training or test, found among the LOLv2-syn references | 0 |

Because several test images share one reference, resampling images treats dependent images as independent. The
next table adds intervals obtained by resampling distinct references. They are wider; the loss of Retinexformer
and CIDNet stays below zero and the Zero-DCE++ interval includes zero either way.

<!-- table: lolv2real_by_reference -->
| model | gain (dB) | 95% interval, images resampled | 95% interval, distinct references resampled | references that saturate | mean of their gains | references that do not | mean of their gains | difference | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Retinexformer | -2.738 | [-3.60, -1.90] | [-4.04, -1.46] | 17 | +0.26 | 26 | -4.78 | +5.04 | [+3.12, +6.94] |
| CIDNet | -5.525 | [-7.01, -3.97] | [-7.98, -2.90] | 17 | -0.91 | 26 | -9.39 | +8.48 | [+4.47, +12.76] |
| Zero-DCE++ | -0.824 | [-1.80, +0.11] | [-2.32, +0.51] | 17 | +1.05 | 26 | -2.28 | +3.33 | [+1.09, +5.67] |

Post hoc. The following three tables were computed after the results above had been seen and are not part of
the plan. The first applies the rule to LOL-v1 with the models of this check, so that Retinexformer and CIDNet
can be read on three benchmarks. LOL-v1 fails the precondition as well, and the manuscript already has the rule
on six LOL-v1 models; URetinex-Net and Zero-DCE++ are among them and reappear here from a new inference run.
The second repeats the rank correlation of T3 within the two groups of images. The third shows how the summed
change divides between the groups; the ratio exceeds one because the summed gain of the images whose reference
saturates is positive.

<!-- table: posthoc_lolv1 -->
| model | PSNR before | PSNR after | gain (dB) | 95% interval | changed images | reference saturates: images | mean gain | reference does not saturate: images | mean gain | Spearman on changed images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Retinexformer | 25.153 | 22.467 | -2.686 | [-4.96, -0.48] | 13 | 5 | +0.661 | 10 | -4.360 | -0.363 |
| CIDNet | 23.610 | 22.309 | -1.300 | [-3.61, +0.73] | 12 | 5 | -0.229 | 10 | -1.836 | -0.490 |
| URetinex-Net | 19.860 | 18.687 | -1.174 | [-4.08, +1.84] | 13 | 5 | +0.686 | 10 | -2.103 | +0.319 |
| Zero-DCE++ | 15.344 | 18.352 | +3.008 | [+0.93, +4.88] | 15 | 5 | +2.439 | 10 | +3.293 | +0.539 |

<!-- table: posthoc_strata -->
| pair | reference saturates: changed images | Spearman | 95% interval | a* > 1 (%) | reference does not saturate: changed images | Spearman | 95% interval | a* > 1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LOLv2-real / Retinexformer | 27 | -0.11 | [-0.47, +0.35] | 85 | 57 | -0.12 | [-0.35, +0.15] | 30 |
| LOLv2-real / CIDNet | 41 | +0.36 | [+0.02, +0.62] | 66 | 59 | -0.10 | [-0.40, +0.17] | 51 |
| LOLv2-real / Zero-DCE++ | 39 | +0.47 | [+0.11, +0.81] | 82 | 59 | +0.44 | [+0.20, +0.62] | 73 |
| LOLv2-syn / Retinexformer | 21 | +0.11 | [-0.37, +0.58] | 67 | 61 | -0.09 | [-0.35, +0.19] | 52 |
| LOLv2-syn / CIDNet | 14 | +0.40 | [-0.10, +0.73] | 64 | 56 | -0.20 | [-0.46, +0.09] | 52 |
| LOLv2-syn / Zero-DCE++ | 16 | -0.10 | [-0.71, +0.55] | 81 | 53 | -0.49 | [-0.69, -0.24] | 72 |

<!-- table: posthoc_share -->
| quantity (six main pairs pooled) | value |
| --- | --- |
| share of the images whose reference does not saturate (%) | 62 |
| sum of their gains divided by the sum of all gains | 1.046 |
| their share of the summed losses, negative gains only (%) | 86.2 |

Harness checks, passed before the results were read. Outputs written for this check reproduce the PSNR of the
earlier LOL-v2 measurement (`numbers/measure_LOLv2.json`) and of Table 1.

<!-- table: harness -->
| model and benchmark | images | PSNR measured here | expected | within 0.01 dB | largest output difference from the earlier run |
| --- | --- | --- | --- | --- | --- |
| Retinexformer, LOLv2-real | 100 | 22.7939 | 22.7937 | yes | 4.3e-04 |
| CIDNet best_PSNR at alpha = 0.80, LOLv2-real | 100 | 23.8885 | 23.8884 | yes | 5.3e-01 |
| Retinexformer, LOLv2-syn | 100 | 25.6684 | 25.6676 | yes | 2.6e-03 |
| CIDNet wo_perc, LOLv2-syn | 100 | 25.7162 | 25.7164 | yes | 7.2e-04 |
| Retinexformer, LOL-v1 | 15 | 25.1529 | 25.15 | yes |  |
| CIDNet wo_perc, LOL-v1 | 15 | 23.6096 | 23.61 | yes |  |
| URetinex-Net, LOL-v1 | 15 | 19.8601 | 19.86 | yes |  |
| Zero-DCE++, LOL-v1 | 15 | 15.3441 | 15.34 | yes |  |

For CIDNet on LOLv2-real a few output values differ visibly between the two inference runs. The audit of (i)
counted them after the results had been seen (not part of the plan); the pooled gain is not affected.

<!-- table: rerun_difference -->
| CIDNet best_PSNR at alpha = 0.80 on LOLv2-real, two inference runs | value |
| --- | --- |
| output values compared | 72000000 |
| values that differ by more than 0.1 | 9 |
| frames that contain such a value | 3 |
| largest difference of a value | 0.53 |
| mean absolute difference | 2.2e-05 |
| largest difference of the gain of a frame (dB) | 0.0049 |
| difference of the pooled gain (dB) | 5.0e-05 |

The implementation of the rule used here reproduces the gain the manuscript prints for Retinexformer on Sony.
`newbench_anchor.py` and `newbench_posthoc.py` count an image as changed whenever p exceeds one, while the
manuscript and section (d) require abs(p - 1) to exceed 1e-4; the two counts differ by a few frames.

<!-- table: selfcheck -->
| quantity (Retinexformer on Sony) | value |
| --- | --- |
| frames | 598 |
| PSNR before the rule (dB) | 24.438 |
| gain of the rule here (dB) | +0.2057 |
| gain printed in the manuscript (dB) | +0.206 |
| frames with p above 1 by more than 1e-9, in newbench_anchor.py | 151 |
| frames with abs(p - 1) above 1e-4, the count of the manuscript | 148 |

Limitations. Both new benchmarks fail the precondition, so this check tests only the side of the sign rule
that predicts a loss. LOLv2-real shares its references with LOL-v1 and adds little independent evidence beyond
it; LOLv2-syn shares no reference with LOL-v1. Six pairs come from three models, and Zero-DCE++ uses one
checkpoint throughout. The thresholds were fixed in the plan; (i) shows how s_B moves with the saturation
threshold. The outcome of T1 does not depend on that choice within the range tried, since s_B stays below
99 percent at every threshold of that table. Section (j) repeats the check on three more benchmarks; they
fail the precondition as well.

## (b) Error energy by frequency band, with and without the block fit

What was measured. For every method-benchmark pair of Table 1 and every frame, the output y is multiplied by
its oracle global gain a*; E0 = a* y - g is the residual in RGB on the 0 to 255 scale, not clipped. The block
fit replaces a* by one least-squares gain per 16-pixel block, shared by the three channels, and leaves the
residual E1. Each residual is split by an ideal low-pass filter at 0.10 cycles per pixel into a low-frequency
(LF) and a high-frequency (HF) part, and energies are summed over the frames of a benchmark before any ratio is
taken. Columns: the LF share of the energy of E0; the LF energy the fit removes, as a share of the LF energy of
E0; the change of HF energy, as a share of the HF energy of E0; the LF energy removed as a share of all energy
removed, which exceeds 100 when HF energy rises; the same two quantities for a structureless control; and
Delta_16, the column of Table 1 (PSNR gain of the block fit over the global fit, with the gain of the control
subtracted). The control fits the same blocks against the target a* y minus white noise whose standard
deviation per channel equals that of E0, so it shows what the fit removes when the residual has no spatial
structure.

<!-- table: band_energy -->
| benchmark | method | frames | PSNR | LF share of the error before the fit (%) | LF energy removed by the fit (%) | HF energy change (%) | LF share of the removed energy (%) | control: LF energy removed (%) | control: HF energy change (%) | Delta_16 (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sony | Input | 598 | 11.50 | 68.7 | 28.7 | +14.9 | 131.0 | 2.21 | -0.08 | 1.14 |
| Sony | CLAHE | 598 | 13.32 | 55.0 | 37.1 | +4.5 | 111.2 | 2.72 | -0.06 | 1.22 |
| Sony | Zero-DCE++ | 598 | 12.74 | 57.6 | 30.2 | -5.3 | 88.6 | 2.52 | -0.06 | 1.27 |
| Sony | SCI | 598 | 11.80 | 57.4 | 25.1 | -4.2 | 88.9 | 2.43 | -0.06 | 1.02 |
| Sony | AR (in-house) | 598 | 12.93 | 58.4 | 23.4 | +2.9 | 109.7 | 2.31 | -0.07 | 0.75 |
| Sony | LightenDiffusion | 598 | 17.09 | 86.2 | 31.6 | +3.1 | 101.6 | 3.52 | -0.02 | 1.71 |
| Sony | SNR-Net | 598 | 22.87 | 69.3 | 36.4 | +1.8 | 102.2 | 3.67 | -0.02 | 1.35 |
| Sony | Retinexformer | 598 | 24.44 | 64.4 | 35.6 | +0.9 | 101.5 | 3.71 | -0.02 | 1.19 |
| LOL | Input | 15 | 7.77 | 81.7 | 68.9 | +28.8 | 110.3 | 3.34 | -0.03 | 3.15 |
| LOL | CLAHE | 15 | 9.13 | 81.2 | 66.0 | +9.9 | 103.6 | 3.56 | -0.02 | 2.99 |
| LOL | Zero-DCE++ | 15 | 15.34 | 71.9 | 40.1 | +28.6 | 138.6 | 3.26 | -0.03 | 0.88 |
| LOL | SCI | 15 | 14.85 | 78.8 | 58.0 | +49.7 | 130.0 | 3.27 | -0.03 | 1.74 |
| LOL | AR (in-house) | 15 | 11.04 | 67.6 | 44.6 | +21.2 | 129.6 | 3.29 | -0.03 | 0.96 |
| LOL | LightenDiffusion | 15 | 20.12 | 81.8 | 38.8 | +2.5 | 101.5 | 3.69 | -0.02 | 1.87 |
| LOL | URetinex-Net | 15 | 19.86 | 82.2 | 38.5 | -0.5 | 99.7 | 3.71 | -0.02 | 1.73 |
| LOL | SNR-Net | 15 | 24.61 | 72.0 | 38.2 | +0.6 | 100.6 | 3.70 | -0.02 | 1.15 |
| LOL | LLFormer | 15 | 23.65 | 70.1 | 31.0 | +1.0 | 101.4 | 3.74 | -0.02 | 1.13 |
| LOL | GSAD | 15 | 22.81 | 66.4 | 37.3 | -3.3 | 95.7 | 3.67 | -0.02 | 1.37 |
| LOL | Retinexformer | 15 | 25.15 | 68.1 | 36.6 | +0.6 | 100.8 | 3.71 | -0.02 | 1.17 |
| LOL | CIDNet | 15 | 23.61 | 69.6 | 65.2 | +0.6 | 100.4 | 3.74 | -0.02 | 2.29 |

A block-constant gain has seams, which add high-frequency error of their own. The next table repeats the fit
with the gain interpolated bilinearly between block centres.

<!-- table: band_energy_seamfree -->
| benchmark | method | total energy removed, block-constant gain (%) | total energy removed, interpolated gain (%) | interpolated gain: LF energy removed (%) | interpolated gain: HF energy change (%) |
| --- | --- | --- | --- | --- | --- |
| Sony | Input | 15.1 | 14.6 | 28.4 | +15.6 |
| Sony | CLAHE | 18.3 | 18.3 | 36.8 | +4.4 |
| Sony | Zero-DCE++ | 19.7 | 19.9 | 29.9 | -6.2 |
| Sony | SCI | 16.2 | 16.4 | 24.8 | -5.0 |
| Sony | AR (in-house) | 12.5 | 12.6 | 23.1 | +2.3 |
| Sony | LightenDiffusion | 26.8 | 25.7 | 30.3 | +3.1 |
| Sony | SNR-Net | 24.7 | 24.3 | 35.4 | +0.7 |
| Sony | Retinexformer | 22.6 | 20.9 | 33.2 | +1.1 |
| LOL | Input | 51.0 | 51.1 | 68.9 | +28.5 |
| LOL | CLAHE | 51.7 | 52.6 | 66.2 | +6.1 |
| LOL | Zero-DCE++ | 20.8 | 21.3 | 40.1 | +27.0 |
| LOL | SCI | 35.2 | 35.6 | 58.0 | +47.7 |
| LOL | AR (in-house) | 23.2 | 22.3 | 44.6 | +24.2 |
| LOL | LightenDiffusion | 31.2 | 31.9 | 39.0 | -0.3 |
| LOL | URetinex-Net | 31.7 | 32.4 | 38.7 | -3.3 |
| LOL | SNR-Net | 27.3 | 27.8 | 38.2 | -0.9 |
| LOL | LLFormer | 21.4 | 21.9 | 31.0 | -0.3 |
| LOL | GSAD | 25.8 | 26.2 | 37.4 | -4.1 |
| LOL | Retinexformer | 24.7 | 24.9 | 36.3 | -0.6 |
| LOL | CIDNet | 45.2 | 45.7 | 65.1 | -1.2 |

<!-- table: band_energy_summary -->
| quantity (method pairs of Table 1, the two Input rows left out) | value |
| --- | --- |
| pairs | 18 |
| LF energy removed by the fit, smallest and largest (%) | 23.4 and 66.0 |
| pairs in which HF energy falls | 4 |
| largest fall of HF energy (%) | 5.3 |
| pairs in which HF energy rises | 14 |
| of these, pairs in which it rises by less than 5 % | 10 |
| largest rise of HF energy (%) | 49.7 |
| gain interpolated between block centres: pairs in which HF energy falls | 9 |
| gain interpolated between block centres: largest fall and largest rise of HF energy (%) | 6.2 and 47.7 |
| gain interpolated between block centres: LF energy removed, smallest and largest (%) | 23.1 and 66.2 |
| control: LF energy removed, smallest and largest over all rows (%) | 2.21 and 3.74 |

The script recomputes PSNR, the LF share and Delta_16 of every pair and compares them with the dump behind
Table 1.

<!-- table: band_acceptance -->
| check against numbers/compare_methods.json (Table 1) | value |
| --- | --- |
| pairs compared | 20 |
| largest difference of PSNR (dB) | 8.4e-04 |
| largest difference of the LF share (points) | 5.2e-03 |
| largest difference of Delta_16 (dB) | 4.3e-04 |
| all within the tolerances of the script | yes |
| LF share of Retinexformer on Sony here, and as printed in the manuscript | 64.4 and 64.4 |

Limitations. The block fit is an oracle: it uses the reference. The tables say in which band a spatially
varying gain can remove error, not that a model can predict that gain. The LOL rows rest on 15 images. For the
methods with low PSNR on LOL (Zero-DCE++, SCI, the in-house model) the block-constant fit raises HF energy by a
fifth to a half, so for them the removed error is not confined to low frequencies; with the interpolated gain
the picture is the same for these three. How many pairs show a fall of HF energy depends on the variant of the
fit (four with the block-constant gain, nine with the interpolated one), because the changes are small for most
pairs.

## (c) Dispersion of the oracle global gain on training and on test frames

What was measured. The manuscript reports the standard deviation (SD) of a* over training frames and over test
frames for Retinexformer on Sony and reads the difference as a generalisation gap. Prediction T5 of the plan
extended this to seven more pairs. The SDs of the first columns are population SDs. The audit columns use
sample SDs, an interval from resampling training and test frames separately, and the Brown-Forsythe test of
equal variances (Levene's test centred at the median). The audit columns, and the reading of a test SD at least
twice the training SD used in the summary, in (h) and below, were added after the results had been seen; the
prediction of the plan is the column "training below test".

<!-- table: sd_pairs -->
| model | benchmark | training frames | test frames | SD of a*, training | SD of a*, test | test / training | training below test | source | audit: ratio of the sample SDs | bootstrap 95% interval | Brown-Forsythe p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Retinexformer | Sony | 644 | 598 | 0.0133 | 0.1039 | 7.79 | yes | manuscript |  |  |  |
| Retinexformer | LOL-v1 | 485 | 15 | 0.0851 | 0.0738 | 0.87 | no | new | 0.90 | [0.49, 1.20] | 0.83 |
| Retinexformer | LOLv2-real | 689 | 100 | 0.1737 | 0.1787 | 1.03 | yes | new | 1.03 | [0.88, 1.19] | 0.54 |
| Retinexformer | LOLv2-syn | 900 | 100 | 0.0560 | 0.1195 | 2.14 | yes | new | 2.15 | [1.62, 2.66] | 1.3e-16 |
| CIDNet | LOL-v1 | 485 | 15 | 0.0220 | 0.1625 | 7.40 | yes | new | 7.65 | [3.77, 10.09] | 2.1e-37 |
| CIDNet | LOLv2-real | 689 | 100 | 0.2588 | 0.1758 | 0.68 | no | new | 0.68 | [0.56, 0.80] | 0.038 |
| CIDNet | LOLv2-syn | 900 | 100 | 0.0103 | 0.1066 | 10.32 | yes | new | 10.37 | [8.57, 12.14] | 2.2e-145 |
| URetinex-Net | LOL-v1 | 485 | 15 | 0.2500 | 0.2304 | 0.92 | no | new | 0.95 | [0.60, 1.21] | 0.72 |

<!-- table: sd_summary -->
| pairs | count | test / training, smallest and largest |
| --- | --- | --- |
| test SD at least twice the training SD | 4 | 2.1 and 10.3 |
| the others | 4 | 0.68 and 1.03 |

The prediction that the training SD is the smaller one in every pair failed. In three pairs the training SD is
the larger one, and for one of them, CIDNet on LOLv2-real, the test rejects equal variances at the 5 percent
level.

Section (j) measures the same two SDs for three more pairs, the Retinexformer checkpoints of SMID, SDSD-indoor
and SDSD-outdoor; its table has their values. The next two tables count the pairs of both sections and give
the range of the ratio. The prediction fails for one of the three as well, SMID, where the training SD is the
larger one.

<!-- table: sd_combined -->
| pairs | count | training SD below test SD | test SD at least twice the training SD |
| --- | --- | --- | --- |
| pairs of this section | 8 | 5 | 4 |
| pairs of section (j) | 3 | 2 | 1 |
| all | 11 | 7 | 5 |

<!-- table: sd_summary_all -->
| pairs of both sections | count | test / training, smallest and largest |
| --- | --- | --- |
| test SD at least twice the training SD | 5 | 2.1 and 10.3 |
| the others | 6 | 0.68 and 1.21 |

Limitations. The LOL-v1 test set has 15 images, so its three ratios are imprecise, as their intervals show.
Training outputs were not stored: the training-side values are those of `stats/`, and (i) re-inferred a sample
of training frames for Retinexformer and CIDNet to check them. URetinex-Net was not part of that sample. The
Sony pair is the one of the manuscript, taken from its receipts.

## (d) Prescribed multiplier against the oracle global gain

What was measured. p is the multiplier the rule prescribes for a frame and a* the gain an oracle would choose.
A frame is changed when abs(p - 1) exceeds 1e-4, the threshold behind the count of changed frames in the
manuscript. "p > a*" means that the rule brightens more than the oracle would; "a* > 1" means that the oracle
asks for brightening. Correlations are between log p and log a*.

Scenes, Retinexformer on Sony. Scene values are means over the frames of a scene.

<!-- table: scene_level -->
| quantity (Retinexformer on Sony, scene means of log p and log a*) | value |
| --- | --- |
| test scenes | 50 |
| scenes with at least one changed frame | 17 |
| Pearson correlation over these scenes | 0.71 |
| its bootstrap 95% interval | [-0.04, +0.90] |
| Pearson correlation with one scene left out, smallest | 0.29 (without scene 10167) |
| Pearson correlation with one scene left out, largest | 0.76 |
| Spearman correlation over these scenes | 0.33 |
| its p-value | 0.20 |
| its bootstrap 95% interval | [-0.28, +0.81] |
| of these scenes, those whose mean log a* is positive | 13 |
| scenes whose mean log a* is positive, all scenes | 25 of 50 |
| pooled gain over the 598 frames (dB) | +0.206 |
| share of the summed frame gains that comes from one scene (%) | 41.5 (scene 10167) |
| changed frames | 148 |
| frames with a* > 1 | 301 |
| of these, frames the rule leaves unchanged | 179 |

The Pearson correlation over the scenes with a changed frame rests on one scene: without it the correlation
drops to the smallest value of the table, and that scene alone supplies the share of the summed gain shown.
The rank correlation is lower and its interval includes zero. The scene-level data therefore do not show that
the multiplier follows the oracle gain.

Frames, all eighteen pairs: the ten pairs on which the manuscript reports the rule, the six pairs of (a), and
Retinexformer and CIDNet on LOL-v1 from the post hoc run of (a).

<!-- table: multiplier_pairs -->
| benchmark | model | changed frames | p > a* among changed (%) | median of p / a* among changed | a* > 1 among changed (%) | a* > 1 among all frames (%) | Spearman(log p, log a*) on changed | gain (dB) | trained with this benchmark's references |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sony | Retinexformer | 148 of 598 | 33.1 | 0.954 | 82.4 | 50.3 | +0.49 | +0.206 | yes |
| Sony | SNR-Net | 128 of 598 | 38.3 | 0.955 | 69.5 | 49.0 | +0.16 | +0.054 | yes |
| Sony | LightenDiffusion | 146 of 598 | 30.8 | 0.887 | 74.0 | 51.3 | +0.15 | +0.050 | no |
| Sony | Zero-DCE++ | 321 of 598 | 82.2 | 1.301 | 20.6 | 20.7 | +0.62 | -0.018 | no |
| LOL-v1 (Table 1 cache) | Zero-DCE++ | 15 of 15 | 33.3 | 0.954 | 93.3 | 93.3 | +0.54 | +3.008 | no |
| LOL-v1 (Table 1 cache) | SNR-Net | 13 of 15 | 92.3 | 1.075 | 46.2 | 53.3 | -0.12 | -2.880 | yes |
| LOL-v1 (Table 1 cache) | LLFormer | 11 of 15 | 81.8 | 1.109 | 45.5 | 46.7 | +0.01 | -2.517 | yes |
| LOL-v1 (Table 1 cache) | GSAD | 13 of 15 | 53.8 | 1.044 | 69.2 | 66.7 | -0.31 | -1.230 | yes |
| LOL-v1 (Table 1 cache) | LightenDiffusion | 14 of 15 | 78.6 | 1.055 | 71.4 | 66.7 | +0.34 | +0.193 | no |
| LOL-v1 (Table 1 cache) | URetinex-Net | 13 of 15 | 84.6 | 1.146 | 76.9 | 66.7 | +0.27 | -1.175 | yes |
| LOLv2-real | Retinexformer | 84 of 100 | 77.4 | 1.189 | 47.6 | 47.0 | -0.40 | -2.738 | yes |
| LOLv2-real | CIDNet | 100 of 100 | 91.0 | 1.329 | 57.0 | 57.0 | -0.08 | -5.525 | yes |
| LOLv2-real | Zero-DCE++ | 98 of 100 | 55.1 | 1.067 | 76.5 | 77.0 | +0.26 | -0.824 | no |
| LOLv2-syn | Retinexformer | 82 of 100 | 64.6 | 1.033 | 56.1 | 57.0 | -0.11 | -0.630 | yes |
| LOLv2-syn | CIDNet | 70 of 100 | 65.7 | 1.034 | 54.3 | 54.0 | -0.15 | -0.668 | yes |
| LOLv2-syn | Zero-DCE++ | 69 of 100 | 30.4 | 0.908 | 73.9 | 68.0 | -0.47 | -0.123 | no |
| LOL-v1 (new run) | Retinexformer | 13 of 15 | 76.9 | 1.084 | 76.9 | 80.0 | -0.36 | -2.686 | yes |
| LOL-v1 (new run) | CIDNet | 11 of 15 | 81.8 | 1.075 | 72.7 | 73.3 | -0.34 | -1.300 | yes |

<!-- table: multiplier_summary -->
| quantity | Sony pairs | other pairs |
| --- | --- | --- |
| pairs | 4 | 14 |
| Spearman on changed frames, smallest and largest | +0.15 and +0.62 | -0.47 and +0.54 |
| share of frames changed, smallest and largest (%) | 21 and 54 | 69 and 100 |
| largest distance between a* > 1 among changed and among all frames (points) | 32.1 | 10.3 |
| pairs in which p > a* on most changed frames | 1 | 12 |

Two columns must not be compared across benchmarks. The share of changed frames with a* > 1 is tied to how many
frames the rule changes: where it changes almost every frame, as in the LOL family, that share cannot differ
much from the share over all frames whatever the rule does, and on Sony it changes a minority of the frames.
The share with p > a* is tied to the size of the multipliers, which differs between benchmarks. Within Sony,
three of the four models have a* > 1 on 69.5 to 82.4 percent of the changed frames against about half of all
frames; for the fourth, Zero-DCE++, the two shares are nearly equal.

The ten pairs of the manuscript were recomputed here from the cached outputs and agree with its receipts. For
Retinexformer on Sony the dump of Table 1 comes from another inference pass than the cache from which the
correction is computed, which is why its stored oracle gains differ in the fourth decimal.

<!-- table: multiplier_acceptance -->
| check against numbers/method_260909/final_rule.json and numbers/compare_methods.json | value |
| --- | --- |
| pairs of the manuscript recomputed | 10 |
| largest difference of the pooled gain (dB) | 1.9e-06 |
| largest difference of the PSNR before the rule (dB) | 7.9e-07 |
| largest difference of a frame's oracle gain from the one stored with Table 1: Retinexformer on Sony | 2.8e-04 |
| the same for the other pairs | 2.7e-15 |
| all within the tolerance of the script | yes |

The threshold for a changed frame matters for one pair outside Sony. With CIDNet on LOL-v1 one frame has a
multiplier between the two thresholds, and the rank correlation moves with it. With the smaller threshold the
lowest of the fourteen correlations outside Sony would be that value, -0.490, instead of -0.47. On Sony the
count of changed frames moves by a few frames; the correlations at the smaller threshold were not recorded.

<!-- table: threshold_note -->
| pair | threshold on p - 1 | changed frames | Spearman on changed frames | file |
| --- | --- | --- | --- | --- |
| CIDNet, LOL-v1 | 1e-4 | 11 | -0.336 | multiplier_ratio_all.json |
| CIDNet, LOL-v1 | 1e-9 | 12 | -0.490 | newbench_posthoc.json |
| Retinexformer, Sony | 1e-4 | 148 | +0.494 | multiplier_ratio_all.json |
| Retinexformer, Sony | 1e-9 | 151 | not recorded | newbench_anchor.json |

Limitations. The rank correlations on LOL-v1 rest on at most 15 frames. Frames of one scene are not
independent, so the frame-level correlations on Sony carry no interval here; the scene-level table is the one
to read for uncertainty.

## (e) Band-wise reference correlation for four Sony models

What was measured. Table 2 of the manuscript gives the pooled band-wise reference correlation of Eq. (1) for
Retinexformer and for the short-exposure input. Here it is computed for the three other models with Sony
outputs as well. Each output or input frame is multiplied by its own oracle global gain; luminance is
0.299 R + 0.587 G + 0.114 B; radial frequency is cut into bands of width 0.05 up to 0.50 cycles per pixel, with
the corner of the spectrum as the last band; band powers and the real cross term are summed over the frames of
one exposure before the ratio is formed. No noise correction is applied in this section.

<!-- table: rho_0033 -->
| band (cycles per pixel) | short-exposure input | Retinexformer | SNR-Net | LightenDiffusion | Zero-DCE++ |
| --- | --- | --- | --- | --- | --- |
| 0.00 to 0.05 | 0.923 | 0.995 | 0.993 | 0.954 | 0.946 |
| 0.05 to 0.10 | 0.541 | 0.809 | 0.766 | 0.555 | 0.535 |
| 0.10 to 0.15 | 0.310 | 0.674 | 0.612 | 0.398 | 0.279 |
| 0.15 to 0.20 | 0.207 | 0.587 | 0.507 | 0.286 | 0.177 |
| 0.20 to 0.25 | 0.148 | 0.511 | 0.374 | 0.207 | 0.121 |
| 0.25 to 0.30 | 0.112 | 0.444 | 0.368 | 0.149 | 0.092 |
| 0.30 to 0.35 | 0.089 | 0.390 | 0.324 | 0.118 | 0.072 |
| 0.35 to 0.40 | 0.069 | 0.357 | 0.111 | 0.095 | 0.056 |
| 0.40 to 0.45 | 0.053 | 0.327 | 0.227 | 0.087 | 0.042 |
| 0.45 to 0.50 | 0.045 | 0.295 | 0.182 | 0.080 | 0.037 |
| 0.50 to 0.71 | 0.025 | 0.102 | 0.025 | 0.022 | 0.022 |

<!-- table: rho_004 -->
| band (cycles per pixel) | short-exposure input | Retinexformer | SNR-Net | LightenDiffusion | Zero-DCE++ |
| --- | --- | --- | --- | --- | --- |
| 0.00 to 0.05 | 0.888 | 0.996 | 0.995 | 0.962 | 0.941 |
| 0.05 to 0.10 | 0.609 | 0.858 | 0.823 | 0.680 | 0.654 |
| 0.10 to 0.15 | 0.454 | 0.753 | 0.704 | 0.554 | 0.445 |
| 0.15 to 0.20 | 0.346 | 0.672 | 0.608 | 0.447 | 0.317 |
| 0.20 to 0.25 | 0.261 | 0.595 | 0.490 | 0.355 | 0.228 |
| 0.25 to 0.30 | 0.206 | 0.529 | 0.466 | 0.284 | 0.176 |
| 0.30 to 0.35 | 0.169 | 0.483 | 0.420 | 0.242 | 0.145 |
| 0.35 to 0.40 | 0.138 | 0.449 | 0.202 | 0.202 | 0.117 |
| 0.40 to 0.45 | 0.114 | 0.417 | 0.328 | 0.179 | 0.096 |
| 0.45 to 0.50 | 0.102 | 0.392 | 0.287 | 0.165 | 0.088 |
| 0.50 to 0.71 | 0.071 | 0.275 | 0.116 | 0.079 | 0.065 |

<!-- table: rho_01 -->
| band (cycles per pixel) | short-exposure input | Retinexformer | SNR-Net | LightenDiffusion | Zero-DCE++ |
| --- | --- | --- | --- | --- | --- |
| 0.00 to 0.05 | 0.891 | 0.997 | 0.995 | 0.979 | 0.961 |
| 0.05 to 0.10 | 0.756 | 0.937 | 0.918 | 0.867 | 0.860 |
| 0.10 to 0.15 | 0.699 | 0.888 | 0.864 | 0.807 | 0.768 |
| 0.15 to 0.20 | 0.632 | 0.839 | 0.810 | 0.727 | 0.665 |
| 0.20 to 0.25 | 0.560 | 0.782 | 0.739 | 0.629 | 0.552 |
| 0.25 to 0.30 | 0.503 | 0.743 | 0.700 | 0.547 | 0.472 |
| 0.30 to 0.35 | 0.456 | 0.716 | 0.666 | 0.485 | 0.412 |
| 0.35 to 0.40 | 0.411 | 0.686 | 0.592 | 0.432 | 0.360 |
| 0.40 to 0.45 | 0.379 | 0.664 | 0.599 | 0.403 | 0.322 |
| 0.45 to 0.50 | 0.360 | 0.648 | 0.576 | 0.394 | 0.306 |
| 0.50 to 0.71 | 0.284 | 0.564 | 0.437 | 0.278 | 0.240 |

<!-- table: rho_summary -->
| output | cells in which the input is below the output | at 0.033 s | at 0.04 s | at 0.1 s | top band at 0.033 s | top band at 0.04 s | top band at 0.1 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Retinexformer | 33 of 33 | 11 of 11 | 11 of 11 | 11 of 11 | 0.102 | 0.275 | 0.564 |
| SNR-Net | 33 of 33 | 11 of 11 | 11 of 11 | 11 of 11 | 0.025 | 0.116 | 0.437 |
| LightenDiffusion | 31 of 33 | 10 of 11 | 11 of 11 | 10 of 11 | 0.022 | 0.079 | 0.278 |
| Zero-DCE++ | 7 of 33 | 1 of 11 | 2 of 11 | 4 of 11 | 0.022 | 0.065 | 0.240 |
| short-exposure input |  |  |  |  | 0.025 | 0.071 | 0.284 |
| frames | 598 | 28 | 180 | 390 |  |  |  |

The script reproduces the cells of Table 2 to the printed digit.

<!-- table: rho_acceptance -->
| check against Table 2 of the manuscript | value |
| --- | --- |
| printed cells compared (Retinexformer and input columns) | 66 |
| cells that differ at the printed digit | 0 |
| largest difference from a printed value | 0.0005 |

Limitations. These are raw correlations. The manuscript marks several input cells at the two shortest exposures
as unstable under its noise correction; the comparison of input and output in those cells is correspondingly
weak for every model.

## (f) Price of each protocol choice, per pair

What was measured, from the receipts only. Plain is the protocol of Table 1: PSNR averaged over frames, 8-bit
rounding, no rectification. Rectification is the gain from scaling the output so that its mean equals that of
the reference. The 8-bit rule is rounding minus truncation: "printed" are the checkpoints the manuscript
prices, and "from the per-frame dump" is the same quantity for every pair (CLAHE writes 8-bit output, so the
choice does not apply to it). Aggregation is frame-mean PSNR minus the PSNR of the pooled mean squared error.
The last LOL row is the third checkpoint of the 8-bit comparison, CIDNet trained with the perceptual loss; it
is not a row of Table 1.

<!-- table: protocol -->
| benchmark | method | family | plain PSNR (dB) | rectification (dB) | 8-bit rule, printed in the manuscript (dB) | 8-bit rule, from the per-frame dump (dB) | aggregation (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LOL | CLAHE | training-free or self-supervised | 9.13 | +9.81 |  |  | 0.82 |
| LOL | Zero-DCE++ | training-free or self-supervised | 15.34 | +4.73 |  | +0.066 | 2.03 |
| LOL | SCI | training-free or self-supervised | 14.85 | +4.20 |  | +0.070 | 2.10 |
| LOL | AR (in-house) | training-free or self-supervised | 11.04 | +8.90 |  | +0.056 | 1.20 |
| LOL | LightenDiffusion | unpaired | 20.12 | +3.60 |  | +0.048 | 1.03 |
| LOL | URetinex-Net | paired | 19.86 | +4.76 |  | +0.018 | 1.64 |
| LOL | SNR-Net | paired | 24.61 | +2.20 |  | +0.011 | 2.19 |
| LOL | LLFormer | paired | 23.65 | +2.46 |  | +0.011 | 2.52 |
| LOL | GSAD | paired | 22.81 | +4.90 |  | +0.079 | 3.31 |
| LOL | Retinexformer | paired | 25.15 | +2.02 | +0.082 | +0.082 | 0.92 |
| LOL | CIDNet | paired | 23.61 | +4.62 | +0.110 | +0.110 | 2.97 |
| LOL | CIDNet (perc.) | paired | 23.84 |  | +0.031 | +0.031 |  |
| Sony | CLAHE | training-free or self-supervised | 13.32 | +1.43 |  |  | 0.97 |
| Sony | Zero-DCE++ | training-free or self-supervised | 12.74 | +0.01 |  | -0.004 | 1.16 |
| Sony | SCI | training-free or self-supervised | 11.80 | +0.93 |  | -0.008 | 1.06 |
| Sony | AR (in-house) | training-free or self-supervised | 12.93 | -0.26 |  | +0.027 | 1.10 |
| Sony | LightenDiffusion | unpaired | 17.09 | +0.89 |  | +0.017 | 1.39 |
| Sony | SNR-Net | paired | 22.87 | +1.24 |  | +0.010 | 1.56 |
| Sony | Retinexformer | paired | 24.44 | +1.16 |  | +0.011 | 1.45 |

<!-- table: protocol_ranges -->
| protocol choice | pairs | smallest (dB) | largest (dB) |
| --- | --- | --- | --- |
| reference-mean rectification, all pairs | 18 | -0.26 | +9.81 |
| reference-mean rectification, paired-supervised | 8 | +1.16 | +4.90 |
| 8-bit rule, the checkpoints printed in the manuscript | 3 | +0.031 | +0.110 |
| 8-bit rule, from the per-frame dump | 16 | -0.008 | +0.110 |
| 8-bit rule from the dump: pairs with a negative value | 2 |  |  |
| PSNR aggregation, all pairs | 18 | +0.82 | +3.31 |

The 8-bit rule is negative for two Sony pairs, so the sign of that choice is not fixed. The rendition example
of the manuscript is the score of a checkpoint on a rendition other than its own, not a difference, and stays out of the
table; `tab_protocol.txt` repeats it.

Order of the methods. Rectification alone changes the order of some method pairs; aggregation by pooled mean
squared error changes none.

<!-- table: rank_summary -->
| benchmark | methods | method pairs whose order changes under rectification | under pooled-MSE aggregation |
| --- | --- | --- | --- |
| LOL | 11 | 8 of 55 | 0 of 55 |
| Sony | 7 | 2 of 21 | 0 of 21 |

<!-- table: rank_lol -->
| rank | plain protocol | PSNR (dB) | with rectification | PSNR (dB) |
| --- | --- | --- | --- | --- |
| 1 | Retinexformer | 25.15 | CIDNet | 28.23 |
| 2 | SNR-Net | 24.61 | GSAD | 27.71 |
| 3 | LLFormer | 23.65 | Retinexformer | 27.17 |
| 4 | CIDNet | 23.61 | SNR-Net | 26.81 |
| 5 | GSAD | 22.81 | LLFormer | 26.11 |
| 6 | LightenDiffusion | 20.12 | URetinex-Net | 24.62 |
| 7 | URetinex-Net | 19.86 | LightenDiffusion | 23.72 |
| 8 | Zero-DCE++ | 15.34 | Zero-DCE++ | 20.08 |
| 9 | SCI | 14.85 | AR (in-house) | 19.94 |
| 10 | AR (in-house) | 11.04 | SCI | 19.05 |
| 11 | CLAHE | 9.13 | CLAHE | 18.94 |

<!-- table: rank_sony -->
| rank | plain protocol | PSNR (dB) | with rectification | PSNR (dB) |
| --- | --- | --- | --- | --- |
| 1 | Retinexformer | 24.44 | Retinexformer | 25.60 |
| 2 | SNR-Net | 22.87 | SNR-Net | 24.11 |
| 3 | LightenDiffusion | 17.09 | LightenDiffusion | 17.99 |
| 4 | CLAHE | 13.32 | CLAHE | 14.75 |
| 5 | AR (in-house) | 12.93 | Zero-DCE++ | 12.75 |
| 6 | Zero-DCE++ | 12.74 | SCI | 12.73 |
| 7 | SCI | 11.80 | AR (in-house) | 12.67 |

Which methods rectification promotes. Rectification multiplies every output frame by one number taken from
the reference. A method whose error is mostly an error of global brightness therefore gets more back from it
than a method whose error lies elsewhere. The next tables set the rectification gain of every method of Table 1
against its global share, the share of its squared error that the oracle global gain removes (the column gl.
of Table 1); the methods are in the order of their plain PSNR (`rect_vs_global_share.py`).

<!-- table: rect_share_lol -->
| method | plain PSNR (dB) | global share (%) | rectification gain (dB) |
| --- | --- | --- | --- |
| Retinexformer | 25.15 | 41.4 | +2.02 |
| SNR-Net | 24.61 | 53.7 | +2.20 |
| LLFormer | 23.65 | 63.9 | +2.46 |
| CIDNet | 23.61 | 75.7 | +4.62 |
| GSAD | 22.81 | 80.9 | +4.90 |
| LightenDiffusion | 20.12 | 62.7 | +3.60 |
| URetinex-Net | 19.86 | 73.5 | +4.76 |
| Zero-DCE++ | 15.34 | 75.7 | +4.73 |
| SCI | 14.85 | 70.1 | +4.20 |
| AR (in-house) | 11.04 | 86.5 | +8.90 |
| CLAHE | 9.13 | 88.2 | +9.81 |

<!-- table: rect_share_sony -->
| method | plain PSNR (dB) | global share (%) | rectification gain (dB) |
| --- | --- | --- | --- |
| Retinexformer | 24.44 | 27.0 | +1.16 |
| SNR-Net | 22.87 | 33.6 | +1.24 |
| LightenDiffusion | 17.09 | 27.3 | +0.89 |
| CLAHE | 13.32 | 26.2 | +1.43 |
| AR (in-house) | 12.93 | 15.0 | -0.26 |
| Zero-DCE++ | 12.74 | 28.4 | +0.01 |
| SCI | 11.80 | 41.4 | +0.93 |

<!-- table: rect_share_summary -->
| benchmark | methods | Spearman of rectification gain with global share | methods without the in-house model | Spearman without it | Spearman among the five methods with the highest plain PSNR | global share, smallest to largest (%) | rectification gain, smallest to largest (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LOL | 11 | +0.955 | 10 | +0.939 | +1.000 | 41.4 to 88.2 | +2.02 to +9.81 |
| Sony | 7 | +0.143 | 6 | -0.371 | +0.300 | 15.0 to 41.4 | -0.26 to +1.43 |

On LOL the two columns rank the methods almost alike: the rank correlation is +0.955 over the eleven methods
and +0.939 without the in-house model, and among the five methods with the highest plain PSNR the order is the
same (+1.000). Of those five, CIDNet and GSAD have the largest global shares and the largest rectification
gains, and these are the two that move from fourth and fifth to first and second in the table of ranks above.
On Sony the relation does not hold: the correlation is +0.143 over the seven methods and -0.371 without the
in-house model. The global shares are smaller there (15.0 to 41.4 percent) and so are the rectification gains
(-0.26 to +1.43 dB).

Rectified score against the score after the oracle global gain. The next tables set the rectified PSNR of
every method beside its PSNR after the oracle global gain a*, with the output clipped and rounded to 8 bits
(the field `psnr_gainfix` of the dump); both are means over frames, and the difference is taken before
rounding.

<!-- table: rect_oracle_lol -->
| method | plain PSNR (dB) | rectified PSNR (dB) | PSNR after the oracle global gain (dB) | rectified minus oracle (dB) |
| --- | --- | --- | --- | --- |
| Retinexformer | 25.15 | 27.17 | 27.22 | -0.05 |
| SNR-Net | 24.61 | 26.81 | 26.80 | +0.01 |
| LLFormer | 23.65 | 26.11 | 26.18 | -0.07 |
| CIDNet | 23.61 | 28.23 | 28.13 | +0.10 |
| GSAD | 22.81 | 27.71 | 27.74 | -0.03 |
| LightenDiffusion | 20.12 | 23.72 | 23.86 | -0.14 |
| URetinex-Net | 19.86 | 24.62 | 24.79 | -0.17 |
| Zero-DCE++ | 15.34 | 20.08 | 20.64 | -0.56 |
| SCI | 14.85 | 19.05 | 19.51 | -0.46 |
| AR (in-house) | 11.04 | 19.94 | 20.31 | -0.37 |
| CLAHE | 9.13 | 18.94 | 18.65 | +0.29 |

<!-- table: rect_oracle_sony -->
| method | plain PSNR (dB) | rectified PSNR (dB) | PSNR after the oracle global gain (dB) | rectified minus oracle (dB) |
| --- | --- | --- | --- | --- |
| Retinexformer | 24.44 | 25.60 | 25.78 | -0.18 |
| SNR-Net | 22.87 | 24.11 | 24.23 | -0.12 |
| LightenDiffusion | 17.09 | 17.99 | 18.58 | -0.59 |
| CLAHE | 13.32 | 14.75 | 14.94 | -0.19 |
| AR (in-house) | 12.93 | 12.67 | 13.81 | -1.14 |
| Zero-DCE++ | 12.74 | 12.75 | 14.10 | -1.35 |
| SCI | 11.80 | 12.73 | 14.12 | -1.39 |

<!-- table: rect_oracle_summary -->
| benchmark | methods | rectified minus oracle, smallest to largest (dB) | the same among the five methods with the highest plain PSNR (dB) | method pairs the two scores order differently | the same without the in-house model | Spearman of the two scores |
| --- | --- | --- | --- | --- | --- | --- |
| LOL | 11 | -0.56 to +0.29 | -0.07 to +0.10 | 0 of 55 | 0 of 45 | +1.000 |
| Sony | 7 | -1.39 to -0.12 | -1.14 to -0.12 | 1 of 21 | 1 of 15 | +0.964 |

On LOL the two scores differ by -0.56 to +0.29 dB over the eleven methods and by -0.07 to +0.10 dB among the
five with the highest plain PSNR, and they put no pair of methods in a different order. There the rectified
score is in effect the score after the oracle global gain, so the rectified ranking is the ranking of what is
left once the global term is taken out. On Sony rectification falls short of the oracle gain for all seven
methods (-1.39 to -0.12 dB), and one pair of methods, Zero-DCE++ and SCI, is ordered differently.

Limitations. Rectification uses the mean of the reference, so the rectified order is not a ranking a deployed
method could obtain; the tables show how far a common reporting habit moves the order. The rank correlations
with the global share and the comparison with the score after the oracle global gain were computed after the
tables of ranks had been seen. They describe eleven and seven methods and are not a test, the LOL test set has
15 images, and the relation with the global share is found on one of the two benchmarks only. Rectification
scales by the ratio of two means and the oracle gain is a least-squares fit, so the two scores are not equal in
general; Sony is the example.

## (g) Error shares by how a method was trained

What was measured, from the dump behind Table 1. Global share, channel share and remainder are the three
shares of squared error of Table 1. The groups are: paired-supervised (URetinex-Net, SNR-Net, LLFormer, GSAD,
Retinexformer, CIDNet); unpaired, zero-reference or self-supervised (Zero-DCE++, SCI, the in-house model,
LightenDiffusion); classical or input (CLAHE and the input itself). Cells give the smallest and the largest
value of a group; `tab_shares.txt` has the rows of every method.

<!-- table: shares -->
| benchmark | group | PSNR (dB) | global share (%) | channel share (%) | remainder (%) | Delta_16 (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| LOL | paired-supervised | 19.86 to 25.15 | 41.4 to 80.9 | 1.1 to 4.3 | 17.8 to 54.5 | 1.13 to 2.29 |
| LOL | unpaired, zero-reference, self-supervised | 11.04 to 20.12 | 62.7 to 86.5 | 0.8 to 3.6 | 12.7 to 33.7 | 0.88 to 1.87 |
| LOL | classical, input | 7.77 to 9.13 | 88.2 | 0.4 to 0.7 | 11.2 to 11.4 | 2.99 to 3.15 |
| Sony | paired-supervised | 22.87 to 24.44 | 27.0 to 33.6 | 8.8 to 9.9 | 56.5 to 64.2 | 1.19 to 1.35 |
| Sony | unpaired, zero-reference, self-supervised | 11.80 to 17.09 | 15.0 to 41.4 | 3.5 to 23.9 | 48.8 to 81.5 | 0.75 to 1.71 |
| Sony | classical, input | 11.50 to 13.32 | 21.7 to 26.2 | 4.1 to 4.6 | 69.7 to 73.7 | 1.14 to 1.22 |

<!-- table: shares_spearman -->
| benchmark | methods | PSNR against global share | against channel share | against remainder | against Delta_16 |
| --- | --- | --- | --- | --- | --- |
| LOL | 11 | -0.73 | +0.65 | +0.79 | -0.18 |
| Sony | 7 | -0.25 | +0.57 | -0.14 | +0.39 |

The ranges of the groups overlap on both benchmarks: the shares do not separate by training type.

Limitations. The groups hold two to six methods. Training type is confounded with the PSNR level, and the rank
correlations are over 11 and 7 methods.

## (h) Corrections to the manuscript

1. Scale of the rule (Sec. 2). The manuscript defines images on [0,255] and writes the multiplier with
   1 / Q_q(y). On that scale it reads clip(255 / Q_q(y), 0.5, 2). The code works on [0,1], so no number changes.
2. Input of the convolutional predictor (Sec. 3). The manuscript describes it as a predictor on the input
   frame. It reads the short-exposure input and the model output, 12 channels in all, as documented under
   "Definitions behind the diagnostics" in the top-level README.
3. Scope of "the global term is a generalisation gap" (abstract, Sec. 3 and the closing section). The sentence
   rests on one pair. Section (c) supports it for four of eight pairs and not for the other four, and with the
   three pairs of (j) for five of eleven; it should be limited to those.
4. Scope of "raw input correlation is below the model's in every band and exposure" (Sec. 3). The model of that
   sentence is Retinexformer. Section (e) shows that it also holds for SNR-Net, in 31 of 33 cells for
   LightenDiffusion, and not for Zero-DCE++.

## (i) Independent recomputation of (a) and (c)

`audit/audit_newbench_recompute.py` was written from the text of the plan alone, without reading
`newbench_anchor.py` or `newbench_infer.py`. Its first stage recomputes everything from the float outputs and
the reference images with its own percentile, metric and bootstrap (and its own seed); its second stage opens
the result files of (a) and compares. Bootstrap intervals are compared with a tolerance that allows for the
different seed. The whole audit was run after the results had been seen; besides the recomputation, its first and
third stages make further attempts to refute them, and the re-split, reference-level and benchmark-order tables
of (a), among others, come from these.

<!-- table: audit_summary -->
| item | value |
| --- | --- |
| quantities compared | 582 |
| outside tolerance | 0 |
| tolerance on PSNR and gain (dB) | 0.001 |
| tolerance on percentages (points) | 0.1 |
| tolerance on standard deviations | 0.0001 |
| largest difference of a frame gain (dB) | 1.4e-04 |
| largest difference of a frame multiplier p | 1.9e-06 |
| largest difference of a frame oracle gain a* | 6.2e-08 |
| frames whose saturation flag differs | 0 |
| reference images decoded with two libraries, mismatches | 0 of 92 |
| s_B identical under the five percentile interpolation rules | yes |
| largest change of a pooled gain across those rules (dB) | 0.0015 |

Saturation threshold. The plan fixed 0.999 on the [0,1] scale. A threshold of exactly one gives the same s_B.
Lower thresholds raise it; at the loosest threshold tried it reaches 86.3 percent on LOLv2-syn, still below the
99 percent at which the precondition holds. Counting each distinct reference once changes little.

<!-- table: sens_threshold -->
| benchmark | Q at least 1.0 | Q at least 0.999 | Q at least 0.995 | Q at least 0.99 | Q at least 0.98 | Q at least 0.95 | Q at least 0.9 | distinct training references | s_B over distinct references (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LOLv2-real | 19.9 | 19.9 | 22.8 | 24.4 | 28.3 | 38.0 | 56.0 | 599 | 20.4 |
| LOL-v1 | 25.2 | 25.2 | 28.5 | 29.3 | 32.4 | 43.3 | 59.2 | 399 | 23.8 |
| LOLv2-syn | 33.6 | 33.6 | 39.7 | 42.8 | 54.9 | 74.8 | 86.3 | 894 | 33.7 |

Quantisation. Under truncation the losses are slightly smaller, by at most 0.141 dB, and no pooled gain changes
sign.

<!-- table: sens_quantisation -->
| benchmark | model | gain, round half to even (dB) | round half up | truncation | no quantisation | truncation minus rounding | sign of the pooled gain changes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LOLv2-real | Retinexformer | -2.738 | -2.738 | -2.700 | -2.738 | +0.037 | no |
| LOLv2-real | CIDNet | -5.525 | -5.525 | -5.463 | -5.526 | +0.061 | no |
| LOLv2-real | Zero-DCE++ | -0.824 | -0.824 | -0.786 | -0.824 | +0.038 | no |
| LOLv2-syn | Retinexformer | -0.630 | -0.630 | -0.562 | -0.630 | +0.068 | no |
| LOLv2-syn | CIDNet | -0.668 | -0.668 | -0.619 | -0.668 | +0.049 | no |
| LOLv2-syn | Zero-DCE++ | -0.123 | -0.123 | -0.120 | -0.123 | +0.003 | no |
| LOL-v1 | Retinexformer | -2.686 | -2.686 | -2.557 | -2.687 | +0.129 | no |
| LOL-v1 | CIDNet | -1.300 | -1.300 | -1.159 | -1.300 | +0.141 | no |
| LOL-v1 | URetinex-Net | -1.174 | -1.174 | -1.065 | -1.174 | +0.108 | no |
| LOL-v1 | Zero-DCE++ | +3.008 | +3.008 | +3.033 | +3.008 | +0.025 | no |

Training frames. The outputs of training frames were not stored, so the training-side values of (c) cannot be
recomputed from files. A second script re-inferred a sample on the CPU with an inference loop written for the
purpose, after validating that loop on test frames against the stored outputs.

<!-- table: spotcheck -->
| model | benchmark | training frames re-inferred | largest difference of a* | largest difference of PSNR (dB) | test frames re-inferred | largest difference of an output value |
| --- | --- | --- | --- | --- | --- | --- |
| Retinexformer | LOLv2-syn | 12 | 1.5e-04 | 0.022 | 3 | 4.6e-04 |
| Retinexformer | LOL-v1 | 12 | 1.3e-04 | 0.003 | 3 | 2.5e-04 |
| Retinexformer | LOLv2-real | 12 | 6.0e-05 | 0.003 | 3 | 2.6e-04 |
| CIDNet | LOLv2-syn | 12 | 8.9e-05 | 0.009 | 3 | 3.5e-04 |
| CIDNet | LOL-v1 | 12 | 1.7e-04 | 0.012 | 3 | 7.0e-04 |
| CIDNet | LOLv2-real | 12 | 2.7e-04 | 0.003 | 3 | 2.3e-04 |

What the audit does not establish. It recomputes from the same float outputs, so an error in the inference
itself would pass, apart from the sample above. The post hoc file of (a) is covered by the comparison stage;
sections (b), (d) and (e) are not covered by this audit and rest on their own checks against the receipts of
the manuscript.

## (j) Precondition of the correction on SMID and SDSD

What was measured. The correction was applied to the outputs of the Retinexformer checkpoints its authors
released for SMID, SDSD-indoor and SDSD-outdoor, on the processed form of these benchmarks that is distributed
with Retinexformer and SNR-Net. Split and reading are those of the official Retinexformer loaders. The test
scenes of SMID are the ones listed in `test_list.txt`, and every frame of a scene is scored against the one
reference of the scene. The test folders of SDSD are the ones named in the released configurations, and a
folder whose name carries the suffix `_2` goes with the folder of that name. Arrays are read at 960x512,
converted from BGR to RGB, and padded by reflection to a multiple of 4. For every frame `smid_sdsd_run.py`
records PSNR before and after the rule, p, a* and the percentiles of output and reference. A unit is a scene of
SMID or a folder of SDSD. The frames of a unit come from one scene or one clip and are not independent, so every
interval of this section resamples units. As in (a), whether the reference of a unit saturates is used only to
form two groups of units and is never seen by the rule. The rule, the scores and the thresholds are those of
"Definitions used throughout".

<!-- table: smid_constants -->
| quantity | value | read from |
| --- | --- | --- |
| bootstrap resamples (units resampled) | 20000 | smid_sdsd_anchor.json |
| bootstrap seed | 20261204 | smid_sdsd_anchor.json |
| benchmarks analysed | 3 | smid_sdsd_anchor.json |

The plan. `PREREG2_smid_sdsd_261203.md` was written on 3 December 2026, before any of the three datasets had
been downloaded; `PREREG2_smid_sdsd_261203_en.md` is a translation. As in (a) the record is the authors' own:
the hash of the file and the local time were noted when it was written and again when it was amended
(`PREREG2_smid_sdsd_261203.sha256`), and there is no external timestamp. Amendment 1 was appended after the
split sizes and the precondition statistic had been computed from the training references, and before any file
of per-frame results had been written. The wording of the amendment itself, that no model output, PSNR or gain
had been computed yet, is not right. The run logs and the record of the working session, kept by the authors and
not shipped, show that the three test runs had already started when it was appended (the times are in
`PREREG2_smid_sdsd_261203.sha256`) and had computed per-frame PSNR and gains in memory for part of their frames;
that the SMID run, on another machine, logged a running PSNR of its first test frames, before the rule, within a
few seconds of it, in a log that was read during the run (read before the amendment, it showed only the split
sizes; its first PSNR line was read about eleven seconds after the amendment); and that the first file of
per-frame results was written about seven minutes later.
Amendment 1 records s_B, notes that T3 is stated only
for a benchmark on which the precondition holds and therefore applies to none of the three, and adds intervals
for the two groups of T2; no decision rule was changed. The copy in this folder differs from the frozen file in
six lines, in which the name of the reply document, the name of a table of replies and two machine names are
replaced by bracketed placeholders, eight in all; apart from a particle of the Korean text next to a placeholder
in two lines, every other byte is unchanged. Its hash therefore is not a
recorded one. The field `prereg_sha256` of `smid_sdsd_anchor.json` is the second recorded hash, and running
`smid_sdsd_analyze.py` again writes the hash of the copy in its place.

One departure from amendment 1. It says that the two SDSD benchmarks are computed on the CPU. The training
frames of SDSD-outdoor were in the end computed on the GPU, like SMID, to save time; SDSD-indoor and the test
frames of SDSD-outdoor were computed on the CPU. Script and checkpoints are the same.

<!-- table: smid_split -->
| benchmark | training units | training frames | test units | test frames | training units whose reference saturates | s_B (%) | training reference frames | saturated among all training reference frames (%) | precondition holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 153 | 15763 | 49 | 5046 | 68 | 44.4 | 153 | 44.4 | no |
| SDSD-indoor | 56 | 1655 | 12 | 308 | 18 | 32.1 | 1655 | 35.7 | no |
| SDSD-outdoor | 106 | 2650 | 20 | 500 | 57 | 53.8 | 2650 | 53.1 | no |

The precondition fails on all three benchmarks, so the sign rule predicts a loss in each pair, and T3 applies
to none of them.

Harness check, passed on each benchmark before the gains of the rule on it were read; the printout that gave its
PSNR also gave the test-frame SD of a* used by T5 and the number of frames the rule brightens. The mean float PSNR over the test frames, the score of the
official test script, agrees with the value reported for Retinexformer within 0.05 dB on each benchmark.

<!-- table: smid_harness -->
| benchmark | test frames | float PSNR measured here (dB) | reported in the Retinexformer paper (dB) | difference (dB) | within 0.05 dB |
| --- | --- | --- | --- | --- | --- |
| SMID | 5046 | 29.151 | 29.15 | +0.001 | yes |
| SDSD-indoor | 308 | 29.765 | 29.77 | -0.005 | yes |
| SDSD-outdoor | 500 | 29.842 | 29.84 | +0.002 | yes |

Results. The first table has the pooled gain of each pair, the second the two groups of test units.

<!-- table: smid_pairs -->
| benchmark | test units | test frames | PSNR before | PSNR after | gain (dB) | 95% interval, units resampled | changed frames | units with a changed frame | units with a positive mean gain | lowest mean gain of a unit (dB) | gain of the oracle global gain (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 49 | 5046 | 29.145 | 23.782 | -5.364 | [-7.42, -3.42] | 3133 | 32 | 3 | -20.23 | +0.461 |
| SDSD-indoor | 12 | 308 | 29.758 | 23.980 | -5.779 | [-7.86, -3.67] | 252 | 10 | 0 | -11.33 | +0.843 |
| SDSD-outdoor | 20 | 500 | 29.835 | 25.372 | -4.463 | [-6.41, -2.58] | 450 | 18 | 1 | -12.26 | +2.163 |

<!-- table: smid_groups -->
| benchmark | reference saturates: units | frames | mean gain (dB) | 95% interval | reference does not saturate: units | frames | mean gain (dB) | 95% interval | difference of the two means (dB) | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 24 | 2569 | +0.078 | [-0.13, +0.38] | 25 | 2477 | -10.892 | [-13.23, -8.55] | +10.97 | [+8.62, +13.34] |
| SDSD-indoor | 5 | 136 | -2.496 | [-4.20, -0.79] | 7 | 172 | -8.209 | [-9.76, -6.72] | +5.71 | [+3.43, +8.09] |
| SDSD-outdoor | 4 | 100 | -0.039 |  | 16 | 400 | -5.377 |  | +5.34 |  |

All three pooled gains are negative and all three intervals exclude zero. On SMID the loss comes from the
scenes whose reference does not saturate: their mean gain is -10.892 dB, against +0.078 dB for the scenes whose
reference saturates, with an interval that includes zero. On SDSD-indoor the folders whose reference saturates
lose as well, -2.496 dB on average, with an interval below zero. On SDSD-outdoor only four test folders have a
saturating reference. The plan requires five units in each group, so T2 is not decided there, and the table
gives the two means and their difference without intervals.

<!-- table: smid_predictions -->
| prediction | SMID | SDSD-indoor | SDSD-outdoor |
| --- | --- | --- | --- |
| T1: pooled gain < 0 where the precondition does not hold | held | held | held |
| T2: units whose reference saturates gain more than the others (at least five units in each group) | held | held | not decided |
| T3: Spearman(log p, log a*) > 0 on the changed frames, only where the precondition holds | not applied | not applied | not applied |
| T5: SD of a* on training frames below SD on test frames | failed | held | held |

T1 held on all three benchmarks. T2 held on SMID and on SDSD-indoor. T5 failed on SMID, where the SD of a* is
larger on the training frames (0.0647) than on the test frames (0.0473), and held on the two SDSD benchmarks.
The training side uses the first four frames of every training unit, as the plan states.

<!-- table: smid_sd -->
| benchmark | training frames | test frames | SD of a*, training | SD of a*, test | test / training | training below test | mean of a*, training | mean of a*, test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 612 | 5046 | 0.0647 | 0.0473 | 0.73 | no | 0.974 | 0.992 |
| SDSD-indoor | 224 | 308 | 0.0386 | 0.0465 | 1.21 | yes | 1.003 | 0.978 |
| SDSD-outdoor | 424 | 500 | 0.0535 | 0.1204 | 2.25 | yes | 1.032 | 0.928 |

Post hoc. The next six tables were computed after the results above had been seen (`smid_sdsd_units.py`,
`sdsd_pair_similarity.py`, `smid_sdsd_multiplier.py`). The first counts the test units by what the rule does
to them. Every unit whose reference does not saturate is changed by the rule and has a negative mean gain, on
all three benchmarks. Most units whose reference saturates are left unchanged, because their output already
reaches the ceiling. Of the changed ones, those of SDSD-indoor all lose, and those of the other two benchmarks
are mixed.

<!-- table: smid_units_summary -->
| benchmark | reference saturates: units | unchanged | changed | negative mean gain | positive mean gain | reference does not saturate: units | unchanged | changed | negative mean gain | positive mean gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 24 | 17 | 7 | 4 | 3 | 25 | 0 | 25 | 25 | 0 |
| SDSD-indoor | 5 | 2 | 3 | 3 | 0 | 7 | 0 | 7 | 7 | 0 |
| SDSD-outdoor | 4 | 2 | 2 | 1 | 1 | 16 | 0 | 16 | 16 | 0 |
| all three | 33 | 21 | 12 | 8 | 4 | 48 | 0 | 48 | 48 | 0 |

The second table lists the test folders of SDSD-indoor. In three of the five folders whose reference saturates,
the 99.9th percentile of the output stays below the ceiling, the rule brightens the output, and the folder
loses (-4.484, -4.044 and -3.950 dB). The other two are unchanged. A saturating reference therefore does not
protect a unit whose output stops short of the ceiling.

<!-- table: sdsd_indoor_units -->
| folder | frames | reference saturates | Q_99.9 of the reference | mean Q_99.9 of the output | mean multiplier p | changed frames | mean a* | mean gain (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pair1 | 31 | no | 0.867 | 0.844 | 1.185 | 31 | 0.999 | -10.869 |
| pair11 | 30 | no | 0.859 | 0.853 | 1.173 | 30 | 0.985 | -8.584 |
| pair11_2 | 20 | no | 0.902 | 0.908 | 1.101 | 20 | 0.987 | -6.376 |
| pair19 | 30 | yes | 1.000 | 0.930 | 1.076 | 30 | 0.995 | -4.484 |
| pair19_2 | 20 | no | 0.867 | 0.836 | 1.196 | 20 | 0.997 | -11.327 |
| pair1_2 | 21 | no | 0.894 | 0.880 | 1.137 | 21 | 1.006 | -5.508 |
| pair21 | 30 | no | 0.906 | 0.895 | 1.117 | 30 | 1.002 | -8.479 |
| pair21_2 | 20 | no | 0.886 | 0.870 | 1.149 | 20 | 0.998 | -6.321 |
| pair4 | 26 | yes | 1.000 | 1.000 | 1.000 | 0 | 1.009 | +0.000 |
| pair4_2 | 30 | yes | 1.000 | 1.000 | 1.000 | 0 | 0.995 | +0.000 |
| pair9 | 30 | yes | 1.000 | 0.894 | 1.118 | 30 | 0.849 | -4.044 |
| pair9_2 | 20 | yes | 1.000 | 0.942 | 1.062 | 20 | 0.925 | -3.950 |

The third table shows how far the mean of the units whose reference saturates rests on single units. On SMID
the positive mean is the gain of one scene (+3.112 dB); the other scenes of the group have a mean of -0.053 dB.

<!-- table: smid_sat_group -->
| benchmark | units whose reference saturates | mean gain (dB) | unit with the highest gain | its gain (dB) | mean of the other units (dB) | lowest gain of a unit (dB) | mean over the changed units only (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 24 | +0.078 | 0145 | +3.112 | -0.053 | -0.998 | +0.269 |
| SDSD-indoor | 5 | -2.496 | pair4 | +0.000 | -3.120 | -4.484 | -4.159 |
| SDSD-outdoor | 4 | -0.039 | MVI_1026 | +0.046 | -0.068 | -0.203 | -0.079 |

The fourth table concerns the units of SDSD. By the rule of the loader a test folder and the folder that
carries its name with the suffix `_2` are both test folders. The table compares the first reference of a folder
with that of its partner, as the correlation of two thumbnails (96x54 pixels, mean over the channels), and sets
it against the same correlation between test folders of different names. A folder and its partner are not
repeats of one view, but their references are more alike than those of folders with different names.

<!-- table: sdsd_pair_similarity -->
| benchmark | test folders that have a partner with the suffix | correlation with the partner: smallest | median | largest | pairs of test folders with different names | their correlation: median | largest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SDSD-indoor | 6 | -0.268 | +0.301 | +0.478 | 15 | +0.031 | +0.449 |
| SDSD-outdoor | 10 | +0.140 | +0.395 | +0.794 | 45 | +0.101 | +0.720 |

The last two tables repeat for the three pairs of this section the comparison of (d) between the multiplier
and the oracle gain: on the test frames the rule changes, where abs(p - 1) exceeds 0.0001 as in (d), the rank
correlation of log p with log a*, and the share of frames with a* > 1 among the changed frames and among all
test frames. T3 of the plan is stated only for a benchmark on which the precondition holds, so these values are
not part of a decision; they are descriptive. Added to the fourteen pairs outside Sony of (d), whose rank
correlations run from -0.47 to +0.54, they give seventeen pairs outside Sony with a range of -0.47 to +0.61.

<!-- table: smid_multiplier -->
| benchmark | test frames | changed frames (abs(p - 1) above 0.0001) | Spearman(log p, log a*) on changed | a* > 1 among changed (%) | a* > 1 among all frames (%) |
| --- | --- | --- | --- | --- | --- |
| SMID | 5046 | 3131 | +0.097 | 41.5 | 41.6 |
| SDSD-indoor | 308 | 252 | +0.306 | 25.0 | 28.9 |
| SDSD-outdoor | 500 | 450 | +0.615 | 29.1 | 31.2 |

<!-- table: smid_multiplier_range -->
| pairs outside Sony | count | Spearman on changed frames, smallest and largest |
| --- | --- | --- |
| the pairs of (d) | 14 | -0.47 and +0.54 |
| with the three pairs of this section | 17 | -0.47 and +0.61 |

Independent recomputation. `audit/audit_smid_sdsd.py` was written separately from the two scripts above and
shares no function with them. It lists the units from the folders with its own code, recomputes s_B from the
training references with its own percentile, re-infers a random sample of test frames on the CPU and
recomputes p, a* and the PSNRs with integer 8-bit arithmetic, and recomputes the aggregates from the stored
per-frame values with its own resampling loop and another seed.

<!-- table: smid_audit -->
| benchmark | training and test units found | training units whose reference saturates | s_B (%) | test frames re-inferred on the CPU | largest difference of p | of a* | of PSNR before the rule (dB) | of PSNR after the rule (dB) | of float PSNR (dB) | largest difference of an aggregate from the main analysis | largest difference of an interval end (dB) | frames with p below one |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMID | 153 and 49 | 68 | 44.4 | 12 | 8.9e-05 | 6.1e-05 | 2.5e-03 | 1.9e-03 | 2.4e-03 | 0.0e+00 | 0.017 | 0 |
| SDSD-indoor | 56 and 12 | 18 | 32.1 | 12 | 3.3e-06 | 1.1e-15 | 0.0e+00 | 1.4e-04 | 7.1e-15 | 0.0e+00 | 0.042 | 0 |
| SDSD-outdoor | 106 and 20 | 57 | 53.8 | 12 | 4.1e-06 | 6.7e-16 | 3.6e-15 | 9.2e-05 | 7.1e-15 | 0.0e+00 | 0.074 | 0 |

The unit counts, the saturation counts and every aggregate agree with the main analysis. The test frames of
SMID were computed on a GPU and the sample was re-inferred on the CPU, which is why its differences are larger
than those of the two SDSD benchmarks, whose test frames were computed on the CPU in the first place. The ends
of the intervals differ because the audit resamples with another seed and fewer draws. The audit does not
re-infer training frames, so the training-side SDs rest on the main run alone.

Limitations. All three benchmarks fail the precondition, so this check, like (a), tests only the side of the
sign rule that predicts a loss; the side that predicts a gain still rests on Sony alone. One model was used,
the checkpoint its authors released for each benchmark. The SDSD test sets have 12 and 20 folders, and a folder
and its partner with the suffix `_2` are both among them. The two are not repeats of one view, but their
references correlate more than those of folders with different names (medians of +0.301 and +0.395 against
+0.031 and +0.101), so the folders cannot be taken as fully independent units. On SDSD-outdoor the group of
units whose reference saturates has four folders. SMID and the training frames of SDSD-outdoor were computed on
a GPU and the rest on the CPU; the sample of the audit bounds the difference between the two for the test
frames of SMID only. The runs used the following versions.

    CPU runs and audit   Python 3.13.9, NumPy 2.2.6, OpenCV 4.13.0, PyTorch 2.10.0
    GPU runs             NumPy 2.2.6, OpenCV 4.13.0, PyTorch 2.10.0
