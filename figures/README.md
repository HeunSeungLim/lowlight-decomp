# Figures

The manuscript's overview figure `fig_workflow.pdf` is the vector figure written by `fig1_mpl.py` from the panel
PNGs in this directory, `verdicts.json` and `../paper_tables/evidence.json` (run it from this directory).

The photo panels (`P1_input.png`, `P2_output.png`, `P3_gt.png`) are written by `make_panels.py`, and the residual
maps (`P_res_raw.png`, `P_lf_raw.png`, `P_blk_raw.png`, `P_hf_raw.png`) and `verdicts.json` by `build_overview.py`;
run both from the release root. They read the benchmark frame and the released Retinexformer checkpoint under
`$LLDATA` and the clone under `third_party/Retinexformer` (see the top-level README). `build_overview.py` also
draws an earlier raster version of the overview, which the manuscript does not use and which is not shipped.
`fig1_check.log` is the label-placement check that `fig1_mpl.py` writes.

The frame shown is Sony scene 10198 at 0.033 s. The benchmark `.npy` files are stored BGR; the scripts flip them
to RGB before inference, as the released loader does, and the frame scores 17.66 dB under that convention.

`fig_cmp_lol.pdf`: the LOL frame is selected by the largest PSNR range over the three learned methods SCI, CIDNet
(w/o perceptual loss) and Retinexformer (`pick_lol_frame` in `code/compare_methods.py`); the four methods displayed
are `FIG_METHODS` and differ from that selection set. Both are recorded in `fig_cmp_numbers.json` (`criterion`,
`displayed_set`).

The three photo panels are derived from one frame of the SID dataset (Chen et al., CVPR 2018) in the processed
form released with Retinexformer; `P2_output.png` is the output of the released Retinexformer checkpoint on it.
