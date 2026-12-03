"""Checks the numbers of README.md against the result files of this folder.

Every table of the README sits directly under a marker line `<!-- table: NAME -->`. For each marker this
script rebuilds the table from the JSON files and compares it with the README cell by cell, as text, so the
rounding shown in the README is part of the check.

Numbers in the running text are checked more weakly: each must occur in a cell of a checked table of the same
section (of any section, for the sections without tables) or in the short list of constants near the end of
this file. That catches a number left behind after a table changed; it does not catch a number quoted from the
wrong cell.

    python check_readme_numbers.py               exit status 0 when nothing differs
    python check_readme_numbers.py --print NAME  print one table (or `all`) as rebuilt from the result files

Standard library only.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def J(name):
    if name not in _cache:
        _cache[name] = json.load(open(os.path.join(HERE, name)))
    return _cache[name]


def f(x, nd):
    return f"{x:.{nd}f}"


def s(x, nd):
    return f"{x:+.{nd}f}"


def ci(c, nd=2):
    return f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def yn(b):
    return "yes" if b else "no"


DISPLAY = {"retinexformer": "Retinexformer", "snrnet": "SNR-Net", "lightendiff": "LightenDiffusion",
           "zerodcepp": "Zero-DCE++", "llformer": "LLFormer", "gsad": "GSAD", "uretinex": "URetinex-Net",
           "Retinexformer": "Retinexformer", "CIDNet": "CIDNet", "Zero-DCE++": "Zero-DCE++",
           "URetinex-Net": "URetinex-Net", "input": "input"}
AUDKEY = {("LOLv2-real", "Retinexformer"): "rf|LOLv2real", ("LOLv2-real", "CIDNet"): "cid|LOLv2real",
          ("LOLv2-real", "Zero-DCE++"): "zdce|LOLv2real", ("LOLv2-syn", "Retinexformer"): "rf|LOLv2syn",
          ("LOLv2-syn", "CIDNet"): "cid|LOLv2syn", ("LOLv2-syn", "Zero-DCE++"): "zdce|LOLv2syn"}
TABLES = {}


def table(name):
    def deco(fn):
        TABLES[name] = fn
        return fn
    return deco


# ------------------------------------------------------------------ (a) precondition check
@table("constants")
def _constants():
    A, MV, BB = J("newbench_anchor.json"), J("multiplier_vs_oracle_all.json"), J("band_blockfit_per_method.json")
    return ["quantity", "value", "read from"], [
        ["percentile q of the rule", f"{A['q']:g}", "newbench_anchor.json"],
        ["a reference counts as saturated when its Q_q is at least", f"{A['sat_threshold']:g}", "newbench_anchor.json"],
        ["the precondition holds when s_B (%) is at least", f"{A['hold_pct']:g}", "newbench_anchor.json"],
        ["bootstrap resamples", str(A["n_boot"]), "newbench_anchor.json"],
        ["bootstrap seed", str(A["seed"]), "newbench_anchor.json"],
        ["a frame counts as changed when abs(p - 1) exceeds", f"{MV['act_eps']:g}", "multiplier_vs_oracle_all.json"],
        ["side of the blocks of the block fit (pixels)", str(BB["block"]), "band_blockfit_per_method.json"],
        ["split between low and high frequency (cycles per pixel)", f(BB["lf_cut"], 2), "band_blockfit_per_method.json"],
        ["seed of the structureless control", str(BB["seed"]), "band_blockfit_per_method.json"]]


@table("precondition")
def _precondition():
    A, U = J("newbench_anchor.json"), J("audit/audit_newbench_recompute.json")
    key = {"LOLv2-real": "LOLv2real", "LOLv1": "LOLv1", "LOLv2-syn": "LOLv2syn"}
    name = {"LOLv2-real": "LOLv2-real", "LOLv1": "LOL-v1 (the LOL of the manuscript)", "LOLv2-syn": "LOLv2-syn"}
    rows = []
    for b in sorted(A["s_B"], key=lambda k: A["s_B"][k]["sat_pct"]):
        t, te = A["s_B"][b], A["s_B_test_refs"][b]
        rows.append([name[b], str(t["n"]), str(U["item1"][key[b]]["train"]["n_sat"]), f(t["sat_pct"], 2),
                     str(te["n"]), f(te["sat_pct"], 1)])
    sony = [x for x in A["T4"] if x["bench"] == "Sony"][0]
    rows.append(["Sony (value of the manuscript)", "", "", f(sony["s_B"], 2), "", ""])
    return ["benchmark", "training references", "of which saturated", "s_B (%)", "test references",
            "saturated among the test references (%)"], rows


@table("predictions")
def _predictions():
    A = J("newbench_anchor.json")
    st = lambda c: "held" if c[0] == c[1] else "failed as stated"
    t5 = A["T5"]
    all8 = [sum(x["T5_ok"] for x in t5), len(t5)]
    return ["prediction", "stated for", "holds in", "outcome"], [
        ["T1: sign of the pooled gain follows the precondition", "every main pair", f"{A['T1_count'][0]} of {A['T1_count'][1]}", st(A["T1_count"])],
        ["T2a: images whose reference saturates gain more than the others", "every main pair", f"{A['T2a_count'][0]} of {A['T2a_count'][1]}", st(A["T2a_count"])],
        ["T2b: mean gain >= 0 where the reference saturates and < 0 elsewhere", "every pair of a reference-trained model", f"{A['T2b_count'][0]} of {A['T2b_count'][1]}", st(A["T2b_count"])],
        ["T3: Spearman(log p, log a*) > 0 on the changed frames", "every main pair", f"{A['T3_count'][0]} of {A['T3_count'][1]}", st(A["T3_count"])],
        ["T4: benchmark-mean gain increases with s_B (descriptive, no test)", f"{len(A['T4'])} benchmarks", "monotone" if A["T4_monotone"] else "not monotone", "held nominally" if A["T4_monotone"] else "failed"],
        ["T5: SD of a* on training frames below SD on test frames", "every pair", f"{A['T5_count'][0]} of {A['T5_count'][1]} new pairs ({all8[0]} of {all8[1]} with the Sony pair of the manuscript)", st(A["T5_count"])]]


@table("main_pairs")
def _main_pairs():
    A = J("newbench_anchor.json")
    rows = []
    for m in A["main"]:
        rows.append([m["bench"], m["model"], str(m["n"]), f(m["base"], 3), f(m["anchored"], 3), s(m["gain"], 3), ci(m["ci"]),
                     str(m["n_acting"]), str(m["n_ref_sat"]), s(m["gain_ref_sat"], 3), str(m["n_ref_unsat"]),
                     s(m["gain_ref_unsat"], 3), s(m["sat_minus_unsat"], 2), ci(m["sat_minus_unsat_ci"]),
                     s(m["spearman_acting"], 3), ci(m["spearman_acting_ci"])])
    return ["benchmark", "model", "images", "PSNR before", "PSNR after", "gain (dB)", "95% interval", "changed images",
            "reference saturates: images", "mean gain", "reference does not saturate: images", "mean gain",
            "difference of the two means", "95% interval", "Spearman on changed images", "95% interval"], rows


@table("secondary")
def _secondary():
    A = J("newbench_anchor.json")
    rows = [[m["bench"], m["model"].replace("alpha", "alpha "), f(m["base"], 3), f(m["anchored"], 3), s(m["gain"], 3), ci(m["ci"]),
             str(m["n_acting"]), s(m["gain_ref_sat"], 3), s(m["gain_ref_unsat"], 3)] for m in A["secondary"]]
    return ["benchmark", "released variant", "PSNR before", "PSNR after", "gain (dB)", "95% interval", "changed images",
            "mean gain, reference saturates", "mean gain, reference does not saturate"], rows


@table("alpha_split")
def _alpha_split():
    X = J("audit/audit_newbench_extras.json")["cid_real_alpha_split"]
    return ["quantity", "dB"], [
        ["PSNR of the output at alpha = 0.80 (the authors' setting), before the rule", f(X["base_alpha080"], 3)],
        ["PSNR of the output at alpha = 1.00, before the rule", f(X["base_alpha100"], 3)],
        ["PSNR of the output at alpha = 0.80, after the rule", f(X["after_rule_alpha080"], 3)],
        ["alpha = 1.00 minus alpha = 0.80, both before the rule", s(X["part_alpha_undone"], 3)],
        ["gain of the rule on the alpha = 1.00 output", s(X["part_rule_on_alpha100"], 3)],
        ["total: alpha = 0.80 after the rule minus before", s(X["total"], 3)]]


@table("t4")
def _t4():
    A = J("newbench_anchor.json")
    rows = []
    for x in A["T4"]:
        rows.append([{"LOL": "LOL-v1"}.get(x["bench"], x["bench"]), f(x["s_B"], 2), "; ".join(f"{DISPLAY[k]} {s(v, 3)}" for k, v in x["gains"].items()),
                     s(x["mean"], 3), x["source"]])
    return ["benchmark", "s_B (%)", "reference-trained models and their gain (dB)", "mean gain (dB)", "source"], rows


@table("t4_order")
def _t4_order():
    P = J("audit/audit_newbench_extras.json")["benchmark_ordering"]["bootstrap_order_by_train_sB"]
    lab = {"rf": "Retinexformer", "cid": "CIDNet", "both": "mean of the two",
           "both_with_cid_alpha1.00_on_real": "mean of the two, CIDNet at alpha = 1.00 on LOLv2-real"}
    rows = [[lab[k], f(v["P_real_lt_v1"], 2), f(v["P_v1_lt_syn"], 2), f(v["P_monotone"], 2)] for k, v in P.items()]
    return ["gains averaged over", "P(LOLv2-real below LOL-v1)", "P(LOL-v1 below LOLv2-syn)", "P(both)"], rows


@table("resplit")
def _resplit():
    U, X = J("audit/audit_newbench_recompute.json"), J("audit/audit_newbench_extras.json")
    c, e = U["refute_E"]["cross_benchmark"], U["refute_E"]["LOLv2real"]
    sc = U["scene_clusters"]["LOLv2real"]
    fmm = X["scene_level_LOLv2real"]["rf|LOLv2real"]["frames_per_scene_min_max"]
    return ["quantity", "value"], [
        ["LOLv2-real test references that are pixel-identical to a LOL-v1 training reference", f"{c['LOLv2real_test_in_LOLv1_train']} of {e['n_test']}"],
        ["LOLv2-real test references that are pixel-identical to a LOL-v1 test reference", str(c["LOLv2real_test_in_LOLv1_test"])],
        ["LOLv2-real test references whose thumbnail correlates above 0.98 with a LOL-v1 test reference", str(c["near0.98_LOLv2real_test_in_LOLv1_test"])],
        ["LOLv2-real test references that are pixel-identical to a LOLv2-real training reference", str(e["n_test_gt_pixelhash_in_train"])],
        ["LOL-v1 training references found among the LOLv2-real training references", f"{c['LOLv1_train_in_LOLv2real_train']} of {U['refute_E']['LOLv1']['n_train']}"],
        ["distinct reference images among the LOLv2-real test references", f"{sc['n_unique_reference_images']} of {sc['n_test']}"],
        ["test images per distinct reference", f"{fmm[0]} to {fmm[1]}"],
        ["LOL-v1 references, training or test, found among the LOLv2-syn references",
         str(sum(c[k] for k in ("LOLv1_train_in_LOLv2syn_train", "LOLv1_train_in_LOLv2syn_test", "LOLv1_test_in_LOLv2syn_train", "LOLv1_test_in_LOLv2syn_test")))]]


@table("lolv2real_by_reference")
def _lolv2real_by_reference():
    A, U, X = J("newbench_anchor.json"), J("audit/audit_newbench_recompute.json"), J("audit/audit_newbench_extras.json")
    rows = []
    for m in A["main"]:
        if m["bench"] != "LOLv2-real":
            continue
        k = AUDKEY[(m["bench"], m["model"])]
        cb, sl = U["item2"][k]["cluster_boot"], X["scene_level_LOLv2real"][k]
        rows.append([m["model"], s(m["gain"], 3), ci(m["ci"]), ci(cb["gain_ci"]), str(sl["n_scenes_sat"]), s(sl["scene_mean_sat"], 2),
                     str(sl["n_scenes_non"]), s(sl["scene_mean_non"], 2), s(sl["scene_mean_diff"], 2), ci(sl["scene_mean_diff_ci"])])
    return ["model", "gain (dB)", "95% interval, images resampled", "95% interval, distinct references resampled",
            "references that saturate", "mean of their gains", "references that do not", "mean of their gains",
            "difference", "95% interval"], rows


@table("posthoc_lolv1")
def _posthoc_lolv1():
    P = J("newbench_posthoc.json")["lolv1_same_models"]
    rows = [[k, f(v["base"], 3), f(v["anchored"], 3), s(v["gain"], 3), ci(v["ci"]), str(v["n_acting"]), str(v["n_ref_sat"]),
             s(v["gain_ref_sat"], 3), str(v["n_ref_unsat"]), s(v["gain_ref_unsat"], 3), s(v["spearman_acting"], 3)] for k, v in P.items()]
    return ["model", "PSNR before", "PSNR after", "gain (dB)", "95% interval", "changed images", "reference saturates: images",
            "mean gain", "reference does not saturate: images", "mean gain", "Spearman on changed images"], rows


@table("posthoc_strata")
def _posthoc_strata():
    P = J("newbench_posthoc.json")["spearman_by_ref_sat"]
    rows = []
    for k, v in P.items():
        a, b = v["ref_sat"], v["ref_unsat"]
        rows.append([k.replace("|", " / "), str(a["n"]), s(a["rho"], 2), ci(a["ci"]), pct(a["frac_a_gt1"], 0),
                     str(b["n"]), s(b["rho"], 2), ci(b["ci"]), pct(b["frac_a_gt1"], 0)])
    return ["pair", "reference saturates: changed images", "Spearman", "95% interval", "a* > 1 (%)",
            "reference does not saturate: changed images", "Spearman", "95% interval", "a* > 1 (%)"], rows


@table("posthoc_share")
def _posthoc_share():
    P, L = J("newbench_posthoc.json"), J("audit/audit_newbench_recompute.json")["loss_share_main_pooled"]
    return ["quantity (six main pairs pooled)", "value"], [
        ["share of the images whose reference does not saturate (%)", pct(L["share_of_frames_non"], 0)],
        ["sum of their gains divided by the sum of all gains", f(P["loss_share_unsat_refs"], 3)],
        ["their share of the summed losses, negative gains only (%)", pct(L["share_of_negative_sum_in_non"], 1)]]


@table("harness")
def _harness():
    A = J("newbench_anchor.json")["harness"]
    lab = {"real_rf": "Retinexformer, LOLv2-real", "real_cid_bestPSNR_a0.80": "CIDNet best_PSNR at alpha = 0.80, LOLv2-real",
           "syn_rf": "Retinexformer, LOLv2-syn", "syn_cid_woperc": "CIDNet wo_perc, LOLv2-syn",
           "rf_LOLv1__LOLv1_test": "Retinexformer, LOL-v1", "cid_LOLv1__LOLv1_test": "CIDNet wo_perc, LOL-v1",
           "uret_LOLv1__LOLv1_test": "URetinex-Net, LOL-v1", "zdce__LOLv1_test": "Zero-DCE++, LOL-v1"}
    rows = []
    for k, v in A.items():
        d = v.get("max_abs_diff_vs_260905_cache")
        rows.append([lab[k], str(v["n"]), f(v["psnr_round"], 4), f(v["expect_psnr_round"], 4) if d is not None else f(v["expect_psnr_round"], 2),
                     yn(v["ok"]), "" if d is None else f"{d:.1e}"])
    return ["model and benchmark", "images", "PSNR measured here", "expected", "within 0.01 dB",
            "largest output difference from the earlier run"], rows


@table("rerun_difference")
def _rerun_difference():
    F = J("audit/audit_newbench_recompute.json")["refute_F"]["LOLv2_real_cid_bestPSNR_a0.80"]
    return ["CIDNet best_PSNR at alpha = 0.80 on LOLv2-real, two inference runs", "value"], [
        ["output values compared", str(F["n_values_total"])],
        ["values that differ by more than 0.1", str(F["n_pix_gt_0p1"])],
        ["frames that contain such a value", str(F["n_frames_with_dmax_gt_0p1"])],
        ["largest difference of a value", f(F["pix_max_abs_diff"], 2)],
        ["mean absolute difference", f"{F['pix_mean_abs_diff']:.1e}"],
        ["largest difference of the gain of a frame (dB)", f(F["max_abs_frame_gain_diff"], 4)],
        ["difference of the pooled gain (dB)", f"{abs(F['delta_gain_old_minus_new']):.1e}"]]


@table("selfcheck")
def _selfcheck():
    A, MV = J("newbench_anchor.json")["selfcheck_sony_retinexformer"], J("multiplier_vs_oracle_all.json")["pairs"]["Sony/retinexformer"]
    return ["quantity (Retinexformer on Sony)", "value"], [
        ["frames", str(A["n"])],
        ["PSNR before the rule (dB)", f(A["base"], 3)],
        ["gain of the rule here (dB)", s(A["gain"], 4)],
        ["gain printed in the manuscript (dB)", s(A["expect_gain"], 3)],
        ["frames with p above 1 by more than 1e-9, in newbench_anchor.py", str(A["n_acting"])],
        ["frames with abs(p - 1) above 1e-4, the count of the manuscript", str(MV["acting_frames"])]]


# ------------------------------------------------------------------ (b) band energy
def _bb_rows(fn):
    B = J("band_blockfit_per_method.json")["methods"]
    return [fn(k.split("/")[0], v) for k, v in B.items()]


@table("band_energy")
def _band_energy():
    rows = _bb_rows(lambda b, v: [b, v["method"], str(v["n"]), f(v["psnr"], 2), f(v["lf_share_before_pct"], 1), f(v["lf_removed_pct"], 1),
                                  s(v["hf_change_pct"], 1), f(v["lf_share_of_removed_pct"], 1), f(v["control_lf_removed_pct"], 2),
                                  s(v["control_hf_change_pct"], 2), f(v["d16"], 2)])
    return ["benchmark", "method", "frames", "PSNR", "LF share of the error before the fit (%)", "LF energy removed by the fit (%)",
            "HF energy change (%)", "LF share of the removed energy (%)", "control: LF energy removed (%)",
            "control: HF energy change (%)", "Delta_16 (dB)"], rows


@table("band_energy_seamfree")
def _band_energy_seamfree():
    rows = _bb_rows(lambda b, v: [b, v["method"], f(v["total_removed_pct"], 1), f(v["seamfree_total_removed_pct"], 1),
                                  f(v["seamfree_lf_removed_pct"], 1), s(v["seamfree_hf_change_pct"], 1)])
    return ["benchmark", "method", "total energy removed, block-constant gain (%)", "total energy removed, interpolated gain (%)",
            "interpolated gain: LF energy removed (%)", "interpolated gain: HF energy change (%)"], rows


@table("band_energy_summary")
def _band_energy_summary():
    B = J("band_blockfit_per_method.json")["methods"]
    v = [x for k, x in B.items() if not k.endswith("/input")]
    lf, hf = [x["lf_removed_pct"] for x in v], [x["hf_change_pct"] for x in v]
    rise = [h for h in hf if h > 0]
    return ["quantity (method pairs of Table 1, the two Input rows left out)", "value"], [
        ["pairs", str(len(v))],
        ["LF energy removed by the fit, smallest and largest (%)", f"{f(min(lf), 1)} and {f(max(lf), 1)}"],
        ["pairs in which HF energy falls", str(sum(h < 0 for h in hf))],
        ["largest fall of HF energy (%)", f(-min(hf), 1)],
        ["pairs in which HF energy rises", str(len(rise))],
        ["of these, pairs in which it rises by less than 5 %", str(sum(h < 5 for h in rise))],
        ["largest rise of HF energy (%)", f(max(hf), 1)],
        ["gain interpolated between block centres: pairs in which HF energy falls", str(sum(x["seamfree_hf_change_pct"] < 0 for x in v))],
        ["gain interpolated between block centres: largest fall and largest rise of HF energy (%)",
         f"{f(-min(x['seamfree_hf_change_pct'] for x in v), 1)} and {f(max(x['seamfree_hf_change_pct'] for x in v), 1)}"],
        ["gain interpolated between block centres: LF energy removed, smallest and largest (%)",
         f"{f(min(x['seamfree_lf_removed_pct'] for x in v), 1)} and {f(max(x['seamfree_lf_removed_pct'] for x in v), 1)}"],
        ["control: LF energy removed, smallest and largest over all rows (%)",
         f"{f(min(x['control_lf_removed_pct'] for x in B.values()), 2)} and {f(max(x['control_lf_removed_pct'] for x in B.values()), 2)}"]]


@table("band_acceptance")
def _band_acceptance():
    B = J("band_blockfit_per_method.json")
    A = B["acceptance"]
    return ["check against numbers/compare_methods.json (Table 1)", "value"], [
        ["pairs compared", str(len(A))],
        ["largest difference of PSNR (dB)", f"{max(abs(a['psnr_diff']) for a in A):.1e}"],
        ["largest difference of the LF share (points)", f"{max(abs(a['lf_diff']) for a in A):.1e}"],
        ["largest difference of Delta_16 (dB)", f"{max(abs(a['d16_diff']) for a in A):.1e}"],
        ["all within the tolerances of the script", yn(B["all_ok"])],
        ["LF share of Retinexformer on Sony here, and as printed in the manuscript", f"{f(B['macro_check']['here'], 1)} and {f(B['macro_check']['nLFshare'], 1)}"]]


# ------------------------------------------------------------------ (c) dispersion of the oracle gain
@table("sd_pairs")
def _sd_pairs():
    A, U = J("newbench_anchor.json"), J("audit/audit_newbench_recompute.json")["item4"]
    mk = {"Retinexformer": "rf", "CIDNet": "cid", "URetinex-Net": "uret"}
    bk = {"LOLv1": "LOLv1", "LOLv2-real": "LOLv2real", "LOLv2-syn": "LOLv2syn"}
    rows = []
    for x in A["T5"]:
        r = [x["model"], x["bench"].replace("LOLv1", "LOL-v1"), str(x["n_train"]), str(x["n_test"]), f(x["sd_train"], 4), f(x["sd_test"], 4),
             f(x["ratio_test_over_train"], 2), yn(x["T5_ok"]), "manuscript" if x["source"].startswith("manuscript") else "new"]
        if x["bench"] in bk:
            u = U[f"{mk[x['model']]}|{bk[x['bench']]}"]
            c = u["ratio_boot_ci"]
            r += [f(u["ratio_test_over_train_ddof1"], 2), f"[{c[0]:.2f}, {c[1]:.2f}]", f"{u['brown_forsythe_p']:.2g}"]
        else:
            r += ["", "", ""]
        rows.append(r)
    return ["model", "benchmark", "training frames", "test frames", "SD of a*, training", "SD of a*, test", "test / training",
            "training below test", "source", "audit: ratio of the sample SDs", "bootstrap 95% interval", "Brown-Forsythe p"], rows


@table("sd_summary")
def _sd_summary():
    r = sorted(x["ratio_test_over_train"] for x in J("newbench_anchor.json")["T5"])
    hi, lo = [x for x in r if x >= 2], [x for x in r if x < 2]
    return ["pairs", "count", "test / training, smallest and largest"], [
        ["test SD at least twice the training SD", str(len(hi)), f"{f(min(hi), 1)} and {f(max(hi), 1)}"],
        ["the others", str(len(lo)), f"{f(min(lo), 2)} and {f(max(lo), 2)}"]]


# ------------------------------------------------------------------ (d) multiplier against the oracle gain
@table("scene_level")
def _scene_level():
    R = J("scene_level_robustness.json")
    return ["quantity (Retinexformer on Sony, scene means of log p and log a*)", "value"], [
        ["test scenes", str(R["n_scenes"])],
        ["scenes with at least one changed frame", str(R["acting_scenes"])],
        ["Pearson correlation over these scenes", f(R["pearson"], 2)],
        ["its bootstrap 95% interval", f"[{R['boot95_pearson'][0]:+.2f}, {R['boot95_pearson'][1]:+.2f}]"],
        ["Pearson correlation with one scene left out, smallest", f"{f(R['loo_min_pearson'], 2)} (without scene {R['loo_min_scene']})"],
        ["Pearson correlation with one scene left out, largest", f(R["loo_max_pearson"], 2)],
        ["Spearman correlation over these scenes", f(R["spearman"], 2)],
        ["its p-value", f(R["spearman_p"], 2)],
        ["its bootstrap 95% interval", f"[{R['boot95_spearman'][0]:+.2f}, {R['boot95_spearman'][1]:+.2f}]"],
        ["of these scenes, those whose mean log a* is positive", str(R["direction_right"])],
        ["scenes whose mean log a* is positive, all scenes", f"{R['base_rate_scenes'][0]} of {R['base_rate_scenes'][1]}"],
        ["pooled gain over the 598 frames (dB)", s(R["pooled_gain_db"], 3)],
        ["share of the summed frame gains that comes from one scene (%)", f"{pct(R['best_scene_share_of_summed_gain'], 1)} (scene {R['best_scene']})"],
        ["changed frames", str(R["frames_acting"])],
        ["frames with a* > 1", str(R["frames_need_brighten"])],
        ["of these, frames the rule leaves unchanged", str(R["frames_need_brighten_untouched"])]]


@table("multiplier_pairs")
def _multiplier_pairs():
    R = J("multiplier_ratio_all.json")["rows"]
    rows = []
    for r in R:
        b, m = r["pair"].split("/")
        rows.append([{"LOL": "LOL-v1 (Table 1 cache)", "LOLv1": "LOL-v1 (new run)"}.get(b, b), DISPLAY.get(m, m), f"{r['acting']} of {r['n']}", pct(r["over_rate"]), f(r["median_p_over_a"], 3),
                     pct(r["need_brighten_acting"]), pct(r["need_brighten_all"]), s(r["spearman"], 2), s(r["gain_db"], 3),
                     yn(r["trained_on_benchmark"])])
    return ["benchmark", "model", "changed frames", "p > a* among changed (%)", "median of p / a* among changed",
            "a* > 1 among changed (%)", "a* > 1 among all frames (%)", "Spearman(log p, log a*) on changed",
            "gain (dB)", "trained with this benchmark's references"], rows


@table("multiplier_summary")
def _multiplier_summary():
    S = J("multiplier_ratio_all.json")["summary"]
    R = J("multiplier_ratio_all.json")["rows"]
    sony = [r for r in R if r["pair"].startswith("Sony")]
    oth = [r for r in R if not r["pair"].startswith("Sony")]
    gap = lambda r: abs(r["need_brighten_acting"] - r["need_brighten_all"]) * 100
    return ["quantity", "Sony pairs", "other pairs"], [
        ["pairs", str(len(sony)), str(len(oth))],
        ["Spearman on changed frames, smallest and largest", f"{s(S['sony_spearman_range'][0], 2)} and {s(S['sony_spearman_range'][1], 2)}",
         f"{s(S['other_spearman_range'][0], 2)} and {s(S['other_spearman_range'][1], 2)}"],
        ["share of frames changed, smallest and largest (%)", f"{pct(min(r['acting_frac'] for r in sony), 0)} and {pct(max(r['acting_frac'] for r in sony), 0)}",
         f"{pct(min(r['acting_frac'] for r in oth), 0)} and {pct(max(r['acting_frac'] for r in oth), 0)}"],
        ["largest distance between a* > 1 among changed and among all frames (points)", f(max(gap(r) for r in sony), 1), f(max(gap(r) for r in oth), 1)],
        ["pairs in which p > a* on most changed frames", str(sum(r["over_rate"] > 0.5 for r in sony)), str(S["other_pairs_majority_over"])]]


@table("multiplier_acceptance")
def _multiplier_acceptance():
    M = J("multiplier_vs_oracle_all.json")
    A = M["acceptance"]
    return ["check against numbers/method_260909/final_rule.json and numbers/compare_methods.json", "value"], [
        ["pairs of the manuscript recomputed", str(len(A))],
        ["largest difference of the pooled gain (dB)", f"{max(abs(a['diff']) for a in A):.1e}"],
        ["largest difference of the PSNR before the rule (dB)", f"{max(abs(a['base_diff']) for a in A):.1e}"],
        ["largest difference of a frame's oracle gain from the one stored with Table 1: Retinexformer on Sony",
         f"{M['pairs']['Sony/retinexformer']['oracle_gain_max_abs_diff_vs_receipt']:.1e}"],
        ["the same for the other pairs",
         f"{max(v['oracle_gain_max_abs_diff_vs_receipt'] for k, v in M['pairs'].items() if k != 'Sony/retinexformer'):.1e}"],
        ["all within the tolerance of the script", yn(M["all_ok"])]]


@table("threshold_note")
def _threshold_note():
    R = {r["pair"]: r for r in J("multiplier_ratio_all.json")["rows"]}
    P = J("newbench_posthoc.json")["lolv1_same_models"]["CIDNet"]
    A = J("newbench_anchor.json")["selfcheck_sony_retinexformer"]
    return ["pair", "threshold on p - 1", "changed frames", "Spearman on changed frames", "file"], [
        ["CIDNet, LOL-v1", "1e-4", str(R["LOLv1/CIDNet"]["acting"]), s(R["LOLv1/CIDNet"]["spearman"], 3), "multiplier_ratio_all.json"],
        ["CIDNet, LOL-v1", "1e-9", str(P["n_acting"]), s(P["spearman_acting"], 3), "newbench_posthoc.json"],
        ["Retinexformer, Sony", "1e-4", str(R["Sony/retinexformer"]["acting"]), s(R["Sony/retinexformer"]["spearman"], 3), "multiplier_ratio_all.json"],
        ["Retinexformer, Sony", "1e-9", str(A["n_acting"]), "not recorded", "newbench_anchor.json"]]


# ------------------------------------------------------------------ (e) band-wise reference correlation
def _rho(exp):
    C = J("band_corr_sony_models.json")
    keys = ["input", "retinexformer", "snrnet", "lightendiff", "zerodcepp"]
    rows = [[b.replace("--", " to ")] + [f(C["rho"][k][exp][i], 3) for k in keys] for i, b in enumerate(C["bands"])]
    return ["band (cycles per pixel)", "short-exposure input", "Retinexformer", "SNR-Net", "LightenDiffusion", "Zero-DCE++"], rows


@table("rho_0033")
def _rho_0033():
    return _rho("0.033s")


@table("rho_004")
def _rho_004():
    return _rho("0.04s")


@table("rho_01")
def _rho_01():
    return _rho("0.1s")


@table("rho_summary")
def _rho_summary():
    C = J("band_corr_sony_models.json")
    rows = []
    for m in ("retinexformer", "snrnet", "lightendiff", "zerodcepp"):
        S = C["summary"][m]
        rows.append([DISPLAY[m], f"{S['cells_input_below_model']} of {S['cells']}"]
                    + [f"{S['by_exposure'][e]['bands_input_below_model']} of {S['by_exposure'][e]['bands']}" for e in C["exposures"]]
                    + [f(S["by_exposure"][e]["corner_band_rho_model"], 3) for e in C["exposures"]])
    rows.append(["short-exposure input", "", "", "", ""] + [f(C["summary"]["retinexformer"]["by_exposure"][e]["corner_band_rho_input"], 3) for e in C["exposures"]])
    rows.append(["frames"] + [str(sum(C["n_frames"].values()))] + [str(C["n_frames"][e]) for e in C["exposures"]] + ["", "", ""])
    return ["output", "cells in which the input is below the output", "at 0.033 s", "at 0.04 s", "at 0.1 s",
            "top band at 0.033 s", "top band at 0.04 s", "top band at 0.1 s"], rows


@table("rho_acceptance")
def _rho_acceptance():
    C = J("band_corr_sony_models.json")["acceptance"]
    return ["check against Table 2 of the manuscript", "value"], [
        ["printed cells compared (Retinexformer and input columns)", str(C["cells"])],
        ["cells that differ at the printed digit", str(len(C["mismatches"]))],
        ["largest difference from a printed value", f(C["max_abs_diff_vs_printed"], 4)]]


# ------------------------------------------------------------------ (f) protocol price
@table("protocol")
def _protocol():
    P = J("protocol_tables.json")["protocol"]
    fam = {"P": "paired", "U": "unpaired", "F": "training-free or self-supervised"}
    rows = []
    for k, v in P.items():
        extra = k == "LOL/cidnet_wperc"
        rows.append([k.split("/")[0], v["method"], fam[v["family"]], f(v["plain"], 2), "" if extra else s(v["rectification"], 2),
                     "" if v["eight_bit_printed"] is None else s(v["eight_bit_printed"], 3),
                     "" if v["eight_bit_dump"] == 0.0 else s(v["eight_bit_dump"], 3), "" if extra else f(v["aggregation"], 2)])
    order = [r for r in rows if r[0] == "LOL" and r[1] != "CIDNet (perc.)"] + [r for r in rows if r[1] == "CIDNet (perc.)"] + [r for r in rows if r[0] == "Sony"]
    return ["benchmark", "method", "family", "plain PSNR (dB)", "rectification (dB)", "8-bit rule, printed in the manuscript (dB)",
            "8-bit rule, from the per-frame dump (dB)", "aggregation (dB)"], order


@table("protocol_ranges")
def _protocol_ranges():
    T = J("protocol_tables.json")
    P = {k: v for k, v in T["protocol"].items() if k != "LOL/cidnet_wperc"}
    R = T["ranges"]
    n8 = [v["eight_bit_dump"] for v in P.values() if v["eight_bit_dump"] != 0.0]
    return ["protocol choice", "pairs", "smallest (dB)", "largest (dB)"], [
        ["reference-mean rectification, all pairs", str(len(P)), s(R["rect_all"][0], 2), s(R["rect_all"][1], 2)],
        ["reference-mean rectification, paired-supervised", str(sum(v["family"] == "P" for v in P.values())), s(R["rect_paired"][0], 2), s(R["rect_paired"][1], 2)],
        ["8-bit rule, the checkpoints printed in the manuscript", str(sum(v["eight_bit_printed"] is not None for v in T["protocol"].values())),
         s(R["bit_printed3"][0], 3), s(R["bit_printed3"][1], 3)],
        ["8-bit rule, from the per-frame dump", str(len(n8)), s(R["bit_dump18"][0], 3), s(R["bit_dump18"][1], 3)],
        ["8-bit rule from the dump: pairs with a negative value", str(sum(x < 0 for x in n8)), "", ""],
        ["PSNR aggregation, all pairs", str(len(P)), s(R["agg_all"][0], 2), s(R["agg_all"][1], 2)]]


@table("rank_summary")
def _rank_summary():
    R = J("rank_under_protocol.json")
    rows = [[b, str(R[b]["n"]), f"{R[b]['swaps_plain_vs_rect'][0]} of {R[b]['swaps_plain_vs_rect'][1]}",
             f"{R[b]['swaps_plain_vs_pooled'][0]} of {R[b]['swaps_plain_vs_pooled'][1]}"] for b in ("LOL", "Sony")]
    return ["benchmark", "methods", "method pairs whose order changes under rectification", "under pooled-MSE aggregation"], rows


def _rank(b):
    R = J("rank_under_protocol.json")[b]
    rows = [[str(i + 1), p, f(R["plain"][p], 2), r, f(R["rect"][r], 2)] for i, (p, r) in enumerate(zip(R["plain_order"], R["rect_order"]))]
    return ["rank", "plain protocol", "PSNR (dB)", "with rectification", "PSNR (dB)"], rows


@table("rank_lol")
def _rank_lol():
    return _rank("LOL")


@table("rank_sony")
def _rank_sony():
    return _rank("Sony")


# ------------------------------------------------------------------ (g) shares by training type
@table("shares")
def _shares():
    G = J("protocol_tables.json")["shares_by_group"]
    r2 = lambda v, nd: f(v[0], nd) if f(v[0], nd) == f(v[1], nd) else f"{f(v[0], nd)} to {f(v[1], nd)}"
    rows = [[k.split("/", 1)[0], k.split("/", 1)[1].replace(" / ", ", "), r2(v["psnr"], 2), r2(v["glob"], 1), r2(v["chan"], 1), r2(v["resid"], 1), r2(v["d16"], 2)]
            for k, v in G.items()]
    return ["benchmark", "group", "PSNR (dB)", "global share (%)", "channel share (%)", "remainder (%)", "Delta_16 (dB)"], rows


@table("shares_spearman")
def _shares_spearman():
    O = J("protocol_tables.json")["observations"]
    rows = [[b, str(O[b]["n"])] + [s(O[b]["spearman_psnr_vs"][k], 2) for k in ("glob", "chan", "resid", "d16")] for b in ("LOL", "Sony")]
    return ["benchmark", "methods", "PSNR against global share", "against channel share", "against remainder", "against Delta_16"], rows


# ------------------------------------------------------------------ (i) independent recomputation
@table("audit_summary")
def _audit_summary():
    C = J("audit/audit_newbench_compare.json")
    U = J("audit/audit_newbench_recompute.json")
    rows = C["rows"]
    mx = lambda q: max(abs(r["diff"]) for r in rows if r["qty"] == q and r["diff"] is not None)
    interp = max(abs(e["gain"] - v["linear"]["gain"]) for v in U["refute_B"]["pairs"].values() for e in v.values())
    sb = U["refute_B"]["s_B"]
    return ["item", "value"], [
        ["quantities compared", str(C["n_rows"])],
        ["outside tolerance", str(C["n_fail"])],
        ["tolerance on PSNR and gain (dB)", f"{C['tolerances']['psnr_gain_db']:g}"],
        ["tolerance on percentages (points)", f"{C['tolerances']['pct']:g}"],
        ["tolerance on standard deviations", f"{C['tolerances']['sd']:g}"],
        ["largest difference of a frame gain (dB)", f"{mx('max |frame diff| gain'):.1e}"],
        ["largest difference of a frame multiplier p", f"{mx('max |frame diff| p'):.1e}"],
        ["largest difference of a frame oracle gain a*", f"{mx('max |frame diff| a'):.1e}"],
        ["frames whose saturation flag differs", str(int(mx("n frames with different sat flag")))],
        ["reference images decoded with two libraries, mismatches", f"{U['decode_check']['n_mismatch_pil_vs_cv2']} of {U['decode_check']['n_checked']}"],
        ["s_B identical under the five percentile interpolation rules", yn(all(len(set(v.values())) == 1 for v in sb.values()))],
        ["largest change of a pooled gain across those rules (dB)", f"{interp:.4f}"]]


@table("sens_threshold")
def _sens_threshold():
    U = J("audit/audit_newbench_recompute.json")["item1"]
    ths = ["1.0", "0.999", "0.995", "0.99", "0.98", "0.95", "0.9"]
    name = {"LOLv2real": "LOLv2-real", "LOLv1": "LOL-v1", "LOLv2syn": "LOLv2-syn"}
    rows = [[name[k]] + [f(U[k]["train"]["by_threshold"][t], 1) for t in ths] + [str(U[k]["train"]["n_unique_images"]), f(U[k]["train"]["pct_sat_unique_images"], 1)]
            for k in ("LOLv2real", "LOLv1", "LOLv2syn")]
    return ["benchmark"] + [f"Q at least {t}" for t in ths] + ["distinct training references", "s_B over distinct references (%)"], rows


@table("sens_quantisation")
def _sens_quantisation():
    U = J("audit/audit_newbench_recompute.json")["refute_C"]
    name = {"rf": "Retinexformer", "cid": "CIDNet", "zdce": "Zero-DCE++", "uret": "URetinex-Net"}
    bn = {"LOLv2real": "LOLv2-real", "LOLv1": "LOL-v1", "LOLv2syn": "LOLv2-syn"}
    rows = []
    for k, v in U.items():
        m, b = k.split("|")
        rows.append([bn[b], name[m], s(v["rint"]["gain"], 3), s(v["halfup"]["gain"], 3), s(v["trunc"]["gain"], 3), s(v["float"]["gain"], 3),
                     s(v["trunc"]["gain"] - v["rint"]["gain"], 3), yn(v["sign_flip_trunc_vs_rint"])])
    return ["benchmark", "model", "gain, round half to even (dB)", "round half up", "truncation", "no quantisation",
            "truncation minus rounding", "sign of the pooled gain changes"], rows


@table("spotcheck")
def _spotcheck():
    T = J("audit/audit_train_spotcheck.json")
    name = {"rf": "Retinexformer", "cid": "CIDNet"}
    bn = {"LOLv2real": "LOLv2-real", "LOLv1": "LOL-v1", "LOLv2syn": "LOLv2-syn"}
    rows = []
    for k, v in T["configs"].items():
        m, b = k.split("|")
        rows.append([name[m], bn[b], str(len(v["train_frames"])), f"{v['train_max_abs_a_diff']:.1e}", f(v["train_max_abs_psnr_diff"], 3),
                     str(len(v["test_validation"])), f"{v['test_max_abs_pixel_diff']:.1e}"])
    return ["model", "benchmark", "training frames re-inferred", "largest difference of a*", "largest difference of PSNR (dB)",
            "test frames re-inferred", "largest difference of an output value"], rows


# ------------------------------------------------------------------ (c) counts with the three pairs of (j)
@table("sd_combined")
def _sd_combined():
    a = [(x["T5_ok"], x["ratio_test_over_train"]) for x in J("newbench_anchor.json")["T5"]]
    b = [(x["T5_ok"], x["sd_ratio"]) for x in J("smid_sdsd_anchor.json")["benches"] if x["status"] == "ok"]
    row = lambda name, v: [name, str(len(v)), str(sum(bool(o) for o, _ in v)), str(sum(r >= 2 for _, r in v))]
    return ["pairs", "count", "training SD below test SD", "test SD at least twice the training SD"], [
        row("pairs of this section", a), row("pairs of section (j)", b), row("all", a + b)]


@table("sd_summary_all")
def _sd_summary_all():
    r = sorted([x["ratio_test_over_train"] for x in J("newbench_anchor.json")["T5"]]
               + [x["sd_ratio"] for x in J("smid_sdsd_anchor.json")["benches"] if x["status"] == "ok"])
    hi, lo = [x for x in r if x >= 2], [x for x in r if x < 2]
    return ["pairs of both sections", "count", "test / training, smallest and largest"], [
        ["test SD at least twice the training SD", str(len(hi)), f"{f(min(hi), 1)} and {f(max(hi), 1)}"],
        ["the others", str(len(lo)), f"{f(min(lo), 2)} and {f(max(lo), 2)}"]]


# ------------------------------------------------------------------ (f) rectification gain against the global share
RSNAME = {"clahe": "CLAHE", "zerodcepp": "Zero-DCE++", "sci": "SCI", "ar": "AR (in-house)", "lightendiff": "LightenDiffusion",
          "uretinex": "URetinex-Net", "snrnet": "SNR-Net", "llformer": "LLFormer", "gsad": "GSAD",
          "retinexformer": "Retinexformer", "cidnet_woperc": "CIDNet"}


def _rect_share(b):
    R = J("rect_vs_global_share.json")[b]
    rows = [[RSNAME[r["method"]], f(r["plain"], 2), f(r["glob"], 1), s(r["rect_gain"], 2)]
            for r in sorted(R["rows"], key=lambda r: -r["plain"])]
    return ["method", "plain PSNR (dB)", "global share (%)", "rectification gain (dB)"], rows


@table("rect_share_lol")
def _rect_share_lol():
    return _rect_share("LOL")


@table("rect_share_sony")
def _rect_share_sony():
    return _rect_share("Sony")


@table("rect_share_summary")
def _rect_share_summary():
    R = J("rect_vs_global_share.json")
    rows = []
    for b in ("LOL", "Sony"):
        x = R[b]
        g, rg = [r["glob"] for r in x["rows"]], [r["rect_gain"] for r in x["rows"]]
        rows.append([b, str(x["n"]), s(x["spearman_all"], 3), str(x["n_published"]), s(x["spearman_published"], 3),
                     s(x["spearman_top5"], 3), f"{f(min(g), 1)} to {f(max(g), 1)}", f"{s(min(rg), 2)} to {s(max(rg), 2)}"])
    return ["benchmark", "methods", "Spearman of rectification gain with global share", "methods without the in-house model",
            "Spearman without it", "Spearman among the five methods with the highest plain PSNR",
            "global share, smallest to largest (%)", "rectification gain, smallest to largest (dB)"], rows


def _rect_oracle(b):
    R = J("rect_vs_global_share.json")[b]
    rows = [[RSNAME[r["method"]], f(r["plain"], 2), f(r["rect_psnr"], 2), f(r["oracle_gain_psnr"], 2), s(r["rect_minus_oracle"], 2)]
            for r in sorted(R["rows"], key=lambda r: -r["plain"])]
    return ["method", "plain PSNR (dB)", "rectified PSNR (dB)", "PSNR after the oracle global gain (dB)",
            "rectified minus oracle (dB)"], rows


@table("rect_oracle_lol")
def _rect_oracle_lol():
    return _rect_oracle("LOL")


@table("rect_oracle_sony")
def _rect_oracle_sony():
    return _rect_oracle("Sony")


@table("rect_oracle_summary")
def _rect_oracle_summary():
    R = J("rect_vs_global_share.json")
    rng = lambda v: f"{s(v[0], 2)} to {s(v[1], 2)}"
    of = lambda v: f"{v[0]} of {v[1]}"
    rows = [[b, str(R[b]["n"]), rng(R[b]["rect_minus_oracle_all"]), rng(R[b]["rect_minus_oracle_top5"]),
             of(R[b]["pairs_ordered_differently"]), of(R[b]["pairs_ordered_differently_published"]),
             s(R[b]["spearman_rect_vs_oracle_psnr"], 3)] for b in ("LOL", "Sony")]
    return ["benchmark", "methods", "rectified minus oracle, smallest to largest (dB)",
            "the same among the five methods with the highest plain PSNR (dB)",
            "method pairs the two scores order differently", "the same without the in-house model",
            "Spearman of the two scores"], rows


# ------------------------------------------------------------------ (j) SMID and SDSD
SSNAME = {"SMID": "SMID", "SDSD_indoor": "SDSD-indoor", "SDSD_outdoor": "SDSD-outdoor"}


def _ss():
    return [b for b in J("smid_sdsd_anchor.json")["benches"] if b["status"] == "ok"]


@table("smid_constants")
def _smid_constants():
    A = J("smid_sdsd_anchor.json")
    return ["quantity", "value", "read from"], [
        ["bootstrap resamples (units resampled)", str(A["n_boot"]), "smid_sdsd_anchor.json"],
        ["bootstrap seed", str(A["seed"]), "smid_sdsd_anchor.json"],
        ["benchmarks analysed", str(len(_ss())), "smid_sdsd_anchor.json"]]


@table("smid_split")
def _smid_split():
    U = J("audit/audit_smid_sdsd.json")
    rows = []
    for b in _ss():
        u = U[b["bench"]]
        rows.append([SSNAME[b["bench"]], str(u["train_units"]), str(u["train_frames"]), str(u["test_units"]), str(u["test_frames"]),
                     str(u["n_sat"]), f(b["s_B"], 1), str(b["n_train_refs"]), f(b["s_B_all_refs"], 1), yn(b["precondition_holds"])])
    return ["benchmark", "training units", "training frames", "test units", "test frames",
            "training units whose reference saturates", "s_B (%)", "training reference frames",
            "saturated among all training reference frames (%)", "precondition holds"], rows


@table("smid_harness")
def _smid_harness():
    rows = [[SSNAME[b["bench"]], str(b["n_frames"]), f(b["psnr_float"], 3), f(b["published"], 2),
             s(b["psnr_float"] - b["published"], 3), yn(b["harness_ok"])] for b in _ss()]
    return ["benchmark", "test frames", "float PSNR measured here (dB)", "reported in the Retinexformer paper (dB)",
            "difference (dB)", "within 0.05 dB"], rows


@table("smid_pairs")
def _smid_pairs():
    rows = [[SSNAME[b["bench"]], str(b["n_units"]), str(b["n_frames"]), f(b["base"], 3), f(b["anchored"], 3), s(b["gain"], 3),
             ci(b["ci"]), str(b["n_acting"]), str(b["units_acting"]), str(b["units_improved"]), s(b["worst_unit"], 2),
             s(b["oracle_gain"], 3)] for b in _ss()]
    return ["benchmark", "test units", "test frames", "PSNR before", "PSNR after", "gain (dB)", "95% interval, units resampled",
            "changed frames", "units with a changed frame", "units with a positive mean gain", "lowest mean gain of a unit (dB)",
            "gain of the oracle global gain (dB)"], rows


@table("smid_groups")
def _smid_groups():
    G = J("smid_sdsd_units.json")
    rows = []
    for b in _ss():
        g = G[b["bench"]]["groups"]
        has = b.get("gain_ref_sat_ci") is not None
        rows.append([SSNAME[b["bench"]], str(b["n_units_ref_sat"]), str(g["ref_saturates"]["frames"]), s(b["gain_ref_sat"], 3),
                     ci(b["gain_ref_sat_ci"]) if has else "", str(b["n_units_ref_unsat"]), str(g["ref_does_not_saturate"]["frames"]),
                     s(b["gain_ref_unsat"], 3), ci(b["gain_ref_unsat_ci"]) if has else "",
                     s(b["gain_ref_sat"] - b["gain_ref_unsat"], 2), ci(b["sat_minus_unsat_ci"]) if has else ""])
    return ["benchmark", "reference saturates: units", "frames", "mean gain (dB)", "95% interval",
            "reference does not saturate: units", "frames", "mean gain (dB)", "95% interval",
            "difference of the two means (dB)", "95% interval"], rows


@table("smid_predictions")
def _smid_predictions():
    B = {b["bench"]: b for b in _ss()}
    order = ["SMID", "SDSD_indoor", "SDSD_outdoor"]
    st = lambda v: "not decided" if v is None else ("held" if v else "failed")
    t3 = lambda b: st(b["T3_ok"]) if b["precondition_holds"] else "not applied"
    return ["prediction"] + [SSNAME[k] for k in order], [
        ["T1: pooled gain < 0 where the precondition does not hold"] + [st(B[k]["T1_ok"]) for k in order],
        ["T2: units whose reference saturates gain more than the others (at least five units in each group)"] + [st(B[k]["T2_ok"]) for k in order],
        ["T3: Spearman(log p, log a*) > 0 on the changed frames, only where the precondition holds"] + [t3(B[k]) for k in order],
        ["T5: SD of a* on training frames below SD on test frames"] + [st(B[k]["T5_ok"]) for k in order]]


@table("smid_sd")
def _smid_sd():
    rows = [[SSNAME[b["bench"]], str(b["n_train_frames"]), str(b["n_frames"]), f(b["sd_train"], 4), f(b["sd_test"], 4),
             f(b["sd_ratio"], 2), yn(b["T5_ok"]), f(b["mean_a_train"], 3), f(b["mean_a_test"], 3)] for b in _ss()]
    return ["benchmark", "training frames", "test frames", "SD of a*, training", "SD of a*, test", "test / training",
            "training below test", "mean of a*, training", "mean of a*, test"], rows


@table("smid_units_summary")
def _smid_units_summary():
    G = J("smid_sdsd_units.json")
    keys = ["SMID", "SDSD_indoor", "SDSD_outdoor"]
    cell = lambda g: [g["units"], g["units"] - g["units_with_a_changed_frame"], g["units_with_a_changed_frame"],
                      g["units_with_negative_gain"], g["units_with_positive_gain"]]
    rows, tot = [], [0] * 10
    for k in keys:
        v = cell(G[k]["groups"]["ref_saturates"]) + cell(G[k]["groups"]["ref_does_not_saturate"])
        tot = [a + b for a, b in zip(tot, v)]
        rows.append([SSNAME[k]] + [str(x) for x in v])
    rows.append(["all three"] + [str(x) for x in tot])
    return ["benchmark", "reference saturates: units", "unchanged", "changed", "negative mean gain", "positive mean gain",
            "reference does not saturate: units", "unchanged", "changed", "negative mean gain", "positive mean gain"], rows


@table("sdsd_indoor_units")
def _sdsd_indoor_units():
    rows = [[r["unit"], str(r["frames"]), yn(r["ref_saturates"]), f(r["ref_q999"], 3), f(r["out_q999_mean"], 3), f(r["p_mean"], 3),
             str(r["changed_frames"]), f(r["a_mean"], 3), s(r["gain_mean"], 3)]
            for r in J("smid_sdsd_units.json")["SDSD_indoor"]["rows"]]
    return ["folder", "frames", "reference saturates", "Q_99.9 of the reference", "mean Q_99.9 of the output", "mean multiplier p",
            "changed frames", "mean a*", "mean gain (dB)"], rows


@table("smid_sat_group")
def _smid_sat_group():
    G = J("smid_sdsd_units.json")
    rows = []
    for k in ("SMID", "SDSD_indoor", "SDSD_outdoor"):
        g = G[k]["groups"]["ref_saturates"]
        rows.append([SSNAME[k], str(g["units"]), s(g["mean_of_unit_gains"], 3), g["best_unit"], s(g["best_unit_gain"], 3),
                     s(g["mean_of_unit_gains_without_best"], 3), s(g["worst_unit_gain"], 3),
                     s(g["mean_of_unit_gains_changed_units"], 3)])
    return ["benchmark", "units whose reference saturates", "mean gain (dB)", "unit with the highest gain", "its gain (dB)",
            "mean of the other units (dB)", "lowest gain of a unit (dB)", "mean over the changed units only (dB)"], rows


@table("sdsd_pair_similarity")
def _sdsd_pair_similarity():
    P = J("sdsd_pair_similarity.json")
    rows = [[SSNAME[k], str(len(P[k]["pairs"])), s(P[k]["pair_min"], 3), s(P[k]["pair_median"], 3), s(P[k]["pair_max"], 3),
             str(P[k]["control_n"]), s(P[k]["control_median"], 3), s(P[k]["control_max"], 3)] for k in ("SDSD_indoor", "SDSD_outdoor")]
    return ["benchmark", "test folders that have a partner with the suffix", "correlation with the partner: smallest", "median", "largest",
            "pairs of test folders with different names", "their correlation: median", "largest"], rows


@table("smid_multiplier")
def _smid_multiplier():
    M = J("smid_sdsd_multiplier.json")
    rows = [[SSNAME[r["bench"]], str(r["n"]), str(r["changed"]), s(r["spearman"], 3), pct(r["need_brighten_changed"]),
             pct(r["need_brighten_all"])] for r in M["rows"]]
    return ["benchmark", "test frames", f"changed frames (abs(p - 1) above {M['eps']:g})", "Spearman(log p, log a*) on changed",
            "a* > 1 among changed (%)", "a* > 1 among all frames (%)"], rows


@table("smid_multiplier_range")
def _smid_multiplier_range():
    M = J("smid_sdsd_multiplier.json")
    row = lambda name, d: [name, str(d["pairs"]), f"{s(d['spearman_range'][0], 2)} and {s(d['spearman_range'][1], 2)}"]
    return ["pairs outside Sony", "count", "Spearman on changed frames, smallest and largest"], [
        row("the pairs of (d)", M["outside_sony"]), row("with the three pairs of this section", M["outside_sony_with_these"])]


@table("smid_audit")
def _smid_audit():
    U = J("audit/audit_smid_sdsd.json")
    rows = []
    for b in _ss():
        u = U[b["bench"]]
        d, m = u["sample_max_abs_diff"], u["abs_diff_vs_main"]
        agg = max(v for k, v in m.items() if k not in ("ci_lo", "ci_hi"))
        rows.append([SSNAME[b["bench"]], f"{u['train_units']} and {u['test_units']}", str(u["n_sat"]), f(u["s_B"], 1),
                     str(u["sample_frames"]), f"{d['p']:.1e}", f"{d['a']:.1e}", f"{d['psnr8']:.1e}", f"{d['anc8']:.1e}",
                     f"{d['psnr_float']:.1e}", f"{agg:.1e}", f(max(m["ci_lo"], m["ci_hi"]), 3), str(u["n_p_below_one"])])
    return ["benchmark", "training and test units found", "training units whose reference saturates", "s_B (%)",
            "test frames re-inferred on the CPU", "largest difference of p", "of a*", "of PSNR before the rule (dB)",
            "of PSNR after the rule (dB)", "of float PSNR (dB)", "largest difference of an aggregate from the main analysis",
            "largest difference of an interval end (dB)", "frames with p below one"], rows


# ------------------------------------------------------------------ README parsing and comparison
MARK = re.compile(r"^<!--\s*table:\s*([\w.-]+)\s*-->\s*$")


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def render(name):
    head, rows = TABLES[name]()
    out = [f"<!-- table: {name} -->", "| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def parse_readme(text):
    """-> tables {name: rows}, sections [(title, [table names], running text)]. Indented and fenced blocks
    (file lists, commands) are not running text."""
    lines = text.split("\n")
    found, sections, i = {}, [["", [], []]], 0
    fence = False
    while i < len(lines):
        m = MARK.match(lines[i])
        if lines[i].startswith("```") or lines[i].startswith("    "):
            fence = (not fence) if lines[i].startswith("```") else fence
            i += 1
            continue
        if fence:
            i += 1
            continue
        if lines[i].startswith("## "):
            sections.append([lines[i][3:].strip(), [], []])
        if m:
            j, tab = i + 1, []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                tab.append(cells(lines[j]))
                j += 1
            tab = [r for r in tab if not all(re.fullmatch(r":?-{3,}:?", c) for c in r)]
            if m.group(1) in found:
                raise SystemExit(f"README line {i + 1}: table {m.group(1)} is marked twice")
            found[m.group(1)] = tab
            sections[-1][1].append(m.group(1))
            i = j
            continue
        if lines[i].lstrip().startswith("|"):
            raise SystemExit(f"README line {i + 1}: a table without a marker")
        sections[-1][2].append(lines[i])
        i += 1
    return found, [(t, names, "\n".join(body)) for t, names, body in sections]


NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w]|\.\d)")
# Numbers that may stand in the running text without being a table cell of the section:
#   0 1 2 0.5 255      scales and clip bounds of the rule, section numbers
#   8 16 0.10          the 8-bit rule, the block side, the split between low and high frequency
#   99 100 5 6         percent levels; "5 to 6 dB" is quoted from amendment 1 of the plan
#   0.299 0.587 0.114 0.05 0.50   luminance weights and band edges of Eq. (1)
#   12 15              channels of the predictor input, images of the LOL-v1 test set
#   3 2026             the date of the plans
#   960 512 4          frame size read by the official SMID and SDSD loaders, and the multiple they pad to
PROSE_OK = set("0 1 2 0.5 255 8 16 0.10 99 100 5 6 0.299 0.587 0.114 0.05 0.50 12 15 3 2026 960 512 4".split())


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--print":
        for n in (TABLES if sys.argv[2] == "all" else [sys.argv[2]]):
            print(render(n) + "\n")
        return 0
    text = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
    found, sections = parse_readme(text)
    bad, ncell, ntab = [], 0, 0
    for name in TABLES:
        if name not in found:
            bad.append(f"table {name}: marker not found in README.md")
    seen = {}
    for name, tab in found.items():
        if name not in TABLES:
            bad.append(f"table {name}: marked in README.md but unknown here")
            continue
        head, rows = TABLES[name]()
        want = [head] + rows
        ntab += 1
        if len(tab) != len(want):
            bad.append(f"table {name}: {len(tab) - 1} rows in README.md, {len(want) - 1} from the result files")
        for r, (a, b) in enumerate(zip(tab, want)):
            if len(a) != len(b):
                bad.append(f"table {name} row {r}: {len(a)} cells in README.md, {len(b)} expected")
                continue
            for c, (x, y) in enumerate(zip(a, b)):
                ncell += 1
                if x != y:
                    bad.append(f"table {name} row {r} column {c + 1}: README.md has '{x}', result files give '{y}'")
                seen.setdefault(name, set()).update(t.lstrip("+") for t in NUM.findall(x))
    everything = set().union(*seen.values()) if seen else set()
    nprose = 0
    for title, names, body in sections:
        pool = set().union(*(seen.get(n, set()) for n in names)) if names else everything
        body = re.sub(r"`[^`\n]*`", " ", body)
        for t in NUM.findall(body):
            nprose += 1
            if t.lstrip("+") not in pool and t.lstrip("+-") not in PROSE_OK and t.lstrip("+") not in PROSE_OK:
                bad.append(f"running text of section '{title}': the number {t} is neither a cell of a table of "
                           f"{'this section' if names else 'this file'} nor a listed constant")
    print(f"tables checked {ntab} of {len(TABLES)}, cells compared {ncell}, numbers in the running text {nprose}, "
          f"mismatches {len(bad)}")
    for b in bad:
        print("  MISMATCH", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
