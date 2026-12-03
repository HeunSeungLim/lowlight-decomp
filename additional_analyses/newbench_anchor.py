"""Pre-registered check of the highlight-anchor precondition on LOLv2-real and LOLv2-syn,
and train-versus-test dispersion of the oracle global gain (PREREG_newbench_261203.md).
CPU only. Own implementation of the rule, the metric and the bootstrap.

Reads the float outputs written by newbench_infer.py ($LLNEW), the earlier LOL-v2 outputs of
code/repro_lolv2.py ($LLDATA/lowlight_model/repro_out), stats/ next to this file, and the receipts
under numbers/ at the release root. --selfcheck also needs the Retinexformer Sony cache ($LLCACHE).
"""
import os, sys, json, glob, hashlib
import numpy as np
from PIL import Image
from scipy.stats import spearmanr, pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))      # release root


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


LLDATA = _from_root(os.environ.get("LLDATA", "data"))
D = LLDATA + "/lowlight_model/data"
RO = LLDATA + "/lowlight_model/repro_out"
NEW = os.environ.get("LLNEW", f"{RO}/newbench")
NUM = os.path.join(ROOT, "numbers")
CACHE = _from_root(os.environ.get("LLCACHE", "cache"))
STAT = os.path.join(HERE, "stats")
Q, SEED, NB = 99.9, 20261203, 20000
SAT_TH, HOLD_PCT = 0.999, 99.0


def rgb01(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def u8(x):
    return np.rint(np.clip(np.asarray(x, dtype=np.float64), 0, 1) * 255.0)


def psnr(a, b):
    return 10 * np.log10(255.0 ** 2 / max(float(np.mean((a - b) ** 2)), 1e-12))


def load_out(p):
    a = np.load(p)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[2] != 3:
        a = a.transpose(1, 2, 0)
    return np.ascontiguousarray(a.astype(np.float32))


def frame_row(y, g, fid):
    gu = u8(g)
    base = psnr(u8(y), gu)
    qy = float(np.percentile(y, Q))
    p = float(np.clip(1.0 / max(qy, 1e-6), 0.5, 2.0))
    anc = psnr(u8(y * p), gu)
    y64, g64 = y.astype(np.float64), g.astype(np.float64)
    a = float((y64 * g64).sum() / max(float((y64 * y64).sum()), 1e-12))
    ora = psnr(u8(y64 * a), gu)
    qg = float(np.percentile(g, Q))
    return dict(id=fid, base=base, anc=anc, gain=anc - base, p=p, a=a, ora_gain=ora - base, qy=qy, qg=qg,
                ref_sat=bool(qg >= SAT_TH))


def analyse_dir(outdir, gt_dir):
    rows = []
    for gp in sorted(glob.glob(f"{gt_dir}/*.png")):
        n = os.path.basename(gp)
        y, g = load_out(f"{outdir}/{n}.npy"), rgb01(gp)
        assert y.shape == g.shape, (outdir, n, y.shape, g.shape)
        rows.append(frame_row(y, g, n))
    return rows


def boot_mean(x, rng):
    x = np.asarray(x, dtype=np.float64)
    m = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], float(2 * min((m <= 0).mean(), (m >= 0).mean()))


def boot_spearman(x, y, rng, nb=4000):
    x, y = np.asarray(x), np.asarray(y)
    out = []
    for _ in range(nb):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        out.append(spearmanr(x[i], y[i])[0])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def sat_fraction(gt_dir):
    fs = sorted(glob.glob(f"{gt_dir}/*.png"))
    q = np.array([float(np.percentile(rgb01(f), Q)) for f in fs])
    return dict(n=len(fs), sat_pct=float((q >= SAT_TH).mean() * 100), q_mean=float(q.mean()),
                q_median=float(np.median(q)), q_min=float(q.min()))


def summarise(rows, rng):
    g = np.array([r["gain"] for r in rows]); p = np.array([r["p"] for r in rows]); a = np.array([r["a"] for r in rows])
    sat = np.array([r["ref_sat"] for r in rows]); act = p > 1.0 + 1e-9
    ci, pv = boot_mean(g, rng)
    s = dict(n=len(rows), base=float(np.mean([r["base"] for r in rows])), anchored=float(np.mean([r["anc"] for r in rows])),
             gain=float(g.mean()), ci=ci, p_boot=pv, improved=int((g > 0).sum()), worst=float(g.min()),
             oracle_gain=float(np.mean([r["ora_gain"] for r in rows])), a_mean=float(a.mean()), a_sd=float(a.std()),
             n_acting=int(act.sum()), mean_p_acting=float(p[act].mean()) if act.any() else None,
             n_ref_sat=int(sat.sum()), n_ref_unsat=int((~sat).sum()),
             gain_ref_sat=float(g[sat].mean()) if sat.any() else None,
             gain_ref_unsat=float(g[~sat].mean()) if (~sat).any() else None)
    if sat.sum() >= 5:
        s["ci_ref_sat"] = boot_mean(g[sat], rng)[0]
    if (~sat).sum() >= 5:
        s["ci_ref_unsat"] = boot_mean(g[~sat], rng)[0]
    if sat.sum() >= 5 and (~sat).sum() >= 5:
        d = [g[sat][rng.integers(0, sat.sum(), sat.sum())].mean() - g[~sat][rng.integers(0, (~sat).sum(), (~sat).sum())].mean()
             for _ in range(NB)]
        s["sat_minus_unsat"] = float(g[sat].mean() - g[~sat].mean())
        s["sat_minus_unsat_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    if act.sum() >= 5 and np.ptp(p[act]) > 0:
        lp, la = np.log(p[act]), np.log(a[act])
        s["spearman_acting"] = float(spearmanr(lp, la)[0]); s["spearman_acting_ci"] = boot_spearman(lp, la, rng)
        s["pearson_acting"] = float(pearsonr(lp, la)[0])
        s["direction_ok_acting"] = int((a[act] > 1).sum())
    if np.ptp(p) > 0:
        s["spearman_all"] = float(spearmanr(np.log(p), np.log(a))[0])
    return s


MAIN = [("LOLv2-real", "Retinexformer", f"{NEW}/rf_LOLv2real__LOLv2real_test", True),
        ("LOLv2-real", "CIDNet", f"{NEW}/cid_LOLv2real__LOLv2real_test", True),
        ("LOLv2-real", "Zero-DCE++", f"{NEW}/zdce__LOLv2real_test", False),
        ("LOLv2-syn", "Retinexformer", f"{NEW}/rf_LOLv2syn__LOLv2syn_test", True),
        ("LOLv2-syn", "CIDNet", f"{NEW}/cid_LOLv2syn__LOLv2syn_test", True),
        ("LOLv2-syn", "Zero-DCE++", f"{NEW}/zdce__LOLv2syn_test", False)]
SECOND = [("LOLv2-real", "CIDNet best_PSNR alpha1.00", f"{RO}/LOLv2_real_cid_bestPSNR_a1.00"),
          ("LOLv2-real", "CIDNet best_SSIM alpha0.82", f"{RO}/LOLv2_real_cid_bestSSIM_a0.82"),
          ("LOLv2-real", "CIDNet best_SSIM alpha1.00", f"{RO}/LOLv2_real_cid_bestSSIM_a1.00"),
          ("LOLv2-real", "CIDNet w_perc alpha0.84", f"{RO}/LOLv2_real_cid_wperc_a0.84"),
          ("LOLv2-real", "CIDNet w_perc alpha1.00", f"{RO}/LOLv2_real_cid_wperc_a1.00"),
          ("LOLv2-syn", "CIDNet w_perc", f"{RO}/LOLv2_syn_cid_wperc")]
CROSS = [(f"{NEW}/rf_LOLv2real__LOLv2real_test", f"{RO}/LOLv2_real_rf", "real_rf"),
         (f"{NEW}/cid_LOLv2real__LOLv2real_test", f"{RO}/LOLv2_real_cid_bestPSNR_a0.80", "real_cid_bestPSNR_a0.80"),
         (f"{NEW}/rf_LOLv2syn__LOLv2syn_test", f"{RO}/LOLv2_syn_rf", "syn_rf"),
         (f"{NEW}/cid_LOLv2syn__LOLv2syn_test", f"{RO}/LOLv2_syn_cid_woperc", "syn_cid_woperc")]
GT = {"LOLv2-real": (f"{D}/LOLv2_real/Train/GT", f"{D}/LOLv2_real/Test/GT"),
      "LOLv2-syn": (f"{D}/LOLv2_syn/Train/GT", f"{D}/LOLv2_syn/Test/GT"),
      "LOLv1": (f"{D}/LOLv1/our485/high", f"{D}/LOLv1/eval15/high")}
# expected rounded PSNR for the harness check: Table 1 (LOLv1) and numbers/measure_LOLv2.json (LOLv2)
EXPECT_T1 = {"rf_LOLv1__LOLv1_test": 25.15, "cid_LOLv1__LOLv1_test": 23.61, "uret_LOLv1__LOLv1_test": 19.86,
             "zdce__LOLv1_test": 15.34}
DISP = [("Retinexformer", "LOLv1", "rf_LOLv1", "LOLv1"), ("Retinexformer", "LOLv2-real", "rf_LOLv2real", "LOLv2real"),
        ("Retinexformer", "LOLv2-syn", "rf_LOLv2syn", "LOLv2syn"), ("CIDNet", "LOLv1", "cid_LOLv1", "LOLv1"),
        ("CIDNet", "LOLv2-real", "cid_LOLv2real", "LOLv2real"), ("CIDNet", "LOLv2-syn", "cid_LOLv2syn", "LOLv2syn"),
        ("URetinex-Net", "LOLv1", "uret_LOLv1", "LOLv1")]


def selfcheck_sony(res):
    """The rule on the released Retinexformer Sony outputs must give the manuscript's +0.206 dB."""
    cache = CACHE
    rows = json.load(open(f"{NUM}/compare_methods.json"))["per_frame"]["Sony"]["retinexformer"]
    gtd, gc, out = f"{D}/SID_raw/SID/long_sid2", {}, []
    for i, r in enumerate(rows):
        s = r["scene"]
        if s not in gc:
            gc.clear()
            f = [x for x in sorted(os.listdir(f"{gtd}/{s}")) if x.endswith(".npy")][0]
            gc[s] = np.load(f"{gtd}/{s}/{f}")[:, :, ::-1].astype(np.float32) / 255.0
        out.append(frame_row(load_out(f"{cache}/{i:04d}.npy"), gc[s], r.get("id", str(i))))
    res["selfcheck_sony_retinexformer"] = dict(n=len(out), base=float(np.mean([o["base"] for o in out])),
                                               gain=float(np.mean([o["gain"] for o in out])), expect_gain=0.206,
                                               n_acting=int(sum(o["p"] > 1 + 1e-9 for o in out)))
    print("selfcheck Sony Retinexformer:", res["selfcheck_sony_retinexformer"], flush=True)


def main():
    rng = np.random.default_rng(SEED)
    res = dict(prereg_sha256=hashlib.sha256(open(f"{HERE}/PREREG_newbench_261203.md", "rb").read()).hexdigest(),
               q=Q, sat_threshold=SAT_TH, hold_pct=HOLD_PCT, seed=SEED, n_boot=NB)

    # ---- precondition statistic (training references only) ----
    res["s_B"] = {b: sat_fraction(GT[b][0]) for b in GT}
    res["s_B_test_refs"] = {b: sat_fraction(GT[b][1]) for b in GT}
    for b, v in res["s_B"].items():
        print(f"s_B {b:11s} train refs n={v['n']:4d} saturated {v['sat_pct']:5.1f}%  (test refs {res['s_B_test_refs'][b]['sat_pct']:5.1f}%)", flush=True)

    # ---- harness checks ----
    hc = {}
    m2 = json.load(open(f"{NUM}/measure_LOLv2.json"))["runs"]
    for mine, old, tag in CROSS:
        d, n = 0.0, 0
        for f in sorted(glob.glob(f"{old}/*.npy")):
            d = max(d, float(np.abs(load_out(f) - load_out(f"{mine}/{os.path.basename(f)}")).max())); n += 1
        st = np.load(f"{STAT}/{os.path.basename(mine)}.npz")
        hc[tag] = dict(n=n, max_abs_diff_vs_260905_cache=d, psnr_round=float(st["PSNR"].mean()),
                       expect_psnr_round=float(m2[tag]["avg"]["psnr_round"]))
    for tag, exp in EXPECT_T1.items():
        st = np.load(f"{STAT}/{tag}.npz")
        hc[tag] = dict(n=int(len(st["A"])), psnr_round=float(st["PSNR"].mean()), expect_psnr_round=exp)
    for k, v in hc.items():
        v["ok"] = bool(abs(v["psnr_round"] - v["expect_psnr_round"]) < 0.01)
        print(f"harness {k:26s} psnr {v['psnr_round']:.4f} expect {v['expect_psnr_round']:.4f} ok={v['ok']} "
              + (f"maxdiff {v['max_abs_diff_vs_260905_cache']:.2e}" if "max_abs_diff_vs_260905_cache" in v else ""), flush=True)
    res["harness"] = hc
    if "--selfcheck" in sys.argv:
        selfcheck_sony(res)

    # ---- T1-T3 on the six main pairs, then the secondary variants ----
    res["main"], res["secondary"], res["frames"] = [], [], {}
    for bench, model, outdir, ref_trained in MAIN:
        rows = analyse_dir(outdir, GT[bench][1])
        s = summarise(rows, rng)
        holds = res["s_B"][bench]["sat_pct"] >= HOLD_PCT
        s.update(bench=bench, model=model, ref_trained=ref_trained, precondition_holds=bool(holds),
                 T1_pred=">=0" if holds else "<0", T1_ok=bool((s["gain"] >= 0) == holds))
        if s["n_ref_sat"] >= 5 and s["n_ref_unsat"] >= 5:
            s["T2a_ok"] = bool(s["gain_ref_sat"] > s["gain_ref_unsat"])
            if ref_trained:
                s["T2b_ok"] = bool(s["gain_ref_sat"] >= 0 and s["gain_ref_unsat"] < 0)
        else:
            s["T2a_ok"] = None
        s["T3_ok"] = (bool(s["spearman_acting"] > 0) if "spearman_acting" in s else None)
        res["main"].append(s); res["frames"][f"{bench}|{model}"] = rows
        print(f"MAIN {bench:10s} {model:13s} {s['base']:.3f}->{s['anchored']:.3f} ({s['gain']:+.3f}) CI[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] "
              f"act {s['n_acting']}/{s['n']} oracle {s['oracle_gain']:+.3f} | ref-sat n={s['n_ref_sat']} {s['gain_ref_sat']} / unsat n={s['n_ref_unsat']} {s['gain_ref_unsat']} "
              f"| rho_act {s.get('spearman_acting')} | T1 {s['T1_ok']} T2a {s['T2a_ok']} T2b {s.get('T2b_ok')} T3 {s['T3_ok']}", flush=True)
    for bench, model, outdir in SECOND:
        s = summarise(analyse_dir(outdir, GT[bench][1]), rng); s.update(bench=bench, model=model)
        res["secondary"].append(s)
        print(f"SEC  {bench:10s} {model:27s} {s['base']:.3f}->{s['anchored']:.3f} ({s['gain']:+.3f}) "
              f"ref-sat {s['gain_ref_sat']} / unsat {s['gain_ref_unsat']}", flush=True)
    m = res["main"]
    res["T1_count"] = [int(sum(x["T1_ok"] for x in m)), len(m)]
    res["T2a_count"] = [int(sum(bool(x["T2a_ok"]) for x in m if x["T2a_ok"] is not None)), int(sum(x["T2a_ok"] is not None for x in m))]
    res["T2b_count"] = [int(sum(x["T2b_ok"] for x in m if "T2b_ok" in x)), int(sum("T2b_ok" in x for x in m))]
    res["T3_count"] = [int(sum(bool(x["T3_ok"]) for x in m if x["T3_ok"] is not None)), int(sum(x["T3_ok"] is not None for x in m))]

    # ---- T4: benchmark-level gain of reference-trained models against s_B ----
    fr = json.load(open(f"{NUM}/method_260909/final_rule.json"))
    lol_ref = {k: v["gain"] for k, v in fr["lol"].items() if k in ("retinexformer", "snrnet", "llformer", "gsad", "uretinex", "cidnet_woperc")}
    sony_ref = {k: v["gain"] for k, v in fr["sony"].items() if k in ("retinexformer", "snrnet")}
    t4 = [dict(bench="Sony", s_B=float(fr["sat_train_sony"]), gains=sony_ref, mean=float(np.mean(list(sony_ref.values()))), source="manuscript"),
          dict(bench="LOL", s_B=float(fr["sat_train_lol"]), gains=lol_ref, mean=float(np.mean(list(lol_ref.values()))), source="manuscript")]
    for b in ("LOLv2-real", "LOLv2-syn"):
        gs = {x["model"]: x["gain"] for x in m if x["bench"] == b and x["ref_trained"]}
        t4.append(dict(bench=b, s_B=res["s_B"][b]["sat_pct"], gains=gs, mean=float(np.mean(list(gs.values()))), source="new"))
    t4.sort(key=lambda x: x["s_B"])
    res["T4"] = t4
    res["T4_monotone"] = bool(all(t4[i]["mean"] <= t4[i + 1]["mean"] for i in range(len(t4) - 1)))
    for x in t4:
        print(f"T4 {x['bench']:10s} s_B {x['s_B']:5.1f}%  mean gain of reference-trained models {x['mean']:+.3f}  {x['gains']}", flush=True)

    # ---- T5: train versus test dispersion of the oracle global gain ----
    res["T5"] = []
    tf = np.load(f"{NUM}/method_260909/train_feats.npz", allow_pickle=False)
    # test-side features of the Sony Retinexformer outputs: tr_retinexformer.npz where it has been rebuilt,
    # otherwise the tracked calib2_cache.npz, which holds the same oracle gains (as in code/method_260909)
    tt = f"{NUM}/method_260909/tr_retinexformer.npz"
    tt = np.load(tt if os.path.exists(tt) else f"{NUM}/method_260909/calib2_cache.npz", allow_pickle=False)
    res["T5"].append(dict(model="Retinexformer", bench="Sony", n_train=int(len(tf["A"])), n_test=int(len(tt["A"])),
                          sd_train=float(tf["A"].std()), sd_test=float(tt["A"].std()),
                          sdlog_train=float(np.log(tf["A"]).std()), sdlog_test=float(np.log(tt["A"]).std()), source="manuscript receipts"))
    for model, bench, tag, sn in DISP:
        tr = np.load(f"{STAT}/{tag}__{sn}_train.npz")["A"]; te = np.load(f"{STAT}/{tag}__{sn}_test.npz")["A"]
        res["T5"].append(dict(model=model, bench=bench, n_train=int(len(tr)), n_test=int(len(te)),
                              sd_train=float(tr.std()), sd_test=float(te.std()), mean_train=float(tr.mean()), mean_test=float(te.mean()),
                              sdlog_train=float(np.log(tr).std()), sdlog_test=float(np.log(te).std()), source="new"))
    for x in res["T5"]:
        x["ratio_test_over_train"] = x["sd_test"] / x["sd_train"]
        x["T5_ok"] = bool(x["sd_train"] < x["sd_test"])
        print(f"T5 {x['model']:13s} {x['bench']:10s} sd(a*) train {x['sd_train']:.4f} (n={x['n_train']}) test {x['sd_test']:.4f} (n={x['n_test']}) "
              f"ratio {x['ratio_test_over_train']:.2f} ok={x['T5_ok']}", flush=True)
    new5 = [x for x in res["T5"] if x["source"] == "new"]
    res["T5_count"] = [int(sum(x["T5_ok"] for x in new5)), len(new5)]
    print("T1", res["T1_count"], "T2a", res["T2a_count"], "T2b", res["T2b_count"], "T3", res["T3_count"],
          "T4 monotone", res["T4_monotone"], "T5", res["T5_count"], flush=True)
    json.dump(res, open(f"{HERE}/newbench_anchor.json", "w"), indent=1)


if __name__ == "__main__":
    main()
