"""Post hoc summaries that go with newbench_anchor.py: computed after the pre-registered results were seen and
not part of PREREG_newbench_261203.md.

  lolv1_same_models    the rule on LOL-v1 with the models of the check (Retinexformer, CIDNet, URetinex-Net,
                       Zero-DCE++), same summary as newbench_anchor.summarise
  spearman_by_ref_sat  Spearman correlation of log p with log a* on the changed images of the six main pairs,
                       separately for images whose reference saturates and for the others
  same_models_vs_sB    Retinexformer and CIDNet on the three LOL-family benchmarks, ordered by s_B
  loss_share_unsat_refs  summed gain of the images whose reference does not saturate over the summed gain of
                       all images, six main pairs pooled

The commands that first wrote newbench_posthoc.json were run interactively and were not kept as a file. This
script was written afterwards; with the seed and the order of random draws below it reproduces that file to
the last digit. CPU only. Reads newbench_anchor.json and, for LOL-v1, the float outputs under $LLNEW.
"""
import os, json
import numpy as np
from scipy.stats import spearmanr

import newbench_anchor as N

HERE = os.path.dirname(os.path.abspath(__file__))
LOLV1 = [("Retinexformer", "rf_LOLv1__LOLv1_test"), ("CIDNet", "cid_LOLv1__LOLv1_test"),
         ("URetinex-Net", "uret_LOLv1__LOLv1_test"), ("Zero-DCE++", "zdce__LOLv1_test")]
NB_STRATA = 2000


def main():
    A = json.load(open(os.path.join(HERE, "newbench_anchor.json")))
    rng = np.random.default_rng(N.SEED + 1)
    out = dict(note="post hoc: computed after the pre-registered results were seen")

    # ---- LOL-v1 with the models of the check
    out["lolv1_same_models"] = {}
    for model, d in LOLV1:
        s = N.summarise(N.analyse_dir(f"{N.NEW}/{d}", N.GT["LOLv1"][1]), rng)
        out["lolv1_same_models"][model] = s
        print(f"LOLv1 {model:13s} {s['base']:.3f}->{s['anchored']:.3f} ({s['gain']:+.3f}) CI[{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] "
              f"ref-sat n={s['n_ref_sat']} {s['gain_ref_sat']:+.3f} / unsat n={s['n_ref_unsat']} {s['gain_ref_unsat']:+.3f}")

    # ---- Spearman on the changed images, by whether the reference saturates
    out["spearman_by_ref_sat"] = {}
    for key, fr in A["frames"].items():
        p = np.array([q["p"] for q in fr]); a = np.array([q["a"] for q in fr]); sat = np.array([q["ref_sat"] for q in fr])
        act = p > 1.0 + 1e-9
        e = {}
        for name, msk in (("ref_sat", act & sat), ("ref_unsat", act & ~sat)):
            lp, la = np.log(p[msk]), np.log(a[msk])
            e[name] = dict(n=int(msk.sum()), rho=float(spearmanr(lp, la)[0]), ci=N.boot_spearman(lp, la, rng, NB_STRATA),
                           frac_a_gt1=float((a[msk] > 1).mean()))
        out["spearman_by_ref_sat"][key] = e
        print(key, {k: (v["n"], round(v["rho"], 3), [round(c, 2) for c in v["ci"]], round(v["frac_a_gt1"], 2)) for k, v in e.items()})

    # ---- the same two reference-trained models on the three LOL-family benchmarks, by s_B
    main_ = {(m["bench"], m["model"]): m for m in A["main"]}
    rows = []
    for bench in ("LOLv2-real", "LOLv1", "LOLv2-syn"):
        src = {m: (out["lolv1_same_models"][m] if bench == "LOLv1" else main_[(bench, m)]) for m in ("Retinexformer", "CIDNet")}
        rows.append(dict(bench=bench, s_B=A["s_B"][bench]["sat_pct"], gain={m: v["gain"] for m, v in src.items()},
                         gain_ref_sat={m: v["gain_ref_sat"] for m, v in src.items()},
                         gain_ref_unsat={m: v["gain_ref_unsat"] for m, v in src.items()}))
    rows.sort(key=lambda r: r["s_B"])
    out["same_models_vs_sB"] = rows
    for r in rows:
        print(f"{r['bench']:10s} s_B {r['s_B']:5.1f}%  " + "  ".join(
            f"{m} {r['gain'][m]:+.3f} (sat {r['gain_ref_sat'][m]:+.3f} / unsat {r['gain_ref_unsat'][m]:+.3f})" for m in r["gain"]))

    # ---- how the summed change divides between the two groups of images
    unsat_sum = sum(float(np.sum([q["gain"] for q in fr if not q["ref_sat"]])) for fr in A["frames"].values())
    all_sum = sum(float(np.sum([q["gain"] for q in fr])) for fr in A["frames"].values())      # summed pair by pair
    out["loss_share_unsat_refs"] = unsat_sum / all_sum
    print(f"share of summed change carried by images whose reference does not saturate: {out['loss_share_unsat_refs']:.3f}")
    json.dump(out, open(os.path.join(HERE, "newbench_posthoc.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
