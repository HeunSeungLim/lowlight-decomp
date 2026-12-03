"""Analysis for PREREG2_smid_sdsd_261203.md from the per-frame statistics written by smid_sdsd_run.py.
Unit-level (scene / folder) cluster bootstrap. CPU only.

Reads : stats_smid_sdsd/<benchmark>__{test,train4,trainref}.npz, PREREG2_smid_sdsd_261203.md (for its hash)
Writes: smid_sdsd_anchor.json (next to this file)
"""
import os, json, hashlib
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
STAT = os.path.join(HERE, "stats_smid_sdsd")
OUT = os.path.join(HERE, "smid_sdsd_anchor.json")
SEED, NB, SAT_TH, HOLD = 20261204, 20000, 0.999, 99.0
PUBLISHED = {"SMID": 29.15, "SDSD_indoor": 29.77, "SDSD_outdoor": 29.84}
I999 = 4          # index of the 99.9th percentile in QL = [50, 90, 99, 99.5, 99.9]


def cluster_boot(units, values, rng, stat=np.mean, nb=NB):
    """Resample units with replacement, keep all frames of each, return the 95% interval of stat."""
    names = np.unique(units)
    idx = {n: np.flatnonzero(units == n) for n in names}
    sums = np.array([values[idx[n]].sum() for n in names]); cnts = np.array([len(idx[n]) for n in names])
    if stat is np.mean:
        pick = rng.integers(0, len(names), (nb, len(names)))
        m = sums[pick].sum(1) / cnts[pick].sum(1)
    else:
        m = np.array([stat(np.concatenate([idx[n] for n in rng.choice(names, len(names))])) for _ in range(nb)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyse(bench, rng):
    f = lambda ph: os.path.join(STAT, f"{bench}__{ph}.npz")
    if not all(os.path.exists(f(ph)) for ph in ("test", "train4", "trainref")):
        return dict(bench=bench, status="not available")
    te, tr, rf = np.load(f("test")), np.load(f("train4")), np.load(f("trainref"))
    out = dict(bench=bench, status="ok")
    # precondition statistic: one reference per training unit (first), and over all training references
    out["s_B"] = float((rf["qg"][rf["first"], I999] >= SAT_TH).mean() * 100)
    out["s_B_all_refs"] = float((rf["qg"][:, I999] >= SAT_TH).mean() * 100)
    out["n_train_units"] = int(rf["first"].sum()); out["n_train_refs"] = int(len(rf["first"]))
    holds = out["s_B"] >= HOLD
    out["precondition_holds"] = bool(holds)
    # harness
    out["psnr_float"] = float(te["psnr_float"].mean()); out["published"] = PUBLISHED[bench]
    out["harness_ok"] = bool(abs(out["psnr_float"] - PUBLISHED[bench]) <= 0.05)
    units, gain = te["unit"], te["anc8"] - te["psnr8"]
    p, a = te["p"], te["a"]
    act = p > 1 + 1e-9
    out.update(n_frames=int(len(gain)), n_units=int(len(np.unique(units))), base=float(te["psnr8"].mean()),
               anchored=float(te["anc8"].mean()), gain=float(gain.mean()), ci=cluster_boot(units, gain, rng),
               oracle_gain=float((te["ora8"] - te["psnr8"]).mean()), n_acting=int(act.sum()),
               units_acting=int(len(np.unique(units[act]))))
    um = {n: float(gain[units == n].mean()) for n in np.unique(units)}
    out["units_improved"] = int(sum(v > 0 for v in um.values())); out["worst_unit"] = float(min(um.values()))
    out["T1_pred"] = ">=0" if holds else "<0"; out["T1_ok"] = bool((out["gain"] >= 0) == holds)
    # T2: units split by whether their own reference saturates (first frame's reference of the unit)
    usat = {n: bool(te["qg"][np.flatnonzero(units == n)[0], I999] >= SAT_TH) for n in um}
    s = np.array([um[n] for n in um if usat[n]]); u = np.array([um[n] for n in um if not usat[n]])
    out.update(n_units_ref_sat=int(len(s)), n_units_ref_unsat=int(len(u)),
               gain_ref_sat=float(s.mean()) if len(s) else None, gain_ref_unsat=float(u.mean()) if len(u) else None)
    out["T2_ok"] = bool(s.mean() > u.mean()) if (len(s) >= 5 and len(u) >= 5) else None
    # amendment 1: unit-bootstrap intervals for the two group means and their difference (reporting only)
    if len(s) >= 5 and len(u) >= 5:
        bs = np.array([rng.choice(s, len(s)).mean() for _ in range(NB)])
        bu = np.array([rng.choice(u, len(u)).mean() for _ in range(NB)])
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        out.update(gain_ref_sat_ci=q(bs), gain_ref_unsat_ci=q(bu), sat_minus_unsat=float(s.mean() - u.mean()),
                   sat_minus_unsat_ci=q(bs - bu),
                   frames_ref_sat=int(sum((units == n).sum() for n in um if usat[n])),
                   frames_ref_unsat=int(sum((units == n).sum() for n in um if not usat[n])))
    # T3: only where the precondition holds
    if holds and act.sum() >= 8 and np.ptp(p[act]) > 0:
        lp, la = np.log(p[act]), np.log(a[act])
        out["spearman_acting"] = float(spearmanr(lp, la)[0])
        ua = units[act]; names = np.unique(ua); idx = {n: np.flatnonzero(ua == n) for n in names}
        bs = []
        for _ in range(4000):
            ii = np.concatenate([idx[n] for n in rng.choice(names, len(names))])
            if np.ptp(lp[ii]) > 0 and np.ptp(la[ii]) > 0:
                bs.append(spearmanr(lp[ii], la[ii])[0])
        out["spearman_acting_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out["direction_ok_acting"] = int((a[act] > 1).sum())
        out["T3_ok"] = bool(out["spearman_acting"] > 0)
    else:
        out["T3_ok"] = None
    # T5
    out.update(sd_train=float(tr["a"].std()), sd_test=float(te["a"].std()), n_train_frames=int(len(tr["a"])),
               mean_a_train=float(tr["a"].mean()), mean_a_test=float(te["a"].mean()))
    out["sd_ratio"] = out["sd_test"] / out["sd_train"]; out["T5_ok"] = bool(out["sd_train"] < out["sd_test"])
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = dict(prereg_sha256=hashlib.sha256(open(f"{HERE}/PREREG2_smid_sdsd_261203.md", "rb").read()).hexdigest(),
               seed=SEED, n_boot=NB, benches=[analyse(b, rng) for b in ("SMID", "SDSD_indoor", "SDSD_outdoor")])
    for b in res["benches"]:
        if b["status"] != "ok":
            print(b["bench"], "not available"); continue
        print(f"{b['bench']:12s} s_B {b['s_B']:.1f}% (all refs {b['s_B_all_refs']:.1f}%) holds={b['precondition_holds']} | "
              f"harness {b['psnr_float']:.3f} vs {b['published']} ok={b['harness_ok']} | frames {b['n_frames']} units {b['n_units']}")
        print(f"   {b['base']:.3f}->{b['anchored']:.3f} gain {b['gain']:+.4f} CI[{b['ci'][0]:+.3f},{b['ci'][1]:+.3f}] oracle {b['oracle_gain']:+.3f} "
              f"acting {b['n_acting']} frames/{b['units_acting']} units, units improved {b['units_improved']}/{b['n_units']} worst {b['worst_unit']:+.2f}")
        print(f"   T2 intervals: sat {b.get('gain_ref_sat_ci')} unsat {b.get('gain_ref_unsat_ci')} diff {b.get('sat_minus_unsat')} {b.get('sat_minus_unsat_ci')} frames {b.get('frames_ref_sat')}/{b.get('frames_ref_unsat')}")
        print(f"   T1 {b['T1_pred']} ok={b['T1_ok']} | T2 sat n={b['n_units_ref_sat']} {b['gain_ref_sat']} unsat n={b['n_units_ref_unsat']} {b['gain_ref_unsat']} ok={b['T2_ok']} | "
              f"T3 {b.get('spearman_acting')} {b.get('spearman_acting_ci')} ok={b['T3_ok']} | T5 sd {b['sd_train']:.4f}/{b['sd_test']:.4f} ratio {b['sd_ratio']:.2f} ok={b['T5_ok']}")
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
