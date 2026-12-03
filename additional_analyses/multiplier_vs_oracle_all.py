"""Prescribed multiplier p = clip(1/Q_99.9(y), 0.5, 2) against the oracle global gain
a* = <y,g>/<y,y>, for the ten method-benchmark pairs of the manuscript's anchor family
(Sony: retinexformer, snrnet, lightendiff, zerodcepp; LOL: zerodcepp, snrnet, llformer, gsad, lightendiff, uretinex).

Independent implementation: no analysis function of the project is imported. Only the data locations and the
loader conventions are shared (Sony npy are uint8 BGR 512x960, flipped to RGB; LOL eval15 png read as RGB;
cached outputs are float32 CHW RGB in [0,1]). The percentile pools all pixels of all three channels, as the
rule in the manuscript does. Scoring: 8-bit rounding, no rectification. CPU only, inputs are read-only.

Needs the Sony frames and LOL eval15 under $LLDATA/lowlight_model/data, the Retinexformer Sony cache ($LLCACHE)
and the per-method output caches numbers/cache_<method>/<bench>/ (written by code/newbase_*.py).
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))      # release root


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


LLDATA = _from_root(os.environ.get("LLDATA", "data"))
NUM = os.path.join(ROOT, "numbers")
SID = LLDATA + "/lowlight_model/data/SID_raw/SID"
LOL = LLDATA + "/lowlight_model/data/LOLv1/eval15"
OUT = os.path.join(HERE, "multiplier_vs_oracle_all.json")
Q = 99.9
ACT_EPS = 1e-4          # a frame is "acted on" when |p - 1| exceeds this
SAT_THR = 0.999         # a reference "reaches the ceiling" when its Q_99.9 >= 0.999 (same threshold as the precondition)
RF_CACHE = _from_root(os.environ.get("LLCACHE", "cache"))
PAIRS = [("Sony", m) for m in ("retinexformer", "snrnet", "lightendiff", "zerodcepp")] + \
        [("LOL", m) for m in ("zerodcepp", "snrnet", "llformer", "gsad", "lightendiff", "uretinex")]


def sony_frames():
    """(id, scene, exposure, gt_u8 RGB). Test scenes start with '1'; one long reference per scene (first file)."""
    out = []
    for scene in sorted(d for d in os.listdir(f"{SID}/short_sid2") if d[0] == "1"):
        gname = sorted(os.listdir(f"{SID}/long_sid2/{scene}"))[0]
        g = np.load(f"{SID}/long_sid2/{scene}/{gname}")
        assert g.shape == (512, 960, 3) and g.dtype == np.uint8, (scene, g.shape, g.dtype)
        g = np.ascontiguousarray(g[:, :, ::-1])
        for f in sorted(os.listdir(f"{SID}/short_sid2/{scene}")):
            out.append(dict(id=f, scene=scene, exp=f.rsplit("_", 1)[1][:-len(".npy")], gt=g))
    return out


def lol_frames():
    out = []
    for f in sorted(x for x in os.listdir(f"{LOL}/high") if x.lower().endswith(".png")):
        g = np.array(Image.open(f"{LOL}/high/{f}").convert("RGB"))
        out.append(dict(id=f, scene=f, exp="", gt=g))
    return out


def load_output(bench, method, i, fr):
    if bench == "Sony" and method == "retinexformer":
        a = np.load(f"{RF_CACHE}/{i:04d}.npy")
    else:
        a = np.load(f"{NUM}/cache_{method}/{bench}/{fr['id']}.npy")
    assert a.ndim == 3 and a.shape[0] == 3, a.shape
    y = a.transpose(1, 2, 0).astype(np.float64)
    assert y.shape == fr["gt"].shape, (y.shape, fr["gt"].shape)
    return y


def psnr8(y01, gt_u8):
    yu = np.rint(np.clip(y01, 0.0, 1.0) * 255.0)
    return 10.0 * np.log10(255.0 ** 2 / np.mean((yu - gt_u8.astype(np.float64)) ** 2))


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(n=int(len(x)), pearson=None, spearman=None)
    return dict(n=int(len(x)), pearson=float(np.corrcoef(x, y)[0, 1]), spearman=float(stats.spearmanr(x, y).correlation))


def mean_or_none(v):
    v = np.asarray(v, float)
    return float(v.mean()) if len(v) else None


def main():
    receipts = json.load(open(f"{NUM}/compare_methods.json"))["per_frame"]
    rule = json.load(open(f"{NUM}/method_260909/final_rule.json"))
    frames = {"Sony": sony_frames(), "LOL": lol_frames()}
    res = dict(q=Q, act_eps=ACT_EPS, sat_thr=SAT_THR, pairs={}, acceptance=[])
    per_frame = {}
    for bench, m in PAIRS:
        fr_list = frames[bench]
        rec = receipts[bench][m]
        assert [r["id"] for r in rec] == [f["id"] for f in fr_list], (bench, m, "frame order differs from receipt")
        P, A, GAIN, BASE, QG, QY = [], [], [], [], [], []
        max_da = 0.0
        for i, fr in enumerate(fr_list):
            y = load_output(bench, m, i, fr)
            g = fr["gt"].astype(np.float64) / 255.0
            qy = float(np.percentile(y, Q))
            p = float(np.clip(1.0 / max(qy, 1e-6), 0.5, 2.0))
            a = float((y * g).sum() / (y * y).sum())
            b = psnr8(y, fr["gt"])
            GAIN.append(psnr8(y * p, fr["gt"]) - b)
            BASE.append(b); P.append(p); A.append(a); QY.append(qy)
            QG.append(float(np.percentile(g, Q)))
            max_da = max(max_da, abs(a - rec[i]["gain_global_float"]))
        P, A, GAIN, BASE, QG = map(np.array, (P, A, GAIN, BASE, QG))
        lp, la = np.log(P), np.log(A)
        act = np.abs(P - 1.0) > ACT_EPS
        sat = QG >= SAT_THR
        scenes = np.array([f["scene"] for f in fr_list])
        us = sorted(set(scenes.tolist()))
        d = dict(
            n=int(len(P)), n_scenes=len(us), base_psnr=float(BASE.mean()), anchor_gain_db=float(GAIN.mean()),
            acting_frames=int(act.sum()), acting_scenes=int(sum(act[scenes == s].any() for s in us)),
            gain_on_acting_frames_db=mean_or_none(GAIN[act]),
            frames_improved=int((GAIN > 0).sum()), frames_harmed=int((GAIN < 0).sum()),
            corr_all=corr(lp, la), corr_acting=corr(lp[act], la[act]),
            base_rate_oracle_brighten=float((A > 1).mean()),
            direction_agree_acting=(float((A[act] > 1).mean()) if act.any() else None),
            table=dict(act_oracle_brighten=int((act & (A > 1)).sum()), act_oracle_darken=int((act & (A <= 1)).sum()),
                       noact_oracle_brighten=int((~act & (A > 1)).sum()), noact_oracle_darken=int((~act & (A <= 1)).sum())),
            p_median_acting=(float(np.median(P[act])) if act.any() else None),
            a_median_acting=(float(np.median(A[act])) if act.any() else None),
            a_median_nonacting=(float(np.median(A[~act])) if (~act).any() else None),
            a_median_all=float(np.median(A)),
            log_p_over_a_mean_acting=mean_or_none((lp - la)[act]),
            slope_log_a_on_log_p_acting=(float(np.polyfit(lp[act], la[act], 1)[0]) if act.sum() >= 3 and np.ptp(lp[act]) > 0 else None),
            ref_saturated=dict(n=int(sat.sum()), gain_db=mean_or_none(GAIN[sat]), acting=int((act & sat).sum()),
                               improved=int((GAIN[sat] > 0).sum()), harmed=int((GAIN[sat] < 0).sum())),
            ref_unsaturated=dict(n=int((~sat).sum()), gain_db=mean_or_none(GAIN[~sat]), acting=int((act & ~sat).sum()),
                                 improved=int((GAIN[~sat] > 0).sum()), harmed=int((GAIN[~sat] < 0).sum())),
            ref_q_min=float(QG.min()), ref_q_median=float(np.median(QG)),
            oracle_gain_max_abs_diff_vs_receipt=float(max_da))
        if bench == "Sony":
            sp = np.array([lp[scenes == s].mean() for s in us]); sa = np.array([la[scenes == s].mean() for s in us])
            sact = np.array([act[scenes == s].any() for s in us]); sg = np.array([GAIN[scenes == s].mean() for s in us])
            d["scene_level"] = dict(corr_all=corr(sp, sa), corr_acting=corr(sp[sact], sa[sact]),
                                    direction_agree_acting=(float((sa[sact] > 0).mean()) if sact.any() else None),
                                    acting_scenes_positive_gain=int((sg[sact] > 0).sum()), scenes_positive_gain=int((sg > 0).sum()))
        res["pairs"][f"{bench}/{m}"] = d
        per_frame[f"{bench}__{m}__p"] = P; per_frame[f"{bench}__{m}__a"] = A; per_frame[f"{bench}__{m}__gain"] = GAIN
        per_frame[f"{bench}__{m}__base"] = BASE; per_frame[f"{bench}__ref_q"] = QG
        per_frame[f"{bench}__ids"] = np.array([f["id"] for f in fr_list])
        ref = rule["sony" if bench == "Sony" else "lol"][m]
        res["acceptance"].append(dict(pair=f"{bench}/{m}", gain_here=d["anchor_gain_db"], gain_receipt=ref["gain"],
                                      diff=d["anchor_gain_db"] - ref["gain"], base_here=d["base_psnr"], base_receipt=ref["base"],
                                      base_diff=d["base_psnr"] - ref["base"],
                                      ok=bool(abs(d["anchor_gain_db"] - ref["gain"]) < 1e-3 and abs(d["base_psnr"] - ref["base"]) < 1e-3)))
        c1, c2 = d["corr_all"], d["corr_acting"]
        f = lambda v: "  n/a " if v is None else f"{v:+.3f}"
        print(f"{bench:4s} {m:14s} n={d['n']:3d} gain {d['anchor_gain_db']:+.4f} (receipt {ref['gain']:+.4f}) act {d['acting_frames']:3d} "
              f"| all P {f(c1['pearson'])} S {f(c1['spearman'])} | act P {f(c2['pearson'])} S {f(c2['spearman'])} "
              f"| dir {f(d['direction_agree_acting'])} base-rate {d['base_rate_oracle_brighten']:.3f} "
              f"| ref sat n={d['ref_saturated']['n']} {f(d['ref_saturated']['gain_db'])} / unsat n={d['ref_unsaturated']['n']} {f(d['ref_unsaturated']['gain_db'])}",
              flush=True)
    # LOL frames split by whether the TEST reference reaches the ceiling at q (analysis only; the rule never sees it)
    lol_models = [m for b, m in PAIRS if b == "LOL"]
    sat = per_frame["LOL__ref_q"] >= SAT_THR
    G = np.stack([per_frame[f"LOL__{m}__gain"] for m in lol_models], 0)            # models x frames
    A_ = np.stack([per_frame[f"LOL__{m}__a"] for m in lol_models], 0)
    diff = {m: float(G[k][sat].mean() - G[k][~sat].mean()) for k, m in enumerate(lol_models)}
    keep = [k for k, m in enumerate(lol_models) if m != "zerodcepp"]
    res["lol_by_reference_saturation"] = dict(
        models=lol_models, saturated_ids=per_frame["LOL__ids"][sat].tolist(), unsaturated_ids=per_frame["LOL__ids"][~sat].tolist(),
        ref_q=[float(v) for v in per_frame["LOL__ref_q"]],
        mean_gain_saturated_all6=float(G[:, sat].mean()), mean_gain_unsaturated_all6=float(G[:, ~sat].mean()),
        mean_gain_saturated_excl_zerodcepp=float(G[keep][:, sat].mean()), mean_gain_unsaturated_excl_zerodcepp=float(G[keep][:, ~sat].mean()),
        model_frame_cells_improved_saturated=[int((G[:, sat] > 0).sum()), int(G[:, sat].size)],
        model_frame_cells_improved_unsaturated=[int((G[:, ~sat] > 0).sum()), int(G[:, ~sat].size)],
        oracle_gain_median_saturated=float(np.median(A_[:, sat])), oracle_gain_median_unsaturated=float(np.median(A_[:, ~sat])),
        sat_minus_unsat_gain_by_model=diff, models_with_sat_better=int(sum(v > 0 for v in diff.values())),
        note="post hoc split on 15 test frames (5 saturated, 10 not); the reference is used only to form the two groups")
    print("LOL by reference saturation:", json.dumps({k: v for k, v in res["lol_by_reference_saturation"].items()
                                                       if k not in ("ref_q", "saturated_ids", "unsaturated_ids", "note")}))
    np.savez_compressed(OUT.replace(".json", "_frames.npz"), **per_frame)
    res["frames_file"] = os.path.basename(OUT.replace(".json", "_frames.npz"))
    res["all_ok"] = bool(all(a["ok"] for a in res["acceptance"]))
    json.dump(res, open(OUT, "w"), indent=1)
    print("acceptance all ok:", res["all_ok"], " max |gain diff|:", max(abs(a["diff"]) for a in res["acceptance"]))
    print("wrote", os.path.basename(OUT))


if __name__ == "__main__":
    main()
