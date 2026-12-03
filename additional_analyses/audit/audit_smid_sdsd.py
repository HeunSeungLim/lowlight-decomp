"""Independent recomputation for the SMID / SDSD run (PREREG2_smid_sdsd_261203.md).

Written separately from smid_sdsd_run.py and smid_sdsd_analyze.py; shares no function with them.
  A. precondition statistic s_B from the raw training references (own percentile code)
  B. a random sample of test frames re-inferred on CPU; multiplier, oracle gain and the three PSNRs
     recomputed with integer 8-bit arithmetic and compared with the stored per-frame values
  C. pooled gain, unit-level bootstrap interval (own resampling loop, other seed), reference-saturation
     split and train/test dispersion recomputed from the stored per-frame values

    python3 -I audit/audit_smid_sdsd.py full [n_sample]   stages A, B and C; needs the benchmarks, the checkpoints
                                                          and the Retinexformer checkout; writes audit_smid_sdsd.json
    python3 -I audit/audit_smid_sdsd.py compare           stage C only, from stats_smid_sdsd/ and
                                                          smid_sdsd_anchor.json; compares with the recorded
                                                          audit_smid_sdsd.json and writes nothing

Paths as in smid_sdsd_run.py: $LLDATA/lowlight_model/data, $LLDATA/lowlight_model/weights/retinexformer/
pretrain_model, $RETINEXFORMER_REPO. LL_THREADS sets the number of CPU threads (default 8).
"""
import glob, importlib.util, json, math, os, random, sys
import numpy as np

MODE = sys.argv[1] if len(sys.argv) > 1 else ""
if MODE not in ("full", "compare"):
    sys.exit(__doc__)
if MODE == "full":
    import cv2
    import torch

HERE = os.path.dirname(os.path.abspath(__file__))                      # .../additional_analyses/audit
AA = os.path.dirname(HERE)                                             # .../additional_analyses
RELEASE = os.environ.get("LLROOT", os.path.abspath(os.path.join(AA, "..")))


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(RELEASE, p)


LLDATA = _from_root(os.environ.get("LLDATA", "data"))
ROOT = LLDATA + "/lowlight_model/data"
STAT = os.path.join(AA, "stats_smid_sdsd")
MAIN = os.path.join(AA, "smid_sdsd_anchor.json")
OUT = os.path.join(HERE, "audit_smid_sdsd.json")
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ARCH = os.path.join(_from_root(os.environ.get("RETINEXFORMER_REPO", "third_party/Retinexformer")),
                    "basicsr", "models", "archs", "RetinexFormer_arch.py")
WDIR = LLDATA + "/lowlight_model/weights/retinexformer/pretrain_model"
SDSD_TEST = {"SDSD_indoor": {"pair11", "pair21", "pair1", "pair19", "pair4", "pair9"},
             "SDSD_outdoor": {"MVI_0898", "MVI_0928", "MVI_0906", "MVI_0975", "MVI_1001", "MVI_0997", "MVI_1003",
                              "MVI_1026", "MVI_1030", "MVI_1032"}}
PUB = {"SMID": 29.15, "SDSD_indoor": 29.77, "SDSD_outdoor": 29.84}


def load_rgb01(path):
    a = np.load(path, allow_pickle=False)
    a = cv2.resize(a, (960, 512))
    return a[..., [2, 1, 0]].astype(np.float32) / np.float32(255.0)      # BGR -> RGB


def pct(x, q):
    """q-th percentile by sorting, linear interpolation between order statistics."""
    v = np.sort(np.asarray(x, dtype=np.float64).ravel())
    pos = (len(v) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = min(lo + 1, len(v) - 1)
    return float(v[lo] + (v[hi] - v[lo]) * (pos - lo))


def split(bench):
    """-> train units, test units; a unit is (name, [inputs], [references aligned with inputs])."""
    tr, te = [], []
    if bench == "SMID":
        tl = {s.strip() for s in open(f"{ROOT}/SMID/test_list.txt").read().split("\n") if s.strip()}
        for name in sorted(os.listdir(f"{ROOT}/SMID/SMID_LQ_np")):
            lq = sorted(glob.glob(f"{ROOT}/SMID/SMID_LQ_np/{name}/*"))
            gt = [g for g in sorted(glob.glob(f"{ROOT}/SMID/SMID_Long_np/{name}/*")) if ".ARW" not in g and "half" not in g]
            (te if name in tl else tr).append((name, lq, [gt[0]] * len(lq)))
    else:
        sub = {"SDSD_indoor": "indoor_static_np", "SDSD_outdoor": "outdoor_static_np"}[bench]
        for name in sorted(os.listdir(f"{ROOT}/SDSD/{sub}/GT")):
            gt = sorted(glob.glob(f"{ROOT}/SDSD/{sub}/GT/{name}/*"))
            lq = sorted(glob.glob(f"{ROOT}/SDSD/{sub}/input/{name}/*"))
            assert len(gt) == len(lq)
            base = name[:-2] if name.endswith("_2") else name
            (te if base in SDSD_TEST[bench] else tr).append((name, lq, gt))
    return tr, te


def to8(x):
    return np.floor(np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0) * 255.0 + 0.5).astype(np.int64)


def psnr_int(a8, b8):
    d = (a8 - b8).astype(np.int64)
    mse = float((d * d).sum()) / d.size
    return 10.0 * math.log10(65025.0 / mse) if mse > 0 else float("inf")


def net_for(bench):
    spec = importlib.util.spec_from_file_location("rf_arch_audit", ARCH)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    net = mod.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    sd = torch.load(f"{WDIR}/{bench}.pth", map_location="cpu")["params"]
    net.load_state_dict(sd, strict=True)
    return net.eval()


def boot_units(units, vals, seed, nb=5000):
    rnd = random.Random(seed)
    names = sorted(set(units.tolist()))
    by = {n: vals[units == n] for n in names}
    out = []
    for _ in range(nb):
        pick = [names[rnd.randrange(len(names))] for _ in names]
        s = sum(float(by[n].sum()) for n in pick); c = sum(len(by[n]) for n in pick)
        out.append(s / c)
    out.sort()
    return out[int(0.025 * nb)], out[int(0.975 * nb) - 1]


def stages_ab(bench, f):
    """Stages A and B for one benchmark; returns the fields they add and the per-field largest differences."""
    tr, te = split(bench)
    r = dict(train_units=len(tr), test_units=len(te), test_frames=sum(len(u[1]) for u in te),
             train_frames=sum(len(u[1]) for u in tr))
    # A. precondition statistic from raw references (first reference of each training unit)
    sat = [pct(load_rgb01(u[2][0]), 99.9) >= 0.999 for u in tr]
    r["s_B"] = 100.0 * sum(sat) / len(sat); r["n_sat"] = int(sum(sat))
    # B. sample of test frames, re-inferred
    z = np.load(f("test"))
    key = {(str(u), str(fr)): i for i, (u, fr) in enumerate(zip(z["unit"], z["frame"]))}
    allf = [(u[0], lp, gp) for u in te for lp, gp in zip(u[1], u[2])]
    rnd = random.Random(20261205 + len(bench)); sample = rnd.sample(allf, min(NS, len(allf)))
    net = net_for(bench); dmax = dict(p=0.0, a=0.0, psnr8=0.0, anc8=0.0, ora8=0.0, psnr_float=0.0, qg999=0.0)
    with torch.inference_mode():
        for name, lp, gp in sample:
            x = torch.from_numpy(np.ascontiguousarray(load_rgb01(lp).transpose(2, 0, 1)))[None]
            y = net(x).clamp(0, 1)[0].permute(1, 2, 0).numpy().astype(np.float64)
            g = load_rgb01(gp).astype(np.float64)
            p = min(max(1.0 / max(pct(y, 99.9), 1e-6), 0.5), 2.0)
            a = float((y * g).sum() / (y * y).sum())
            g8 = to8(g)
            mine = dict(p=p, a=a, psnr8=psnr_int(to8(y), g8), anc8=psnr_int(to8(y * p), g8),
                        ora8=psnr_int(to8(y * a), g8), psnr_float=-10 * math.log10(float(((y - g) ** 2).mean())),
                        qg999=pct(g, 99.9))
            i = key[(name, os.path.basename(lp))]
            theirs = dict(p=float(z["p"][i]), a=float(z["a"][i]), psnr8=float(z["psnr8"][i]), anc8=float(z["anc8"][i]),
                          ora8=float(z["ora8"][i]), psnr_float=float(z["psnr_float"][i]), qg999=float(z["qg"][i][4]))
            for k in dmax:
                dmax[k] = max(dmax[k], abs(mine[k] - theirs[k]))
    r["sample_frames"] = len(sample); r["sample_max_abs_diff"] = dmax
    return r, dmax


def stage_c(bench, f, r, stored):
    """Stage C for one benchmark, added to r; returns the comparison with the main analysis."""
    z = np.load(f("test"))
    # C. aggregates from the stored per-frame values, own code
    units = z["unit"].astype(str); gain = z["anc8"] - z["psnr8"]
    r["frames"] = int(len(gain)); r["units"] = int(len(set(units.tolist())))
    r["psnr_float_mean"] = float(z["psnr_float"].mean()); r["published"] = PUB[bench]
    r["base"] = float(z["psnr8"].mean()); r["gain"] = float(gain.mean())
    r["ci"] = list(boot_units(units, gain, seed=777))
    r["n_changed"] = int((z["p"] > 1 + 1e-9).sum()); r["n_p_below_one"] = int((z["p"] < 1 - 1e-9).sum())
    um = {n: float(gain[units == n].mean()) for n in sorted(set(units.tolist()))}
    us = {n: bool(z["qg"][np.flatnonzero(units == n)[0]][4] >= 0.999) for n in um}
    s = [um[n] for n in um if us[n]]; u = [um[n] for n in um if not us[n]]
    r["units_ref_sat"] = len(s); r["units_ref_unsat"] = len(u)
    r["gain_ref_sat"] = float(np.mean(s)) if s else None; r["gain_ref_unsat"] = float(np.mean(u)) if u else None
    t4 = np.load(f("train4"))
    r["sd_train"] = float(np.std(t4["a"])); r["sd_test"] = float(np.std(z["a"]))
    # compare with the main analysis
    st = stored.get(bench, {})
    cmp = {}
    for k_mine, k_theirs in (("s_B", "s_B"), ("gain", "gain"), ("base", "base"), ("psnr_float_mean", "psnr_float"),
                             ("gain_ref_sat", "gain_ref_sat"), ("gain_ref_unsat", "gain_ref_unsat"),
                             ("sd_train", "sd_train"), ("sd_test", "sd_test")):
        if st.get(k_theirs) is not None and r.get(k_mine) is not None:
            cmp[k_mine] = abs(r[k_mine] - st[k_theirs])
    if st.get("ci"):
        cmp["ci_lo"] = abs(r["ci"][0] - st["ci"][0]); cmp["ci_hi"] = abs(r["ci"][1] - st["ci"][1])
    r["abs_diff_vs_main"] = cmp
    return cmp


C_FIELDS = ("frames", "units", "psnr_float_mean", "published", "base", "gain", "ci", "n_changed", "n_p_below_one",
            "units_ref_sat", "units_ref_unsat", "gain_ref_sat", "gain_ref_unsat", "sd_train", "sd_test",
            "abs_diff_vs_main")


def main():
    stored = {b["bench"]: b for b in json.load(open(MAIN))["benches"]}
    recorded = json.load(open(OUT)) if (MODE == "compare" and os.path.exists(OUT)) else {}
    if MODE == "full":
        torch.set_num_threads(int(os.environ.get("LL_THREADS", "8")))
    res, bad = {}, []
    for bench in ("SMID", "SDSD_indoor", "SDSD_outdoor"):
        f = lambda ph: f"{STAT}/{bench}__{ph}.npz"
        if not all(os.path.exists(f(p)) for p in ("test", "train4", "trainref")):
            res[bench] = "not available"; continue
        r, dmax = stages_ab(bench, f) if MODE == "full" else ({}, {})
        cmp = stage_c(bench, f, r, stored)
        res[bench] = r
        print(bench, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                                 if k not in ("sample_max_abs_diff", "abs_diff_vs_main")}))
        if MODE == "full":
            print("   sample max abs diff:", {k: float(f"{v:.3g}") for k, v in dmax.items()})
        print("   abs diff vs main   :", {k: float(f"{v:.3g}") for k, v in cmp.items()})
        if MODE == "compare":
            rec = recorded.get(bench)
            if not isinstance(rec, dict):
                bad.append(f"{bench}: no recorded audit entry"); continue
            diff = [k for k in C_FIELDS if k != "abs_diff_vs_main" and rec.get(k) != r.get(k)]
            diff += [f"abs_diff_vs_main.{k}" for k, v in cmp.items() if rec.get("abs_diff_vs_main", {}).get(k) != v]
            print("   stage C against the recorded audit:", "identical" if not diff else f"differs in {diff}")
            bad += [f"{bench}: {k}" for k in diff]
    if MODE == "full":
        json.dump(res, open(OUT, "w"), indent=1)
    else:
        print("compare:", "all stage C values equal the recorded audit" if not bad else f"MISMATCH {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
