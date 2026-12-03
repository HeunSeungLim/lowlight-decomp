"""Table 2 of the manuscript (pooled band-wise reference correlation, Eq. (1)) extended
from Retinexformer to the three other Sony models (SNR-Net, LightenDiffusion, Zero-DCE++).

Definition (confirmed against the manuscript and the original diagnostic, then re-implemented here in NumPy):
  * frames: the 598 Sony test frames, split by exposure (0.033 s / 0.04 s / 0.1 s), every frame used once;
  * each output (or raw input) frame is multiplied by its own oracle scalar gain a = <y,g>/<y,y> (RGB, [0,1]);
  * luminance L = 0.299 R + 0.587 G + 0.114 B on the 0-255 scale; 2-D DFT;
  * radial frequency r = sqrt(fy^2 + fx^2) in cycles/pixel; eleven bands with edges 0, 0.05, ..., 0.50 and the
    corner (0.50, 0.7071]; band b holds edge_b < r <= edge_{b+1}, the lowest band also holds DC;
  * P_ij, G_ij: band powers of frame i and of its reference, C_ij: real cross term;
  * rho_j = sum_i C_ij / sqrt(sum_i P_ij * sum_i G_ij), pooled over the frames of one exposure (Eq. (1)).
No noise correction is applied anywhere in this file.

No analysis function of the project is imported. CPU only; inputs are read-only; output goes next to this file.
Needs the Sony frames under $LLDATA/lowlight_model/data, the Retinexformer Sony cache ($LLCACHE) and the
output caches numbers/cache_<method>/Sony/ (written by code/newbase_*.py).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import math
import multiprocessing as mp
import re

import numpy as np
import scipy.fft as sfft

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))      # release root


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


LLDATA = _from_root(os.environ.get("LLDATA", "data"))
NUM = os.path.join(ROOT, "numbers")
PAPER = os.path.join(ROOT, "paper_tables")
SID = LLDATA + "/lowlight_model/data/SID_raw/SID"
OUT = os.path.join(HERE, "band_corr_sony_models.json")
LUMA = np.array([0.299, 0.587, 0.114])
EDGES = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, math.sqrt(0.5) + 1e-9]
NB = len(EDGES) - 1
MODELS = ["retinexformer", "snrnet", "lightendiff", "zerodcepp"]
NAME = {"retinexformer": "Retinexformer", "snrnet": "SNR-Net", "lightendiff": "LightenDiffusion",
        "zerodcepp": "Zero-DCE++", "input": "raw input"}
EXPS = ["0.033s", "0.04s", "0.1s"]
H, W = 512, 960
N = H * W
RF_CACHE = _from_root(os.environ.get("LLCACHE", "cache"))
TH_FLOOR, TH_GAP = 0.20, 0.05          # the manuscript's fixed diagnostic thresholds (raw, uncorrected use here)


def frame_list():
    out = []
    for scene in sorted(d for d in os.listdir(f"{SID}/short_sid2") if d[0] == "1"):
        gname = sorted(os.listdir(f"{SID}/long_sid2/{scene}"))[0]
        for f in sorted(os.listdir(f"{SID}/short_sid2/{scene}")):
            exp = re.search(r"_([0-9.]+)s\.npy$", f).group(1) + "s"
            out.append(dict(i=len(out), id=f, scene=scene, exp=exp, gt=f"{SID}/long_sid2/{scene}/{gname}"))
    return out


def band_index_half():
    """Band index on the rfft2 half plane and the weights that restore full-plane sums."""
    fy = np.fft.fftfreq(H)
    fx = np.fft.rfftfreq(W)
    r = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    idx = np.searchsorted(np.array(EDGES[1:-1]), r, side="left")       # edge_b < r <= edge_{b+1}
    wgt = np.full(W // 2 + 1, 2.0)
    wgt[0] = 1.0
    wgt[-1] = 1.0                                                       # W is even: the Nyquist column is its own mirror
    return idx.ravel(), np.broadcast_to(wgt[None, :], idx.shape).ravel().copy()


def load_rgb_u8(path):
    a = np.load(path)
    assert a.dtype == np.uint8 and a.shape == (H, W, 3), (path, a.dtype, a.shape)
    return a[:, :, ::-1].astype(np.float64)                             # stored BGR -> RGB


def luma_fft(img01_hwc, gain):
    return sfft.rfft2((img01_hwc @ LUMA) * (255.0 * gain), workers=1)


def do_scene(frames):
    idx, wgt = band_index_half()
    bsum = lambda v: np.bincount(idx, weights=(v.ravel() * wgt), minlength=NB) / (N * N)
    g = load_rgb_u8(frames[0]["gt"]) / 255.0
    Fg = luma_fft(g, 1.0)
    gg = bsum(Fg.real ** 2 + Fg.imag ** 2)
    acc = {}
    for fr in frames:
        srcs = {"input": load_rgb_u8(f"{SID}/short_sid2/{fr['scene']}/{fr['id']}") / 255.0}
        for m in MODELS:
            p = f"{RF_CACHE}/{fr['i']:04d}.npy" if m == "retinexformer" else f"{NUM}/cache_{m}/Sony/{fr['id']}.npy"
            y = np.load(p)
            assert y.shape == (3, H, W), (p, y.shape)
            srcs[m] = np.clip(y.transpose(1, 2, 0).astype(np.float64), 0.0, 1.0)
        for key, y in srcs.items():
            a = float((y * g).sum() / max(float((y * y).sum()), 1e-30))
            Fp = luma_fft(y, a)
            d = acc.setdefault((key, fr["exp"]), dict(pp=np.zeros(NB), gg=np.zeros(NB), cx=np.zeros(NB), n=0, gain=0.0))
            d["pp"] += bsum(Fp.real ** 2 + Fp.imag ** 2)
            d["cx"] += bsum(Fp.real * Fg.real + Fp.imag * Fg.imag)
            d["gg"] += gg
            d["n"] += 1
            d["gain"] += a
    return acc


def self_test():
    """Half-plane band sums must equal brute-force full-plane sums, and band powers must add up to mean(x^2)."""
    rng = np.random.default_rng(3)
    a, b = rng.random((H, W)), rng.random((H, W))
    idx, wgt = band_index_half()
    Fa, Fb = sfft.rfft2(a), sfft.rfft2(b)
    half_p = np.bincount(idx, weights=((Fa.real ** 2 + Fa.imag ** 2).ravel() * wgt), minlength=NB) / (N * N)
    half_c = np.bincount(idx, weights=((Fa.real * Fb.real + Fa.imag * Fb.imag).ravel() * wgt), minlength=NB) / (N * N)
    fy, fx = np.fft.fftfreq(H), np.fft.fftfreq(W)
    full = np.searchsorted(np.array(EDGES[1:-1]), np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2), side="left").ravel()
    FA, FB = np.fft.fft2(a), np.fft.fft2(b)
    full_p = np.bincount(full, weights=(FA.real ** 2 + FA.imag ** 2).ravel(), minlength=NB) / (N * N)
    full_c = np.bincount(full, weights=(FA.real * FB.real + FA.imag * FB.imag).ravel(), minlength=NB) / (N * N)
    assert np.allclose(half_p, full_p, rtol=1e-10, atol=0) and np.allclose(half_c, full_c, rtol=1e-9, atol=1e-12)
    assert abs(half_p.sum() - float((a * a).mean())) < 1e-10 and abs(half_c.sum() - float((a * b).mean())) < 1e-10
    assert full.max() == NB - 1 and full.min() == 0


def printed_table():
    rows = []
    for line in open(f"{PAPER}/tab_rho_rows.tex"):
        line = line.strip()
        if not line:
            continue
        cells = [c.strip() for c in line.rstrip("\\").strip().split("&")]
        rows.append(dict(band=cells[0], vals=[c.replace("\\dag", "").strip() for c in cells[1:]],
                         dag=["\\dag" in c for c in cells[1:]]))
    return rows


def main():
    self_test()
    frames = frame_list()
    rec = json.load(open(f"{NUM}/compare_methods.json"))["per_frame"]["Sony"]["retinexformer"]
    assert [r["id"] for r in rec] == [f["id"] for f in frames], "frame order differs from the receipt (cache index)"
    by_scene = {}
    for f in frames:
        by_scene.setdefault(f["scene"], []).append(f)
    with mp.get_context("spawn").Pool(4) as pool:
        parts = pool.map(do_scene, [by_scene[s] for s in sorted(by_scene)], chunksize=1)
    acc = {}
    for part in parts:                                   # fixed (scene-sorted) order of summation
        for k, d in part.items():
            t = acc.setdefault(k, dict(pp=np.zeros(NB), gg=np.zeros(NB), cx=np.zeros(NB), n=0, gain=0.0))
            for q in ("pp", "gg", "cx"):
                t[q] += d[q]
            t["n"] += d["n"]
            t["gain"] += d["gain"]
    rho = lambda d: d["cx"] / np.sqrt(np.maximum(d["pp"] * d["gg"], 1e-30))
    keys = ["input"] + MODELS
    res = dict(definition="pooled band-wise reference correlation of Eq. (1); luminance, per-frame oracle scalar gain, "
                          "eleven radial bands, pooled over the frames of one exposure; no noise correction",
               edges=EDGES[:-1] + [math.sqrt(0.5)], exposures=EXPS, n_frames={e: acc[("input", e)]["n"] for e in EXPS},
               bands=[f"{EDGES[b]:.2f}--{(EDGES[b + 1] if b < NB - 1 else math.sqrt(0.5)):.2f}" for b in range(NB)],
               rho={}, rho_all_exposures={}, mean_gain={})
    for k in keys:
        res["rho"][k] = {e: [float(v) for v in rho(acc[(k, e)])] for e in EXPS}
        tot = dict(pp=sum(acc[(k, e)]["pp"] for e in EXPS), gg=sum(acc[(k, e)]["gg"] for e in EXPS),
                   cx=sum(acc[(k, e)]["cx"] for e in EXPS))
        res["rho_all_exposures"][k] = [float(v) for v in rho(tot)]
        res["mean_gain"][k] = {e: acc[(k, e)]["gain"] / acc[(k, e)]["n"] for e in EXPS}

    # ---- acceptance: Table 2 (Retinexformer model and input columns), to the printed digits
    tab = printed_table()
    assert len(tab) == NB and all(len(r["vals"]) == 6 for r in tab)
    mism, maxd = [], 0.0
    for b, row in enumerate(tab):
        for j, e in enumerate(EXPS):
            for col, key in ((2 * j, "retinexformer"), (2 * j + 1, "input")):
                here = res["rho"][key][e][b]
                maxd = max(maxd, abs(here - float(row["vals"][col])))
                if f"{here:.3f}" != row["vals"][col]:
                    mism.append(dict(band=res["bands"][b], exp=e, column=key, printed=row["vals"][col], here=here))
    res["acceptance"] = dict(cells=6 * NB, mismatches=mism, max_abs_diff_vs_printed=maxd, ok=bool(not mism))
    res["printed_unstable_input_cells"] = {e: [res["bands"][b] for b, row in enumerate(tab) if row["dag"][2 * j + 1]]
                                           for j, e in enumerate(EXPS)}

    # ---- summary per model (raw, no noise correction)
    res["summary"] = {}
    for m in MODELS:
        s = dict(by_exposure={}, cells_input_below_model=0, cells=NB * len(EXPS), cells_raw_input_advantage=0,
                 cells_where_input_higher=[])
        for e in EXPS:
            ri, ro = np.array(res["rho"]["input"][e]), np.array(res["rho"][m][e])
            below = ri < ro
            s["by_exposure"][e] = dict(bands_input_below_model=int(below.sum()), bands=NB,
                                       corner_band_rho_model=float(ro[-1]), corner_band_rho_input=float(ri[-1]),
                                       lowest_band_rho_model=float(ro[0]), min_gap_model_minus_input=float((ro - ri).min()),
                                       band_of_min_gap=res["bands"][int(np.argmin(ro - ri))],
                                       raw_input_advantage_bands=int(((ri - ro) > TH_GAP).sum()))
            s["cells_input_below_model"] += int(below.sum())
            s["cells_raw_input_advantage"] += int(((ri - ro) > TH_GAP).sum())
            s["cells_where_input_higher"] += [dict(exp=e, band=res["bands"][b], rho_input=float(ri[b]), rho_model=float(ro[b]))
                                              for b in np.where(~below)[0]]
        ri, ro = np.array(res["rho_all_exposures"]["input"]), np.array(res["rho_all_exposures"][m])
        s["all_exposures_pooled"] = dict(bands_input_below_model=int((ri < ro).sum()), bands=NB,
                                         corner_band_rho_model=float(ro[-1]), corner_band_rho_input=float(ri[-1]))
        res["summary"][m] = s
    res["input_below_floor_cells"] = {e: int((np.array(res["rho"]["input"][e]) < TH_FLOOR).sum()) for e in EXPS}
    json.dump(res, open(OUT, "w"), indent=1)

    for e in EXPS:
        print(f"\n{e}  (n={res['n_frames'][e]})")
        print(f"{'band':>11s} " + " ".join(f"{NAME[k][:12]:>12s}" for k in keys))
        for b in range(NB):
            print(f"{res['bands'][b]:>11s} " + " ".join(f"{res['rho'][k][e][b]:12.3f}" for k in keys))
    print("\nacceptance (Table 2, 66 cells): ok =", res["acceptance"]["ok"], "| max |diff| vs printed =",
          f"{maxd:.5f}", "| mismatches:", mism)
    for m in MODELS:
        s = res["summary"][m]
        print(f"{NAME[m]:16s} input<model in {s['cells_input_below_model']}/{s['cells']} cells | "
              + " | ".join(f"{e}: {v['bands_input_below_model']}/{NB}, corner {v['corner_band_rho_model']:.3f} (input {v['corner_band_rho_input']:.3f})"
                           for e, v in s["by_exposure"].items())
              + f" | raw input-advantage cells {s['cells_raw_input_advantage']}")
    print("wrote", os.path.basename(OUT))


if __name__ == "__main__":
    main()
