"""Low- and high-frequency error energy before and after the 16-pixel block-gain fit, per method.

For every method-benchmark pair of Table 1, and every frame:
  1. oracle global gain a* = <y,g>/<y,y>; residual E0 = a* y - g              (0-255 scale, unclipped, RGB)
  2. per-block scalar least-squares gain on 16-pixel blocks (channels pooled); residual E1
  3. split each residual at radial frequency 0.10 cycles/pixel (ideal low-pass, the manuscript's definition:
     RGB, energy pooled over frames) into low- and high-frequency energy
  4. the same block fit against a structureless target of matched variance (t = a* y - white noise whose
     per-channel standard deviation equals that of E0): the fitting-capacity control of Sec. 2
Reported per method: LF share before the fit, LF energy removed by the fit, HF energy change, the share of the
removed energy that is LF, the same for the control, and the control-corrected Delta_16 of Table 1.

Independent implementation in NumPy: no analysis function of the project is imported. Data locations, loader
conventions and the way training-free / small baselines are produced follow code/compare_methods.py and
code/enhancers.py. CPU only (CUDA is hidden). Inputs are read-only; everything is written next to this file.

The in-house model of Table 1 ("AR (in-house)") is not distributed. With its files absent from $AR_INHOUSE_DIR
(ar_inhouse.py exposing build_model(), and ar_inhouse.pth; see code/enhancers.py) its two pairs are not
measured, and the rows recorded in the existing band_blockfit_per_method.json are carried over, marked
"recorded_only".
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import multiprocessing as mp
import sys
import time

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
OUT_DIR = HERE
PART_DIR = f"{OUT_DIR}/band_blockfit_parts"
OUT_JSON = f"{OUT_DIR}/band_blockfit_per_method.json"
OUT_NPZ = f"{OUT_DIR}/band_blockfit_per_method_frames.npz"
SID = LLDATA + "/lowlight_model/data/SID_raw/SID"
LOL = LLDATA + "/lowlight_model/data/LOLv1/eval15"
RF_REPO = _from_root(os.environ.get("RETINEXFORMER_REPO", "third_party/Retinexformer"))
RF_LOL_W = LLDATA + "/lowlight_model/weights/retinexformer/pretrain_model/LOL_v1.pth"
RF_CACHE = _from_root(os.environ.get("LLCACHE", "cache"))
SCI_DIR = LLDATA + "/enhance_data/lowlight_bench/SCI_official/CVPR"
AR_DIR = _from_root(os.environ.get("AR_INHOUSE_DIR", "weights"))
AR_FILES = ("ar_inhouse.py", "ar_inhouse.pth")
B = 16
SEED = 20261203
METHODS = {
    "Sony": ["input", "clahe", "zerodcepp", "sci", "ar", "lightendiff", "snrnet", "retinexformer"],
    "LOL": ["input", "clahe", "zerodcepp", "sci", "ar", "lightendiff", "uretinex", "snrnet", "llformer", "gsad",
            "retinexformer", "cidnet_woperc"],
}
NAME = {"input": "Input", "clahe": "CLAHE", "zerodcepp": "Zero-DCE++", "sci": "SCI", "ar": "AR (in-house)",
        "lightendiff": "LightenDiffusion", "uretinex": "URetinex-Net", "snrnet": "SNR-Net", "llformer": "LLFormer",
        "gsad": "GSAD", "retinexformer": "Retinexformer", "cidnet_woperc": "CIDNet"}
CACHED = ("zerodcepp", "uretinex", "snrnet", "llformer", "gsad", "lightendiff")


def ar_available():
    return all(os.path.exists(os.path.join(AR_DIR, f)) for f in AR_FILES)


# ------------------------------------------------------------------ data
def sony_frames():
    out = []
    for scene in sorted(d for d in os.listdir(f"{SID}/short_sid2") if d[0] == "1"):
        gname = sorted(os.listdir(f"{SID}/long_sid2/{scene}"))[0]
        for f in sorted(os.listdir(f"{SID}/short_sid2/{scene}")):
            out.append(dict(id=f, scene=scene, lq=f"{SID}/short_sid2/{scene}/{f}", gt=f"{SID}/long_sid2/{scene}/{gname}"))
    return out


def lol_frames():
    return [dict(id=f, scene=f, lq=f"{LOL}/low/{f}", gt=f"{LOL}/high/{f}")
            for f in sorted(x for x in os.listdir(f"{LOL}/high") if x.lower().endswith(".png"))]


def read_u8_rgb(path, _cache={}):
    """uint8 HxWx3 RGB. Sony npy are stored BGR (the authors' loader flips them); LOL png are read as RGB."""
    if path in _cache:
        return _cache[path]
    if path.endswith(".npy"):
        a = np.load(path)
        assert a.dtype == np.uint8 and a.shape == (512, 960, 3), (path, a.dtype, a.shape)
        a = np.ascontiguousarray(a[:, :, ::-1])
    else:
        from PIL import Image
        a = np.array(Image.open(path).convert("RGB"))
    _cache.clear()
    _cache[path] = a
    return a


# ------------------------------------------------------------------ method outputs (3xHxW float64 in [0,1])
class Outputs:
    def __init__(self, bench):
        self.bench = bench
        self.net = {}
        self.rf_cache = RF_CACHE

    def _torch(self):
        import functools
        import torch
        torch.set_num_threads(1)
        if not getattr(torch, "_cpu_load_patched", False):
            torch.load = functools.partial(torch.load, map_location="cpu")
            torch._cpu_load_patched = True
        return torch

    def _sci(self):
        if "sci" not in self.net:
            self._torch()
            sys.path.insert(0, SCI_DIR)
            from model import Finetunemodel
            self.net["sci"] = Finetunemodel(os.path.join(SCI_DIR, "weights/medium.pt")).eval()
        return self.net["sci"]

    def _ar(self):
        if "ar" not in self.net:
            torch = self._torch()
            sys.path.insert(0, AR_DIR)
            from ar_inhouse import build_model
            sd = torch.load(os.path.join(AR_DIR, AR_FILES[1]), weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            if isinstance(sd, dict) and "model" in sd and not any(k.startswith("e1") for k in sd):
                sd = sd["model"]
            m = build_model()
            m.load_state_dict(sd)
            self.net["ar"] = m.eval()
        return self.net["ar"]

    def _rf(self):
        if "rf" not in self.net:
            torch = self._torch()
            sys.path.insert(0, RF_REPO)
            from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
            net = RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
            net.load_state_dict(torch.load(RF_LOL_W)["params"])
            self.net["rf"] = net.eval()
        return self.net["rf"]

    def __call__(self, method, i, fr):
        bench = self.bench
        if method in CACHED:
            y = np.load(f"{NUM}/cache_{method}/{bench}/{fr['id']}.npy").astype(np.float64)
        elif method == "cidnet_woperc":
            y = np.load(f"{NUM}/LOLv1_woperc/{fr['id']}.npy").astype(np.float64)
        elif method == "retinexformer" and bench == "Sony":
            y = np.load(f"{self.rf_cache}/{i:04d}.npy").astype(np.float64)
        elif method == "input":
            y = read_u8_rgb(fr["lq"]).astype(np.float64).transpose(2, 0, 1) / 255.0
        elif method == "clahe":
            import cv2
            if "clahe" not in self.net:
                self.net["clahe"] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            bgr = np.ascontiguousarray(read_u8_rgb(fr["lq"])[:, :, ::-1])
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.net["clahe"].apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[:, :, ::-1]
            y = out.astype(np.float64).transpose(2, 0, 1) / 255.0
        else:
            torch = self._torch()
            x01 = read_u8_rgb(fr["lq"]).astype(np.float32) / 255.0
            x = torch.from_numpy(np.ascontiguousarray(x01.transpose(2, 0, 1)))[None].float()
            with torch.inference_mode():
                if method == "sci":
                    _, r = self._sci()(x)
                    y = torch.clamp(r, 0, 1)[0].double().numpy()
                elif method == "ar":
                    y = torch.clamp(self._ar()(x)[0], 0, 1)[0].double().numpy()
                elif method == "retinexformer":
                    import torch.nn.functional as F
                    h, w = x.shape[2], x.shape[3]
                    ph, pw = (-h) % 4, (-w) % 4
                    if ph or pw:
                        x = F.pad(x, (0, pw, 0, ph), "reflect")
                    y = torch.clamp(self._rf()(x)[:, :, :h, :w], 0, 1)[0].double().numpy()
                else:
                    raise ValueError(method)
        assert y.ndim == 3 and y.shape[0] == 3, (method, y.shape)
        return np.clip(y, 0.0, 1.0)


# ------------------------------------------------------------------ analysis primitives
def lp_mask_half(H, W):
    """Ideal low-pass r <= 0.10 cycles/pixel on the rfft2 half plane, decided in exact integer arithmetic,
    with the weights that restore the full-plane sum."""
    ky = np.rint(np.fft.fftfreq(H) * H).astype(np.int64)
    kx = np.arange(W // 2 + 1, dtype=np.int64)
    mask = 100 * ((ky[:, None] * W) ** 2 + (kx[None, :] * H) ** 2) <= (H * W) ** 2
    wgt = np.full(W // 2 + 1, 2.0)
    wgt[0] = 1.0
    if W % 2 == 0:
        wgt[-1] = 1.0
    return mask, np.broadcast_to(wgt[None, :], mask.shape)[mask]


def band_energy(E, mask, wsel):
    """E: 3xHxW residual. Returns (total, low) mean-square energy over all 3*H*W values."""
    n = E.shape[1] * E.shape[2]
    F = sfft.rfft2(E, axes=(1, 2), workers=1)
    pw = F.real ** 2 + F.imag ** 2
    low = float((pw[:, mask] * wsel[None, :]).sum() / (n * n * 3.0))
    return float((E * E).mean()), low


def block_gain(y, t):
    """Per-block scalar least-squares gain of y against t (channels pooled), blocks of side B, partial
    blocks at the right/bottom edges kept. Returns the block grid of gains."""
    H, W = y.shape[1:]
    r0, c0 = np.arange(0, H, B), np.arange(0, W, B)
    syt = np.add.reduceat(np.add.reduceat((y * t).sum(0), r0, axis=0), c0, axis=1)
    syy = np.add.reduceat(np.add.reduceat((y * y).sum(0), r0, axis=0), c0, axis=1)
    return syt / np.maximum(syy, 1e-30)


def expand_blocks(a, H, W):
    return np.repeat(np.repeat(a, B, axis=0), B, axis=1)[:H, :W]


def expand_smooth(a, H, W):
    """Seam-free variant: bilinear interpolation between block centres (edge-clamped)."""
    def centres(n):
        s = np.arange(0, n, B, dtype=np.float64)
        e = np.minimum(s + B, n)
        return (s + e) / 2.0
    cy, cx = centres(H), centres(W)
    px, py = np.arange(W) + 0.5, np.arange(H) + 0.5
    tmp = np.stack([np.interp(px, cx, row) for row in a], 0)                 # nby x W
    return np.stack([np.interp(py, cy, tmp[:, j]) for j in range(W)], 1)     # H x W


def self_test():
    rng = np.random.default_rng(1)
    for (H, W) in ((48, 80), (40, 60)):
        E = rng.standard_normal((3, H, W))
        mask, wsel = lp_mask_half(H, W)
        tot, low = band_energy(E, mask, wsel)
        fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
        full = np.sqrt(fy ** 2 + fx ** 2) <= 0.10 + 1e-12
        D = np.fft.ifft2(np.fft.fft2(E, axes=(1, 2)) * full[None], axes=(1, 2)).real
        assert abs(low - float((D ** 2).mean())) < 1e-10 * max(1.0, low), ("low-pass energy", H, W, low, float((D ** 2).mean()))
        assert abs(tot - float((E ** 2).mean())) < 1e-12
        y, t = rng.random((3, H, W)), rng.random((3, H, W))
        a = block_gain(y, t)
        for (by, bx) in ((0, 0), (a.shape[0] - 1, a.shape[1] - 1), (1, 2)):
            ys = y[:, by * B:(by + 1) * B, bx * B:(bx + 1) * B]
            ts = t[:, by * B:(by + 1) * B, bx * B:(bx + 1) * B]
            assert abs(a[by, bx] - (ys * ts).sum() / (ys * ys).sum()) < 1e-12, ("block gain", by, bx)
        f = expand_blocks(a, H, W)
        assert f.shape == (H, W) and f[0, 0] == a[0, 0] and f[H - 1, W - 1] == a[-1, -1]
        # a constant grid must stay constant under the smooth expansion, and a full fit beats the global fit
        assert np.allclose(expand_smooth(np.full_like(a, 0.7), H, W), 0.7)
        g1 = (y * t).sum() / (y * y).sum()
        assert ((f[None] * y - t) ** 2).sum() <= ((g1 * y - t) ** 2).sum() + 1e-12


def psnr8(y, gt_u8_chw):
    yu = np.rint(np.clip(y, 0.0, 1.0) * 255.0)
    return 10.0 * np.log10(255.0 ** 2 / np.mean((yu - gt_u8_chw) ** 2))


KEYS = ["psnr", "a", "T0", "L0", "T1", "L1", "T1s", "L1s", "T0c", "L0c", "T1c", "L1c"]


def run_task(task):
    bench, method, limit = task
    t0 = time.time()
    try:
        frames = sony_frames() if bench == "Sony" else lol_frames()
        if limit:
            frames = frames[:limit]
        outs = Outputs(bench)
        rng = np.random.default_rng(SEED)
        rows = []
        mask = wsel = None
        for i, fr in enumerate(frames):
            gu = read_u8_rgb(fr["gt"]).astype(np.float64).transpose(2, 0, 1)
            g = gu / 255.0
            y = outs(method, i, fr)
            assert y.shape == g.shape, (y.shape, g.shape)
            H, W = y.shape[1:]
            if mask is None or mask.shape != (H, W // 2 + 1):
                mask, wsel = lp_mask_half(H, W)
            syy = max(float((y * y).sum()), 1e-30)
            a = float((y * g).sum()) / syy
            p = a * y
            e = p - g
            T0, L0 = band_energy(e * 255.0, mask, wsel)
            ab = block_gain(y, g)
            T1, L1 = band_energy((expand_blocks(ab, H, W)[None] * y - g) * 255.0, mask, wsel)
            T1s, L1s = band_energy((expand_smooth(ab, H, W)[None] * y - g) * 255.0, mask, wsel)
            # structureless target of matched (per-channel) variance
            sd = e.std(axis=(1, 2), keepdims=True)
            wn = rng.standard_normal(y.shape)
            wn = wn / np.maximum(wn.std(axis=(1, 2), keepdims=True), 1e-30) * sd
            t = p - wn
            aw = float((y * t).sum()) / syy
            T0c, L0c = band_energy((aw * y - t) * 255.0, mask, wsel)
            abw = block_gain(y, t)
            T1c, L1c = band_energy((expand_blocks(abw, H, W)[None] * y - t) * 255.0, mask, wsel)
            rows.append([psnr8(y, gu), a, T0, L0, T1, L1, T1s, L1s, T0c, L0c, T1c, L1c])
            if (i + 1) % 100 == 0:
                print(f"  {bench}/{method} {i + 1}/{len(frames)} {time.time() - t0:.0f}s", flush=True)
        arr = np.array(rows, dtype=np.float64)
        os.makedirs(PART_DIR, exist_ok=True)
        np.savez(f"{PART_DIR}/{bench}_{method}.npz", rows=arr, ids=np.array([f["id"] for f in frames]),
                 scenes=np.array([f["scene"] for f in frames]), keys=np.array(KEYS))
        print(f"done {bench}/{method} n={len(frames)} psnr {arr[:, 0].mean():.4f} {time.time() - t0:.0f}s", flush=True)
        return (bench, method, None)
    except Exception as ex:                      # report, never hide
        import traceback
        traceback.print_exc()
        return (bench, method, f"{type(ex).__name__}: {ex}")


# ------------------------------------------------------------------ aggregation
def aggregate(arr):
    c = {k: arr[:, j] for j, k in enumerate(KEYS)}
    S = lambda k: float(c[k].sum())
    H0, H1, H1s = S("T0") - S("L0"), S("T1") - S("L1"), S("T1s") - S("L1s")
    H0c, H1c = S("T0c") - S("L0c"), S("T1c") - S("L1c")
    n = len(arr)
    pf = lambda num, den: float(np.mean(10.0 * np.log10(c[num] / c[den])))
    lf_rem_f = 100.0 * (c["L0"] - c["L1"]) / c["L0"]
    hf_chg_f = 100.0 * ((c["T1"] - c["L1"]) - (c["T0"] - c["L0"])) / (c["T0"] - c["L0"])
    o = dict(
        n=int(n), psnr=float(c["psnr"].mean()), psnr_sd=float(c["psnr"].std(ddof=1)) if n > 1 else 0.0,
        oracle_gain_mean=float(c["a"].mean()),
        lf_share_before_pct=100.0 * S("L0") / S("T0"),
        lf_share_after_pct=100.0 * S("L1") / S("T1"),
        lf_removed_pct=100.0 * (S("L0") - S("L1")) / S("L0"),
        hf_change_pct=100.0 * (H1 - H0) / H0,
        total_removed_pct=100.0 * (S("T0") - S("T1")) / S("T0"),
        lf_share_of_removed_pct=100.0 * (S("L0") - S("L1")) / (S("T0") - S("T1")),
        seamfree_lf_removed_pct=100.0 * (S("L0") - S("L1s")) / S("L0"),
        seamfree_hf_change_pct=100.0 * (H1s - H0) / H0,
        seamfree_total_removed_pct=100.0 * (S("T0") - S("T1s")) / S("T0"),
        control_lf_share_before_pct=100.0 * S("L0c") / S("T0c"),
        control_lf_removed_pct=100.0 * (S("L0c") - S("L1c")) / S("L0c"),
        control_hf_change_pct=100.0 * (H1c - H0c) / H0c,
        control_total_removed_pct=100.0 * (S("T0c") - S("T1c")) / S("T0c"),
        # absolute energies, mean per frame, squared 8-bit units (so that fit and control can be compared directly)
        abs_mse=dict(lf_before=S("L0") / n, hf_before=H0 / n, lf_after=S("L1") / n, hf_after=H1 / n,
                     control_lf_before=S("L0c") / n, control_hf_before=H0c / n,
                     control_lf_after=S("L1c") / n, control_hf_after=H1c / n),
        control_lf_removed_as_pct_of_real_lf=100.0 * (S("L0c") - S("L1c")) / S("L0"),
        control_hf_removed_as_pct_of_real_hf=100.0 * (H0c - H1c) / H0,
        frame_median_lf_removed_pct=float(np.median(lf_rem_f)), frame_median_hf_change_pct=float(np.median(hf_chg_f)),
        frame_p10_lf_removed_pct=float(np.percentile(lf_rem_f, 10)), frame_p90_hf_change_pct=float(np.percentile(hf_chg_f, 90)),
        frames_lf_drop_exceeds_hf_drop=int((lf_rem_f > -hf_chg_f).sum()),
        d16_raw=pf("T0", "T1"), white16=pf("T0c", "T1c"))
    o["d16"] = o["d16_raw"] - o["white16"]
    return o


def merge():
    rec = json.load(open(f"{NUM}/compare_methods.json"))
    ref = {(v["bench"], v["key"]): v for v in rec["agg"].values()}
    macro_lf = [l for l in open(f"{PAPER}/numbers.tex") if l.startswith("\\newcommand{\\nLFshare}")][0]
    macro_lf = float(macro_lf.split("}{")[1].rstrip("}\n"))
    out = dict(block=B, lf_cut=0.10, seed=SEED, definition="RGB residual after the oracle global gain, unclipped, 0-255 scale; "
               "energies pooled over frames; ideal low-pass at radial frequency <= 0.10 cycles/pixel",
               methods={}, acceptance=[], excluded=[], frames_file=os.path.basename(OUT_NPZ))
    frames = {}
    # rows of pairs that cannot be measured here (the in-house model) are carried over from the recorded files
    prev = json.load(open(OUT_JSON))["methods"] if os.path.exists(OUT_JSON) else {}
    prev_frames = dict(np.load(OUT_NPZ)) if os.path.exists(OUT_NPZ) else {}
    for bench, ms in METHODS.items():
        for m in ms:
            p = f"{PART_DIR}/{bench}_{m}.npz"
            if not os.path.exists(p):
                out["excluded"].append(f"{bench}/{m}")
                if f"{bench}/{m}" in prev:
                    out["methods"][f"{bench}/{m}"] = dict(prev[f"{bench}/{m}"], recorded_only=True)
                    for k in (f"{bench}__{m}", f"{bench}__ids"):
                        if k in prev_frames:
                            frames[k] = prev_frames[k]
                continue
            z = np.load(p)
            o = aggregate(z["rows"])
            o["method"] = NAME[m]
            r = ref.get((bench, m))
            if r is not None:
                acc = dict(pair=f"{bench}/{m}", psnr=o["psnr"], psnr_ref=r["psnr"], psnr_diff=o["psnr"] - r["psnr"],
                           lf=o["lf_share_before_pct"], lf_ref=r["lf"], lf_diff=o["lf_share_before_pct"] - r["lf"],
                           d16=o["d16"], d16_ref=r["d16"], d16_diff=o["d16"] - r["d16"],
                           white16=o["white16"], white16_ref=r["white16"])
                acc["ok_psnr"] = bool(abs(acc["psnr_diff"]) < 0.01)
                acc["ok_lf"] = bool(abs(acc["lf_diff"]) < 0.05)
                acc["ok_d16"] = bool(abs(acc["d16_diff"]) < 0.01)
                out["acceptance"].append(acc)
            out["methods"][f"{bench}/{m}"] = o
            frames[f"{bench}__{m}"] = z["rows"]
            frames[f"{bench}__ids"] = z["ids"]
    rs = out["methods"].get("Sony/retinexformer")
    if rs:
        out["macro_check"] = dict(nLFshare=macro_lf, here=rs["lf_share_before_pct"],
                                  ok=bool(f"{rs['lf_share_before_pct']:.1f}" == f"{macro_lf:.1f}"))
    out["all_ok"] = bool(all(a["ok_psnr"] and a["ok_lf"] and a["ok_d16"] for a in out["acceptance"]))
    np.savez_compressed(OUT_NPZ, keys=np.array(KEYS), **frames)
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    hdr = (f"{'pair':22s} {'n':>3s} {'PSNR':>6s} | {'LF%':>5s} {'LFrem%':>6s} {'HFchg%':>6s} {'LFofRem%':>8s} | "
           f"{'cLFrem%':>7s} {'cHFchg%':>7s} | {'sLFrem%':>7s} {'sHFchg%':>7s} | {'D16':>5s} {'ref':>5s}")
    print(hdr)
    for k, o in out["methods"].items():
        r = ref.get(tuple(k.split("/")))
        print(f"{k:22s} {o['n']:3d} {o['psnr']:6.2f} | {o['lf_share_before_pct']:5.1f} {o['lf_removed_pct']:6.1f} {o['hf_change_pct']:+6.1f} "
              f"{o['lf_share_of_removed_pct']:8.1f} | {o['control_lf_removed_pct']:7.2f} {o['control_hf_change_pct']:+7.2f} | "
              f"{o['seamfree_lf_removed_pct']:7.1f} {o['seamfree_hf_change_pct']:+7.1f} | {o['d16']:5.2f} {r['d16'] if r else float('nan'):5.2f}")
    print("acceptance:")
    for a in out["acceptance"]:
        print(f"  {a['pair']:22s} psnr {a['psnr_diff']:+.5f} {'ok' if a['ok_psnr'] else 'FAIL'} | lf {a['lf_diff']:+.4f} "
              f"{'ok' if a['ok_lf'] else 'FAIL'} | d16 {a['d16_diff']:+.5f} {'ok' if a['ok_d16'] else 'FAIL'} (white16 {a['white16']:.4f} vs {a['white16_ref']:.4f})")
    print("excluded:", out["excluded"], "| macro nLFshare:", out.get("macro_check"), "| all ok:", out["all_ok"])
    print("wrote", os.path.basename(OUT_JSON))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="bench/method ...")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    self_test()
    if not a.merge_only:
        tasks = [(b, m, a.limit) for b in ("Sony", "LOL") for m in METHODS[b]
                 if a.only is None or f"{b}/{m}" in a.only]
        if not ar_available():
            print("AR (in-house) is not distributed and its files are not under AR_INHOUSE_DIR: "
                  "its pairs are skipped and their recorded rows are carried over", flush=True)
            tasks = [t for t in tasks if t[1] != "ar"]
        with mp.get_context("spawn").Pool(min(a.procs, 4)) as pool:
            for bench, method, err in pool.imap_unordered(run_task, tasks, chunksize=1):
                if err:
                    print(f"FAILED {bench}/{method}: {err}", flush=True)
    if not a.limit:
        merge()


if __name__ == "__main__":
    main()
