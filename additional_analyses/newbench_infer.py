"""Inference for the new-benchmark check (PREREG_newbench_261203.md).

One model family per process (--job rf|cid|zdce|uret) so that the third-party
packages do not shadow each other. For every frame it stores the oracle global
gain, the rounded 8-bit PSNR and output/reference percentiles; float outputs are
kept for the test sets only.

Paths (README of this folder): benchmarks and weights under $LLDATA/lowlight_model, the
Retinexformer checkout at $RETINEXFORMER_REPO, Zero-DCE++ and URetinex-Net under third_party/
at the release root. Float outputs of the test sets go to $LLNEW (default
$LLDATA/lowlight_model/repro_out/newbench), per-frame statistics to stats/ next to this file.
Needs a CUDA device.
"""
import os, sys, glob, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))      # release root


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


LLDATA = _from_root(os.environ.get("LLDATA", "data"))
D = LLDATA + "/lowlight_model/data"
W = LLDATA + "/lowlight_model/weights"
OUT = os.environ.get("LLNEW", LLDATA + "/lowlight_model/repro_out/newbench")
STAT = os.path.join(HERE, "stats")
TP = os.path.join(ROOT, "third_party")
RF_ARCH = os.path.join(_from_root(os.environ.get("RETINEXFORMER_REPO", "third_party/Retinexformer")),
                       "basicsr", "models", "archs", "RetinexFormer_arch.py")
CID_REPO = LLDATA + "/lowlight_model/HVI-CIDNet"
QL = [50, 90, 99, 99.5, 99.9]


def rgb01(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


# ---------------- frame lists: (id, unit, low path, reference path) ----------------
def lol_list(low_dir, gt_dir):
    out = []
    for n in sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(".png")):
        cands = [os.path.join(low_dir, n), os.path.join(low_dir, "r" + n)]
        lo = [c for c in cands if os.path.exists(c)]
        if lo:
            out.append((n, n, lo[0], os.path.join(gt_dir, n)))
    return out


def sonytd_list(split, per_scene=0):
    out = []
    for sc in sorted(os.listdir(f"{D}/Sony_total_dark/{split}/short")):
        gts = sorted(glob.glob(f"{D}/Sony_total_dark/{split}/long/{sc}/*"))
        if not gts:
            continue
        lqs = sorted(glob.glob(f"{D}/Sony_total_dark/{split}/short/{sc}/*"))
        if per_scene:
            lqs = lqs[:per_scene]
        out += [(os.path.basename(p), sc, p, gts[0]) for p in lqs]
    return out


def frame_set(name):
    if name == "LOLv1_train":
        return lol_list(f"{D}/LOLv1/our485/low", f"{D}/LOLv1/our485/high")
    if name == "LOLv1_test":
        return lol_list(f"{D}/LOLv1/eval15/low", f"{D}/LOLv1/eval15/high")
    if name == "LOLv2real_train":
        return lol_list(f"{D}/LOLv2_real/Train/Input", f"{D}/LOLv2_real/Train/GT")
    if name == "LOLv2real_test":
        return lol_list(f"{D}/LOLv2_real/Test/Input", f"{D}/LOLv2_real/Test/GT")
    if name == "LOLv2syn_train":
        return lol_list(f"{D}/LOLv2_syn/Train/Input", f"{D}/LOLv2_syn/Train/GT")
    if name == "LOLv2syn_test":
        return lol_list(f"{D}/LOLv2_syn/Test/Input", f"{D}/LOLv2_syn/Test/GT")
    if name == "SonyTD_train4":
        return sonytd_list("train", per_scene=4)
    if name == "SonyTD_test":
        return sonytd_list("test")
    raise KeyError(name)


# ---------------- models: each returns f(low_path) -> HxWx3 float32 RGB in [0,1] ----------------
def build_rf(weight):
    # The architecture file is loaded directly from the Retinexformer checkout. Strict weight loading and
    # the PSNR check against numbers/measure_LOLv2.json (harness block of newbench_anchor.py) guard it.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "RetinexFormer_arch", RF_ARCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    RetinexFormer = mod.RetinexFormer
    net = RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    net.load_state_dict(torch.load(f"{W}/retinexformer/pretrain_model/{weight}", map_location="cpu")["params"])
    net = net.cuda().eval()

    def f(p):
        x = torch.from_numpy(rgb01(p).transpose(2, 0, 1).copy())[None].cuda()
        h, w = x.shape[2], x.shape[3]
        ph, pw = (-h) % 4, (-w) % 4
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), "reflect")
        return torch.clamp(net(x)[:, :, :h, :w], 0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    return f


def build_cid(weight_path, mode, alpha):
    sys.path.insert(0, CID_REPO)
    from net.CIDNet import CIDNet
    from torchvision import transforms
    net = CIDNet().cuda()
    net.load_state_dict(torch.load(weight_path, map_location="cpu"))
    net.eval()
    net.trans.gated = (mode == "lol")
    net.trans.gated2 = (mode == "v2")
    net.trans.alpha = float(alpha)
    tt = transforms.ToTensor()

    def f(p):
        x = tt(Image.open(p).convert("RGB"))[None].cuda()
        return torch.clamp(net(x), 0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    return f


def build_zdce():
    sys.path.insert(0, os.path.join(TP, "Zero-DCE++"))
    import model as zdce_model
    sf = 12
    net = zdce_model.enhance_net_nopool(sf).cuda()
    net.load_state_dict(torch.load(os.path.join(TP, "Zero-DCE++", "snapshots_Zero_DCE++", "Epoch99.pth"),
                                   map_location="cuda", weights_only=True))
    net.eval()

    def f(p):
        x = torch.from_numpy(rgb01(p).transpose(2, 0, 1).copy())[None].cuda()
        H, Wd = x.shape[2], x.shape[3]
        h, w = (H // sf) * sf, (Wd // sf) * sf
        _, x_r = net(x[:, :, :h, :w].contiguous())
        if (h, w) != (H, Wd):
            x_r = F.pad(x_r, (0, Wd - w, 0, H - h), mode="replicate")
        y = net.enhance(x, x_r)
        return torch.clamp(y, 0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    return f


def build_uret():
    """URetinex-Net with the bundled checkpoints and the test.py default ratio 5 (same graph as the
    harness that produced the Table 1 row; the LOLv1 test PSNR check guards it)."""
    repo = os.path.join(TP, "URetinex-Net")
    sys.path.insert(0, repo)
    from network.Math_Module import P as P_module, Q as Q_module
    from network.decom import Decom
    from network.restoration import HalfDnCNNSE
    from network.illumination_enhance import Illumination_Alone
    from network.illumination_adjustment import Adjust_naive
    ld = lambda n: torch.load(os.path.join(repo, "ckpt", n), map_location="cpu", weights_only=False)
    dec_low = Decom(); dec_low.load_state_dict(ld("init_low.pth")["state_dict"]["model_R"])
    ck = ld("unfolding.pth"); uo = ck["opts"]
    assert uo.R_model == "HalfDnCNNSE" and uo.L_model == "Illumination_Alone", uo
    mR, mL = HalfDnCNNSE(uo), Illumination_Alone(uo)
    mR.load_state_dict(ck["state_dict"]["model_R"]); mL.load_state_dict(ck["state_dict"]["model_L"])
    ca = ld("L_adjust.pth"); assert ca["opts"].A_model == "naive", ca["opts"]
    mA = Adjust_naive(ca["opts"]); mA.load_state_dict(ca["state_dict"]["model_A"])
    for n in (dec_low, mR, mL, mA):
        n.cuda().eval()
    Pm, Qm, ratio = P_module(), Q_module(), 5

    def f(p):
        I = torch.from_numpy(rgb01(p).transpose(2, 0, 1).copy())[None].cuda()
        for t in range(uo.round):
            if t == 0:
                Pt, Qt = dec_low(I)
            else:
                Pt = Pm(I=I, Q=Qt, R=Rr, gamma=uo.gamma + uo.Roffset * t)
                Qt = Qm(I=I, P=Pt, L=L, lamda=uo.lamda + uo.Loffset * t)
            Rr = mR(r=Pt, l=Qt)
            L = mL(l=Qt)
        y = mA(l=L, alpha=torch.ones_like(L) * ratio) * Rr
        return torch.clamp(y, 0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
    return f


A_ALL = f"{W}/author_all"
JOBS = {
    "rf": [("rf_LOLv1", lambda: build_rf("LOL_v1.pth"), ["LOLv1_train", "LOLv1_test"]),
           ("rf_LOLv2real", lambda: build_rf("LOL_v2_real.pth"), ["LOLv2real_train", "LOLv2real_test"]),
           ("rf_LOLv2syn", lambda: build_rf("LOL_v2_synthetic.pth"), ["LOLv2syn_train", "LOLv2syn_test"])],
    "cid": [("cid_LOLv1", lambda: build_cid(f"{W}/HVI-CIDNet-LOLv1-woperc/pytorch_model.bin", "lol", 1.0),
             ["LOLv1_train", "LOLv1_test"]),
            ("cid_LOLv2real", lambda: build_cid(f"{A_ALL}/LOLv2_real_best_PSNR.pth", "v2", 0.80),
             ["LOLv2real_train", "LOLv2real_test"]),
            ("cid_LOLv2syn", lambda: build_cid(f"{A_ALL}/LOLv2_syn_wo_perc.pth", "none", 1.0),
             ["LOLv2syn_train", "LOLv2syn_test"])],
    # Sony-Total-Dark dropped before any anchor result (PREREG amendment 1): the folder at hand was a conversion
    # of this release's Sony rendition into the layout of the other one, so the released SID.pth does not
    # reproduce there.
    "zdce": [("zdce", build_zdce, ["LOLv1_test", "LOLv2real_test", "LOLv2syn_test"])],
    "uret": [("uret_LOLv1", build_uret, ["LOLv1_train", "LOLv1_test"])],
}


def frame_stats(y, g):
    y64, g64 = y.astype(np.float64), g.astype(np.float64)
    a = float((y64 * g64).sum() / max(float((y64 * y64).sum()), 1e-12))
    yu = np.rint(np.clip(y64, 0, 1) * 255.0)
    gu = np.rint(g64 * 255.0)
    mse = float(np.mean((yu - gu) ** 2))
    psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
    return a, psnr, np.percentile(y, QL), np.percentile(g, QL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(STAT, exist_ok=True)
    for tag, build, sets in JOBS[a.job]:
        f = build()
        for sname in sets:
            frames = frame_set(sname)
            if a.limit:
                frames = frames[:a.limit]
            keep = sname.endswith("_test")
            odir = os.path.join(OUT, f"{tag}__{sname}")
            if keep:
                os.makedirs(odir, exist_ok=True)
            ids, units, A, P, QY, QG = [], [], [], [], [], []
            gcache = {}
            t0 = time.time()
            with torch.no_grad():
                for i, (fid, unit, lo, gp) in enumerate(frames):
                    y = f(lo)
                    if gp not in gcache:
                        gcache.clear()
                        gcache[gp] = rgb01(gp)
                    g = gcache[gp]
                    assert y.shape == g.shape, (tag, sname, fid, y.shape, g.shape)
                    aa, pp, qy, qg = frame_stats(y, g)
                    ids.append(fid); units.append(unit); A.append(aa); P.append(pp); QY.append(qy); QG.append(qg)
                    if keep:
                        np.save(os.path.join(odir, fid + ".npy"), y)
                    if i % 200 == 0:
                        print(f"  [{tag} {sname}] {i}/{len(frames)} psnr(avg)={np.mean(P):.3f}", flush=True)
            suffix = f"_limit{a.limit}" if a.limit else ""
            np.savez(os.path.join(STAT, f"{tag}__{sname}{suffix}.npz"), ids=np.array(ids), units=np.array(units),
                     A=np.array(A), PSNR=np.array(P), QY=np.array(QY), QG=np.array(QG), QL=np.array(QL),
                     outdir=np.array(os.path.basename(odir) if keep else ""))     # directory name under $LLNEW
            print(f"[{tag} {sname}] n={len(ids)} units={len(set(units))} psnr_round={np.mean(P):.4f} "
                  f"a*: mean {np.mean(A):.4f} sd {np.std(A):.4f}  {time.time() - t0:.0f}s", flush=True)
        del f
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
