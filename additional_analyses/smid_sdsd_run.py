"""SMID / SDSD-indoor / SDSD-outdoor with the released Retinexformer checkpoints.

Split and reading follow the official loaders (Dataset_SMIDImage, Dataset_SDSDImage, read_img_seq2):
np.load -> cv2.resize to 960x512 -> /255 -> BGR to RGB. Per-frame statistics for
PREREG2_smid_sdsd_261203.md are written to npz; no image is stored.
The downloaded arrays are read with allow_pickle=False.

Paths (README of this folder): the benchmarks under $LLDATA/lowlight_model/data, laid out as in the
Retinexformer release (SMID/SMID_LQ_np, SMID/SMID_Long_np, SMID/test_list.txt, SDSD/indoor_static_np,
SDSD/outdoor_static_np), the checkpoints under $LLDATA/lowlight_model/weights/retinexformer/pretrain_model,
the Retinexformer checkout at $RETINEXFORMER_REPO. Statistics go to stats_smid_sdsd/ next to this file.
LL_THREADS sets the number of CPU threads (default 4).

usage: python3 -I smid_sdsd_run.py --bench SMID --phase test [--device cpu]
       phases: trainref (references only, no network), train4 (first four frames of each training unit), test
"""
import os, glob, time, argparse, importlib.util
import numpy as np
import cv2
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("LLROOT", os.path.abspath(os.path.join(HERE, "..")))      # release root


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


LLDATA = _from_root(os.environ.get("LLDATA", "data"))
RF_ARCH = os.path.join(_from_root(os.environ.get("RETINEXFORMER_REPO", "third_party/Retinexformer")),
                       "basicsr", "models", "archs", "RetinexFormer_arch.py")

QL = [50, 90, 99, 99.5, 99.9]
Q_ANCHOR = 99.9
SIZE = (960, 512)
TEST_DIRS = {"SDSD_indoor": "pair11,pair21,pair1,pair19,pair4,pair9".split(","),
             "SDSD_outdoor": ("MVI_0898,MVI_0928,MVI_0906,MVI_0975,MVI_1001,MVI_0997,MVI_1003,"
                              "MVI_1026,MVI_1030,MVI_1032").split(",")}
WEIGHT = {"SMID": "SMID.pth", "SDSD_indoor": "SDSD_indoor.pth", "SDSD_outdoor": "SDSD_outdoor.pth"}


def read(path):
    img = np.load(path, allow_pickle=False)
    img = cv2.resize(img, SIZE)
    img = img.astype(np.float32) / 255.0
    if img.ndim == 2:
        img = img[:, :, None]
    if img.shape[2] > 3:
        img = img[:, :, :3]
    return np.ascontiguousarray(img[:, :, ::-1])


def units(root, bench):
    """-> (train, test), each a list of (unit name, [input paths], [reference paths])."""
    train, test = [], []
    if bench == "SMID":
        lq_root, gt_root = f"{root}/SMID/SMID_LQ_np", f"{root}/SMID/SMID_Long_np"
        tl = set(l.strip() for l in open(f"{root}/SMID/test_list.txt") if l.strip())
        for d in sorted(glob.glob(f"{lq_root}/*")):
            name = os.path.basename(d)
            if not os.path.isdir(d):
                continue
            gts = [g for g in sorted(glob.glob(f"{gt_root}/{name}/*")) if ".ARW" not in g and "half" not in g]
            assert gts, f"no reference for {name}"
            lqs = sorted(glob.glob(f"{d}/*"))
            (test if name in tl else train).append((name, lqs, [gts[0]] * len(lqs)))
    else:
        sub = "indoor_static_np" if bench == "SDSD_indoor" else "outdoor_static_np"
        lq_root, gt_root = f"{root}/SDSD/{sub}/input", f"{root}/SDSD/{sub}/GT"
        for d in sorted(glob.glob(f"{gt_root}/*")):
            name = os.path.basename(d)
            if not os.path.isdir(d):
                continue
            gts, lqs = sorted(glob.glob(f"{d}/*")), sorted(glob.glob(f"{lq_root}/{name}/*"))
            assert len(gts) == len(lqs) and gts, (name, len(gts), len(lqs))
            is_test = (name in TEST_DIRS[bench]) or (name.split("_2")[0] in TEST_DIRS[bench])
            (test if is_test else train).append((name, lqs, gts))
    return train, test


def build(arch, weight, dev):
    spec = importlib.util.spec_from_file_location("RetinexFormer_arch", arch)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    net.load_state_dict(torch.load(weight, map_location="cpu")["params"])
    return net.to(dev).eval()


def u8(x):
    return np.rint(np.clip(np.asarray(x, dtype=np.float64), 0, 1) * 255.0)


def psnr8(a, b):
    return 10 * np.log10(255.0 ** 2 / max(float(np.mean((a - b) ** 2)), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=sorted(WEIGHT))
    ap.add_argument("--phase", required=True, choices=["test", "train4", "trainref"])
    ap.add_argument("--data-root", default=LLDATA + "/lowlight_model/data")
    ap.add_argument("--weights", default=LLDATA + "/lowlight_model/weights/retinexformer/pretrain_model")
    ap.add_argument("--arch", default=RF_ARCH)
    ap.add_argument("--out", default=os.path.join(HERE, "stats_smid_sdsd"))
    ap.add_argument("--limit-units", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("LL_THREADS", "4")))
    cv2.setNumThreads(1)
    train, test = units(a.data_root, a.bench)
    print(f"[{a.bench}] units train {len(train)} test {len(test)} | frames train {sum(len(u[1]) for u in train)} "
          f"test {sum(len(u[1]) for u in test)}", flush=True)
    us = test if a.phase == "test" else train
    if a.limit_units:
        us = us[:a.limit_units]
    rows = dict(unit=[], frame=[], qg=[], qy=[], a=[], psnr_float=[], psnr8=[], anc8=[], p=[], ora8=[])
    t0 = time.time()

    if a.phase == "trainref":            # references only: every training reference frame, flagged first-of-unit
        first = []
        for name, lqs, gts in us:
            seen = []
            for g in gts:
                if g in seen:
                    continue
                seen.append(g)
                rows["unit"].append(name); rows["frame"].append(os.path.basename(g))
                rows["qg"].append(np.percentile(read(g), QL)); first.append(len(seen) == 1)
        np.savez(os.path.join(a.out, f"{a.bench}__trainref.npz"), unit=np.array(rows["unit"]),
                 frame=np.array(rows["frame"]), qg=np.array(rows["qg"]), first=np.array(first), QL=np.array(QL))
        print(f"[{a.bench} trainref] references {len(first)} units {len(us)} {time.time() - t0:.0f}s", flush=True)
        return

    net = build(a.arch, os.path.join(a.weights, WEIGHT[a.bench]), a.device)
    n_done = 0
    with torch.inference_mode():
        for name, lqs, gts in us:
            pairs = list(zip(lqs, gts))
            if a.phase == "train4":
                pairs = pairs[:4]
            gcache = {}
            for lp, gp in pairs:
                x = torch.from_numpy(read(lp).transpose(2, 0, 1).copy())[None].to(a.device)
                h, w = x.shape[2], x.shape[3]
                ph, pw = (-h) % 4, (-w) % 4
                if ph or pw:
                    x = F.pad(x, (0, pw, 0, ph), "reflect")
                y = torch.clamp(net(x)[:, :, :h, :w], 0, 1)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
                if gp not in gcache:
                    gcache.clear()
                    g = read(gp)
                    gcache[gp] = (g, u8(g), np.percentile(g, QL))
                g, gu, qg = gcache[gp]
                y64, g64 = y.astype(np.float64), g.astype(np.float64)
                qy = np.percentile(y, QL)
                p = float(np.clip(1.0 / max(float(np.percentile(y, Q_ANCHOR)), 1e-6), 0.5, 2.0))
                aa = float((y64 * g64).sum() / max(float((y64 * y64).sum()), 1e-12))
                rows["unit"].append(name); rows["frame"].append(os.path.basename(lp)); rows["qg"].append(qg)
                rows["qy"].append(qy); rows["a"].append(aa); rows["p"].append(p)
                rows["psnr_float"].append(10 * np.log10(1.0 / max(float(np.mean((g64 - y64) ** 2)), 1e-12)))
                rows["psnr8"].append(psnr8(u8(y), gu)); rows["anc8"].append(psnr8(u8(y * p), gu))
                rows["ora8"].append(psnr8(u8(y64 * aa), gu))
                n_done += 1
                if n_done % 500 == 0:
                    print(f"  [{a.bench} {a.phase}] {n_done} frames, psnr_float(avg) {np.mean(rows['psnr_float']):.3f} "
                          f"{time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(a.out, f"{a.bench}__{a.phase}.npz"), QL=np.array(QL),
             **{k: np.array(v) for k, v in rows.items()})
    gain = np.array(rows["anc8"]) - np.array(rows["psnr8"])
    print(f"[{a.bench} {a.phase}] frames {n_done} units {len(us)} psnr_float {np.mean(rows['psnr_float']):.4f} "
          f"psnr8 {np.mean(rows['psnr8']):.4f} a* sd {np.std(rows['a']):.4f} "
          + ("" if a.phase != "test" else f"| frames with p>1: {int((np.array(rows['p']) > 1 + 1e-9).sum())}")
          + f" {time.time() - t0:.0f}s", flush=True)
    del gain


if __name__ == "__main__":
    main()
