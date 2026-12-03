#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_newbench_recompute.py

Independent recomputation audit of the new-benchmark anchor analysis
(PREREG_newbench_261203.md incl. amendment 1).

Independence rule: this file is written from the PREREG text only.  It does not
import, read or copy newbench_anchor.py / newbench_infer.py.

  stage "compute": everything is recomputed from the raw model outputs and the
                   reference PNGs and written to audit_newbench_recompute.json.
  stage "compare": (separate function, run afterwards) opens the author's json
                   files and compares them against the stage-1 file.

CPU only.  At most 4 processes (3 workers + parent), 1 BLAS thread each.

Paths: benchmarks under $LLDATA/lowlight_model/data, the float outputs of newbench_infer.py under $LLNEW
(default $LLDATA/lowlight_model/repro_out/newbench), the earlier LOL-v2 outputs of code/repro_lolv2.py under
$LLDATA/lowlight_model/repro_out.  Usage: audit_newbench_recompute.py compute | compare | extras
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import sys
import json
import math
import time
import hashlib
import numpy as np
from PIL import Image
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))                      # .../additional_analyses/audit
AA = os.path.dirname(HERE)                                             # .../additional_analyses
RELEASE = os.environ.get('LLROOT', os.path.abspath(os.path.join(AA, '..')))


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(RELEASE, p)


ROOT = _from_root(os.environ.get('LLDATA', 'data')) + '/lowlight_model'
DATA = ROOT + '/data'
OLD = ROOT + '/repro_out'
NEW = os.environ.get('LLNEW', OLD + '/newbench')
STATS = AA + '/stats'
AUD = HERE
OUT_JSON = AUD + '/audit_newbench_recompute.json'

Q_LEVEL = 99.9
THR = 0.999
METHODS = ['linear', 'nearest', 'higher', 'lower', 'midpoint']
QUANTS = ['rint', 'halfup', 'trunc', 'float']
NWORK = 3
BOOT_B = 20000
MY_SEED = 73519          # auditor's own seed (the author's is 20261203)
# optional per-frame cache (about 100 MB, thumbnails etc.); not a deliverable, only speeds up re-analysis.
# Used only when AUDIT_CACHE=<path> is given; AUDIT_REUSE=1 then loads it instead of recomputing.
CACHE = os.environ.get('AUDIT_CACHE')
REUSE = os.environ.get('AUDIT_REUSE', '0') == '1'

SETS = {
    'LOLv1': dict(train_gt=DATA + '/LOLv1/our485/high', test_gt=DATA + '/LOLv1/eval15/high',
                  train_in=DATA + '/LOLv1/our485/low', test_in=DATA + '/LOLv1/eval15/low', test_in_prefix=''),
    'LOLv2real': dict(train_gt=DATA + '/LOLv2_real/Train/GT', test_gt=DATA + '/LOLv2_real/Test/GT',
                      train_in=DATA + '/LOLv2_real/Train/Input', test_in=DATA + '/LOLv2_real/Test/Input',
                      test_in_prefix=''),
    'LOLv2syn': dict(train_gt=DATA + '/LOLv2_syn/Train/GT', test_gt=DATA + '/LOLv2_syn/Test/GT',
                     train_in=DATA + '/LOLv2_syn/Train/Input', test_in=DATA + '/LOLv2_syn/Test/Input',
                     test_in_prefix='r'),
}
PAIRS_MAIN = [('rf', 'LOLv2real'), ('cid', 'LOLv2real'), ('zdce', 'LOLv2real'),
              ('rf', 'LOLv2syn'), ('cid', 'LOLv2syn'), ('zdce', 'LOLv2syn')]
PAIRS_POST = [('rf', 'LOLv1'), ('cid', 'LOLv1'), ('uret', 'LOLv1'), ('zdce', 'LOLv1')]
GT_TRAINED = ('rf', 'cid', 'uret')
T5_PAIRS = [('rf', 'LOLv1'), ('rf', 'LOLv2real'), ('rf', 'LOLv2syn'),
            ('cid', 'LOLv1'), ('cid', 'LOLv2real'), ('cid', 'LOLv2syn'), ('uret', 'LOLv1')]
OLD_DIRS = {   # old (260905) cache dir -> (set, new counterpart tag or None)
    'LOLv2_real_cid_bestPSNR_a0.80': ('LOLv2real', 'cid'),
    'LOLv2_real_rf': ('LOLv2real', 'rf'),
    'LOLv2_syn_rf': ('LOLv2syn', 'rf'),
    'LOLv2_syn_cid_woperc': ('LOLv2syn', 'cid'),
    'LOLv2_real_cid_bestPSNR_a1.00': ('LOLv2real', None),
    'LOLv2_real_cid_bestSSIM_a0.82': ('LOLv2real', None),
    'LOLv2_real_cid_bestSSIM_a1.00': ('LOLv2real', None),
    'LOLv2_real_cid_wperc_a0.84': ('LOLv2real', None),
    'LOLv2_real_cid_wperc_a1.00': ('LOLv2real', None),
    'LOLv2_syn_cid_wperc': ('LOLv2syn', None),
}

_kk = np.arange(256, dtype=np.float32)
LUT_NAIVE = np.floor((_kk / np.float32(255.0)) * np.float32(255.0)).astype(np.uint8)  # float32 "(x*255) trunc" of an 8-bit value


def new_dir(tag, s):
    return f'{NEW}/zdce__{s}_test' if tag == 'zdce' else f'{NEW}/{tag}_{s}__{s}_test'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------- primitives
def manual_q(flat, q=Q_LEVEL / 100.0):
    """order statistics + linear interpolation at q*(N-1); does not use np.percentile"""
    N = flat.size
    pos = q * (N - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, N - 1)
    fr = pos - lo
    part = np.partition(flat, [lo, hi])
    vlo, vhi = float(part[lo]), float(part[hi])
    return vlo + fr * (vhi - vlo), vlo, vhi, fr


def quant(x, mode):
    c = np.clip(x, 0.0, 1.0) * 255.0
    if mode == 'rint':
        return np.rint(c)
    if mode == 'halfup':
        return np.floor(c + 0.5)
    if mode == 'trunc':
        return np.floor(c)
    if mode == 'float':
        return c
    raise ValueError(mode)


def psnr255(a, b):
    d = a - b
    mse = float(np.mean(d * d))
    return float('inf') if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)


def lum_corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float('nan')


def lap(x):
    return 4.0 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]


def thumb64(gray_u8):
    return np.asarray(Image.fromarray(gray_u8).resize((64, 64), Image.BOX), dtype=np.float32)


def load_rgb(path):
    im = Image.open(path)
    mode = im.mode
    return np.asarray(im.convert('RGB')), mode


# ----------------------------------------------------------------------------- workers
def w_gt(path):
    u8, mode = load_rgb(path)
    g = u8.astype(np.float64) / 255.0
    flat = g.ravel()
    q = {m: float(np.percentile(flat, Q_LEVEL, method=m)) for m in METHODS}
    qman, vlo, vhi, fr = manual_q(u8.ravel().astype(np.float64))
    q32 = float(np.percentile((u8.astype(np.float32) / np.float32(255.0)).ravel(), Q_LEVEL))
    with open(path, 'rb') as f:
        sha_file = hashlib.sha1(f.read()).hexdigest()
    sha_pix = hashlib.sha1(str(u8.shape).encode() + u8.tobytes()).hexdigest()
    gray = np.asarray(Image.fromarray(u8).convert('L'))
    return dict(path=path, name=os.path.basename(path), mode=mode, shape=list(u8.shape), q=q,
                qman=qman / 255.0, vlo=int(vlo), vhi=int(vhi), q32=q32,
                frac255=float((u8 == 255).mean()), mean=float(g.mean()), median=float(np.median(flat)),
                sha_file=sha_file, sha_pix=sha_pix, thumb=thumb64(gray))


def w_in(path):
    u8, mode = load_rgb(path)
    sha_pix = hashlib.sha1(str(u8.shape).encode() + u8.tobytes()).hexdigest()
    gray = np.asarray(Image.fromarray(u8).convert('L'))
    return dict(path=path, name=os.path.basename(path), mode=mode, shape=list(u8.shape),
                mean=float(u8.mean() / 255.0), sha_pix=sha_pix, thumb=thumb64(gray))


def w_frame(t):
    y_raw = np.load(t['ypath'])
    if t['layout'] == 'CHW':
        y_raw = np.transpose(y_raw, (1, 2, 0))
    y32 = np.ascontiguousarray(y_raw, dtype=np.float32)
    u8, _ = load_rgb(t['gpath'])
    out = dict(key=t['key'], name=t['name'], yshape=list(y32.shape), gshape=list(u8.shape), ydtype=str(y_raw.dtype))
    if y32.shape != u8.shape:
        out['error'] = 'shape mismatch'
        return out
    y = y32.astype(np.float64)
    g = u8.astype(np.float64) / 255.0
    g8 = u8.astype(np.float64)
    flat = y.ravel()
    out['ymin'] = float(flat.min())
    out['ymax'] = float(flat.max())
    out['ymean'] = float(flat.mean())
    out['y_frac_ge1'] = float((flat >= 1.0).mean())
    out['y_nonfinite'] = int((~np.isfinite(flat)).sum())

    Q = {m: float(np.percentile(flat, Q_LEVEL, method=m)) for m in METHODS}
    out['Qy'] = Q
    out['Qy_manual'] = manual_q(flat)[0]

    def p_of(qv):
        return float(np.clip(1.0 / qv, 0.5, 2.0)) if qv > 0 else 2.0
    P = {m: p_of(Q[m]) for m in METHODS}
    out['p'] = P
    y2 = P['linear'] * y
    out['ps0'] = {u: psnr255(quant(y, u), g8) for u in QUANTS}
    out['ps1'] = {u: psnr255(quant(y2, u), g8) for u in QUANTS}
    out['ps1_method'] = {m: (out['ps1']['rint'] if m == 'linear' else psnr255(quant(P[m] * y, 'rint'), g8))
                         for m in METHODS}
    # p from the independent manual percentile
    out['ps1_manualQ'] = psnr255(quant(p_of(out['Qy_manual']) * y, 'rint'), g8)
    # truncation with the naive float32 path applied to the reference as well
    g8n = LUT_NAIVE[u8].astype(np.float64)
    out['ps0_trunc_naiveGT'] = psnr255(quant(y, 'trunc'), g8n)
    out['ps1_trunc_naiveGT'] = psnr255(quant(y2, 'trunc'), g8n)
    # float32-native arithmetic path
    Q32 = np.percentile(y32, Q_LEVEL)
    with np.errstate(divide='ignore'):
        p32 = np.clip(np.float32(1.0) / np.float32(Q32), np.float32(0.5), np.float32(2.0))
    y2_32 = p32 * y32
    out['Qy_f32'] = float(Q32)
    out['p_f32'] = float(p32)
    out['ps0_f32'] = psnr255(np.rint(np.clip(y32, 0, 1) * 255.0).astype(np.float64), g8)
    out['ps1_f32'] = psnr255(np.rint(np.clip(y2_32, 0, 1) * 255.0).astype(np.float64), g8)
    # oracle global gain
    yy = float((y * y).sum())
    out['a'] = float((y * g).sum() / yy) if yy > 0 else float('nan')
    # oracle-gain PSNR (8-bit round), for reference
    out['ps_oracle'] = psnr255(quant(out['a'] * y, 'rint'), g8) if yy > 0 else float('nan')
    # reference statistics
    gflat = g.ravel()
    out['Qg'] = {m: float(np.percentile(gflat, Q_LEVEL, method=m)) for m in METHODS}
    out['g_mean'] = float(gflat.mean())
    out['g_median'] = float(np.median(gflat))
    out['g_frac255'] = float((u8 == 255).mean())
    # pairing correlations (full resolution, channel-mean luminance)
    ly = y.mean(axis=2)
    lg = g.mean(axis=2)
    out['corr_y_g'] = lum_corr(ly, lg)
    if t.get('gnext'):
        gn, _ = load_rgb(t['gnext'])
        out['corr_y_gnext'] = lum_corr(ly, gn.astype(np.float64).mean(axis=2)) if gn.shape == u8.shape else float('nan')
    if t.get('inpath'):
        xi, _ = load_rgb(t['inpath'])
        if xi.shape == u8.shape:
            lx = xi.astype(np.float64).mean(axis=2)
            out['corr_y_in'] = lum_corr(ly, lx)
            out['corr_in_g'] = lum_corr(lx, lg)
            if t.get('gnext') and gn.shape == u8.shape:
                out['corr_in_gnext'] = lum_corr(lx, gn.astype(np.float64).mean(axis=2))
    if t.get('innext'):
        xn, _ = load_rgb(t['innext'])
        if xn.shape == u8.shape:
            lxn = xn.astype(np.float64).mean(axis=2)
            out['corr_y_innext'] = lum_corr(ly, lxn)
            if t.get('inpath') and xi.shape == u8.shape:
                # fine-scale (Laplacian) structure: discriminates frames of one scene that share a reference
                out['corr_hp_y_in'] = lum_corr(lap(ly), lap(lx))
                out['corr_hp_y_innext'] = lum_corr(lap(ly), lap(lxn))
    if t.get('gnext2'):
        g2, _ = load_rgb(t['gnext2'])
        if g2.shape == u8.shape:
            lg2 = g2.astype(np.float64).mean(axis=2)
            out['corr_y_gnext2'] = lum_corr(ly, lg2)
            if t.get('inpath') and xi.shape == u8.shape:
                out['corr_in_gnext2'] = lum_corr(lx, lg2)
    if t.get('innext2'):
        x2, _ = load_rgb(t['innext2'])
        if x2.shape == u8.shape:
            out['corr_y_innext2'] = lum_corr(ly, x2.astype(np.float64).mean(axis=2))
    # channel-order check: PSNR if the output were BGR
    out['ps0_bgr'] = psnr255(quant(y[..., ::-1], 'rint'), g8)
    # comparison against the new output (old caches only)
    if t.get('newpath'):
        yn = np.load(t['newpath']).astype(np.float64)
        if yn.shape == y.shape:
            d = np.abs(y - yn)
            out['d_max'] = float(d.max())
            out['d_mean'] = float(d.mean())
            out['d_n_gt_0p01'] = int((d > 0.01).sum())
            out['d_n_gt_0p1'] = int((d > 0.1).sum())
            out['d_n_gt_0p5'] = int((d > 0.5).sum())
            out['d_psnr8_new_vs_old'] = psnr255(quant(y, 'rint'), quant(yn, 'rint'))
            dq = np.abs(quant(y, 'rint') - quant(yn, 'rint'))
            out['d_n_8bit_diff'] = int((dq > 0).sum())
        else:
            out['d_error'] = 'shape mismatch new vs old'
    out['thumb'] = thumb64(np.rint(np.clip(ly, 0, 1) * 255.0).astype(np.uint8))
    return out


# ----------------------------------------------------------------------------- statistics helpers
def rankdata(x):
    from scipy.stats import rankdata as _r
    return _r(np.asarray(x, float))


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return float('nan')
    rx, ry = rankdata(x), rankdata(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float('nan')
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def partial_spearman(x, y, z):
    """rank correlation of x and y after removing the linear effect of rank(z) from both ranks"""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.c_[np.ones_like(rz), rz]

    def resid(a):
        coef = np.linalg.lstsq(Z, a, rcond=None)[0]
        return a - Z @ coef
    ex, ey = resid(rx), resid(ry)
    den = math.sqrt(float((ex * ex).sum()) * float((ey * ey).sum()))
    return float((ex * ey).sum() / den) if den > 1e-12 else float('nan')


def boot_mean_ci(x, rng, B=BOOT_B):
    x = np.asarray(x, float)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_strata(gain, sat, rng, B=BOOT_B):
    """resample images; group means and their difference"""
    gain = np.asarray(gain, float)
    sat = np.asarray(sat, bool)
    n = len(gain)
    idx = rng.integers(0, n, size=(B, n))
    G = gain[idx]
    S = sat[idx]
    ns = S.sum(1)
    nn = n - ns
    with np.errstate(invalid='ignore', divide='ignore'):
        ms = (G * S).sum(1) / ns
        mn = (G * (~S)).sum(1) / nn
    d = ms - mn
    ok = np.isfinite(d)
    out = dict(valid_frac=float(ok.mean()))
    if ok.sum() > 10:
        out['sat_ci'] = [float(np.nanpercentile(ms, 2.5)), float(np.nanpercentile(ms, 97.5))]
        out['non_ci'] = [float(np.nanpercentile(mn, 2.5)), float(np.nanpercentile(mn, 97.5))]
        out['diff_ci'] = [float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5))]
        out['P_diff_le0'] = float((d[ok] <= 0).mean())
    return out


def boot_cluster_mean_ci(x, labels, rng, B=BOOT_B):
    x = np.asarray(x, float)
    labels = np.asarray(labels)
    ks = np.unique(labels)
    sums = np.array([x[labels == k].sum() for k in ks])
    cnts = np.array([(labels == k).sum() for k in ks], float)
    K = len(ks)
    idx = rng.integers(0, K, size=(B, K))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_cluster_strata(gain, sat, labels, rng, B=BOOT_B):
    gain = np.asarray(gain, float)
    sat = np.asarray(sat, bool)
    labels = np.asarray(labels)
    ks = np.unique(labels)
    ss = np.array([gain[(labels == k) & sat].sum() for k in ks])
    sn = np.array([gain[(labels == k) & ~sat].sum() for k in ks])
    cs = np.array([((labels == k) & sat).sum() for k in ks], float)
    cn = np.array([((labels == k) & ~sat).sum() for k in ks], float)
    K = len(ks)
    idx = rng.integers(0, K, size=(B, K))
    with np.errstate(invalid='ignore', divide='ignore'):
        ms = ss[idx].sum(1) / cs[idx].sum(1)
        mn = sn[idx].sum(1) / cn[idx].sum(1)
    d = ms - mn
    ok = np.isfinite(d)
    out = dict(valid_frac=float(ok.mean()), n_clusters=int(K))
    if ok.sum() > 10:
        out['diff_ci'] = [float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5))]
        out['P_diff_le0'] = float((d[ok] <= 0).mean())
    return out


def unit_rows(T):
    X = np.stack(T).reshape(len(T), -1).astype(np.float64)
    X = X - X.mean(1, keepdims=True)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return X


def cluster_labels(C, thr):
    n = C.shape[0]
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if C[i, j] > thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[rj] = ri
    roots = [find(i) for i in range(n)]
    m = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([m[r] for r in roots])


def clean(o):
    """json-safe"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ----------------------------------------------------------------------------- strata analysis
def strata_summary(gain, sat):
    gain = np.asarray(gain, float)
    sat = np.asarray(sat, bool)
    gs, gn = gain[sat], gain[~sat]
    neg = gain < 0
    tot_neg = float(gain[neg].sum())
    r = dict(n_sat=int(sat.sum()), n_non=int((~sat).sum()),
             mean_sat=float(gs.mean()) if len(gs) else None,
             mean_non=float(gn.mean()) if len(gn) else None,
             median_sat=float(np.median(gs)) if len(gs) else None,
             median_non=float(np.median(gn)) if len(gn) else None,
             n_neg_sat=int((gs < 0).sum()), n_neg_non=int((gn < 0).sum()),
             n_pos_sat=int((gs > 0).sum()), n_pos_non=int((gn > 0).sum()),
             sum_neg_total=tot_neg,
             share_neg_sum_in_non=(float(gn[gn < 0].sum()) / tot_neg) if tot_neg < 0 else None,
             share_frames_non=float((~sat).mean()))
    if len(gs) and len(gn):
        r['diff'] = r['mean_sat'] - r['mean_non']
    judgeable = (len(gs) >= 5 and len(gn) >= 5)
    r['judgeable'] = bool(judgeable)
    r['T2a'] = bool(r['mean_sat'] > r['mean_non']) if judgeable else None
    r['T2b'] = bool(r['mean_sat'] >= 0 and r['mean_non'] < 0) if judgeable else None
    return r


def main_compute():
    t0 = time.time()
    os.makedirs(AUD, exist_ok=True)
    R = dict(meta=dict(script='audit_newbench_recompute.py', q_level=Q_LEVEL, thr=THR, boot_B=BOOT_B, seed=MY_SEED,
                       numpy=np.__version__, lut_naive_mismatch_levels=int((LUT_NAIVE != np.arange(256)).sum())))
    rng = np.random.default_rng(MY_SEED)

    # ---------------------------------------------------------------- task lists
    gt_paths, in_paths = [], []
    names = {}
    for s, c in SETS.items():
        for split in ('train', 'test'):
            d = c[f'{split}_gt']
            ns = sorted(n for n in os.listdir(d) if n.lower().endswith('.png') and not n.startswith('.'))
            names[(s, split)] = ns
            gt_paths += [(s, split, f'{d}/{n}') for n in ns]
            di = c[f'{split}_in']
            in_paths += [(s, split, f'{di}/{n}') for n in sorted(os.listdir(di))
                         if n.lower().endswith('.png') and not n.startswith('.')]
            skipped = [n for n in os.listdir(d) if n not in set(ns)] + \
                      [n for n in os.listdir(di) if not (n.lower().endswith('.png') and not n.startswith('.'))]
            if skipped:
                R.setdefault('non_image_files_skipped', {})[f'{s}_{split}'] = skipped

    def build_frame_tasks(test_labels):
        """test_labels[s]: scene label per sorted test name (loosest clustering) -> 'next different scene' shift"""
        frame_tasks = []
        file_checks = {}

        def nxt2(s, i):
            ns = names[(s, 'test')]
            lab = test_labels[s]
            for k in range(1, len(ns)):
                j = (i + k) % len(ns)
                if lab[j] != lab[i]:
                    return ns[j]
            return None
        for tag, s in PAIRS_MAIN + PAIRS_POST:
            d = new_dir(tag, s)
            ns = names[(s, 'test')]
            have = sorted(x for x in os.listdir(d) if x.endswith('.npy'))
            file_checks[f'{tag}|{s}'] = dict(n_out=len(have), n_gt=len(ns),
                                             names_match=bool(set(have) == {n + '.npy' for n in ns}))
            c = SETS[s]
            pre = c['test_in_prefix']
            for i, n in enumerate(ns):
                nx = ns[(i + 1) % len(ns)]
                n2 = nxt2(s, i)
                t = dict(key=f'{tag}|{s}', name=n, ypath=f'{d}/{n}.npy', layout='HWC',
                         gpath=f"{c['test_gt']}/{n}", gnext=f"{c['test_gt']}/{nx}",
                         inpath=f"{c['test_in']}/{pre}{n}", innext=f"{c['test_in']}/{pre}{nx}")
                if n2 is not None:
                    t['gnext2'] = f"{c['test_gt']}/{n2}"
                    t['innext2'] = f"{c['test_in']}/{pre}{n2}"
                frame_tasks.append(t)
        for od, (s, tag) in OLD_DIRS.items():
            d = f'{OLD}/{od}'
            ns = names[(s, 'test')]
            have = sorted(x for x in os.listdir(d) if x.endswith('.npy'))
            file_checks[f'old|{od}'] = dict(n_out=len(have), n_gt=len(ns),
                                            names_match=bool(set(have) == {n + '.npy' for n in ns}))
            c = SETS[s]
            for i, n in enumerate(ns):
                nx = ns[(i + 1) % len(ns)]
                t = dict(key=f'old|{od}', name=n, ypath=f'{d}/{n}.npy', layout='CHW',
                         gpath=f"{c['test_gt']}/{n}", gnext=f"{c['test_gt']}/{nx}")
                if tag is not None:
                    t['newpath'] = f'{new_dir(tag, s)}/{n}.npy'
                frame_tasks.append(t)
        return frame_tasks, file_checks

    def loosest_labels(gt_test_list):
        X = unit_rows([r['thumb'] for r in gt_test_list])
        C = X @ X.T
        np.fill_diagonal(C, -1.0)
        return cluster_labels(C, 0.90)

    # ---------------------------------------------------------------- run workers (or reuse the per-frame cache)
    import pickle
    if REUSE and CACHE and os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            gt_res, in_res, fr_res, file_checks = pickle.load(f)
        log('reused per-frame cache', CACHE)
    else:
        with Pool(NWORK) as pool:
            gt_res = pool.map(w_gt, [p for _, _, p in gt_paths], chunksize=16)
            log('gt done', round(time.time() - t0, 1))
            in_res = pool.map(w_in, [p for _, _, p in in_paths], chunksize=16)
            log('inputs done', round(time.time() - t0, 1))
            tl = {}
            for s in SETS:
                tl[s] = loosest_labels([r for (ss, split, p), r in zip(gt_paths, gt_res) if ss == s and split == 'test'])
            frame_tasks, file_checks = build_frame_tasks(tl)
            log(f'tasks: gt {len(gt_paths)}, inputs {len(in_paths)}, frames {len(frame_tasks)}')
            fr_res = []
            for k, r in enumerate(pool.imap(w_frame, frame_tasks, chunksize=4)):
                fr_res.append(r)
                if (k + 1) % 200 == 0:
                    log('frames', k + 1, '/', len(frame_tasks), round(time.time() - t0, 1))
        if CACHE:
            os.makedirs(os.path.dirname(CACHE), exist_ok=True)
            with open(CACHE, 'wb') as f:
                pickle.dump((gt_res, in_res, fr_res, file_checks), f, protocol=4)
    R['file_checks'] = file_checks
    log('file checks', json.dumps(file_checks))
    log('workers done', round(time.time() - t0, 1))

    GT = {}
    for (s, split, p), r in zip(gt_paths, gt_res):
        GT.setdefault((s, split), []).append(r)
    IN = {}
    for (s, split, p), r in zip(in_paths, in_res):
        IN.setdefault((s, split), []).append(r)
    FR = {}
    errors = []
    for r in fr_res:
        if 'error' in r:
            errors.append((r['key'], r['name'], r['error']))
        FR.setdefault(r['key'], []).append(r)
    R['frame_errors'] = errors
    for k in FR:
        FR[k].sort(key=lambda r: r['name'])

    # cross-check PIL decode against cv2 on a sample
    try:
        import cv2
        cv2.setNumThreads(1)
        nbad = 0
        nchk = 0
        for (s, split, p) in gt_paths[::25]:
            a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            b, _ = load_rgb(p)
            nchk += 1
            if a is None or a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 or not np.array_equal(a[..., ::-1], b):
                nbad += 1
        R['decode_check'] = dict(n_checked=nchk, n_mismatch_pil_vs_cv2=nbad)
    except Exception as e:  # pragma: no cover
        R['decode_check'] = dict(error=repr(e))
    log('decode check', R['decode_check'])

    # ---------------------------------------------------------------- item 1: s_B and test saturation rates
    thr_list = [1.0, 0.999, 0.995, 0.99, 0.98, 0.95, 0.90]
    item1 = {}
    for s in SETS:
        e = {}
        for split in ('train', 'test'):
            L = GT[(s, split)]
            q = np.array([r['q']['linear'] for r in L])
            e[split] = dict(
                n=len(L),
                modes=sorted(set(r['mode'] for r in L)), shapes=sorted(set(tuple(r['shape']) for r in L)),
                pct_sat=float(100.0 * (q >= THR).mean()), n_sat=int((q >= THR).sum()),
                by_threshold={str(t): float(100.0 * (q >= t).mean()) for t in thr_list},
                by_method={m: float(100.0 * (np.array([r['q'][m] for r in L]) >= THR).mean()) for m in METHODS},
                pct_sat_float32=float(100.0 * (np.array([r['q32'] for r in L]) >= THR).mean()),
                pct_sat_manual=float(100.0 * (np.array([r['qman'] for r in L]) >= THR).mean()),
                max_abs_np_vs_manual=float(np.max(np.abs(q - np.array([r['qman'] for r in L])))),
                # integer view: v_lo is the 8-bit order statistic just below the interpolation point
                n_vlo255=int(sum(r['vlo'] == 255 for r in L)),
                n_vhi255_vlo_lt255=int(sum(r['vhi'] == 255 and r['vlo'] < 255 for r in L)),
                q_hist_8bit={str(k): int(sum(int(round(r['q']['linear'] * 255)) == k for r in L)) for k in range(240, 256)},
                n_q_lt_240=int(sum(int(round(r['q']['linear'] * 255)) < 240 for r in L)),
                mean_gt_mean=float(np.mean([r['mean'] for r in L])),
                median_frac255_pct=float(100 * np.median([r['frac255'] for r in L])),
                q_mean=float(q.mean()), q_median=float(np.median(q)), q_min=float(q.min()),
            )
            # the same statistic counted over distinct reference images (exact pixel duplicates collapsed)
            uq = {}
            for r in L:
                uq[r['sha_pix']] = r['q']['linear']
            uqv = np.array(list(uq.values()))
            e[split]['n_unique_images'] = int(len(uqv))
            e[split]['pct_sat_unique_images'] = float(100.0 * (uqv >= THR).mean())
        e['s_B'] = e['train']['pct_sat']
        e['precondition_holds'] = bool(e['s_B'] >= 99.0)
        item1[s] = e
        log(f"item1 {s}: s_B={e['s_B']:.3f}% (n={e['train']['n']}), test sat={e['test']['pct_sat']:.1f}% (n={e['test']['n']})")
    R['item1'] = item1

    # ---------------------------------------------------------------- per-pair arrays
    def arrays(key):
        L = FR[key]
        A = dict(names=[r['name'] for r in L])
        A['ps0'] = np.array([r['ps0']['rint'] for r in L])
        A['ps1'] = np.array([r['ps1']['rint'] for r in L])
        A['gain'] = A['ps1'] - A['ps0']
        A['p'] = np.array([r['p']['linear'] for r in L])
        A['Qy'] = np.array([r['Qy']['linear'] for r in L])
        A['a'] = np.array([r['a'] for r in L])
        A['Qg'] = np.array([r['Qg']['linear'] for r in L])
        A['g_mean'] = np.array([r['g_mean'] for r in L])
        A['y_mean'] = np.array([r['ymean'] for r in L])
        A['sat'] = A['Qg'] >= THR
        return A

    def pair_summary(key, s, tag, scene_labels=None):
        L = FR[key]
        A = arrays(key)
        g = A['gain']
        sat = A['sat']
        S = dict(n=len(L), psnr_before=float(A['ps0'].mean()), psnr_after=float(A['ps1'].mean()),
                 gain=float(g.mean()), gain_ci=boot_mean_ci(g, rng),
                 gain_median=float(np.median(g)),
                 n_gain_pos=int((g > 0).sum()), n_gain_neg=int((g < 0).sum()), n_gain_zero=int((g == 0).sum()),
                 n_p_gt1=int((A['p'] > 1).sum()), n_p_eq1=int((A['p'] == 1).sum()), n_p_lt1=int((A['p'] < 1).sum()),
                 n_p_eq2=int((A['p'] == 2).sum()), n_p_ne1=int((A['p'] != 1).sum()),
                 p_min=float(A['p'].min()), p_median=float(np.median(A['p'])), p_max=float(A['p'].max()),
                 p_mean=float(A['p'].mean()),
                 Qy_min=float(A['Qy'].min()), Qy_max=float(A['Qy'].max()),
                 y_max_over_frames=float(max(r['ymax'] for r in L)), y_min_over_frames=float(min(r['ymin'] for r in L)),
                 y_nonfinite=int(sum(r['y_nonfinite'] for r in L)),
                 a_mean=float(A['a'].mean()), a_std_ddof0=float(A['a'].std(ddof=0)), a_std_ddof1=float(A['a'].std(ddof=1)),
                 psnr_oracle=float(np.mean([r['ps_oracle'] for r in L])),
                 psnr_before_bgr=float(np.mean([r['ps0_bgr'] for r in L])),
                 strata=strata_summary(g, sat), strata_boot=boot_strata(g, sat, rng))
        # within-group bootstrap of group means
        for nm, msk in (('sat', sat), ('non', ~sat)):
            if msk.sum() >= 2:
                S['strata'][f'mean_{nm}_ci_within'] = boot_mean_ci(g[msk], rng)
        # arithmetic-path sensitivity
        S['manualQ_gain'] = float(np.mean([r['ps1_manualQ'] - r['ps0']['rint'] for r in L]))
        S['f32_psnr_before'] = float(np.mean([r['ps0_f32'] for r in L]))
        S['f32_psnr_after'] = float(np.mean([r['ps1_f32'] for r in L]))
        S['f32_gain'] = S['f32_psnr_after'] - S['f32_psnr_before']
        S['f32_max_abs_frame_gain_diff'] = float(np.max(np.abs(np.array([r['ps1_f32'] - r['ps0_f32'] for r in L]) - g)))
        S['max_abs_Qy_np_vs_manual'] = float(np.max(np.abs(A['Qy'] - np.array([r['Qy_manual'] for r in L]))))
        # T1
        sB = item1[s]['s_B']
        S['T1'] = dict(s_B=sB, predicted_sign='>=0' if sB >= 99.0 else '<0',
                       hit=bool((S['gain'] >= 0) if sB >= 99.0 else (S['gain'] < 0)))
        # T3: Spearman(log p, log a*) over frames the rule changes (p != 1)
        ch = A['p'] != 1
        T3 = dict(n_changed=int(ch.sum()))
        if ch.sum() >= 3:
            lp, la = np.log(A['p']), np.log(A['a'])
            T3['rho'] = spearman(lp[ch], la[ch])
            bs = []
            n = len(lp)
            for _ in range(4000):
                ix = rng.integers(0, n, n)
                m = ch[ix]
                if m.sum() >= 3:
                    bs.append(spearman(lp[ix][m], la[ix][m]))
            bs = np.array(bs, float)
            bs = bs[np.isfinite(bs)]
            if len(bs) > 10:
                T3['rho_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                T3['boot_B'] = 4000
        S['T3'] = T3
        # further quantities (same definitions as obvious from their names; used in the comparison stage)
        act = A['p'] != 1
        S['gain_min'] = float(g.min())
        S['oracle_gain'] = float(np.mean(np.array([r['ps_oracle'] for r in L]) - A['ps0']))
        S['mean_p_acting'] = float(A['p'][act].mean()) if act.any() else None
        if act.sum() >= 3:
            lp_, la_ = np.log(A['p'][act]), np.log(A['a'][act])
            S['pearson_acting'] = float(np.corrcoef(lp_, la_)[0, 1]) if lp_.std() > 0 and la_.std() > 0 else None
            S['direction_ok_acting'] = int((np.sign(lp_) == np.sign(la_)).sum())
        S['spearman_all'] = spearman(np.log(A['p']), np.log(A['a']))
        S['acting_only'] = {}
        for nm, msk in (('sat', sat), ('non', ~sat)):
            m_ = msk & act
            d_ = dict(n=int(msk.sum()), n_acting=int(m_.sum()), n_inactive=int((msk & ~act).sum()))
            if m_.sum():
                d_['mean_gain_acting'] = float(g[m_].mean())
                d_['median_gain_acting'] = float(np.median(g[m_]))
                d_['n_pos_acting'] = int((g[m_] > 0).sum())
                d_['n_neg_acting'] = int((g[m_] < 0).sum())
                d_['frac_a_gt1_acting'] = float((A['a'][m_] > 1).mean())
                d_['mean_p_acting'] = float(A['p'][m_].mean())
                if m_.sum() >= 3:
                    d_['rho_logp_loga_acting'] = spearman(np.log(A['p'][m_]), np.log(A['a'][m_]))
                if m_.sum() >= 2:
                    d_['mean_gain_acting_ci'] = boot_mean_ci(g[m_], rng)
            S['acting_only'][nm] = d_
        S['frames'] = dict(names=A['names'], ps0=A['ps0'], ps1=A['ps1'], gain=g, p=A['p'], Qy=A['Qy'], a=A['a'],
                           Qg=A['Qg'], g_mean=A['g_mean'], y_mean=A['y_mean'], sat=sat)
        return S, A

    # ---------------------------------------------------------------- scene clusters from reference thumbnails
    clusters = {}
    for s in SETS:
        X = unit_rows([r['thumb'] for r in GT[(s, 'test')]])
        C = X @ X.T
        np.fill_diagonal(C, -1.0)
        nn = C.max(1)
        e = dict(nn_corr_quantiles={q: float(np.percentile(nn, q)) for q in (0, 10, 25, 50, 75, 90, 100)})
        for thr in (0.90, 0.95, 0.98):
            lab = cluster_labels(C, thr)
            e[f'n_clusters_{thr}'] = int(lab.max() + 1)
            e[f'labels_{thr}'] = lab
            e[f'max_cluster_size_{thr}'] = int(np.bincount(lab).max())
        shas = [r['sha_pix'] for r in GT[(s, 'test')]]
        e['n_unique_reference_images'] = int(len(set(shas)))
        e['n_test'] = len(shas)
        clusters[s] = e
        log(f"clusters {s}: nn-corr quantiles {e['nn_corr_quantiles']}, n_clusters@0.90/0.95/0.98 = "
            f"{e['n_clusters_0.9']}/{e['n_clusters_0.95']}/{e['n_clusters_0.98']}")
    R['scene_clusters'] = clusters

    # ---------------------------------------------------------------- items 2, 3
    PA = {}
    item2, item3 = {}, {}
    for tag, s in PAIRS_MAIN:
        key = f'{tag}|{s}'
        S, A = pair_summary(key, s, tag)
        lab = clusters[s]['labels_0.95']
        S['cluster_boot'] = dict(n_clusters=int(lab.max() + 1), gain_ci=boot_cluster_mean_ci(A['gain'], lab, rng),
                                 strata=boot_cluster_strata(A['gain'], A['sat'], lab, rng),
                                 n_clusters_in_sat=int(len(np.unique(lab[A['sat']]))),
                                 n_clusters_in_non=int(len(np.unique(lab[~A['sat']]))),
                                 n_clusters_mixed=int(len(set(lab[A['sat']]) & set(lab[~A['sat']]))))
        item2[key] = S
        PA[key] = A
        st = S['strata']
        log(f"item2 {key}: before {S['psnr_before']:.4f} after {S['psnr_after']:.4f} gain {S['gain']:+.4f} "
            f"CI [{S['gain_ci'][0]:+.3f},{S['gain_ci'][1]:+.3f}] | sat n={st['n_sat']} mean {st['mean_sat']} | "
            f"non n={st['n_non']} mean {st['mean_non']} | p>1: {S['n_p_gt1']} | T1 hit {S['T1']['hit']} "
            f"T2a {st['T2a']} T2b {st['T2b']} | T3 {S['T3']}")
    for tag, s in PAIRS_POST:
        key = f'{tag}|{s}'
        S, A = pair_summary(key, s, tag)
        item3[key] = S
        PA[key] = A
        st = S['strata']
        log(f"item3 {key}: before {S['psnr_before']:.4f} after {S['psnr_after']:.4f} gain {S['gain']:+.4f} "
            f"CI [{S['gain_ci'][0]:+.3f},{S['gain_ci'][1]:+.3f}] | sat n={st['n_sat']} mean {st['mean_sat']} | "
            f"non n={st['n_non']} mean {st['mean_non']} | p>1: {S['n_p_gt1']}")
    R['item2'] = item2
    R['item3'] = item3
    R['T1_hits_main'] = int(sum(item2[k]['T1']['hit'] for k in item2))
    # pooled over the six main pairs
    tot = sum(float(PA[k]['gain'].sum()) for k in item2)
    tot_non = sum(float(PA[k]['gain'][~PA[k]['sat']].sum()) for k in item2)
    neg = sum(float(PA[k]['gain'][PA[k]['gain'] < 0].sum()) for k in item2)
    neg_non = sum(float(PA[k]['gain'][(PA[k]['gain'] < 0) & ~PA[k]['sat']].sum()) for k in item2)
    nfr = sum(len(PA[k]['gain']) for k in item2)
    nfr_non = sum(int((~PA[k]['sat']).sum()) for k in item2)
    R['loss_share_main_pooled'] = dict(net_sum_all=tot, net_sum_non=tot_non, ratio_net_non_over_all=tot_non / tot,
                                       neg_sum_all=neg, neg_sum_non=neg_non, share_of_negative_sum_in_non=neg_non / neg,
                                       share_of_frames_non=nfr_non / nfr,
                                       n_neg_frames_sat=int(sum(((PA[k]['gain'] < 0) & PA[k]['sat']).sum() for k in item2)),
                                       n_neg_frames_non=int(sum(((PA[k]['gain'] < 0) & ~PA[k]['sat']).sum() for k in item2)))
    R['T2a_main'] = {k: item2[k]['strata']['T2a'] for k in item2}
    R['T2b_main_gt_trained'] = {k: item2[k]['strata']['T2b'] for k in item2 if k.split('|')[0] in GT_TRAINED}

    # ---------------------------------------------------------------- item 4: a* std, train vs test (T5)
    item4 = {}
    for tag, s in T5_PAIRS:
        key = f'{tag}|{s}'
        ztr = np.load(f'{STATS}/{tag}_{s}__{s}_train.npz', allow_pickle=True)
        zte = np.load(f'{STATS}/{tag}_{s}__{s}_test.npz', allow_pickle=True)
        A = PA[key] if key in PA else arrays(key)
        e = dict(n_train=int(len(ztr['A'])), n_test_npz=int(len(zte['A'])), n_test_mine=len(A['a']))
        # align test by id
        ids = [str(x) for x in zte['ids']]
        pos = {n: i for i, n in enumerate(A['names'])}
        e['test_ids_match'] = bool(sorted(ids) == sorted(A['names']))
        ix = np.array([pos[i] for i in ids])
        a_m = A['a'][ix]
        e['test_max_abs_a_diff'] = float(np.max(np.abs(a_m - zte['A'])))
        e['test_max_abs_psnr_diff'] = float(np.max(np.abs(A['ps0'][ix] - zte['PSNR'])))
        e['test_std_mine_ddof0'] = float(a_m.std(ddof=0))
        e['test_std_mine_ddof1'] = float(a_m.std(ddof=1))
        e['test_std_npz_ddof0'] = float(zte['A'].std(ddof=0))
        e['test_std_npz_ddof1'] = float(zte['A'].std(ddof=1))
        e['train_std_npz_ddof0'] = float(ztr['A'].std(ddof=0))
        e['train_std_npz_ddof1'] = float(ztr['A'].std(ddof=1))
        e['train_mean_a'] = float(ztr['A'].mean())
        e['test_mean_a'] = float(a_m.mean())
        e['train_nonfinite'] = int((~np.isfinite(ztr['A'])).sum())
        e['train_min_max'] = [float(ztr['A'].min()), float(ztr['A'].max())]
        e['test_min_max'] = [float(a_m.min()), float(a_m.max())]
        e['train_lt_test_ddof0'] = bool(e['train_std_npz_ddof0'] < e['test_std_mine_ddof0'])
        e['train_lt_test_ddof1'] = bool(e['train_std_npz_ddof1'] < e['test_std_mine_ddof1'])
        e['ratio_test_over_train_ddof1'] = e['test_std_mine_ddof1'] / e['train_std_npz_ddof1']
        # train ids vs my train reference list; train QG(99.9) vs my reference quantile
        tr_names = [r['name'] for r in GT[(s, 'train')]]
        tr_ids = [str(x) for x in ztr['ids']]
        e['train_ids_match_gt_list'] = bool(sorted(tr_ids) == sorted(tr_names))
        e['train_ids_unique'] = bool(len(set(tr_ids)) == len(tr_ids))
        QL = np.asarray(ztr['QL'], float)
        e['QL'] = QL.tolist()
        j = [i for i, v in enumerate(QL) if abs(v - 99.9) < 1e-9 or abs(v - 0.999) < 1e-12]
        if j and e['train_ids_match_gt_list']:
            mp = {r['name']: r['q']['linear'] for r in GT[(s, 'train')]}
            mine = np.array([mp[i] for i in tr_ids])
            e['train_max_abs_QG999_diff'] = float(np.max(np.abs(mine - ztr['QG'][:, j[0]])))
            e['train_sB_from_npz_QG'] = float(100.0 * (ztr['QG'][:, j[0]] >= THR).mean())
            mpt = {n: q for n, q in zip(A['names'], A['Qg'])}
            e['test_max_abs_QG999_diff'] = float(np.max(np.abs(np.array([mpt[i] for i in ids]) - zte['QG'][:, j[0]])))
            mpy = {n: q for n, q in zip(A['names'], A['Qy'])}
            e['test_max_abs_QY999_diff'] = float(np.max(np.abs(np.array([mpy[i] for i in ids]) - zte['QY'][:, j[0]])))
        # robust spreads and sampling uncertainty of the comparison
        def mad(x):
            return float(1.4826 * np.median(np.abs(x - np.median(x))))

        def iqr(x):
            return float(np.percentile(x, 75) - np.percentile(x, 25))
        atr = np.asarray(ztr['A'], float)
        e['train_mad'], e['test_mad'] = mad(atr), mad(a_m)
        e['train_iqr'], e['test_iqr'] = iqr(atr), iqr(a_m)
        e['train_std_log'] = float(np.log(atr).std(ddof=1))
        e['test_std_log'] = float(np.log(a_m).std(ddof=1))
        e['train_std_log_ddof0'] = float(np.log(atr).std(ddof=0))
        e['test_std_log_ddof0'] = float(np.log(a_m).std(ddof=0))
        e['train_cv'] = float(atr.std(ddof=1) / atr.mean())
        e['test_cv'] = float(a_m.std(ddof=1) / a_m.mean())
        e['train_lt_test_log'] = bool(e['train_std_log'] < e['test_std_log'])
        e['train_lt_test_mad'] = bool(e['train_mad'] < e['test_mad'])
        # the same comparison over distinct training references is not possible (a* is per input frame); instead
        # report how many training frames share a reference with another frame
        e['train_psnr_mean_npz'] = float(np.mean(ztr['PSNR']))
        e['test_psnr_mean_npz'] = float(np.mean(zte['PSNR']))
        Bn = 20000
        rt = np.empty(Bn)
        for b in range(Bn):
            rt[b] = a_m[rng.integers(0, len(a_m), len(a_m))].std(ddof=1) / atr[rng.integers(0, len(atr), len(atr))].std(ddof=1)
        e['ratio_boot_ci'] = [float(np.percentile(rt, 2.5)), float(np.percentile(rt, 97.5))]
        e['ratio_boot_P_le1'] = float((rt <= 1).mean())
        # leave-one-out on the test side: smallest test std after dropping the single most extreme frame
        loo = np.array([np.delete(a_m, i).std(ddof=1) for i in range(len(a_m))])
        e['test_std_min_leave1out'] = float(loo.min())
        e['train_lt_test_after_drop1'] = bool(e['train_std_npz_ddof1'] < loo.min())
        try:
            from scipy.stats import levene
            e['brown_forsythe_p'] = float(levene(atr, a_m, center='median').pvalue)
        except Exception as ex:  # pragma: no cover
            e['brown_forsythe_p'] = None
        item4[key] = e
        log(f"item4 {key}: train std {e['train_std_npz_ddof1']:.5f} (n={e['n_train']}) test std mine {e['test_std_mine_ddof1']:.5f} "
            f"npz {e['test_std_npz_ddof1']:.5f} | max|a diff| {e['test_max_abs_a_diff']:.2e} max|psnr diff| {e['test_max_abs_psnr_diff']:.2e} "
            f"| train<test {e['train_lt_test_ddof1']} ratio CI {e['ratio_boot_ci']} BF p={e['brown_forsythe_p']}")
    R['item4'] = item4
    # the stats npz of test sets without a T5 row (zdce): PSNR / A cross-check only
    extra = {}
    for tag, s in [('zdce', 'LOLv1'), ('zdce', 'LOLv2real'), ('zdce', 'LOLv2syn')]:
        key = f'{tag}|{s}'
        zte = np.load(f'{STATS}/zdce__{s}_test.npz', allow_pickle=True)
        A = PA[key]
        pos = {n: i for i, n in enumerate(A['names'])}
        ix = np.array([pos[str(i)] for i in zte['ids']])
        extra[key] = dict(max_abs_a_diff=float(np.max(np.abs(A['a'][ix] - zte['A']))),
                          max_abs_psnr_diff=float(np.max(np.abs(A['ps0'][ix] - zte['PSNR']))))
    R['item4_extra_npz_checks'] = extra

    # ---------------------------------------------------------------- A: threshold sensitivity
    ALLP = PAIRS_MAIN + PAIRS_POST
    refA = {}
    for tag, s in ALLP:
        key = f'{tag}|{s}'
        A = PA[key]
        e = {}
        for t in thr_list:
            e[str(t)] = strata_summary(A['gain'], A['Qg'] >= t)
        # fraction-of-255 view as well: saturated if at least x% of reference values are 255
        fr255 = np.array([r['g_frac255'] for r in FR[key]])
        for x in (0.0005, 0.001, 0.002, 0.005, 0.01):
            e[f'frac255>={x}'] = strata_summary(A['gain'], fr255 >= x)
        e['sat_identical_1.0_vs_0.999'] = bool(np.array_equal(A['Qg'] >= 1.0, A['Qg'] >= 0.999))
        refA[key] = e
    R['refute_A'] = dict(strata=refA, s_B={s: item1[s]['train']['by_threshold'] for s in SETS},
                         test_sat={s: item1[s]['test']['by_threshold'] for s in SETS})

    # ---------------------------------------------------------------- B: percentile interpolation
    refB = dict(s_B={s: item1[s]['train']['by_method'] for s in SETS},
                test_sat={s: item1[s]['test']['by_method'] for s in SETS}, pairs={})
    for tag, s in ALLP:
        key = f'{tag}|{s}'
        L = FR[key]
        e = {}
        g_lin = np.array([r['ps1_method']['linear'] - r['ps0']['rint'] for r in L])
        for m in METHODS:
            gm = np.array([r['ps1_method'][m] - r['ps0']['rint'] for r in L])
            satm = np.array([r['Qg'][m] for r in L]) >= THR
            ss = strata_summary(gm, satm)
            e[m] = dict(gain=float(gm.mean()), max_abs_frame_diff_vs_linear=float(np.max(np.abs(gm - g_lin))),
                        n_p_gt1=int(sum(r['p'][m] > 1 for r in L)),
                        max_abs_p_diff_vs_linear=float(max(abs(r['p'][m] - r['p']['linear']) for r in L)),
                        n_sat=ss['n_sat'], mean_sat=ss['mean_sat'], mean_non=ss['mean_non'])
        refB['pairs'][key] = e
    R['refute_B'] = refB

    # ---------------------------------------------------------------- C: 8-bit quantiser
    refC = {}
    for tag, s in ALLP:
        key = f'{tag}|{s}'
        L = FR[key]
        A = PA[key]
        e = {}
        for u in QUANTS:
            b = np.array([r['ps0'][u] for r in L])
            a = np.array([r['ps1'][u] for r in L])
            gg = a - b
            ss = strata_summary(gg, A['sat'])
            e[u] = dict(psnr_before=float(b.mean()), psnr_after=float(a.mean()), gain=float(gg.mean()),
                        n_frames_sign_differs_from_rint=int((np.sign(gg) != np.sign(A['gain'])).sum()),
                        mean_sat=ss['mean_sat'], mean_non=ss['mean_non'])
        b = np.array([r['ps0_trunc_naiveGT'] for r in L])
        a = np.array([r['ps1_trunc_naiveGT'] for r in L])
        ss = strata_summary(a - b, A['sat'])
        e['trunc_naiveGT'] = dict(psnr_before=float(b.mean()), psnr_after=float(a.mean()), gain=float((a - b).mean()),
                                  n_frames_sign_differs_from_rint=int((np.sign(a - b) != np.sign(A['gain'])).sum()),
                                  mean_sat=ss['mean_sat'], mean_non=ss['mean_non'])
        e['sign_flip_trunc_vs_rint'] = bool(np.sign(e['trunc']['gain']) != np.sign(e['rint']['gain']))
        e['sign_flip_truncNaive_vs_rint'] = bool(np.sign(e['trunc_naiveGT']['gain']) != np.sign(e['rint']['gain']))
        refC[key] = e
    R['refute_C'] = refC

    # ---------------------------------------------------------------- D: pairing
    refD = {}
    rngD = np.random.default_rng(MY_SEED + 1)

    def col(L, k):
        return np.array([r.get(k, np.nan) for r in L], float)
    for tag, s in ALLP:
        key = f'{tag}|{s}'
        L = FR[key]
        n = len(L)
        cm, cs, cs2 = col(L, 'corr_y_g'), col(L, 'corr_y_gnext'), col(L, 'corr_y_gnext2')
        ci, cin, cin2 = col(L, 'corr_y_in'), col(L, 'corr_y_innext'), col(L, 'corr_y_innext2')
        cig, cign, cign2 = col(L, 'corr_in_g'), col(L, 'corr_in_gnext'), col(L, 'corr_in_gnext2')
        hp, hpn = col(L, 'corr_hp_y_in'), col(L, 'corr_hp_y_innext')
        pick = np.sort(rngD.choice(n, size=min(10, n), replace=False))
        # full assignment check on thumbnails: output i against every reference of the test set
        Xy = unit_rows([r['thumb'] for r in L])
        gl = sorted(GT[(s, 'test')], key=lambda r: r['name'])
        assert [r['name'] for r in gl] == [r['name'] for r in L]
        Xg = unit_rows([r['thumb'] for r in gl])
        Cm = Xy @ Xg.T
        am = Cm.argmax(1)
        sha = [r['sha_pix'] for r in gl]
        lab = clusters[s]['labels_0.9']
        nxt_same_ref = np.array([sha[i] == sha[(i + 1) % n] for i in range(n)])
        nxt_same_scene = np.array([lab[i] == lab[(i + 1) % n] for i in range(n)])
        # input list aligned
        pre = SETS[s]['test_in_prefix']
        im = {r['name']: r for r in IN[(s, 'test')]}
        Xi = unit_rows([im[pre + r['name']]['thumb'] for r in L])
        Ci = Xy @ Xi.T
        Cig = Xi @ Xg.T
        dg = np.arange(n)
        refD[key] = dict(
            n=n, random10_idx=pick.tolist(), random10_names=[L[i]['name'] for i in pick],
            random10_corr_matched=cm[pick].tolist(), random10_corr_shifted1=cs[pick].tolist(),
            random10_corr_shifted_other_scene=cs2[pick].tolist(),
            random10_mean_matched=float(cm[pick].mean()), random10_mean_shifted1=float(np.nanmean(cs[pick])),
            random10_mean_shifted_other_scene=float(np.nanmean(cs2[pick])),
            random10_n_matched_gt_shifted1=int((cm[pick] > cs[pick] + 1e-9).sum()),
            random10_n_matched_eq_shifted1=int((np.abs(cm[pick] - cs[pick]) <= 1e-9).sum()),
            random10_n_matched_gt_other_scene=int((cm[pick] > cs2[pick] + 1e-9).sum()),
            random10_n_next_is_identical_reference=int(nxt_same_ref[pick].sum()),
            all_mean_matched=float(cm.mean()), all_min_matched=float(cm.min()),
            all_mean_shifted1=float(np.nanmean(cs)), all_mean_shifted_other_scene=float(np.nanmean(cs2)),
            all_max_shifted_other_scene=float(np.nanmax(cs2)),
            all_n_matched_gt_shifted1=int((cm > cs + 1e-9).sum()), all_n_matched_eq_shifted1=int((np.abs(cm - cs) <= 1e-9).sum()),
            all_n_matched_gt_other_scene=int((cm > cs2 + 1e-9).sum()),
            n_next_identical_reference=int(nxt_same_ref.sum()), n_next_same_scene=int(nxt_same_scene.sum()),
            thumb_argmax_is_matched_or_identical_ref=int(sum(sha[am[i]] == sha[i] for i in range(n))),
            thumb_argmax_same_scene=int(sum(lab[am[i]] == lab[i] for i in range(n))),
            out_vs_input_mean_matched=float(np.nanmean(ci)), out_vs_input_mean_shifted1=float(np.nanmean(cin)),
            out_vs_input_mean_other_scene=float(np.nanmean(cin2)),
            out_vs_input_n_matched_gt_other_scene=int((ci > cin2).sum()),
            out_vs_input_thumb_argmax_same_scene=int(sum(lab[j] == lab[i] for i, j in enumerate(Ci.argmax(1)))),
            out_vs_input_thumb_argmax_exact=int((Ci.argmax(1) == dg).sum()),
            hp_out_vs_input_mean_matched=float(np.nanmean(hp)), hp_out_vs_input_mean_shifted1=float(np.nanmean(hpn)),
            hp_out_vs_input_n_matched_gt_shifted1=int((hp > hpn).sum()),
            hp_out_vs_input_min_margin=float(np.nanmin(hp - hpn)),
            input_vs_gt_mean_matched=float(np.nanmean(cig)), input_vs_gt_mean_shifted1=float(np.nanmean(cign)),
            input_vs_gt_mean_other_scene=float(np.nanmean(cign2)),
            input_vs_gt_n_matched_gt_other_scene=int((cig > cign2).sum()),
            input_vs_gt_thumb_argmax_same_scene=int(sum(lab[j] == lab[i] for i, j in enumerate(Cig.argmax(1)))),
        )
        e = refD[key]
        log(f"D {key}: rand10 matched {e['random10_mean_matched']:.3f} shift1 {e['random10_mean_shifted1']:.3f} "
            f"other-scene {e['random10_mean_shifted_other_scene']:.3f} | all matched>other-scene {e['all_n_matched_gt_other_scene']}/{n} "
            f"| next identical ref {e['n_next_identical_reference']} | thumb argmax same scene {e['thumb_argmax_same_scene']}/{n} "
            f"| hp out-in matched>shift1 {e['hp_out_vs_input_n_matched_gt_shifted1']}/{n} (mean {e['hp_out_vs_input_mean_matched']:.3f} vs {e['hp_out_vs_input_mean_shifted1']:.3f}) "
            f"| in-gt matched>other-scene {e['input_vs_gt_n_matched_gt_other_scene']}/{n}")
    R['refute_D'] = refD

    # ---------------------------------------------------------------- E: leakage (content hashes, near duplicates)
    refE = {}
    for s in SETS:
        tr, te = GT[(s, 'train')], GT[(s, 'test')]
        trp = {}
        for r in tr:
            trp.setdefault(r['sha_pix'], []).append(r['name'])
        trf = set(r['sha_file'] for r in tr)
        dup = [(r['name'], trp[r['sha_pix']]) for r in te if r['sha_pix'] in trp]
        itr, ite = IN[(s, 'train')], IN[(s, 'test')]
        itp = {}
        for r in itr:
            itp.setdefault(r['sha_pix'], []).append(r['name'])
        dupi = [(r['name'], itp[r['sha_pix']]) for r in ite if r['sha_pix'] in itp]
        Xte = unit_rows([r['thumb'] for r in te])
        Xtr = unit_rows([r['thumb'] for r in tr])
        C = Xte @ Xtr.T
        mx = C.max(1)
        amx = C.argmax(1)
        # mean abs difference of 64x64 thumbs (0..255) to the nearest train reference
        Tte = np.stack([r['thumb'] for r in te]).reshape(len(te), -1)
        Ttr = np.stack([r['thumb'] for r in tr]).reshape(len(tr), -1)
        mad_nn = np.array([np.abs(Tte[i] - Ttr[amx[i]]).mean() for i in range(len(te))])
        refE[s] = dict(
            n_train=len(tr), n_test=len(te),
            n_test_gt_pixelhash_in_train=len(dup), examples=dup[:10],
            n_test_gt_filehash_in_train=int(sum(r['sha_file'] in trf for r in te)),
            n_test_input_pixelhash_in_train=len(dupi), examples_input=dupi[:10],
            n_dup_within_train_gt=int(len(tr) - len(trp)), n_dup_within_test_gt=int(len(te) - len(set(r['sha_pix'] for r in te))),
            n_dup_within_train_input=int(len(itr) - len(itp)),
            n_dup_within_test_input=int(len(ite) - len(set(r['sha_pix'] for r in ite))),
            near_dup_test_gt_vs_train_gt={f'corr>{t}': int((mx > t).sum()) for t in (0.90, 0.95, 0.98, 0.995)},
            near_dup_thumb_mad_lt={f'{t}': int((mad_nn < t).sum()) for t in (1, 2, 5)},
            nn_corr_quantiles={q: float(np.percentile(mx, q)) for q in (0, 25, 50, 75, 90, 100)},
            top5_nearest=[(te[i]['name'], tr[amx[i]]['name'], float(mx[i]), float(mad_nn[i])) for i in np.argsort(-mx)[:5]],
        )
        log(f"E {s}: test GT pixel-hash in train {len(dup)}/{len(te)}, input {len(dupi)}; near-dup {refE[s]['near_dup_test_gt_vs_train_gt']}")
    # cross-benchmark overlap LOLv1 <-> LOLv2-real (reference pixel hashes)
    cross = {}
    for a_s, a_split in (('LOLv1', 'train'), ('LOLv1', 'test')):
        for b_s, b_split in (('LOLv2real', 'train'), ('LOLv2real', 'test'), ('LOLv2syn', 'train'), ('LOLv2syn', 'test')):
            hb = set(r['sha_pix'] for r in GT[(b_s, b_split)])
            cross[f'{a_s}_{a_split}_in_{b_s}_{b_split}'] = int(sum(r['sha_pix'] in hb for r in GT[(a_s, a_split)]))
    # near-duplicate version of the same question (thumb correlation > 0.98)
    for a_s, a_split in (('LOLv1', 'train'), ('LOLv1', 'test')):
        for b_s, b_split in (('LOLv2real', 'train'), ('LOLv2real', 'test')):
            Xa = unit_rows([r['thumb'] for r in GT[(a_s, a_split)]])
            Xb = unit_rows([r['thumb'] for r in GT[(b_s, b_split)]])
            cross[f'near0.98_{a_s}_{a_split}_in_{b_s}_{b_split}'] = int(((Xa @ Xb.T).max(1) > 0.98).sum())
    for b_split in ('train', 'test'):
        Xa = unit_rows([r['thumb'] for r in GT[('LOLv2real', 'test')]])
        Xb = unit_rows([r['thumb'] for r in GT[('LOLv1', b_split)]])
        cross[f'near0.98_LOLv2real_test_in_LOLv1_{b_split}'] = int(((Xa @ Xb.T).max(1) > 0.98).sum())
        hb = set(r['sha_pix'] for r in GT[('LOLv1', b_split)])
        cross[f'LOLv2real_test_in_LOLv1_{b_split}'] = int(sum(r['sha_pix'] in hb for r in GT[('LOLv2real', 'test')]))
    refE['cross_benchmark'] = cross
    log('E cross', cross)
    R['refute_E'] = refE

    # ---------------------------------------------------------------- F: old caches
    refF = {}
    for od, (s, tag) in OLD_DIRS.items():
        key = f'old|{od}'
        if any('error' in r for r in FR[key]):
            refF[od] = dict(error='shape mismatch in old cache')
            continue
        A = arrays(key)
        g = A['gain']
        e = dict(set=s, new_tag=tag, n=len(g), psnr_before=float(A['ps0'].mean()), psnr_after=float(A['ps1'].mean()),
                 gain=float(g.mean()), gain_ci=boot_mean_ci(g, rng), n_p_gt1=int((A['p'] > 1).sum()),
                 psnr_before_bgr=float(np.mean([r['ps0_bgr'] for r in FR[key]])),
                 a_std_ddof1=float(A['a'].std(ddof=1)),
                 strata=strata_summary(g, A['sat']))
        if tag is not None:
            N = PA[f'{tag}|{s}']
            assert N['names'] == A['names']
            L = FR[key]
            e['new'] = dict(psnr_before=float(N['ps0'].mean()), psnr_after=float(N['ps1'].mean()), gain=float(N['gain'].mean()),
                            strata=strata_summary(N['gain'], N['sat']))
            e['delta_gain_old_minus_new'] = e['gain'] - e['new']['gain']
            e['delta_psnr_before_old_minus_new'] = e['psnr_before'] - e['new']['psnr_before']
            e['delta_mean_sat'] = (e['strata']['mean_sat'] - e['new']['strata']['mean_sat']) if e['strata']['mean_sat'] is not None else None
            e['delta_mean_non'] = (e['strata']['mean_non'] - e['new']['strata']['mean_non']) if e['strata']['mean_non'] is not None else None
            e['max_abs_frame_gain_diff'] = float(np.max(np.abs(g - N['gain'])))
            e['max_abs_frame_psnr0_diff'] = float(np.max(np.abs(A['ps0'] - N['ps0'])))
            e['max_abs_frame_p_diff'] = float(np.max(np.abs(A['p'] - N['p'])))
            e['max_abs_frame_a_diff'] = float(np.max(np.abs(A['a'] - N['a'])))
            e['pix_max_abs_diff'] = float(max(r['d_max'] for r in L))
            e['pix_mean_abs_diff'] = float(np.mean([r['d_mean'] for r in L]))
            e['n_pix_gt_0p01'] = int(sum(r['d_n_gt_0p01'] for r in L))
            e['n_pix_gt_0p1'] = int(sum(r['d_n_gt_0p1'] for r in L))
            e['n_pix_gt_0p5'] = int(sum(r['d_n_gt_0p5'] for r in L))
            e['n_values_total'] = int(sum(int(np.prod(r['yshape'])) for r in L))
            e['n_frames_with_dmax_gt_0p1'] = int(sum(r['d_max'] > 0.1 for r in L))
            e['n_8bit_values_differ'] = int(sum(r['d_n_8bit_diff'] for r in L))
            e['min_psnr8_new_vs_old'] = float(min(r['d_psnr8_new_vs_old'] for r in L))
            e['worst_frames'] = [(r['name'], r['d_max'], r['d_n_gt_0p1']) for r in sorted(L, key=lambda r: -r['d_max'])[:5]]
        e['frames'] = dict(names=A['names'], gain=A['gain'], sat=A['sat'], p=A['p'], a=A['a'])
        refF[od] = e
        log(f"F {od}: before {e['psnr_before']:.4f} gain {e['gain']:+.4f} sat {e['strata']['mean_sat']} non {e['strata']['mean_non']}"
            + (f" | new gain {e['new']['gain']:+.4f} d_gain {e['delta_gain_old_minus_new']:+.5f} pixmax {e['pix_max_abs_diff']:.3f} n>0.1 {e['n_pix_gt_0p1']}" if tag else ''))
    # CIDNet LOLv2-real: is the rule simply undoing the author's alpha (global output multiplier 0.80)?
    try:
        A80, A100 = arrays('old|LOLv2_real_cid_bestPSNR_a0.80'), arrays('old|LOLv2_real_cid_bestPSNR_a1.00')
        N80 = PA['cid|LOLv2real']
        refF['cid_alpha_check'] = dict(
            new_n_p_eq_1p25=int((np.abs(N80['p'] - 1.25) < 1e-6).sum()),
            new_n_Qy_eq_0p8=int((np.abs(N80['Qy'] - 0.8) < 1e-6).sum()),
            new_max_y=float(max(r['ymax'] for r in FR['cid|LOLv2real'])),
            old_n_p_eq_1p25=int((np.abs(A80['p'] - 1.25) < 1e-6).sum()),
            a080_after_anchor=float(A80['ps1'].mean()), a100_before_anchor=float(A100['ps0'].mean()),
            a080_before_anchor=float(A80['ps0'].mean()),
            max_abs_frame_diff_a080after_vs_a100before=float(np.max(np.abs(A80['ps1'] - A100['ps0']))),
            n_frames_within_0p01dB=int((np.abs(A80['ps1'] - A100['ps0']) < 0.01).sum()),
            a100_n_p_gt1=int((A100['p'] > 1).sum()), a100_gain=float(A100['gain'].mean()))
        log('F alpha check', refF['cid_alpha_check'])
    except Exception as ex:  # pragma: no cover
        refF['cid_alpha_check'] = dict(error=repr(ex))
    R['refute_F'] = refF

    # ---------------------------------------------------------------- G: dependence on extremes
    refG = {}
    for tag, s in ALLP:
        key = f'{tag}|{s}'
        A = PA[key]
        g, sat = A['gain'], A['sat']
        gs, gn = np.sort(g[sat]), np.sort(g[~sat])
        e = dict(n_sat=len(gs), n_non=len(gn))
        if len(gs) and len(gn):
            e['mean_sat'] = float(gs.mean())
            e['mean_non'] = float(gn.mean())
            e['median_sat'] = float(np.median(gs))
            e['median_non'] = float(np.median(gn))
            if len(gn) > 5:
                e['mean_non_drop_worst5'] = float(gn[5:].mean())
                e['non_lt_sat_after_drop_worst5'] = bool(gn[5:].mean() < gs.mean())
            if len(gs) > 5:
                e['mean_sat_drop_best5'] = float(gs[:-5].mean())
                e['non_lt_sat_after_drop_best5_sat'] = bool(gn.mean() < gs[:-5].mean())
            if len(gn) > 5 and len(gs) > 5:
                e['non_lt_sat_after_both_drops'] = bool(gn[5:].mean() < gs[:-5].mean())
            e['worst5_non'] = gn[:5].tolist()
            e['best5_sat'] = gs[-5:].tolist()
            e['trim10pct_mean_sat'] = float(gs[int(0.1 * len(gs)):len(gs) - int(0.1 * len(gs))].mean()) if len(gs) >= 10 else None
            e['trim10pct_mean_non'] = float(gn[int(0.1 * len(gn)):len(gn) - int(0.1 * len(gn))].mean()) if len(gn) >= 10 else None
            try:
                from scipy.stats import mannwhitneyu
                u = mannwhitneyu(gs, gn, alternative='greater')
                e['mannwhitney_p_sat_gt_non'] = float(u.pvalue)
                e['prob_superiority'] = float(u.statistic / (len(gs) * len(gn)))
            except Exception:  # pragma: no cover
                pass
            e['frac_neg_sat'] = float((gs < 0).mean())
            e['frac_neg_non'] = float((gn < 0).mean())
            e['frac_pos_sat'] = float((gs > 0).mean())
            e['frac_pos_non'] = float((gn > 0).mean())
        refG[key] = e
    R['refute_G'] = refG

    # ---------------------------------------------------------------- H: saturation vs mean brightness
    refH = {}
    for tag, s in ALLP:
        key = f'{tag}|{s}'
        A = PA[key]
        g, qg, mg, sat = A['gain'], A['Qg'], A['g_mean'], A['sat']
        fr255 = np.array([r['g_frac255'] for r in FR[key]])
        e = dict(n=len(g),
                 rho_gain_Qg=spearman(g, qg), rho_gain_gmean=spearman(g, mg), rho_Qg_gmean=spearman(qg, mg),
                 rho_gain_sat=spearman(g, sat.astype(float)), rho_sat_gmean=spearman(sat.astype(float), mg),
                 rho_gain_frac255=spearman(g, fr255),
                 rho_gain_loga=spearman(g, np.log(A['a'])),
                 rho_gain_ymean=spearman(g, A['y_mean']),
                 rho_gain_ratio_gmean_ymean=spearman(g, mg / A['y_mean']),
                 partial_gain_Qg_given_gmean=partial_spearman(g, qg, mg),
                 partial_gain_gmean_given_Qg=partial_spearman(g, mg, qg),
                 partial_gain_sat_given_gmean=partial_spearman(g, sat.astype(float), mg) if 0 < sat.sum() < len(sat) else None,
                 partial_gain_gmean_given_sat=partial_spearman(g, mg, sat.astype(float)) if 0 < sat.sum() < len(sat) else None,
                 gmean_mean_sat=float(mg[sat].mean()) if sat.any() else None,
                 gmean_mean_non=float(mg[~sat].mean()) if (~sat).any() else None)
        if sat.sum() >= 5:
            e['rho_gain_gmean_within_sat'] = spearman(g[sat], mg[sat])
        if (~sat).sum() >= 5:
            e['rho_gain_gmean_within_non'] = spearman(g[~sat], mg[~sat])
            e['rho_gain_Qg_within_non'] = spearman(g[~sat], qg[~sat])
        # OLS gain ~ 1 + sat + g_mean, bootstrap CI of the sat coefficient
        if 5 <= sat.sum() <= len(sat) - 5:
            Xd = np.c_[np.ones(len(g)), sat.astype(float), mg]
            co = np.linalg.lstsq(Xd, g, rcond=None)[0]
            e['ols_coef_sat'] = float(co[1])
            e['ols_coef_gmean'] = float(co[2])
            e['raw_diff_sat_minus_non'] = float(g[sat].mean() - g[~sat].mean())
            bs = []
            for _ in range(4000):
                ix = rng.integers(0, len(g), len(g))
                if 2 <= sat[ix].sum() <= len(g) - 2:
                    bs.append(np.linalg.lstsq(Xd[ix], g[ix], rcond=None)[0][1])
            e['ols_coef_sat_ci'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            # brightness-matched comparison: split by median of g_mean, sat-vs-non difference inside each half
            med = np.median(mg)
            for nm, msk in (('dark_half', mg <= med), ('bright_half', mg > med)):
                a_, b_ = g[msk & sat], g[msk & ~sat]
                e[f'{nm}_n_sat'] = int(len(a_))
                e[f'{nm}_n_non'] = int(len(b_))
                e[f'{nm}_diff'] = float(a_.mean() - b_.mean()) if len(a_) and len(b_) else None
        refH[key] = e
        log(f"H {key}: rho(gain,Qg) {e['rho_gain_Qg']:.3f} rho(gain,gmean) {e['rho_gain_gmean']:.3f} rho(Qg,gmean) {e['rho_Qg_gmean']:.3f} "
            f"partial(gain,Qg|gmean) {e['partial_gain_Qg_given_gmean']:.3f} partial(gain,gmean|Qg) {e['partial_gain_gmean_given_Qg']:.3f}")
    R['refute_H'] = refH

    R['meta']['elapsed_s'] = round(time.time() - t0, 1)
    with open(OUT_JSON, 'w') as f:
        json.dump(clean(R), f, indent=1)
    log('wrote', os.path.basename(OUT_JSON), 'elapsed', R['meta']['elapsed_s'])


# ----------------------------------------------------------------------------- stage 2: comparison with the author's json
def main_compare():
    """Runs only after stage 1 has written OUT_JSON.  Opens the author's result files and compares."""
    M = json.load(open(OUT_JSON))
    J = json.load(open(AA + '/newbench_anchor.json'))
    P = json.load(open(AA + '/newbench_posthoc.json'))
    BN = {'LOLv1': 'LOLv1', 'LOLv2-real': 'LOLv2real', 'LOLv2-syn': 'LOLv2syn'}
    MN = {'Retinexformer': 'rf', 'CIDNet': 'cid', 'Zero-DCE++': 'zdce', 'URetinex-Net': 'uret'}
    TOL_DB, TOL_PCT, TOL_SD = 1e-3, 0.1, 1e-4
    rows = []

    def add(item, key, qty, theirs, mine, tol, note=''):
        if isinstance(theirs, bool) or isinstance(mine, bool):
            ok = (theirs == mine)
            d = None
        elif theirs is None or mine is None:
            ok, d = False, None
        else:
            d = float(mine) - float(theirs)
            ok = abs(d) <= tol
        rows.append(dict(item=item, key=key, qty=qty, theirs=theirs, mine=mine, diff=d, tol=tol, ok=bool(ok), note=note))

    def add_ci(item, key, qty, theirs, mine):
        w = abs(theirs[1] - theirs[0])
        tol = max(0.03, 0.04 * w)
        add(item, key, qty + ' lo', theirs[0], mine[0], tol, 'bootstrap, different seed')
        add(item, key, qty + ' hi', theirs[1], mine[1], tol, 'bootstrap, different seed')

    # ---- item 1
    for b, sname in BN.items():
        t, tt, m = J['s_B'][b], J['s_B_test_refs'][b], M['item1'][sname]
        add('1', b, 's_B (%)', t['sat_pct'], m['s_B'], TOL_PCT)
        add('1', b, 'n train refs', t['n'], m['train']['n'], 0)
        add('1', b, 'test ref sat (%)', tt['sat_pct'], m['test']['pct_sat'], TOL_PCT)
        add('1', b, 'n test refs', tt['n'], m['test']['n'], 0)
        for q in ('q_mean', 'q_median', 'q_min'):
            add('1x', b, f'train {q}', t[q], m['train'][q], 1e-6)
            add('1x', b, f'test {q}', tt[q], m['test'][q], 1e-6)
    add('1x', 'meta', 'sat threshold', J['sat_threshold'], M['meta']['thr'], 0)
    add('1x', 'meta', 'q', J['q'], M['meta']['q_level'], 0)

    # ---- item 2
    def cmp_entry(item, key, m, S, with_flags=True):
        st = S['strata']
        add(item, key, 'n', m['n'], S['n'], 0)
        add(item, key, 'PSNR before', m['base'], S['psnr_before'], TOL_DB)
        add(item, key, 'PSNR after', m['anchored'], S['psnr_after'], TOL_DB)
        add(item, key, 'gain', m['gain'], S['gain'], TOL_DB)
        add(item, key, 'n sat', m['n_ref_sat'], st['n_sat'], 0)
        add(item, key, 'n non-sat', m['n_ref_unsat'], st['n_non'], 0)
        add(item, key, 'mean gain sat', m['gain_ref_sat'], st['mean_sat'], TOL_DB)
        add(item, key, 'mean gain non-sat', m['gain_ref_unsat'], st['mean_non'], TOL_DB)
        add(item, key, 'n frames p>1 (theirs: n_acting)', m['n_acting'], S['n_p_gt1'], 0)
        add_ci(item, key, 'gain CI', m['ci'], S['gain_ci'])
        x = item + 'x'
        add(x, key, 'sat minus non-sat', m['sat_minus_unsat'], st['diff'], TOL_DB)
        add_ci(x, key, 'sat mean CI', m['ci_ref_sat'], st['mean_sat_ci_within'])
        add_ci(x, key, 'non-sat mean CI', m['ci_ref_unsat'], st['mean_non_ci_within'])
        if 'diff_ci' in S['strata_boot']:
            add_ci(x, key, 'sat-non diff CI', m['sat_minus_unsat_ci'], S['strata_boot']['diff_ci'])
        add(x, key, 'improved (gain>0)', m['improved'], S['n_gain_pos'], 0)
        add(x, key, 'worst frame gain', m['worst'], S['gain_min'], TOL_DB)
        add(x, key, 'oracle gain', m['oracle_gain'], S['oracle_gain'], TOL_DB)
        add(x, key, 'a* mean', m['a_mean'], S['a_mean'], TOL_SD)
        add(x, key, 'a* sd (ddof0)', m['a_sd'], S['a_std_ddof0'], TOL_SD)
        add(x, key, 'mean p (acting)', m['mean_p_acting'], S['mean_p_acting'], TOL_SD)
        add(x, key, 'spearman acting (T3)', m['spearman_acting'], S['T3'].get('rho'), 1e-6)
        if 'rho_ci' in S['T3']:
            add_ci(x, key, 'spearman acting CI', m['spearman_acting_ci'], S['T3']['rho_ci'])
        add(x, key, 'spearman all', m['spearman_all'], S['spearman_all'], 1e-6)
        add(x, key, 'pearson acting', m['pearson_acting'], S.get('pearson_acting'), 1e-5)
        add(x, key, 'direction ok acting', m['direction_ok_acting'], S.get('direction_ok_acting'), 0)
        if with_flags:
            add(x, key, 'T1 ok', m['T1_ok'], S['T1']['hit'], 0)
            add(x, key, 'T2a ok', m['T2a_ok'], st['T2a'], 0)
            if 'T2b_ok' in m:
                add(x, key, 'T2b ok', m['T2b_ok'], st['T2b'], 0)
            add(x, key, 'T3 ok', m['T3_ok'], bool(S['T3'].get('rho', float('nan')) > 0), 0)
    for m in J['main']:
        key = f"{MN[m['model']]}|{BN[m['bench']]}"
        cmp_entry('2', key, m, M['item2'][key])
        # per-frame
        fk = f"{m['bench']}|{m['model']}"
        F = {f['id']: f for f in J['frames'][fk]}
        mf = M['item2'][key]['frames']
        names = mf['names']
        add('2f', key, 'frame ids identical', sorted(F) == sorted(names), True, 0)
        for theirs_k, mine_k, tol in (('base', 'ps0', TOL_DB), ('anc', 'ps1', TOL_DB), ('gain', 'gain', TOL_DB),
                                      ('p', 'p', 1e-5), ('a', 'a', 1e-5), ('qy', 'Qy', 1e-5), ('qg', 'Qg', 1e-6)):
            d = max(abs(F[n][theirs_k] - mf[mine_k][i]) for i, n in enumerate(names))
            add('2f', key, f'max |frame diff| {theirs_k}', 0.0, d, tol)
        add('2f', key, 'n frames with different sat flag', 0, int(sum(bool(F[n]['ref_sat']) != bool(mf['sat'][i]) for i, n in enumerate(names))), 0)

    # ---- item 3 (post hoc, LOLv1, same models)
    for name, e in P['lolv1_same_models'].items():
        key = f'{MN[name]}|LOLv1'
        cmp_entry('3', key, e, M['item3'][key], with_flags=False)

    # ---- item 4 (T5)
    for t in J['T5']:
        if t.get('source') != 'new':
            continue
        key = f"{MN[t['model']]}|{BN[t['bench']]}"
        e = M['item4'][key]
        add('4', key, 'n train', t['n_train'], e['n_train'], 0)
        add('4', key, 'n test', t['n_test'], e['n_test_mine'], 0)
        add('4', key, 'sd train (npz, ddof0)', t['sd_train'], e['train_std_npz_ddof0'], TOL_SD)
        add('4', key, 'sd test (recomputed from outputs, ddof0)', t['sd_test'], e['test_std_mine_ddof0'], TOL_SD)
        add('4', key, 'sd test (npz, ddof0)', t['sd_test'], e['test_std_npz_ddof0'], TOL_SD)
        add('4', key, 'train < test', t['T5_ok'], e['train_lt_test_ddof0'], 0)
        add('4x', key, 'mean a* train', t['mean_train'], e['train_mean_a'], TOL_SD)
        add('4x', key, 'mean a* test', t['mean_test'], e['test_mean_a'], TOL_SD)
        add('4x', key, 'sd log a* train (ddof0)', t['sdlog_train'], e['train_std_log_ddof0'], TOL_SD)
        add('4x', key, 'sd log a* test (ddof0)', t['sdlog_test'], e['test_std_log_ddof0'], TOL_SD)
        add('4x', key, 'ratio test/train', t['ratio_test_over_train'], e['test_std_mine_ddof0'] / e['train_std_npz_ddof0'], 1e-3)
    add('4', 'count', 'T5 pairs with train<test (of 7)', J['T5_count'][0], int(sum(M['item4'][k]['train_lt_test_ddof0'] for k in M['item4'])), 0)

    # ---- counts
    add('2', 'count', 'T1 hits (of 6)', J['T1_count'][0], M['T1_hits_main'], 0)
    add('2', 'count', 'T2a ok (of 6)', J['T2a_count'][0], int(sum(bool(v) for v in M['T2a_main'].values())), 0)
    add('2', 'count', 'T2b ok (of 4)', J['T2b_count'][0], int(sum(bool(v) for v in M['T2b_main_gt_trained'].values())), 0)
    add('2', 'count', 'T3 ok (of 6)', J['T3_count'][0], int(sum(M['item2'][k]['T3'].get('rho', -1) > 0 for k in M['item2'])), 0)

    # ---- secondary variants (old caches)
    SEC = {('LOLv2-real', 'CIDNet best_PSNR alpha1.00'): 'LOLv2_real_cid_bestPSNR_a1.00',
           ('LOLv2-real', 'CIDNet best_SSIM alpha0.82'): 'LOLv2_real_cid_bestSSIM_a0.82',
           ('LOLv2-real', 'CIDNet best_SSIM alpha1.00'): 'LOLv2_real_cid_bestSSIM_a1.00',
           ('LOLv2-real', 'CIDNet w_perc alpha0.84'): 'LOLv2_real_cid_wperc_a0.84',
           ('LOLv2-real', 'CIDNet w_perc alpha1.00'): 'LOLv2_real_cid_wperc_a1.00',
           ('LOLv2-syn', 'CIDNet w_perc'): 'LOLv2_syn_cid_wperc'}
    for m in J['secondary']:
        od = SEC[(m['bench'], m['model'])]
        e = M['refute_F'][od]
        add('sec', od, 'PSNR before', m['base'], e['psnr_before'], TOL_DB)
        add('sec', od, 'PSNR after', m['anchored'], e['psnr_after'], TOL_DB)
        add('sec', od, 'gain', m['gain'], e['gain'], TOL_DB)
        add('sec', od, 'mean gain sat', m['gain_ref_sat'], e['strata']['mean_sat'], TOL_DB)
        add('sec', od, 'mean gain non-sat', m['gain_ref_unsat'], e['strata']['mean_non'], TOL_DB)
        add('sec', od, 'n acting', m['n_acting'], e['n_p_gt1'], 0)

    # ---- harness numbers
    H = J['harness']
    for hk, od, key in (('real_rf', 'LOLv2_real_rf', 'rf|LOLv2real'), ('real_cid_bestPSNR_a0.80', 'LOLv2_real_cid_bestPSNR_a0.80', 'cid|LOLv2real'),
                        ('syn_rf', 'LOLv2_syn_rf', 'rf|LOLv2syn'), ('syn_cid_woperc', 'LOLv2_syn_cid_woperc', 'cid|LOLv2syn')):
        add('har', hk, 'expect_psnr_round vs my PSNR on the 260905 cache', H[hk]['expect_psnr_round'], M['refute_F'][od]['psnr_before'], TOL_DB)
        add('har', hk, 'max abs pixel diff new vs cache', H[hk]['max_abs_diff_vs_260905_cache'], M['refute_F'][od]['pix_max_abs_diff'], 1e-6)

    # ---- post hoc extras
    add('ph', 'pooled', 'loss_share_unsat_refs (= net non-sat sum / net total sum)', P['loss_share_unsat_refs'],
        M['loss_share_main_pooled']['ratio_net_non_over_all'], 1e-4)
    for fk, e in P['spearman_by_ref_sat'].items():
        b, mo = fk.split('|')
        key = f'{MN[mo]}|{BN[b]}'
        ao = M['item2'][key]['acting_only']
        for th, mi in (('ref_sat', 'sat'), ('ref_unsat', 'non')):
            add('ph', key, f'{th} n acting', e[th]['n'], ao[mi]['n_acting'], 0)
            add('ph', key, f'{th} rho acting', e[th]['rho'], ao[mi].get('rho_logp_loga_acting'), 1e-6)
            add('ph', key, f'{th} frac a*>1', e[th]['frac_a_gt1'], ao[mi].get('frac_a_gt1_acting'), 1e-6)
    for e in P['same_models_vs_sB']:
        sname = BN[e['bench']]
        add('ph', e['bench'], 's_B in same_models_vs_sB', e['s_B'], M['item1'][sname]['s_B'], TOL_PCT)
        for mo, v in e['gain'].items():
            key = f'{MN[mo]}|{sname}'
            S = M['item2'].get(key) or M['item3'].get(key)
            add('ph', key, 'gain in same_models_vs_sB', v, S['gain'], TOL_DB)
    for e in J['T4']:
        if e['source'] != 'new':
            continue
        sname = BN[e['bench']]
        mine = float(np.mean([M['item2'][f'{MN[mo]}|{sname}']['gain'] for mo in e['gains']]))
        add('T4', e['bench'], 'mean gain of reference-trained models', e['mean'], mine, TOL_DB)

    n_bad = sum(not r['ok'] for r in rows)
    out = dict(n_rows=len(rows), n_fail=n_bad, tolerances=dict(psnr_gain_db=TOL_DB, pct=TOL_PCT, sd=TOL_SD), rows=rows)
    with open(AUD + '/audit_newbench_compare.json', 'w') as f:
        json.dump(clean(out), f, indent=1)

    def fmt(v):
        if isinstance(v, bool) or v is None:
            return str(v)
        if isinstance(v, int):
            return str(v)
        return f'{v:.6f}'
    print(f'rows {len(rows)}  failures {n_bad}')
    cur = None
    for r in rows:
        if r['item'] != cur:
            cur = r['item']
            print(f'--- item {cur}')
        d = '' if r['diff'] is None else f"{r['diff']:+.2e}"
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['key']:<34} {r['qty']:<52} theirs {fmt(r['theirs']):>12} mine {fmt(r['mine']):>12} diff {d:>10} tol {r['tol']:g}")


# ----------------------------------------------------------------------------- stage 3: further refutation attempts
def main_extras():
    """Uses only the stage-1 json (per-frame values).  Scene-level view of LOLv2-real, ordering of benchmark means."""
    M = json.load(open(OUT_JSON))
    rng = np.random.default_rng(MY_SEED + 11)
    X = {}

    # ---- scene-level stratification on LOLv2-real (100 frames share 43 distinct reference images)
    lab = np.array(M['scene_clusters']['LOLv2real']['labels_0.95'])
    sc = {}
    for key in ('rf|LOLv2real', 'cid|LOLv2real', 'zdce|LOLv2real'):
        fr = M['item2'][key]['frames']
        g = np.array(fr['gain'])
        sat = np.array(fr['sat'], bool)
        ks = np.unique(lab)
        gm = np.array([g[lab == k].mean() for k in ks])
        ss = np.array([sat[lab == k].mean() for k in ks])
        assert set(np.unique(ss)) <= {0.0, 1.0}          # the flag is constant inside a scene
        ss = ss > 0.5
        from scipy.stats import mannwhitneyu
        u = mannwhitneyu(gm[ss], gm[~ss], alternative='greater')
        e = dict(n_scenes=int(len(ks)), n_scenes_sat=int(ss.sum()), n_scenes_non=int((~ss).sum()),
                 scene_mean_sat=float(gm[ss].mean()), scene_mean_non=float(gm[~ss].mean()),
                 scene_median_sat=float(np.median(gm[ss])), scene_median_non=float(np.median(gm[~ss])),
                 n_sat_scenes_negative=int((gm[ss] < 0).sum()), n_non_scenes_negative=int((gm[~ss] < 0).sum()),
                 mannwhitney_p=float(u.pvalue),
                 frames_per_scene_min_max=[int(np.bincount(lab).min()), int(np.bincount(lab).max())])
        # scene bootstrap of the scene-mean difference
        B = BOOT_B
        i1 = rng.integers(0, ss.sum(), size=(B, ss.sum()))
        i2 = rng.integers(0, (~ss).sum(), size=(B, (~ss).sum()))
        d = gm[ss][i1].mean(1) - gm[~ss][i2].mean(1)
        e['scene_mean_diff'] = float(gm[ss].mean() - gm[~ss].mean())
        e['scene_mean_diff_ci'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
        sm = gm[ss][i1].mean(1)
        e['scene_mean_sat_ci'] = [float(np.percentile(sm, 2.5)), float(np.percentile(sm, 97.5))]
        sc[key] = e
    X['scene_level_LOLv2real'] = sc

    # ---- ordering of benchmark means (T4-type statement), reference-trained models rf and cid
    def frames(key):
        S = M['item2'].get(key) or M['item3'].get(key)
        return np.array(S['frames']['gain'])
    per = {s: dict(rf=frames(f'rf|{s}'), cid=frames(f'cid|{s}')) for s in ('LOLv2real', 'LOLv1', 'LOLv2syn')}
    per['LOLv2real']['cid_a100'] = np.array(M['refute_F']['LOLv2_real_cid_bestPSNR_a1.00']['frames']['gain'])
    sB = {s: M['item1'][s]['s_B'] for s in per}
    sB_unique = {s: M['item1'][s]['train']['pct_sat_unique_images'] for s in per}
    sT = {s: M['item1'][s]['test']['pct_sat'] for s in per}
    means = {s: dict(rf=float(per[s]['rf'].mean()), cid=float(per[s]['cid'].mean()),
                     both=float((per[s]['rf'].mean() + per[s]['cid'].mean()) / 2)) for s in per}
    means['LOLv2real']['cid_a100'] = float(per['LOLv2real']['cid_a100'].mean())
    means['LOLv2real']['both_a100'] = float((per['LOLv2real']['rf'].mean() + per['LOLv2real']['cid_a100'].mean()) / 2)

    def monotone(order, vals):
        v = [vals[s] for s in order]
        return bool(all(v[i] < v[i + 1] for i in range(len(v) - 1)))
    ord_train = sorted(per, key=lambda s: sB[s])
    ord_test = sorted(per, key=lambda s: sT[s])
    t4 = dict(s_B_train=sB, s_B_train_unique=sB_unique, sat_rate_test=sT, means=means,
              order_by_train_sB=ord_train, order_by_test_sat=ord_test,
              monotone_by_train_sB={m: monotone(ord_train, {s: means[s][m] for s in per}) for m in ('rf', 'cid', 'both')},
              monotone_by_test_sat={m: monotone(ord_test, {s: means[s][m] for s in per}) for m in ('rf', 'cid', 'both')})
    # bootstrap probability that the ordering by train s_B holds (frames resampled; scenes for LOLv2-real)
    B = BOOT_B

    def boot_means(s, which):
        g = per[s][which]
        if s == 'LOLv2real':
            ks = np.unique(lab)
            sums = np.array([g[lab == k].sum() for k in ks])
            cnts = np.array([(lab == k).sum() for k in ks], float)
            ix = rng.integers(0, len(ks), size=(B, len(ks)))
            return sums[ix].sum(1) / cnts[ix].sum(1)
        ix = rng.integers(0, len(g), size=(B, len(g)))
        return g[ix].mean(1)

    def boot_joint(s, a, b):
        ga, gb = per[s][a], per[s][b]
        g = (ga + gb) / 2.0
        if s == 'LOLv2real':
            ks = np.unique(lab)
            sums = np.array([g[lab == k].sum() for k in ks])
            cnts = np.array([(lab == k).sum() for k in ks], float)
            ix = rng.integers(0, len(ks), size=(B, len(ks)))
            return sums[ix].sum(1) / cnts[ix].sum(1)
        ix = rng.integers(0, len(g), size=(B, len(g)))
        return g[ix].mean(1)
    pr = {}
    for name, getter in (('rf', lambda s: boot_means(s, 'rf')), ('cid', lambda s: boot_means(s, 'cid')),
                         ('both', lambda s: boot_joint(s, 'rf', 'cid'))):
        bm = {s: getter(s) for s in per}
        pr[name] = dict(P_real_lt_v1=float((bm['LOLv2real'] < bm['LOLv1']).mean()),
                        P_v1_lt_syn=float((bm['LOLv1'] < bm['LOLv2syn']).mean()),
                        P_monotone=float(((bm['LOLv2real'] < bm['LOLv1']) & (bm['LOLv1'] < bm['LOLv2syn'])).mean()))
    bm = {'LOLv2real': boot_joint('LOLv2real', 'rf', 'cid_a100'), 'LOLv1': boot_joint('LOLv1', 'rf', 'cid'),
          'LOLv2syn': boot_joint('LOLv2syn', 'rf', 'cid')}
    pr['both_with_cid_alpha1.00_on_real'] = dict(
        P_real_lt_v1=float((bm['LOLv2real'] < bm['LOLv1']).mean()), P_v1_lt_syn=float((bm['LOLv1'] < bm['LOLv2syn']).mean()),
        P_monotone=float(((bm['LOLv2real'] < bm['LOLv1']) & (bm['LOLv1'] < bm['LOLv2syn'])).mean()))
    t4['bootstrap_order_by_train_sB'] = pr
    # alternative benchmark-level statistic: mean highlight deficit of the test references, 1 - Q_99.9(g)
    t4['mean_highlight_deficit_test'] = {s: float(1 - M['item1'][s]['test']['q_mean']) for s in per}
    t4['mean_highlight_deficit_train'] = {s: float(1 - M['item1'][s]['train']['q_mean']) for s in per}
    X['benchmark_ordering'] = t4

    # ---- CIDNet LOLv2-real: split of the pooled loss into "alpha undone" and "rule acting on the alpha=1.00 output"
    c = M['refute_F']['cid_alpha_check']
    X['cid_real_alpha_split'] = dict(
        base_alpha080=c['a080_before_anchor'], base_alpha100=c['a100_before_anchor'], after_rule_alpha080=c['a080_after_anchor'],
        part_alpha_undone=c['a100_before_anchor'] - c['a080_before_anchor'],
        part_rule_on_alpha100=c['a100_gain'], total=c['a080_after_anchor'] - c['a080_before_anchor'],
        strata_alpha100=M['refute_F']['LOLv2_real_cid_bestPSNR_a1.00']['strata'])

    with open(AUD + '/audit_newbench_extras.json', 'w') as f:
        json.dump(clean(X), f, indent=1)
    print(json.dumps(clean(X), indent=1))


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'compute'
    if stage == 'compute':
        main_compute()
    elif stage == 'compare':
        main_compare()
    elif stage == 'extras':
        main_extras()
    else:
        raise SystemExit('unknown stage ' + stage)
