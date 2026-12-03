#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_train_spotcheck.py

Spot check of the training-side a* values stored in stats/<tag>_<set>__<set>_train.npz.
The training outputs were not saved, so the T5 "train" column cannot be recomputed from files.
Here a few training frames are re-inferred on CPU with an inference loop written for this audit
(architecture files and released weights only; newbench_infer.py is not read), and a* / PSNR are
compared with the npz.  The loop is first validated on test frames against the saved test outputs.

CPU only, one process, 2 threads.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
import math
import time
import importlib.util
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)
torch.set_grad_enabled(False)

HERE = os.path.dirname(os.path.abspath(__file__))                      # .../additional_analyses/audit
AA = os.path.dirname(HERE)                                             # .../additional_analyses
RELEASE = os.environ.get('LLROOT', os.path.abspath(os.path.join(AA, '..')))


def _from_root(p):
    """Relative locations are taken from the release root."""
    return p if os.path.isabs(p) else os.path.join(RELEASE, p)


ROOT = _from_root(os.environ.get('LLDATA', 'data')) + '/lowlight_model'
DATA = ROOT + '/data'
NEW = os.environ.get('LLNEW', ROOT + '/repro_out/newbench')
RF_ARCH = os.path.join(_from_root(os.environ.get('RETINEXFORMER_REPO', 'third_party/Retinexformer')),
                       'basicsr', 'models', 'archs', 'RetinexFormer_arch.py')
STATS = AA + '/stats'
AUD = HERE
SEED = 73519
N_TRAIN, N_TEST = 12, 3

SETS = {
    'LOLv1': dict(train_gt=DATA + '/LOLv1/our485/high', test_gt=DATA + '/LOLv1/eval15/high',
                  train_in=DATA + '/LOLv1/our485/low', test_in=DATA + '/LOLv1/eval15/low', test_in_prefix=''),
    'LOLv2real': dict(train_gt=DATA + '/LOLv2_real/Train/GT', test_gt=DATA + '/LOLv2_real/Test/GT',
                      train_in=DATA + '/LOLv2_real/Train/Input', test_in=DATA + '/LOLv2_real/Test/Input', test_in_prefix=''),
    'LOLv2syn': dict(train_gt=DATA + '/LOLv2_syn/Train/GT', test_gt=DATA + '/LOLv2_syn/Test/GT',
                     train_in=DATA + '/LOLv2_syn/Train/Input', test_in=DATA + '/LOLv2_syn/Test/Input', test_in_prefix='r'),
}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def rgb01(path):
    return np.asarray(Image.open(path).convert('RGB')).astype(np.float32) / 255.0


def psnr8(y, u8):
    d = np.rint(np.clip(y.astype(np.float64), 0, 1) * 255.0) - u8.astype(np.float64)
    mse = float(np.mean(d * d))
    return float('inf') if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def a_star(y, g):
    y = y.astype(np.float64)
    g = g.astype(np.float64)
    return float((y * g).sum() / (y * y).sum())


def build_retinexformer(weight):
    spec = importlib.util.spec_from_file_location('rf_arch', RF_ARCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    ck = torch.load(weight, map_location='cpu', weights_only=True)
    sd = ck['params'] if 'params' in ck else ck
    net.load_state_dict(sd, strict=True)
    net.eval()

    def run(x):                                    # x: HxWx3 float32 RGB in [0,1]
        t = torch.from_numpy(x).permute(2, 0, 1)[None]
        h, w = t.shape[2], t.shape[3]
        padh = (4 - h % 4) % 4
        padw = (4 - w % 4) % 4
        if padh or padw:
            t = torch.nn.functional.pad(t, (0, padw, 0, padh), 'reflect')
        o = net(t)[:, :, :h, :w]
        return torch.clamp(o, 0, 1)[0].permute(1, 2, 0).numpy()
    return run


def build_cidnet(weight, mode, alpha=1.0):
    if ROOT + '/HVI-CIDNet' not in sys.path:
        sys.path.insert(0, ROOT + '/HVI-CIDNet')
    from net.CIDNet import CIDNet
    net = CIDNet()
    sd = torch.load(weight, map_location='cpu', weights_only=True)
    net.load_state_dict(sd, strict=True)
    net.eval()
    net.trans.gated = (mode == 'lol')
    net.trans.gated2 = (mode == 'v2real')
    net.trans.alpha = alpha

    def run(x):
        t = torch.from_numpy(x).permute(2, 0, 1)[None]
        o = net(t)
        return torch.clamp(o, 0, 1)[0].permute(1, 2, 0).numpy()
    return run


CONFIGS = [
    dict(tag='rf', set='LOLv2syn', build=lambda: build_retinexformer(ROOT + '/weights/retinexformer/pretrain_model/LOL_v2_synthetic.pth')),
    dict(tag='rf', set='LOLv1', build=lambda: build_retinexformer(ROOT + '/weights/retinexformer/pretrain_model/LOL_v1.pth')),
    dict(tag='rf', set='LOLv2real', build=lambda: build_retinexformer(ROOT + '/weights/retinexformer/pretrain_model/LOL_v2_real.pth')),
    dict(tag='cid', set='LOLv2syn', build=lambda: build_cidnet(ROOT + '/weights/author_all/LOLv2_syn_wo_perc.pth', 'plain')),
    dict(tag='cid', set='LOLv1', build=lambda: build_cidnet(ROOT + '/weights/author_all/LOLv1_wo_perc.pth', 'lol')),
    dict(tag='cid', set='LOLv2real', build=lambda: build_cidnet(ROOT + '/weights/author_all/LOLv2_real_best_PSNR.pth', 'v2real', 0.8)),
]


def main():
    rng = np.random.default_rng(SEED + 7)
    R = dict(meta=dict(seed=SEED + 7, n_train=N_TRAIN, n_test=N_TEST, torch=torch.__version__), configs={})
    for cfg in CONFIGS:
        tag, s = cfg['tag'], cfg['set']
        key = f'{tag}|{s}'
        c = SETS[s]
        e = dict()
        try:
            run = cfg['build']()
        except Exception as ex:
            e['error'] = 'build failed: ' + repr(ex)[:300]
            R['configs'][key] = e
            log(key, e['error'])
            continue
        zte = np.load(f'{STATS}/{tag}_{s}__{s}_test.npz', allow_pickle=True)
        ztr = np.load(f'{STATS}/{tag}_{s}__{s}_train.npz', allow_pickle=True)
        te_ids = [str(x) for x in zte['ids']]
        tr_ids = [str(x) for x in ztr['ids']]
        # --- validation on test frames against the saved outputs
        vt = []
        for i in rng.choice(len(te_ids), N_TEST, replace=False):
            n = te_ids[i]
            x = rgb01(f"{c['test_in']}/{c['test_in_prefix']}{n}")
            t0 = time.time()
            y = run(x)
            dt = time.time() - t0
            ys = np.load(f"{NEW}/{tag}_{s}__{s}_test/{n}.npy")
            g = rgb01(f"{c['test_gt']}/{n}")
            u8 = np.asarray(Image.open(f"{c['test_gt']}/{n}").convert('RGB'))
            vt.append(dict(name=n, max_abs_diff_vs_saved=float(np.abs(y - ys).max()), mean_abs_diff_vs_saved=float(np.abs(y - ys).mean()),
                           a_mine=a_star(y, g), a_npz=float(zte['A'][i]), psnr_mine=psnr8(y, u8), psnr_npz=float(zte['PSNR'][i]), sec=dt))
        e['test_validation'] = vt
        e['test_max_abs_pixel_diff'] = float(max(v['max_abs_diff_vs_saved'] for v in vt))
        e['test_max_abs_a_diff'] = float(max(abs(v['a_mine'] - v['a_npz']) for v in vt))
        e['test_max_abs_psnr_diff'] = float(max(abs(v['psnr_mine'] - v['psnr_npz']) for v in vt))
        log(key, 'test validation: max pixel diff', e['test_max_abs_pixel_diff'], 'max |a diff|', e['test_max_abs_a_diff'],
            'max |psnr diff|', e['test_max_abs_psnr_diff'], 'sec/frame', round(np.mean([v['sec'] for v in vt]), 2))
        # --- training frames
        tr = []
        for i in np.sort(rng.choice(len(tr_ids), N_TRAIN, replace=False)):
            n = tr_ids[i]
            x = rgb01(f"{c['train_in']}/{n}")
            y = run(x)
            g = rgb01(f"{c['train_gt']}/{n}")
            u8 = np.asarray(Image.open(f"{c['train_gt']}/{n}").convert('RGB'))
            tr.append(dict(name=n, a_mine=a_star(y, g), a_npz=float(ztr['A'][i]), psnr_mine=psnr8(y, u8), psnr_npz=float(ztr['PSNR'][i])))
        e['train_frames'] = tr
        am = np.array([t['a_mine'] for t in tr])
        an = np.array([t['a_npz'] for t in tr])
        e['train_max_abs_a_diff'] = float(np.max(np.abs(am - an)))
        e['train_max_abs_psnr_diff'] = float(max(abs(t['psnr_mine'] - t['psnr_npz']) for t in tr))
        e['train_sample_sd_mine'] = float(am.std(ddof=1))
        e['train_sample_sd_npz'] = float(an.std(ddof=1))
        e['train_full_sd_npz'] = float(np.asarray(ztr['A']).std(ddof=1))
        log(key, 'train: max |a diff|', e['train_max_abs_a_diff'], 'max |psnr diff|', e['train_max_abs_psnr_diff'],
            'sample sd mine', round(e['train_sample_sd_mine'], 5), 'npz', round(e['train_sample_sd_npz'], 5),
            '(full-train sd npz', round(e['train_full_sd_npz'], 5), ')')
        R['configs'][key] = e
    with open(AUD + '/audit_train_spotcheck.json', 'w') as f:
        json.dump(R, f, indent=1)
    log('wrote', 'audit_train_spotcheck.json')


if __name__ == '__main__':
    main()
