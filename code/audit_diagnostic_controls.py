#!/usr/bin/env python3
"""CPU-only construct/implementation checks, NOT restoration-model results.

All 50 distinct Sony test reference images are loaded using the released
resize/channel/rounding convention. Fixed analytic transformations define known
controls. No diagnostic threshold is selected, and no model is run or trained.
The original scalar/channel implementation is checked against independent
numpy.linalg.lstsq. Fourier-band residual identities are checked by spatial
filtering and independent least squares. This is validation of an instrument's
response to known perturbations, not evidence of new restoration performance.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy import fft

# Run from the release root with $LLDATA pointing at the benchmark (see README).
ROOT = Path(os.environ.get('LLROOT', Path(__file__).resolve().parents[1]))
DATA_ROOT = Path(os.environ.get('LLDATA', 'data'))
OUTBASE = ROOT / 'paper_tables' / 'evidence'
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float64)
EDGES = np.r_[np.arange(11, dtype=np.float64) / 20, math.sqrt(.5) + 1e-9]
CONDITIONS = ['global_gain', 'channel_gains', 'smooth_spatial_gain',
              'high_band_attenuation', 'invertible_circular_shift']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def u8(a):
    return np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)


def load_reference(path):
    # Independent transcription of released loader, then its GT conversion.
    a = np.load(path)
    if (a.shape[1], a.shape[0]) != (960, 512):
        a = cv2.resize(a, (960, 512))
    a = a.astype(np.float32) / 255.0
    if a.ndim == 2:
        a = a[:, :, None]
    a = a[:, :, :3]
    a = np.ascontiguousarray(a[:, :, ::-1])
    b = u8(a)
    return b.astype(np.float64) / 255, b


def independent_fits(p, g):
    # SVD least squares, not the tested sum(pg)/sum(pp) implementation.
    a = float(np.linalg.lstsq(p.reshape(-1, 1), g.ravel(), rcond=None)[0][0])
    ag = a * p
    pc = np.empty_like(p)
    ac = []
    for c in range(3):
        k = float(np.linalg.lstsq(p[:, :, c].reshape(-1, 1),
                                 g[:, :, c].ravel(), rcond=None)[0][0])
        ac.append(k)
        pc[:, :, c] = k * p[:, :, c]
    return {'gain_global': a, 'gain_r': ac[0], 'gain_g': ac[1], 'gain_b': ac[2],
            'mse': float(np.mean((p - g)**2)),
            'mse_glob': float(np.mean((ag - g)**2)),
            'mse_chan': float(np.mean((pc - g)**2))}


def block_fit_mse(p, g, b=64):
    total = 0.
    for r in range(0, p.shape[0], b):
        for c in range(0, p.shape[1], b):
            x = p[r:r+b, c:c+b].ravel()
            y = g[r:r+b, c:c+b].ravel()
            a = float(np.linalg.lstsq(x[:, None], y, rcond=None)[0][0])
            total += float(np.sum((a * x - y)**2))
    return total / p.size


def spectral(p, g, ridx, original_gain):
    lp, lg = p @ LUMA, g @ LUMA
    fp, fg = fft.fft2(lp), fft.fft2(lg)
    n = lp.size
    raw_pp = np.bincount(ridx.ravel(), weights=(abs(fp)**2).ravel(), minlength=11) / n**2
    qq = np.bincount(ridx.ravel(), weights=(abs(fg)**2).ravel(), minlength=11) / n**2
    xy = np.bincount(ridx.ravel(), weights=(fp.real*fg.real + fp.imag*fg.imag).ravel(), minlength=11) / n**2
    rho = xy / np.sqrt(raw_pp * qq)
    res = []
    max_identity_error = 0.
    # Independent reconstruction and SVD fit on low, high and corner bands.
    for j in (0, 6, 10):
        x = fft.ifft2(np.where(ridx == j, fp, 0)).real.ravel()
        y = fft.ifft2(np.where(ridx == j, fg, 0)).real.ravel()
        a = float(np.linalg.lstsq(x[:, None], y, rcond=None)[0][0])
        fraction = float(np.sum((a*x-y)**2) / np.sum(y*y))
        max_identity_error = max(max_identity_error, abs(fraction - (1-rho[j]**2)))
        res.append({'band': j, 'spatial_ls_remaining_fraction': fraction,
                    'one_minus_rho_squared': float(1-rho[j]**2)})
    hi = ridx >= 6
    x, y = fp[hi], fg[hi]
    hp, hg = float(np.sum(abs(x)**2)), float(np.sum(abs(y)**2))
    hxy = float(np.sum(x.real*y.real + x.imag*y.imag))
    return {'rho': rho.tolist(), 'raw_power_ratio': (raw_pp/qq).tolist(),
            'gain_matched_power_ratio': (raw_pp*original_gain**2/qq).tolist(),
            'raw_band_power_output': raw_pp.tolist(), 'band_power_reference': qq.tolist(),
            'raw_band_cross_term': xy.tolist(),
            'gain_matched_band_power_output': (raw_pp*original_gain**2).tolist(),
            'gain_matched_band_cross_term': (xy*original_gain).tolist(),
            'high_rho': hxy/math.sqrt(hp*hg), 'high_raw_power_ratio': hp/hg,
            'independent_band_fits': res,
            'max_band_identity_error': max_identity_error}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTBASE/'diagnostic_controls.json')
    args = parser.parse_args()
    t0 = time.time()
    cv2.setNumThreads(1)
    fft.set_workers(1)
    sys.path.insert(0, str(ROOT/'code'))
    spec = importlib.util.spec_from_file_location('released_decompose', ROOT/'code/diag_sid_failure.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    manifest_path = ROOT/'numbers/diag_sid_failure.json'
    manifest = json.loads(manifest_path.read_text())
    rows = manifest['rows']
    pairs = original.build_pairs()
    assert [(s, Path(lp).name) for s, lp, _ in pairs] == [(r['scene'], r['lq']) for r in rows]
    # The released 598 image rows are the authoritative split. Its 'pairs'
    # field contains repetition-comparison rows, not LQ/GT filenames.
    scene_gt = {}
    for scene, _, gp in pairs:
        if scene in scene_gt:
            assert scene_gt[scene] == gp
        scene_gt[scene] = gp
    assert len(scene_gt) == 50 and len(pairs) == 598
    h, w = 512, 960
    radius = np.sqrt(np.fft.fftfreq(h)[:, None]**2 + np.fft.fftfreq(w)[None, :]**2)
    ridx = np.searchsorted(EDGES[1:-1], radius, side='left')
    smooth = 1 + .8*np.sin(2*np.pi*np.arange(h)[:, None]/h)*np.sin(2*np.pi*np.arange(w)[None, :]/w)
    attenuation = np.where(ridx >= 6, .25, 1.)
    records, sources = [], []
    for i, (scene, gp) in enumerate(sorted(scene_gt.items())):
        path = Path(gp)
        if not path.exists():
            path = DATA_ROOT/'lowlight_model/data/SID_raw/SID/long_sid2'/scene/Path(gp).name
        g, gu8 = load_reference(path)
        # Verify pre-processing against the canonical implementation.
        canon = u8(original.load_npy(str(path)))
        assert np.array_equal(gu8, canon)
        shown = '$LLDATA/' + os.path.relpath(path, DATA_ROOT)          # recorded without the local prefix
        sources.append({'scene': scene, 'path': shown, 'sha256': sha(path),
                        'processed_gt_uint8_sha256': array_sha(gu8)})
        # Analytic amplitude makes the global and smooth controls equal-MSE
        # before quantization. This is control construction, not tuning.
        k = .25*math.sqrt(float(np.sum(g*g)/np.sum((smooth[:, :, None]*g)**2)))
        ps = {
            'global_gain': .75*g,
            'channel_gains': g*np.array([.55, .75, .95]),
            'smooth_spatial_gain': (1-k*smooth[:, :, None])*g,
            'high_band_attenuation': fft.ifft2(fft.fft2(g, axes=(0, 1))*attenuation[:, :, None], axes=(0, 1)).real,
            'invertible_circular_shift': np.roll(g, (17, 23), axis=(0, 1)),
        }
        for condition, p_float in ps.items():
            row = {'scene': scene, 'condition': condition,
                   'float_input_outside_unit_interval_fraction': float(np.mean((p_float < 0)|(p_float > 1))),
                   'smooth_loss_scale': k if condition == 'smooth_spatial_gain' else None}
            for branch, p in [('float_exact_control', p_float),
                              ('canonical_quantized_control', u8(p_float).astype(np.float64)/255)]:
                got = original.decompose(p, g)
                ref = independent_fits(p, g)
                diff = max(abs(got[key]-ref[key]) for key in ref)
                assert diff < 1e-10, (scene, condition, branch, diff)
                result = {k: got[k] for k in ref}
                result['mse_block64'] = block_fit_mse(p, g)
                result['scalar_channel_lstsq_max_abs_error'] = diff
                result['spectral'] = spectral(p, g, ridx, got['gain_global'])
                result['array_sha256'] = array_sha(p)
                row[branch] = result
            if condition == 'invertible_circular_shift':
                restored = np.roll(p_float, (-17, -23), axis=(0, 1))
                row['known_inverse_max_abs_error'] = float(np.max(abs(restored-g)))
                assert row['known_inverse_max_abs_error'] == 0
            if condition == 'high_band_attenuation':
                restored = fft.ifft2(fft.fft2(p_float, axes=(0, 1))/attenuation[:, :, None], axes=(0, 1)).real
                row['known_inverse_max_abs_error'] = float(np.max(abs(restored-g)))
                assert row['known_inverse_max_abs_error'] < 1e-12
            records.append(row)
        print(f'{i+1}/50 scenes complete; elapsed {time.time()-t0:.1f}s', flush=True)
    summaries = {}
    for branch in ('float_exact_control', 'canonical_quantized_control'):
        summaries[branch] = {}
        for condition in CONDITIONS:
            rs = [r[branch] for r in records if r['condition'] == condition]
            mse = np.mean([r['mse'] for r in rs])
            ms = {key: float(np.mean([r[key] for r in rs]))
                  for key in ('mse', 'mse_glob', 'mse_chan', 'mse_block64')}
            sp = [r['spectral'] for r in rs]
            spp = np.sum([s['raw_band_power_output'] for s in sp], axis=0)
            sqq = np.sum([s['band_power_reference'] for s in sp], axis=0)
            sxy = np.sum([s['raw_band_cross_term'] for s in sp], axis=0)
            sppg = np.sum([s['gain_matched_band_power_output'] for s in sp], axis=0)
            sxyg = np.sum([s['gain_matched_band_cross_term'] for s in sp], axis=0)
            summaries[branch][condition] = {
                **ms,
                'mean_frame_psnr': float(np.mean([-10*np.log10(r['mse']) for r in rs])),
                'global_removed_pct': 100*(ms['mse']-ms['mse_glob'])/mse,
                'channel_additional_removed_pct': 100*(ms['mse_glob']-ms['mse_chan'])/mse,
                'after_channel_remaining_pct': 100*ms['mse_chan']/mse,
                'block64_additional_vs_global_removed_pct': 100*(ms['mse_glob']-ms['mse_block64'])/mse,
                'mean_high_rho': float(np.mean([s['high_rho'] for s in sp])),
                'mean_high_raw_power_ratio': float(np.mean([s['high_raw_power_ratio'] for s in sp])),
                'mean_frame_band_rho': np.mean([s['rho'] for s in sp], axis=0).tolist(),
                'mean_frame_raw_power_ratio': np.mean([s['raw_power_ratio'] for s in sp], axis=0).tolist(),
                'pooled_raw_band_rho': (sxy/np.sqrt(spp*sqq)).tolist(),
                'pooled_gain_matched_band_rho': (sxyg/np.sqrt(sppg*sqq)).tolist(),
                'frames_with_high_absrho_below_fixed_point2': sum(abs(s['high_rho']) < .2 for s in sp),
            }
    checks = {
        'distinct_test_scenes': len(scene_gt), 'controls_per_scene': len(CONDITIONS),
        'canonical_gt_loader_exact_matches': len(scene_gt),
        'max_original_vs_svd_lstsq_abs_difference': max(r[b]['scalar_channel_lstsq_max_abs_error'] for r in records for b in summaries),
        'max_fourier_vs_spatial_lstsq_identity_abs_difference': max(r[b]['spectral']['max_band_identity_error'] for r in records for b in summaries),
        'global_spatial_equal_mse_max_abs_difference': max(abs(next(r['float_exact_control']['mse'] for r in records if r['scene']==s and r['condition']=='global_gain')-next(r['float_exact_control']['mse'] for r in records if r['scene']==s and r['condition']=='smooth_spatial_gain')) for s in scene_gt),
        'circular_shift_inverse_max_abs_error': max(r['known_inverse_max_abs_error'] for r in records if r['condition']=='invertible_circular_shift'),
        'attenuation_inverse_max_abs_error': max(r['known_inverse_max_abs_error'] for r in records if r['condition']=='high_band_attenuation'),
    }
    assert checks['max_fourier_vs_spatial_lstsq_identity_abs_difference'] < 1e-10
    assert checks['global_spatial_equal_mse_max_abs_difference'] < 1e-12
    output = {
        'kind': 'synthetic_known_perturbation_construct_validation_not_model_performance',
        'scope': 'instrument selectivity and independent implementation audit; no new scientific contribution is established by this sanity check alone',
        'protocol': {'seed': 20260907, 'randomness_used': False,
                     'data_source': '50 unique real reference images from released Sony test image rows; one per scene, no short-frame weighting; original build_pairs agrees exactly with all 598 recorded scene/LQ rows',
                     'preprocessing': 'original resize 960x512, float32/255, reverse channels, nearest-even uint8 GT; exact equality to original loader checked',
                     'float_exact_control': 'known mathematical perturbation without post-perturbation clipping or rounding; attenuation may ring outside [0,1]',
                     'canonical_quantized_control': 'same perturbation clipped and nearest-even uint8 before diagnostic, matching decomposition input convention',
                     'spectral_note': 'correlation is per image and averaged; both raw and positive-global-gain-matched power retained; no windowing; DC included',
                     'global_gain': .75, 'channel_gains': [.55, .75, .95],
                     'smooth_spatial_gain': '1-k*(1+0.8*sin(2*pi*y/H)*sin(2*pi*x/W)); k analytically matches per-scene global-gain MSE',
                     'frequency_attenuation': 'factor 0.25 on fixed radial bands index >=6 (f>0.30), 1 elsewhere; no threshold fitting',
                     'circular_shift_pixels': [17, 23], 'block_side': 64,
                     'band_edges': EDGES.tolist(), 'threshold_policy': '0.20 is carried from original diagnostic solely for boundary count, never selected using these controls',
                     'runtime': {'python': sys.version, 'numpy': np.__version__, 'opencv': cv2.__version__, 'cpu_only': True}},
        'provenance': {'script_sha256': sha(__file__), 'original_decomposition_sha256': sha(ROOT/'code/diag_sid_failure.py'),
                       'canonical_pair_manifest_sha256': sha(manifest_path), 'references': sources},
        'checks': checks, 'summaries': summaries, 'rows': records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(args.output), 'elapsed_s': time.time()-t0,
                      'checks': checks, 'summaries': summaries}, indent=2), flush=True)


if __name__ == '__main__':
    main()
