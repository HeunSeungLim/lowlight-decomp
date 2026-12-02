#!/usr/bin/env python3
"""Read cached data and independently check the new reduction on real frames.

Does not import the reanalysis script or original diagnostics. Pixel-domain LS loop,
frequency mask projection, donor index constraints, and actual saved cache hashes.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import cv2

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);a=ap.parse_args();root=a.root
stat=json.load(open(root/'evidence/frame_stats.json'));control=json.load(open(root/'evidence/control_rows.json'))
infer=json.load(open(root/'evidence/inference.json'));checks=[]
def add(name,error,tol=1e-9):
    checks.append(dict(name=name,max_abs_error=float(error),tolerance=tol,pass_=bool(error<=tol)))
def load_gt(r):
    x=np.load(root/r['gt'])
    if x.shape[:2]!=(512,960):x=cv2.resize(x,(960,512))
    return x[:,:,:3][:,:,::-1].transpose(2,0,1).astype(np.float64)/255
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert len(infer['rows'])==598
bad_hash=[]
for r in infer['rows']:
    p=root/f"cache/{r['index']:04d}.npy"
    y=np.load(p,mmap_mode='r')
    if sha(p)!=r['output_sha256'] or y.dtype!=np.float32 or y.shape!=(3,512,960):bad_hash.append(r['index'])
checks.append(dict(name='598 cache shape dtype and SHA256',pass_=not bad_hash,bad=bad_hash))
for i in [0,299,597]:
    r=stat['rows'][i];c=control['rows'][i];y=np.load(root/f'cache/{i:04d}.npy').astype(np.float64);g=load_gt(r)
    yf=y.ravel();gf=g.ravel();aa=np.linalg.lstsq(yf[:,None],gf,rcond=None)[0][0]
    m0=np.mean((aa*y-g)**2)
    sums=0.
    for yy in range(0,512,16):
        for xx in range(0,960,16):
            p=y[:,yy:yy+16,xx:xx+16].ravel();t=g[:,yy:yy+16,xx:xx+16].ravel()
            a0=np.linalg.lstsq(p[:,None],t,rcond=None)[0][0]
            sums+=np.sum((a0*p-t)**2)
    m16=sums/y.size
    add(f'frame{i} independent pixel LS MSE',max(abs(m0-c['raw_mse'][0]),abs(m16-c['raw_mse'][1])),1e-12)
    add(f'frame{i} scalar gain LS',abs(aa-r['model_gain']),1e-12)
    # Band power checked via filtered spatial mean-square, using a separately built mask.
    lum=np.tensordot(np.array([.299,.587,.114]),y*aa*255,axes=(0,0))
    f=np.fft.fft2(lum);fy=np.fft.fftfreq(512)[:,None];fx=np.fft.fftfreq(960)[None,:]
    radius=np.hypot(fx,fy);edges=stat['radial_edges'];pw=[]
    for b in range(11):
        mask=(radius<=edges[b+1]) & ((radius>edges[b]) if b else (radius>=0))
        filtered=np.fft.ifft2(f*mask).real;pw.append(np.mean(filtered**2))
    add(f'frame{i} spatial band projection power',np.max(abs(np.array(pw)-r['model']['pp'])),1e-8)
    u=np.rint(y*255);gu=np.rint(g*255);psnr=10*np.log10(255**2/np.mean((u-gu)**2))
    add(f'frame{i} recomputed cached PSNR',abs(psnr-infer['rows'][i]['psnr_round']),1e-12)
violations=[]
for r in control['rows']:
    for d in r['draws']:
        same=control['rows'][d['same_donor']];cross=control['rows'][d['cross_donor']]
        if not (same['scene']==r['scene'] and same['index']!=r['index'] and same['exp']==r['exp'] and cross['scene']!=r['scene'] and cross['exp']==r['exp']):violations.append([r['index'],d['seed']])
        if max(d['same_variance_relerror'],d['cross_variance_relerror'])>1e-10:violations.append([r['index'],'variance'])
checks.append(dict(name='1794 same-scene and 1794 excluded-scene donor selections; per-channel variance',pass_=not violations,violations=violations))
out=dict(status='PASS' if all(c['pass_'] for c in checks) else 'FAIL',checks=checks,
         n_cache=598,n_real_pixel_checks=3,n_donor_checks=3588)
(root/'evidence/independent_real_data_check.json').write_text(json.dumps(out,indent=1))
print(json.dumps(out,indent=1))
if out['status']!='PASS':raise SystemExit(1)
