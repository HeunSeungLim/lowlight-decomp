#!/usr/bin/env python3
"""Append-only SID reanalysis. No imports of previous diagnostic/metric math.

Inference uses the author's architecture and checkpoint. Loader independently follows
the published 598-frame test roster, resize, BGR reversal, and [0,1] convention.
Spectra, scalar/block least squares, donor controls, and bootstrap are new NumPy math.
"""
import argparse, concurrent.futures, hashlib, importlib.util, json, math, os
from pathlib import Path
import re, sys, time
import numpy as np

EDGES=np.array([0,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,math.sqrt(.5)+1e-9])
LW=np.array([.299,.587,.114])
H,W=512,960
SEEDS=[20260907,20260908,20260909]

def clean(x):
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(float,np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x,np.bool_): return bool(x)
    return x

def put(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    with open(tmp,'w') as f:
        json.dump(clean(obj),f,indent=1,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def roster(root):
    rows=[]
    for ld in sorted((root/'data/short_sid2').glob('1*')):
        gt=sorted((root/'data/long_sid2'/ld.name).glob('*.npy'))[0]
        for p in sorted(ld.glob('*.npy')):
            rows.append(dict(index=len(rows),scene=ld.name,exp=re.search(r'_([0-9.]+)s.npy$',p.name)[1]+'s',
                             lq=str(p.relative_to(root)),gt=str(gt.relative_to(root))))
    assert len(rows)==598 and len({r['scene'] for r in rows})==50
    return rows

def load(p):
    import cv2
    x=np.load(p)
    if x.shape[:2]!=(H,W): x=cv2.resize(x,(W,H))
    return np.ascontiguousarray((x.astype(np.float32)/255.)[:,:,:3][:,:,::-1].transpose(2,0,1))

def cache_y(root,i): return np.load(root/f'cache/{i:04d}.npy',mmap_mode='r')

def status(root,stage,done,total,t0,**extra):
    el=time.time()-t0
    o=dict(stage=stage,done=done,total=total,elapsed_s=el,
           eta_s=el/done*(total-done) if done else None,pid=os.getpid(),time=time.time(),**extra)
    put(root/'evidence/progress.json',o); print(json.dumps(clean(o)),flush=True)

def inference(root,rows,device,limit=0):
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    spec=importlib.util.spec_from_file_location('retinex_arch',root/'code/RetinexFormer_arch.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    net=mod.RetinexFormer(in_channels=3,out_channels=3,n_feat=40,stage=1,num_blocks=[1,2,2])
    ck=torch.load(root/'code/SID.pth',map_location='cpu',weights_only=True)
    receipt=str(net.load_state_dict(ck['params'],strict=True))
    net=net.to(device).eval()
    meta=dict(torch=torch.__version__,python=sys.executable,checkpoint_sha256=sha(root/'code/SID.pth'),
              architecture_sha256=sha(root/'code/RetinexFormer_arch.py'),strict_load=receipt,
              matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,model_dtype='float32',
              cache_dtype='float32',device=device,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
              hardware=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU')
    use=rows[:limit] if limit else rows
    scores=[]; t0=time.time()
    with torch.inference_mode():
        for k,r in enumerate(use):
            p=root/f"cache/{r['index']:04d}.npy"
            x=load(root/r['lq']); gt=load(root/r['gt']).astype(np.float64)
            if p.exists() and device=='cuda':
                y=np.load(p); assert y.shape==(3,H,W) and y.dtype==np.float32
            else:
                # CPU smoke uses a real 32x32 crop; full inference always uses 512x960.
                xx=x[:,:32,:32] if device=='cpu' else x
                y=net(torch.from_numpy(xx)[None].to(device))[0].clamp(0,1).cpu().numpy()
                assert np.isfinite(y).all()
                if device=='cuda':
                    with open(str(p)+'.part','wb') as f: np.save(f,y.astype(np.float32))
                    os.replace(str(p)+'.part',p)
            if device=='cpu': gt=gt[:,:32,:32]
            pu=np.clip(np.rint(y.astype(np.float64)*255),0,255)
            gu=np.rint(gt*255)
            psnr=10*np.log10(255**2/np.mean((pu-gu)**2))
            scores.append(dict(index=r['index'],scene=r['scene'],exp=r['exp'],psnr_round=psnr,
                               output_sha256=sha(p) if device=='cuda' else None))
            if (k+1)%25==0 or k==len(use)-1: status(root,'inference_'+device,k+1,len(use),t0,psnr_mean=np.mean([s['psnr_round'] for s in scores]))
    put(root/('evidence/inference.json' if device=='cuda' else 'evidence/cpu_smoke.json'),
        dict(metadata=meta,rows=scores,psnr_round_mean=np.mean([s['psnr_round'] for s in scores])))

def geometry():
    yy=np.fft.fftfreq(H)[:,None]; xx=np.fft.fftfreq(W)[None,:]
    rr=np.sqrt(yy*yy+xx*xx)
    # searchsorted left reproduces inclusive right band edges without importing old math.
    return np.searchsorted(EDGES[1:-1],rr,side='left').ravel()

RIDX=geometry()
def band(v): return np.stack([np.bincount(RIDX,weights=a.ravel(),minlength=11) for a in v.reshape(-1,H,W)]).reshape(v.shape[:-2]+(11,))
def fft(x): return np.fft.fft2(x)/(H*W)
def spectral(x,g):
    fx=fft(x); fg=fft(g)
    lx=np.einsum('c,chw->hw',LW,fx); lg=np.einsum('c,chw->hw',LW,fg)
    return dict(pp=band(abs(lx)**2),pg=band(abs(lg)**2),cx=band((lx*np.conj(lg)).real),
                ppc=band(abs(fx)**2),pgc=band(abs(fg)**2),cxc=band((fx*np.conj(fg)).real),
                residual_rgb=band(abs(fx-fg)**2).sum(0))
def noise_power(x):
    fx=fft(x); fl=np.einsum('c,chw->hw',LW,fx)
    return band(abs(fl)**2)/2,band(abs(fx)**2)/2
def gain(y,g): return float(np.sum(y*g)/np.sum(y*y))
def rho(pp,pg,cx): return cx/np.sqrt(np.maximum(pp*pg,1e-30))

def spectral_stage(root,rows,workers):
    groups={}
    for r in rows: groups.setdefault((r['scene'],r['exp']),[]).append(r)
    gnoise={}
    for key,rr in groups.items():
        d=np.rint(load(root/rr[0]['lq']).astype(np.float64)*255)-np.rint(load(root/rr[1]['lq']).astype(np.float64)*255)
        nl,nc=noise_power(d)
        g=np.rint(load(root/rr[0]['gt']).astype(np.float64)*255)
        x=np.rint(load(root/rr[0]['lq']).astype(np.float64)*255)
        a0=gain(x,g)
        gnoise[key]=dict(nl=nl,nc=nc,first_gain=a0,n=len(rr),first_pair=[r['index'] for r in rr[:2]])
    def one(r):
        x=np.rint(load(root/r['lq']).astype(np.float64)*255); g=np.rint(load(root/r['gt']).astype(np.float64)*255)
        y=np.asarray(cache_y(root,r['index']),dtype=np.float64)*255
        ai=gain(x,g); ao=gain(y,g)
        ist=spectral(ai*x,g); ost=spectral(ao*y,g); nz=gnoise[(r['scene'],r['exp'])]
        n=ai**2*nz['nl']; nold=nz['first_gain']**2*nz['nl']
        return dict(**r,input_gain=ai,model_gain=ao,input=ist,model=ost,
                    noise=n,noise_c=ai**2*nz['nc'],noise_legacy=nold,noise_raw=nz['nl'],noise_pair=nz['first_pair'])
    vals=[];t0=time.time()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i,v in enumerate(pool.map(one,rows)):
            vals.append(v)
            if (i+1)%50==0 or i==len(rows)-1: status(root,'spectral',i+1,len(rows),t0)
    put(root/'evidence/frame_stats.json',dict(radial_edges=EDGES,nfreq=np.bincount(RIDX,minlength=11),rows=vals,
        definition='brightness-matched normalized spectral real inner product; power pooled before normalization',
        noise_definition='first two frames within scene and exposure, difference power/2; each target gain squared applies before equal-frame aggregation',
        noise_assumptions='independent equal-variance additive noise uncorrelated with GT; sample-derived gain is treated as fixed; temporal drift and unequal pair variance may violate assumptions'))
    return vals

def block_mse(y,t):
    # One RGB-shared scalar per 16x16 block. Independent reshape/reduction LS.
    yy=np.sum(y*y); yt=np.sum(y*t); tt=np.sum(t*t)
    yb=y.reshape(3,H//16,16,W//16,16)
    tb=t.reshape(3,H//16,16,W//16,16)
    den=np.sum(yb*yb,axis=(0,2,4)); dot=np.sum(yb*tb,axis=(0,2,4))
    e0=(tt-yt*yt/max(yy,1e-30))/(3*H*W)
    e16=(tt-np.sum(dot*dot/np.maximum(den,1e-30)))/(3*H*W)
    assert e0>=-1e-12 and e16>=-1e-12
    return [float(max(e0,1e-30)),float(max(e16,1e-30))]
def delta(ms): return 10*np.log10(ms[0]/ms[1])

def control_stage(root,rows,workers):
    gt={r['gt']:np.rint(load(root/r['gt']).astype(np.float64)*255)/255 for r in rows}
    # Float32 cache retained throughout. float64 used only for independent calculation.
    ys=[cache_y(root,i) for i in range(len(rows))]
    gains=np.array([gain(np.asarray(ys[i],dtype=np.float64),gt[r['gt']]) for i,r in enumerate(rows)])
    scenes=np.array([r['scene'] for r in rows]); exps=np.array([r['exp'] for r in rows])
    byexp={e:np.flatnonzero(exps==e) for e in sorted(set(exps))}
    partners={}
    for e,ids in byexp.items():
        for k,i in enumerate(ids): partners[int(i)]=int(ids[(k+1)%len(ids)])
    plans=[]
    for seed in SEEDS:
        rg=np.random.default_rng(seed); plan=[]
        for i,r in enumerate(rows):
            same=np.flatnonzero((exps==r['exp'])&(scenes==r['scene'])&(np.arange(len(rows))!=i))
            cross=np.flatnonzero((exps==r['exp'])&(scenes!=r['scene']))
            assert len(same)>0 and len(cross)>0
            j=int(rg.choice(same)); k=int(rg.choice(cross)); plan.append([j,k])
        plans.append(plan)
    def one(r):
        i=r['index']; y=np.asarray(ys[i],dtype=np.float64); p=gains[i]*y
        er=p-gt[r['gt']]; sd=np.std(er,axis=(1,2),keepdims=True)
        vals=dict(**r,raw_mse=block_mse(y,gt[r['gt']]),draws=[])
        def residual(j): return gains[j]*np.asarray(ys[j],dtype=np.float64)-gt[rows[j]['gt']]
        old=residual(partners[i]); old=old/np.maximum(old.std(axis=(1,2),keepdims=True),1e-30)*sd
        vals['legacy_next_donor']=partners[i]; vals['legacy_same_scene']=rows[partners[i]]['scene']==r['scene']
        vals['legacy_mse']=block_mse(y,p-old)
        for s,seed in enumerate(SEEDS):
            j,k=plans[s][i]; rec=dict(seed=seed,same_donor=j,cross_donor=k)
            # Per-image seed makes concurrency/order irrelevant. White means left uncentered,
            # matching the original standard-deviation normalization definition.
            rng=np.random.default_rng(np.random.SeedSequence([seed,i,104729]))
            white=rng.normal(size=y.shape); white=white/white.std(axis=(1,2),keepdims=True)*sd
            rec['white_mse']=block_mse(y,p-white)
            for tag,jj in [('same',j),('cross',k)]:
                e=residual(jj); e=e/np.maximum(e.std(axis=(1,2),keepdims=True),1e-30)*sd
                rec[tag+'_mse']=block_mse(y,p-e)
                # Sensitivity: additionally match channel means; primary preserves old definition.
                ec=e-e.mean(axis=(1,2),keepdims=True)+er.mean(axis=(1,2),keepdims=True)
                rec[tag+'_meanmatched_mse']=block_mse(y,p-ec)
                rec[tag+'_variance_relerror']=float(np.max(abs(e.std(axis=(1,2),keepdims=True)-sd)/np.maximum(sd,1e-30)))
            vals['draws'].append(rec)
        return vals
    vals=[];t0=time.time()
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for i,v in enumerate(pool.map(one,rows)):
            vals.append(v)
            if (i+1)%50==0 or i==len(rows)-1: status(root,'controls',i+1,len(rows),t0)
    put(root/'evidence/control_rows.json',dict(rows=vals,seeds=SEEDS,
        definition='PSNR(global RGB-shared LS)-to-PSNR(block16 RGB-shared LS) gain, per frame then mean; residual donors exposure matched, per-channel std matched; uncentered residual primary, mean-matched sensitivity',
        same_scene_pairs=[sum(scenes[v['draws'][s]['same_donor']]==scenes[i] for i,v in enumerate(vals)) for s in range(3)],
        cross_scene_violations=[sum(scenes[v['draws'][s]['cross_donor']]==scenes[i] for i,v in enumerate(vals)) for s in range(3)],
        legacy_same_scene_pairs=sum(v['legacy_same_scene'] for v in vals)))
    return vals

def spectral_summary(vals,bootstrap_n=2000):
    allsc=sorted({v['scene'] for v in vals}); result={};bootrng=np.random.default_rng(20260907)
    for exp in ['ALL']+sorted({v['exp'] for v in vals},key=lambda s:float(s[:-1])):
        rr=[v for v in vals if exp=='ALL' or v['exp']==exp]
        scenes=sorted({v['scene'] for v in rr}); ids=np.array([scenes.index(v['scene']) for v in rr])
        def stack(k,t=None): return np.array([v[k][t] if t else v[k] for v in rr])
        pp=stack('input','pp');pg=stack('input','pg');cx=stack('input','cx')
        po=stack('model','pp');pgo=stack('model','pg');co=stack('model','cx');nz=stack('noise');old=stack('noise_legacy')
        def calc(P,G,C,O,GO,CO,N):
            ri=rho(P,G,C);ro=rho(O,GO,CO)
            frac=N/np.maximum(P,1e-30)
            # Preserve the declared original bounded correction, while retaining unclipped
            # denominator and flags; no missing/negative power is silently declared valid.
            rd=np.clip(ri/np.sqrt(1-np.clip(frac,0,.999)),-1,1)
            gap=rd-ro
            label=np.where(rd<.2,0,np.where(gap>.05,1,2))
            return ri,ro,rd,frac,gap,label
        a=calc(pp.sum(0),pg.sum(0),cx.sum(0),po.sum(0),pgo.sum(0),co.sum(0),nz.sum(0))
        legacy=calc(pp.sum(0),pg.sum(0),cx.sum(0),po.sum(0),pgo.sum(0),co.sum(0),old.sum(0))
        frame=calc(pp,pg,cx,po,pgo,co,nz)
        arrays=[pp,pg,cx,po,pgo,co,nz]
        grouped=[np.stack([z[ids==i].sum(0) for i in range(len(scenes))]) for z in arrays]
        counts=bootrng.multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=bootstrap_n)
        bs=calc(*[counts@z for z in grouped])
        labels=['below_floor','input_advantage','no_advantage']
        noise_c=stack('noise_c');pic=stack('input','ppc');pgc=stack('input','pgc');cxc=stack('input','cxc')
        denom=pic-noise_c
        # Same per-frame, per-channel, per-band capped nonnegative LS ceiling as original.
        mse=np.maximum(pgc-cxc*cxc/np.maximum(denom,1e-30),0).sum(axis=(1,2))/3
        residual=stack('model','residual_rgb')
        result[exp]=dict(n_frames=len(rr),n_scenes=len(scenes),input_pooled=a[0],model_pooled=a[1],
            corrected_input_pooled=a[2],noise_over_power=a[3],corrected_gap=a[4],
            labels=[labels[i] for i in a[5]],input_frame_mean=frame[0].mean(0),model_frame_mean=frame[1].mean(0),
            corrected_input_frame_mean=frame[2].mean(0),frame_mean_corrected_gap=frame[4].mean(0),
            legacy_gain_weight_corrected_input=legacy[2],correction_gain_weight_delta=a[2]-legacy[2],
            corrected_gap_ci95=np.quantile(bs[4],[.025,.975],axis=0).T,
            corrected_input_ci95=np.quantile(bs[2],[.025,.975],axis=0).T,
            model_pooled_ci95=np.quantile(bs[1],[.025,.975],axis=0).T,
            label_bootstrap_proportion={lab:(bs[5]==i).mean(0) for i,lab in enumerate(labels)},
            nominal_label_bootstrap_stability=np.mean(bs[5]==a[5],axis=0),
            bootstrap_noise_ge_signal_fraction=(bs[3]>=1).mean(0),
            frame_noise_ge_signal_fraction=(frame[3]>=1).mean(0),
            frame_corrected_rho_clipped_fraction=(abs(frame[0]/np.sqrt(1-np.clip(frame[3],0,.999)))>1).mean(0),
            residual_band_share=residual.sum(0)/residual.sum(),
            mean_capped_noise_corrected_ls_psnr=float(np.mean(10*np.log10(255**2/np.maximum(mse,1e-30)))),
            negative_corrected_channel_band_fraction=float((denom<=0).mean()))
    return result

def controls_summary(vals,bootstrap_n=2000):
    result={}; rng=np.random.default_rng(20260907)
    for exp in ['ALL']+sorted({v['exp'] for v in vals},key=lambda s:float(s[:-1])):
        rr=[v for v in vals if exp=='ALL' or v['exp']==exp]
        scenes=sorted({v['scene'] for v in rr});ids=np.array([scenes.index(v['scene']) for v in rr]);n=len(rr)
        counts=rng.multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=bootstrap_n)
        nn=np.bincount(ids,minlength=len(scenes))
        def ci(x):
            sm=np.bincount(ids,weights=x,minlength=len(scenes)); bs=(counts@sm)/(counts@nn)
            return list(np.quantile(bs,[.025,.975]))
        raw=np.array([delta(v['raw_mse']) for v in rr]);legacy=np.array([delta(v['legacy_mse']) for v in rr])
        out=dict(n_frames=n,n_scenes=len(scenes),raw_d16_mean=float(raw.mean()),raw_d16_ci95=ci(raw),
                 legacy_next_d16_mean=float(legacy.mean()),legacy_same_scene_pairs=sum(v['legacy_same_scene'] for v in rr),draws=[])
        arrays={tag:np.array([[delta(d[tag+'_mse']) for d in v['draws']] for v in rr])
                for tag in ['white','same','cross','same_meanmatched','cross_meanmatched']}
        for j,seed in enumerate(SEEDS):
            d=dict(seed=seed)
            for tag,a in arrays.items():
                d[tag+'_d16_mean']=float(a[:,j].mean());d[tag+'_d16_ci95']=ci(a[:,j])
            d['cross_retention_white_corrected']=(arrays['cross'][:,j]-arrays['white'][:,j]).mean()/(raw-arrays['white'][:,j]).mean()
            d['same_retention_white_corrected']=(arrays['same'][:,j]-arrays['white'][:,j]).mean()/(raw-arrays['white'][:,j]).mean()
            out['draws'].append(d)
        for tag,a in arrays.items():
            avg=a.mean(1);out[tag+'_d16_mean']=float(avg.mean());out[tag+'_d16_ci95']=ci(avg)
            out[tag+'_draw_mean_range']=[float(a.mean(0).min()),float(a.mean(0).max())]
        wh=arrays['white'].mean(1); denom=raw-wh
        out['white_corrected_raw_d16_mean']=float(denom.mean());out['white_corrected_raw_d16_ci95']=ci(denom)
        for tag in ['same','cross','same_meanmatched','cross_meanmatched']:
            z=arrays[tag].mean(1)-wh
            sn=np.bincount(ids,weights=z,minlength=len(scenes));sd=np.bincount(ids,weights=denom,minlength=len(scenes))
            rb=(counts@sn)/(counts@sd)
            out[tag+'_retention_white_corrected']=float(z.mean()/denom.mean())
            out[tag+'_retention_ci95']=list(np.quantile(rb,[.025,.975]))
        out['same_minus_cross_d16_mean']=float((arrays['same']-arrays['cross']).mean())
        out['same_minus_cross_d16_ci95']=ci((arrays['same']-arrays['cross']).mean(1))
        result[exp]=out
    return result

def smoke_math(root):
    rng=np.random.default_rng(77);y=rng.random((3,H,W));g=.2+.7*y+rng.normal(0,.1,y.shape)
    m=block_mse(y,g)
    yp=y.reshape(3,H//16,16,W//16,16);gp=g.reshape(3,H//16,16,W//16,16)
    slopes=(yp*gp).sum((0,2,4))/(yp*yp).sum((0,2,4))
    direct=(slopes[None,:,None,:,None]*yp-gp)**2
    err=abs(m[1]-direct.mean()); assert err<1e-12
    st=spectral(y,g)
    parseval=abs(st['ppc'].sum()-np.sum(y*y)/(H*W));assert parseval<1e-11
    spatial=abs(st['cxc'].sum()-np.sum(y*g)/(H*W));assert spatial<1e-11
    # Matching a donor's per-channel population SD must preserve variance exactly.
    r=rng.normal(size=y.shape);sd=y.std((1,2),keepdims=True);r=r/r.std((1,2),keepdims=True)*sd
    varerr=float(np.max(abs(r.std((1,2),keepdims=True)-sd)));assert varerr<1e-12
    put(root/'evidence/math_smoke.json',dict(block_ls_direct_mse_abs_error=err,parseval_abs_error=parseval,
        spectral_cross_vs_spatial_abs_error=spatial,donor_sd_abs_error=varerr,status='PASS'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--stage',choices=['verify','cpu-smoke','infer','spectral','controls','aggregate','all'],required=True)
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
    root=a.root;rows=roster(root)
    if a.stage=='verify':
        manifest=json.load(open(root/'evidence/stage_manifest.json'));bad=[]
        for r in manifest:
            p=root/'data'/r['path']
            if p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']: bad.append(r['path'])
        assert not bad,bad
        put(root/'evidence/stage_verified.json',dict(files=len(manifest),bytes=sum(r['bytes'] for r in manifest),bad=bad,roster=rows))
    if a.stage=='cpu-smoke': smoke_math(root);inference(root,rows,'cpu',limit=2)
    if a.stage in ['infer','all']: inference(root,rows,'cuda',limit=a.limit)
    if a.stage in ['spectral','all']: spectral_stage(root,rows,a.workers)
    if a.stage in ['controls','all']: control_stage(root,rows,a.workers)
    if a.stage in ['aggregate','all']:
        ss=json.load(open(root/'evidence/frame_stats.json'))['rows'];cc=json.load(open(root/'evidence/control_rows.json'))['rows']
        put(root/'evidence/summary.json',dict(spectral=spectral_summary(ss),controls=controls_summary(cc),
            bootstrap=dict(unit='scene',replicates=2000,seed=20260907,estimator='all frames within sampled scenes; original equal-frame weighting',
                           limitations='scene bootstrap conditions on three fixed donor draws; donor-population uncertainty is represented by draw range, not fully modeled by this CI'),
            operational_thresholds=dict(corrected_input_floor=.2,input_minus_output_gap=.05),
            status='COMPLETE'))
        status(root,'complete',598,598,time.time())

if __name__=='__main__':main()
