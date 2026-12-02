#!/usr/bin/env python3
"""Independent pooled-statistic reaggregation with explicit invalid correction cells.
Consumes sufficient statistics only. Does not import the reanalysis runner. This
file changes no cached image, frame statistic, donor plan, or manuscript.
"""
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np

NBOOT=2000
SEED=20260907
LABELS=['below_floor','input_advantage','no_advantage','invalid_correction']
MOMENT_TOL=1e-10


def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)): return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.bool_,)): return bool(x)
    return x


def corr(P,G,C):
    out=np.full(np.broadcast_shapes(P.shape,G.shape,C.shape),np.nan,dtype=float)
    valid=(P>0)&(G>0)&np.isfinite(P)&np.isfinite(G)&np.isfinite(C)
    np.divide(C,np.sqrt(np.maximum(P,0)*np.maximum(G,0)),out=out,where=valid)
    return out


def estimates(a):
    P,G,C,O,GO,CO,N=a
    ri=corr(P,G,C); ro=corr(O,GO,CO)
    nf=np.full_like(P,np.nan,dtype=float)
    np.divide(N,P,out=nf,where=(P>0)&np.isfinite(P)&np.isfinite(N))
    basevalid=(P>N)&(N>=0)&np.isfinite(nf)&np.isfinite(ri)&np.isfinite(ro)
    rdraw=np.full_like(ri,np.nan)
    np.divide(C,np.sqrt(np.maximum(P-N,0)*np.maximum(G,0)),out=rdraw,where=basevalid)
    outbounds=basevalid&(np.abs(rdraw)>1+MOMENT_TOL)
    valid=basevalid&~outbounds
    # Clip only numerical overrun <=1e-10. Larger moment violations are invalid.
    rd=np.where(valid,np.clip(rdraw,-1,1),np.nan)
    gap=rd-ro
    lab=np.full(ri.shape,3,dtype=int)
    lab[valid&(rd<.2)]=0
    lab[valid&(rd>=.2)&(gap>.05)]=1
    lab[valid&(rd>=.2)&(gap<=.05)]=2
    return dict(input=ri,model=ro,corrected_raw=rdraw,corrected_bounded=rd,
                noise_over_power=nf,valid=valid,gap=gap,label=lab,
                corrected_out_of_bounds=outbounds,invalid_noise_ge_power=(N>=P)&np.isfinite(N)&np.isfinite(P),
                invalid_negative_noise=(N<0)&np.isfinite(N),
                invalid_power=(P<=0)|(G<=0)|(O<=0)|(GO<=0),
                invalid_nonfinite=~(np.isfinite(P)&np.isfinite(G)&np.isfinite(C)&np.isfinite(O)&np.isfinite(GO)&np.isfinite(CO)&np.isfinite(N)),
                unstable_noise_fraction=(nf>.9)&(nf<1))


def conditional_quantile(x):
    x=np.asarray(x,dtype=float)
    return np.array([np.quantile(x[np.isfinite(x[:,j]),j],[.025,.975])
                     if np.isfinite(x[:,j]).any() else [np.nan,np.nan]
                     for j in range(x.shape[1])])


def finite_mean(x):
    valid=np.isfinite(x); out=np.full(x.shape[1:],np.nan)
    return np.divide(np.where(valid,x,0).sum(axis=0),valid.sum(axis=0),out=out,where=valid.sum(axis=0)>0)


def summarize(rows,bootstrap_n=NBOOT):
    rng=np.random.default_rng(SEED); out={}
    for exp in ['ALL']+sorted({r['exp'] for r in rows},key=lambda v:float(v[:-1])):
        rr=[r for r in rows if exp=='ALL' or r['exp']==exp]
        sc=sorted({r['scene'] for r in rr})
        ids=np.array([sc.index(r['scene']) for r in rr])
        a=[np.array([r[k][v] if v else r[k] for r in rr],dtype=float)
           for k,v in [('input','pp'),('input','pg'),('input','cx'),
                       ('model','pp'),('model','pg'),('model','cx'),('noise',None)]]
        pooled=estimates([x.sum(axis=0) for x in a]); frame=estimates(a)
        gs=[np.stack([x[ids==j].sum(axis=0) for j in range(len(sc))]) for x in a]
        counts=rng.multinomial(len(sc),np.repeat(1/len(sc),len(sc)),size=bootstrap_n)
        bs=estimates([counts@x for x in gs])
        nvalid=bs['valid'].sum(axis=0)
        conditional={lab:np.divide(((bs['label']==j)&bs['valid']).sum(0),nvalid,
                        out=np.full(nvalid.shape,np.nan),where=nvalid>0) for j,lab in enumerate(LABELS[:3])}
        uncond={lab:(bs['label']==j).mean(0) for j,lab in enumerate(LABELS)}
        residual=np.array([r['model']['residual_rgb'] for r in rr]).sum(0)
        old=list(a);old[-1]=np.array([r['noise_legacy'] for r in rr],dtype=float)
        oldp=estimates([x.sum(0) for x in old])
        d=dict(n_frames=len(rr),n_scenes=len(sc),input_pooled=pooled['input'],model_pooled=pooled['model'],
          corrected_input_pooled=pooled['corrected_bounded'],corrected_input_unbounded=pooled['corrected_raw'],
          corrected_estimate_out_of_bounds=pooled['corrected_out_of_bounds'],
          noise_over_power=pooled['noise_over_power'],correction_valid=pooled['valid'],
          corrected_gap=pooled['gap'],labels=[LABELS[i] for i in pooled['label']],
          input_frame_mean=finite_mean(frame['input']),model_frame_mean=finite_mean(frame['model']),
          corrected_input_frame_mean_valid_only=finite_mean(frame['corrected_bounded']),
          frame_mean_corrected_gap_valid_only=finite_mean(frame['gap']),
          corrected_gap_ci95_conditional_valid=conditional_quantile(bs['gap']),
          corrected_input_ci95_conditional_valid=conditional_quantile(bs['corrected_bounded']),
          corrected_input_unbounded_ci95_conditional_valid=conditional_quantile(np.where(bs['valid'],bs['corrected_raw'],np.nan)),
          model_pooled_ci95=conditional_quantile(bs['model']),
          bootstrap_valid_fraction=bs['valid'].mean(0),bootstrap_valid_replicates=nvalid,
          label_bootstrap_proportion_unconditional=uncond,label_bootstrap_proportion_conditional_valid=conditional,
          nominal_label_bootstrap_stability_unconditional=(bs['label']==pooled['label']).mean(0),
          bootstrap_noise_ge_signal_fraction=(bs['noise_over_power']>=1).mean(0),
          bootstrap_corrected_out_of_bounds_fraction=bs['corrected_out_of_bounds'].mean(0),
          frame_noise_ge_signal_fraction=(frame['noise_over_power']>=1).mean(0),
          frame_valid_fraction=frame['valid'].mean(0),
          frame_corrected_out_of_bounds_fraction=frame['corrected_out_of_bounds'].mean(0),
          residual_band_share=residual/residual.sum(),
          legacy_gain_weight_corrected_input=oldp['corrected_bounded'],
          correction_gain_weight_delta=pooled['corrected_bounded']-oldp['corrected_bounded'])
        for flag in ['invalid_noise_ge_power','invalid_negative_noise','invalid_power','invalid_nonfinite','corrected_out_of_bounds','unstable_noise_fraction']:
            d[flag]=pooled[flag]
            d['frame_'+flag+'_count']=frame[flag].sum(0)
            d['bootstrap_'+flag+'_count']=bs[flag].sum(0)
        # Descriptive equal-scene sensitivity pools each scene's within-scene means.
        sizes=np.bincount(ids,minlength=len(sc))
        eq=estimates([np.sum(x/sizes[:,None],axis=0) for x in gs])
        d['equal_scene_sensitivity']=dict(input_pooled=eq['input'],model_pooled=eq['model'],
             corrected_input_pooled=eq['corrected_bounded'],noise_over_power=eq['noise_over_power'],
             correction_valid=eq['valid'],labels=[LABELS[i] for i in eq['label']])
        out[exp]=d
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--frame-stats',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    src=json.loads(args.frame_stats.read_text())
    result=dict(spectral=summarize(src['rows']),bootstrap=dict(unit='scene',replicates=NBOOT,seed=SEED,
       estimator='retain every frame in each sampled scene; equal-frame target, not equal-scene mean',
       corrected_ci='conditional on N<P, nonnegative noise, finite positive powers, and |corrected rho|<=1+1e-10; coverage reported for every band',
       label_probability='resampling frequency, not a Bayesian probability or population class probability'),
       correction_policy='N>=P, negative noise, nonfinite/nonpositive powers, or |corrected rho|>1+1e-10 invalidate the primary correction. Only numerical overruns within 1e-10 are clipped. Raw moment estimate is retained separately.',
       uncertainty_limits='Conditions on first within-scene/exposure noise pair and fitted gains; scene bootstrap does not separately model finite noise-pair selection uncertainty.',
       source_sha256=hashlib.sha256(args.frame_stats.read_bytes()).hexdigest(),
       source=str(args.frame_stats),status='COMPLETE')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'COMPLETE','output':str(args.output),'cohorts':len(result['spectral'])}))

if __name__=='__main__': main()
