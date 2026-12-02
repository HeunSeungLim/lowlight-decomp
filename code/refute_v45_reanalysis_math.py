#!/usr/bin/env python3
"""Synthetic-only independent oracle tests. No real-dataset result is simulated.
The subject may be imported to call its functions; all expected quantities are
computed independently using direct DFT matrices, direct LS, or expanded resamples.
"""
import hashlib, importlib.util, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'paper_tables/evidence/math_audit_synthetic.json'

def module(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
subject=module('subject',HERE/'audit_v45_reanalysis.py')
validity=module('validity',HERE/'audit_v45_reanalysis_validity.py')
subject.H=32;subject.W=48;subject.RIDX=subject.geometry()
checks=[]
def test(name,ok,**data):
    checks.append(dict(name=name,passed=bool(ok),**data))

rng=np.random.default_rng(9307)
y=rng.uniform(.2,.9,(3,32,48));g=.15+.5*y+rng.normal(0,.13,y.shape)
# Direct least squares over explicitly selected pixels, no closed-form cancellation.
yvec=y.reshape(-1,1);a=np.linalg.lstsq(yvec,g.ravel(),rcond=None)[0]
expected0=np.mean((yvec@a-g.ravel())**2)
fit=np.empty_like(y)
for top in range(0,32,16):
    for left in range(0,48,16):
        z=y[:,top:top+16,left:left+16];t=g[:,top:top+16,left:left+16]
        b=np.linalg.lstsq(z.reshape(-1,1),t.ravel(),rcond=None)[0][0]
        fit[:,top:top+16,left:left+16]=b*z
expected16=np.mean((fit-g)**2)
observed=subject.block_mse(y,g)
test('block LS vs direct explicit block least squares',np.allclose(observed,[expected0,expected16],rtol=0,atol=2e-15),max_abs_error=float(np.max(abs(np.array(observed)-[expected0,expected16]))))
# Dense DFT implementation independent of np.fft.
Dm=np.exp(-2j*np.pi*np.outer(np.arange(32),np.arange(32))/32)
Dn=np.exp(-2j*np.pi*np.outer(np.arange(48),np.arange(48))/48)
fy=np.stack([Dm@c@Dn.T/(32*48) for c in y]);fg=np.stack([Dm@c@Dn.T/(32*48) for c in g])
coords0=np.where(np.arange(32)<16,np.arange(32),np.arange(32)-32)/32
coords1=np.where(np.arange(48)<24,np.arange(48),np.arange(48)-48)/48
radius=np.sqrt(coords0[:,None]**2+coords1[None,:]**2)
edges=[0,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,np.sqrt(.5)+1e-9]
ly=.299*fy[0]+.587*fy[1]+.114*fy[2];lg=.299*fg[0]+.587*fg[1]+.114*fg[2]
expected=[]
for k in range(11):
    m=(radius<=edges[k+1])&((radius>edges[k]) if k else (radius>=0))
    expected.append([np.sum(abs(ly[m])**2),np.sum(abs(lg[m])**2),np.sum((ly[m]*lg[m].conj()).real)])
s=subject.spectral(y,g);observed=np.stack([s['pp'],s['pg'],s['cx']],axis=1)
test('band powers and real cross terms vs dense direct DFT',np.allclose(observed,expected,rtol=0,atol=5e-15),max_abs_error=float(np.max(abs(observed-expected))))
# One duplicated scene and two singleton scenes prove scene cluster weighting.
rows=[]
for i,scene in enumerate(['a','a','a','b','c']):
    P=(np.arange(11)+2.)*(i+1);G=(np.arange(11)+1.)*(i+2)
    C=np.sqrt(P*G)*(.25+.03*i);O=P*1.3;CO=np.sqrt(O*G)*.29
    make=lambda p,c:dict(pp=p,pg=G,cx=c,ppc=np.repeat(p[None]/3,3,0),pgc=np.repeat(G[None]/3,3,0),cxc=np.repeat(c[None]/3,3,0),residual_rgb=p+G-2*c)
    rows.append(dict(scene=scene,exp='0.1s',input=make(P,C),model=make(O,CO),noise=P*.1,noise_c=np.repeat((P*.1)[None]/3,3,0),noise_legacy=P*.1))
summary=subject.spectral_summary(rows,bootstrap_n=257)['ALL']
vsummary=validity.summarize(rows,bootstrap_n=257)['ALL']
counts=np.random.default_rng(20260907).multinomial(3,[1/3]*3,size=257)
bs=[]
for n in counts:
    expanded=[]
    for j,sc in enumerate(['a','b','c']):
        expanded += [r for r in rows if r['scene']==sc]*int(n[j])
    P=np.sum([r['input']['pp'] for r in expanded],axis=0);G=np.sum([r['input']['pg'] for r in expanded],axis=0)
    C=np.sum([r['input']['cx'] for r in expanded],axis=0);N=np.sum([r['noise'] for r in expanded],axis=0)
    O=np.sum([r['model']['pp'] for r in expanded],axis=0);CO=np.sum([r['model']['cx'] for r in expanded],axis=0)
    bs.append(C/np.sqrt((P-N)*G)-CO/np.sqrt(O*G))
expectedci=np.quantile(bs,[.025,.975],axis=0).T
for tag,s,key in [('runner',summary,'corrected_gap_ci95'),('validity',vsummary,'corrected_gap_ci95_conditional_valid')]:
    test(tag+' scene bootstrap vs explicitly expanded frames',np.allclose(s[key],expectedci,rtol=0,atol=2e-15),max_abs_error=float(np.max(abs(s[key]-expectedci))))
# Invalid N>=P must not become a confident corrected correlation or class.
invalidrows=[]
for r in rows:
    q=dict(r);q['noise']=q['input']['pp']*1.1;invalidrows.append(q)
old=subject.spectral_summary(invalidrows,bootstrap_n=257)['ALL'];new=validity.summarize(invalidrows,bootstrap_n=257)['ALL']
test('runner reproduces known invalid-cell flaw',np.isfinite(old['corrected_input_pooled']).all() and all(v!='invalid_correction' for v in old['labels']),expected_failure=True,synthetic_observed_labels=old['labels'])
test('validity masks N>=P, has no spurious CI, and records 0 valid draws',np.isnan(new['corrected_input_pooled']).all() and np.isnan(new['corrected_gap_ci95_conditional_valid']).all() and all(v=='invalid_correction' for v in new['labels']) and (new['bootstrap_valid_replicates']==0).all())
# N<P with impossible deattenuated correlation also invalid, including at 1+tol.
P=np.ones(4);N=np.array([.2,.2,.2,.2]);G=np.ones(4);C=np.sqrt(.8)*np.array([.9,1+5e-11,1+2e-10,1.2]);O=np.ones(4);CO=np.ones(4)*.3
z=validity.estimates([P,G,C,O,G,CO,N])
test('impossible corrected moments excluded with numerical tolerance',np.array_equal(z['valid'],[1,1,0,0]) and np.array_equal(z['corrected_out_of_bounds'],[0,0,1,1]))
# NaN-containing columns cannot erase otherwise valid conditional quantiles.
a=np.array([[np.nan,.1,np.nan],[.1,np.nan,np.nan],[.3,.4,np.nan]])
q=validity.conditional_quantile(a)
test('conditional quantile filters nonfinite, all-invalid returns NaN',np.allclose(q[:2],[[.105,.295],[.1075,.3925]]) and np.isnan(q[2]).all())
# ai^2 weighting identity is verified on heteroscedastic scaling of an explicit noise vector.
d=rng.normal(size=(3,32,48));a=np.array([.5,2.,3.])
N0=subject.noise_power(d)[0]
independent=[]
for ai in a:
    f=np.stack([Dm@(ai*c)@Dn.T/(32*48) for c in d]);l=.299*f[0]+.587*f[1]+.114*f[2]
    independent.append(np.array([np.sum(abs(l[(radius<=edges[k+1])&((radius>edges[k]) if k else (radius>=0))])**2)/2 for k in range(11)]))
err=np.max(abs(np.sum(independent,axis=0)-np.sum(a*a)*N0))
test('each target gain squared before noise pooling',err<2e-14,max_abs_error=float(err))
result=dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',synthetic_only=True,
    note='Synthetic arrays validate mathematics only and are not paper performance evidence.',checks=checks,
    runner_sha256=hashlib.sha256((HERE/'audit_v45_reanalysis.py').read_bytes()).hexdigest(),
    validity_sha256=hashlib.sha256((HERE/'audit_v45_reanalysis_validity.py').read_bytes()).hexdigest())
OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
assert result['status']=='PASS'

# Separate real-data arithmetic audit, using saved actual sufficient statistics.
# This output is distinct from the synthetic checks above.
REAL=HERE.parent/'paper_tables/evidence/reanalysis'
if (REAL/'summary.json').exists() and (REAL/'control_rows.json').exists():
    source=json.loads((REAL/'summary.json').read_text())
    controls=json.loads((REAL/'control_rows.json').read_text())['rows']
    spectra=json.loads((REAL/'frame_stats.json').read_text())['rows']
    realchecks=[]
    def realtest(name,ok,**kw):realchecks.append(dict(name=name,passed=bool(ok),**kw))
    noisedelta=max(np.max(abs(np.array(r['noise'])-r['input_gain']**2*np.array(r['noise_raw']))) for r in spectra)
    realtest('noise applies the target frame gain squared',noisedelta<1e-11,max_abs_error=float(noisedelta))
    pairfail={'same_scene':0,'cross_scene':0,'exposure':0,'self_donor':0}
    for i,r in enumerate(controls):
        for d in r['draws']:
            a=controls[d['same_donor']];b=controls[d['cross_donor']]
            pairfail['same_scene']+=a['scene']!=r['scene'];pairfail['cross_scene']+=b['scene']==r['scene']
            pairfail['exposure']+=(a['exp']!=r['exp'])+(b['exp']!=r['exp'])
            pairfail['self_donor']+=d['same_donor']==i
    realtest('all 1794 same and 1794 cross donor assignments respect scene and exposure',not any(pairfail.values()),violations=pairfail)
    rng=np.random.default_rng(20260907)
    records={}
    for e in ['ALL']+sorted({r['exp'] for r in controls},key=lambda x:float(x[:-1])):
        rr=[r for r in controls if e=='ALL' or r['exp']==e];sc=sorted({r['scene'] for r in rr})
        count=rng.multinomial(len(sc),np.full(len(sc),1/len(sc)),size=2000)
        # Frame weights from scene multiplicities are formed directly per frame;
        # unlike the runner, no group sum/count matrix is used.
        framew=count[:,[sc.index(r['scene']) for r in rr]]
        raw=np.array([10*np.log10(r['raw_mse'][0]/r['raw_mse'][1]) for r in rr])
        arr={tag:np.array([[10*np.log10(d[tag+'_mse'][0]/d[tag+'_mse'][1]) for d in r['draws']] for r in rr]) for tag in ['white','same','cross']}
        avg={tag:np.mean(x,axis=1) for tag,x in arr.items()}
        means={tag:float(v.mean()) for tag,v in avg.items()}
        ref=source['controls'][e]
        err=max(abs(means[tag]-ref[tag+'_d16_mean']) for tag in means)
        ci= np.quantile((framew@(avg['same']-avg['cross']))/framew.sum(1),[.025,.975])
        err=max(err,np.max(abs(ci-ref['same_minus_cross_d16_ci95'])))
        den=framew@(raw-avg['white']);num=framew@(avg['cross']-avg['white'])
        ci2=np.quantile(num/den,[.025,.975])
        err=max(err,np.max(abs(ci2-ref['cross_retention_ci95'])))
        realtest(e+' paired scene-bootstrap controls match independent frame weights',err<1e-12,max_abs_error=float(err))
        realtest(e+' retention denominator positive in every bootstrap draw',bool(np.min(den)>0),min_denominator_sum=float(np.min(den)))
        records[e]=dict(conditional_cross_retention=float(np.mean(avg['cross']-avg['white'])/np.mean(raw-avg['white'])),ci95=ci2.tolist(),paired_same_minus_cross_ci95=ci.tolist())
    realout=dict(status='PASS' if all(c['passed'] for c in realchecks) else 'FAIL',actual_saved_statistics=True,
       checks=realchecks,controls=records,
       statistical_scope='CIs resample target scenes conditional on fixed donor draws. They do not integrate donor-population or within-scene noise-pair selection uncertainty.',
       source_sha256={p:hashlib.sha256((REAL/p).read_bytes()).hexdigest() for p in ['summary.json','control_rows.json','frame_stats.json']})
    (HERE.parent/'paper_tables/evidence/math_audit_real.json').write_text(json.dumps(realout,indent=2)+'\n')
    print(json.dumps(realout,indent=2))
    assert realout['status']=='PASS'
