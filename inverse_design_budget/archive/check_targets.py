"""Descriptive audit of pinned validation results. No fits, no new simulator calls.
Run with Python, numpy, scipy and pandas. The first argument is the path to
evidence_gated_extrapolation/physics_validation_results in DCEKit at commit
ebc3138c22358b11e56a6f6700435223a2a698cb. Writes two CSV files in the current directory.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from math import sqrt
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
f=pd.read_csv(src/'inverse_metrics_fair_raw.csv')
f=f[f.dataset.isin(['D1','D2','D3','D4','D6'])].copy()
key=['dataset','rep','target_index']
assert len(f)==360 and not f.duplicated(key+['method']).any()
assert (f.groupby(key).size()==3).all()
def split(n,rep,seed):
    count=max(28,min(n,int(round(.9*n))))
    return np.sort(np.random.default_rng(seed+1009*rep).choice(n,count,replace=False))
def distances(ref,queries):
    sd=ref.std(0);sd=np.where(sd<1e-10,1.,sd)
    zz=(ref-ref.mean(0))/sd
    zq=(queries-ref.mean(0))/sd
    cutoff=np.quantile(np.sort(cdist(zz,zz),axis=1)[:,1:6].mean(1),.90)
    return np.sort(cdist(zq,zz),axis=1)[:,:5].mean(1)/max(cutoff,1e-10)
def outside(ref,y):
    return ((y<ref.min(0)-1e-10)|(y>ref.max(0)+1e-10)).any(axis=1)
out=[]
for ds,dg in f.groupby('dataset'):
    j=int(ds[1]);nvar={1:5,2:2,3:4,4:6,6:5}[j]
    data=pd.read_csv(src/'datasets'/f'{ds}_data.csv')
    tr=data.loc[data.split=='train'].iloc[:,1:].to_numpy(float)
    te=data.loc[data.split=='test'].iloc[:,1:].to_numpy(float)
    for rep,g in dg.groupby('rep'):
        ti=np.sort(g.target_index.unique());assert len(ti)==8
        assert np.array_equal(ti,np.sort(np.random.default_rng(70000+j*701+rep).choice(len(te),8,replace=False)))
        fit=tr[split(len(tr),rep,50000+j*313)]
        x=fit[:,:nvar];y=fit[:,nvar:];yt=te[ti,nvar:];xt=te[ti,:nvar]
        scales=y.std(0,ddof=1);scales=np.where(scales<1e-10,1.,scales)
        dist=cdist(yt/scales,y/scales)/sqrt(y.shape[1])
        frame=pd.DataFrame(dict(dataset=ds,rep=rep,target_index=ti,nearest_y_error=dist.min(1),
                                test_x_ad=distances(x,xt),target_y_5nn=distances(y,yt),target_y_outside_box=outside(y,yt)))
        for m in ['Absolute','Transition','EGC']:
            rr=g[g.method==m+'-GMR'].sort_values('target_index')
            assert np.array_equal(ti,rr.target_index.to_numpy())
            for c,k in [('response_nrmse','top1'),('topk_response_nrmse','top3'),('top5_response_nrmse','top5'),('candidate_count','count')]:
                frame[m+'_'+k]=rr[c].to_numpy()
            if m=='EGC':
                frame['EGC_status']=rr.rejection_reason.to_numpy()
                candidate=rr[['candidate_'+c for c in data.columns[1:nvar+1]]].to_numpy()
                frame['EGC_first_x_ad']=distances(x,candidate)
        out.append(frame)
a=pd.concat(out,ignore_index=True)
a.to_csv('target_audit.csv',index=False)
print('instances, unique source rows, original x outside, y outside box, y outside 5nn, EGC first x outside')
print(len(a),len(a.drop_duplicates(['dataset','target_index'])),(a.test_x_ad>1).sum(),a.target_y_outside_box.sum(),(a.target_y_5nn>1).sum(),(a.EGC_first_x_ad>1).sum())
table=[]
for tol in [0.5,1.0]:
    for ds in ['All','D1','D2','D3','D4','D6']:
        z=a.copy() if ds=='All' else a[a.dataset==ds].copy()
        covered=z.nearest_y_error<=tol;remaining=~covered
        row=dict(dataset=ds,threshold=tol,n=len(z),covered=sum(covered),remaining=sum(remaining))
        for m in ['Absolute','Transition','EGC']:
            for k in ['top1','top3','top5']:
                ok=z[m+'_'+k]<=tol
                row[m+'_'+k]=sum(ok)
                row[m+'_'+k+'_new']=sum(ok&remaining)
            row[m+'_nominal_candidates']=int(z[m+'_count'].sum())
        E=z.EGC_top5<=tol;T=z.Transition_top5<=tol
        row.update(only_E=sum(E&~T),only_T=sum(T&~E),both=sum(T&E),neither=sum(~T&~E),EGC_only_uncovered=sum(E&~T&remaining),Transition_only_uncovered=sum(T&~E&remaining))
        table.append(row)
        if ds=='All':
            print('threshold:',tol,'EGC successes on previously covered',sum(E&covered),'y outside box / successes',sum(z.target_y_outside_box),sum(z.target_y_outside_box&E))
            print('previously uncovered both successes, E only, T only, neither:',sum(remaining&T&E),sum(remaining&~T&E),sum(remaining&T&~E),sum(remaining&~T&~E))
            print('unique by ds + test index, mean across reps (not pooled):')
            print(pd.DataFrame(dict(ds=z.dataset,idx=z.target_index,covered=covered,E=E,T=T)).groupby(['ds','idx']).mean().mean())
result=pd.DataFrame(table);result.to_csv('comparison_audit.csv',index=False)
print(result[['dataset','threshold','n','covered','remaining','Absolute_top5_new','Transition_top5_new','EGC_top5_new','only_E','only_T']].to_string(index=False))
print(result.loc[result.dataset=='All'].T)
assert len(a)==120 and len(a.drop_duplicates(['dataset','target_index']))==98
assert a.EGC_top5.notna().sum()==105 and (a.EGC_top5<=1).sum()==98 and (a.Transition_top5<=1).sum()==97
