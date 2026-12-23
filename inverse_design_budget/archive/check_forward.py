"""Exploratory diagnostic only: training-shell-tuned quadratic ridge and
two-stage linear ridge + RBF Gaussian-process residual. No tuning on test.
Usage: python check_forward.py PATH/TO/physics_validation_results
All output is written to the current working directory.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
old=pd.read_csv(src/'forward_all_model_summary.csv')
old=old[old.dataset!='D5'].pivot(index='dataset',columns='model',values='test_sd_nrmse_median')
alphas=[1e-4,1e-3,.01,.1,1.,10.,100.]
grid=[(l,v) for l in [.35,.55,.85,1.30,2.] for v in [.005,.015,.05,.15]]
def rmserr(y,yhat):return np.sqrt(np.mean((y-yhat)**2,axis=0))
def gpgrid(x,y,xq):
    d=cdist(x,x,'sqeuclidean');q=cdist(xq,x,'sqeuclidean')
    for l,v in grid:
        k=np.exp(-d/(2*l*l))+np.eye(len(x))*v
        yield np.exp(-q/(2*l*l))@solve(k,y,assume_a='pos')
def ridge_ss(x,y,core,xt):
    preds=[];train=[];tests=[]
    for a in alphas:
        model=Ridge(alpha=a).fit(x[core],y[core])
        preds.append(model.predict(x));model.fit(x,y)
        tests.append(model.predict(xt));train.append(model.predict(x))
    scores=np.array([rmserr(y[~core],p[~core]) for p in preds])
    aa=scores.argmin(axis=0);index=np.arange(y.shape[1])
    return tuple(np.array(v)[aa,:,index].T for v in [preds,train,tests])+(aa,)
with threadpool_limits(limits=1):
    rows=[]
    for j,nx in [(1,5),(2,2),(3,4),(4,6),(6,5),(7,7)]:
        ds='D'+str(j);data=pd.read_csv(src/'datasets'/f'{ds}_data.csv')
        tr=data[data.split=='train'].iloc[:,1:].to_numpy(float)
        te=data[data.split=='test'].iloc[:,1:].to_numpy(float)
        for r in range(5):
            ix=np.sort(np.random.default_rng(10000+211*j+1009*r).choice(len(tr),max(28,min(len(tr),int(round(.9*len(tr))))),replace=False))
            smp=tr[ix];sc=StandardScaler().fit(smp[:,:nx]);x=sc.transform(smp[:,:nx]);xt=sc.transform(te[:,:nx])
            sy=StandardScaler().fit(smp[:,nx:]);y=sy.transform(smp[:,nx:]);yt=te[:,nx:]
            nn=np.sort(cdist(x,x),axis=1)[:,1:6].mean(1);core=nn<=np.quantile(nn,.7)
            if (~core).sum()<4:core[np.argsort(nn)[-4:]]=False
            trend_in,trend_full,rid,aa=ridge_ss(x,y,core,xt)
            pf=PolynomialFeatures(degree=2,include_bias=False).fit(x)
            _,_,quad,aq=ridge_ss(pf.transform(x),y,core,pf.transform(xt))
            def choose_gpr(m0,m1,mt):
                scores=np.array([rmserr(y[~core],m0[~core]+v) for v in gpgrid(x[core],(y-m0)[core],x[~core])])
                b=scores.argmin(axis=0)
                curve=np.array(list(gpgrid(x,y-m1,xt)))
                return mt+curve[b,:,np.arange(y.shape[1])].T,b
            gp,gg=choose_gpr(np.zeros_like(y),np.zeros_like(y),np.zeros_like(rid))
            trend,gt=choose_gpr(trend_in,trend_full,rid)
            for nm,pr in [('Ridge_check',rid),('RBF_check',gp),('Quadratic_Ridge',quad),('Ridge_plus_RBF_residual',trend)]:
                err=rmserr(yt,sy.inverse_transform(pr))/np.maximum(yt.std(0,ddof=1),1e-12)
                rows.append(dict(dataset=ds,rep=r,method=nm,mean_nrmse=err.mean(),alpha_indices=';'.join(map(str,aq if nm=='Quadratic_Ridge' else aa)) if nm!='RBF_check' else '',gp_grid_indices=';'.join(map(str,gg if nm=='RBF_check' else gt)) if nm in ['RBF_check','Ridge_plus_RBF_residual'] else ''))
    q=pd.DataFrame(rows);q.to_csv('forward_diagnostic_runs.csv',index=False)
    p=q.pivot_table(index='dataset',columns='method',values='mean_nrmse',aggfunc='median')
    comp=old[['Tuned-Ridge','Tuned-RBF-GPR','AD-ADE-GPR','AD-ADE-SVR']].join(p)
    print(comp.round(5).to_string())
    print('largest absolute difference against archived controls:',(comp['Tuned-Ridge']-comp.Ridge_check).abs().max(),(comp['Tuned-RBF-GPR']-comp.RBF_check).abs().max())
    comp.to_csv('forward_diagnostic.csv')
