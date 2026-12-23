"""Quota experiment. Run from release root. Records are keyed by system, draw and 0-based target.
Creates plans before simulator answers; the contrast is set in DESIGN.md.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import qmc
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from systems import bounds,setup
from compare import Model,fit_forward
from time import perf_counter
folder=Path('extension')
names={1:'Reactor',6:'Grains',8:'Exchanger',9:'Sorption'}
def box(s):
    if s in (1,6): return bounds(s)
    if s==8:
        # hot/cold inlet temperature (K), heat-capacity rates and conductance (kW/K)
        return np.array([[360,450],[285,330],[1,6],[1,6],[.5,10]]),np.array([[380,430],[295,320],[2,5],[2,5],[2,8]])
    assert s==9
    # initial concentrations (mmol/L), volumetric site inventory (mmol/L), affinity (L/mmol)
    return np.array([[.2,4],[.2,4],[.5,6],[.2,4],[.2,4]]),np.array([[1,3],[1,3],[1.5,4.5],[1,3],[1,3]])
def heat(x):
    th,tc,ch,cc,u=x
    cm=min(ch,cc);z=cm/max(ch,cc);n=u/cm
    h=-np.expm1(-n*(1-z))
    eff=h/(1-z+z*h) if abs(1-z)>1e-10 else n/(1+n)
    q=cm*eff*(th-tc)
    a=th-q/ch; b=tc+q/cc
    dif1=th-b; dif2=a-tc
    assert min(dif1,dif2)>0
    lm=(dif1-dif2)/np.log(dif1/dif2) if abs(dif1-dif2)>1e-7 else (dif1+dif2)/2
    assert abs(q-u*lm)<1e-6
    return np.array([a,b,q])
def sorption(x):
    a,b,k,p,q=x
    def residual(v):return v*(1+p*a/(1+p*v)+q*b/(1+q*v))-k
    v=brentq(residual,0,k,xtol=1e-13)
    x1=a/(1+p*v);x2=b/(1+q*v)
    assert abs(k-(a-x1+b-x2+v))<1e-9
    return np.array([x1,x2,(k-v)/k])
def simulator(s,r):
    return setup(s,r) if s in (1,6) else {8:heat,9:sorption}[s]
def make(s,r):
    B,C=box(s); sim=simulator(s,r)
    def lhs(b,n,j):
        return qmc.scale(qmc.LatinHypercube(5,seed=412000+100*s+2*r+j).random(n),*b.T)
    tr=lhs(C,120,0)
    pool=lhs(B,384,1)
    delta=.035*np.ptp(B,axis=1)
    te=pool[np.any((pool<C[:,0]-delta)|(pool>C[:,1]+delta),axis=1)][:48]
    assert len(te)==48
    X=np.vstack((tr,te)); y=np.array([sim(x) for x in X])
    df=pd.DataFrame(np.c_[X,y],columns=['x1','x2','x3','x4','x5','y1','y2','y3'])
    df.insert(0,'split',['train']*120+['test']*48)
    df.to_csv(f'data/D{s}_{r}.csv',index=False)
def shortlist(pool,B,s,init=(),n=10,cut=.025):
    kept=list(init); w=np.ptp(B,axis=1)
    if len(kept)>=n:return kept[:n]
    for x in pool:
        if (x<B[:,0]).any() or (x>B[:,1]).any():continue
        if s==6:
            x=x.copy();x[-1]=np.rint(x[-1])
        if not kept or np.all(np.linalg.norm((x-np.array(kept))/w,axis=1)>cut):
            kept.append(x)
        if len(kept)==n:break
    return kept
def plan(s,r):
    folder.mkdir(exist_ok=True)
    if s>=8:make(s,r)
    B,_=box(s); seed=98220+100*s+r
    d=pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,1:].to_numpy()
    X=d[:120,:5];Y=d[:120,5:];T=d[120:,5:]; sd=Y.std(0,ddof=1)
    near=cdist(T/sd,Y/sd).min(axis=1)/np.sqrt(len(sd))
    start=perf_counter()
    predict,_=fit_forward(X,Y)
    pool=qmc.scale(qmc.Sobol(5,seed=seed).random_base2(12),*B.T)
    if s==6:pool[:,-1]=np.rint(pool[:,-1])
    phat=predict(pool)
    splits=[perf_counter()-start];models={}
    for k,kind in [('Point7','Absolute7'),('Pair','Transition')]:
        start=perf_counter();models[k]=Model(X,Y,kind,seed);splits.append(perf_counter()-start)
    info=[]; lists=[]; seen={}
    for i,t in enumerate(T):
        if near[i]<=.5:continue
        def keep(m,j,pts,nd):
            assert len(pts)==10
            ids=[seen.setdefault(tuple(x),len(seen)) for x in pts]
            lists.append([i,m,j,nd,*ids])
        then=perf_counter()
        ranked=pool[np.argsort(np.linalg.norm((phat-t)/sd,axis=1))]
        screen=shortlist(ranked,B,s)
        q0=perf_counter()-then
        keep('Screen',0,screen,0)
        keep('Spread',0,shortlist(ranked,B,s,cut=.15),0)
        for k,model in models.items():
            then=perf_counter()
            cand=model.predict(t)
            direct=shortlist(cand,B,s)
            q1=perf_counter()-then
            for j in range(1,11):
                sel=direct[:j]
                keep(k,j,shortlist(ranked,B,s,init=sel),len(sel))
            info.append([i,k,model.K,len(direct),*splits,q0,q1])
    pd.DataFrame({'target':range(len(T)),'nearest':near}).to_csv(folder/f'near_{s}_{r}.csv',index=False)
    pd.DataFrame(info,columns='target source K n_direct screen_fit point_fit pair_fit screen_query direct_query'.split()).to_csv(folder/f'setup_{s}_{r}.csv',index=False)
    pd.DataFrame(lists,columns=['target','method','quota','supplied']+[f'p{a+1}' for a in range(10)]).to_csv(folder/f'lists_{s}_{r}.csv',index=False)
    xx=pd.DataFrame(list(seen),columns=['x1','x2','x3','x4','x5'])
    xx.to_csv(folder/f'inputs_{s}_{r}.csv',index_label='id')
    print('frozen',s,r,len(xx),flush=True)
def block(task):
    s,r,pts=task;sim=simulator(s,r)
    return np.array([sim(x) for x in pts])
def check(s,r,worker):
    inputs=pd.read_csv(folder/f'inputs_{s}_{r}.csv',float_precision='round_trip').iloc[:,1:].to_numpy()
    arr=np.vstack(list(worker.map(block,[(s,r,inputs[a:a+12]) for a in range(0,len(inputs),12)])))
    assert np.isfinite(arr).all()
    pd.DataFrame(arr,columns=['y'+str(i+1) for i in range(arr.shape[1])]).to_csv(folder/f'outputs_{s}_{r}.csv',index_label='id')
    print('solved',s,r,len(arr),flush=True)
if __name__=='__main__':
    jobs=[(s,r) for s in (6,1,8,9) for r in range(4,8)]
    with threadpool_limits(1),ProcessPoolExecutor(5) as worker:
        fs=[worker.submit(plan,s,r) for s,r in jobs]
        for (s,r),f in zip(jobs,fs):
            f.result();check(s,r,worker)
