"""Analytic four-branch check; all four target preimages known exactly."""
from compare import Model,unique,fit_forward
from threadpoolctl import threadpool_limits
from scipy.stats import qmc
from itertools import product
import pandas as pd
import numpy as np
def branch_check():
    B=np.array([[-1.6,1.6]]*2)
    hits=[];samples=[]
    for r in range(4):
        X=2*qmc.LatinHypercube(2,seed=6070+r).random(120)-1
        Y=X**2; sd=Y.std(0,ddof=1)
        tr=np.array(list(product([1.10,1.20,1.30,1.40],repeat=2)))**2
        assert all(np.min(np.linalg.norm((Y-t)/sd,axis=1))/np.sqrt(2)>.5 for t in tr)
        assert np.min(tr)>.5*np.sqrt(2)*sd.max()
        seed=1905+r
        pred,opt=fit_forward(X,Y)
        pool=qmc.scale(qmc.Sobol(2,seed=seed).random_base2(12),*B.T)
        phat=pred(pool)
        for kind in ('Absolute','Absolute7','Transition','One','Endpoint','Shuffle','Screen','Search'):
            if kind not in ['Search','Screen']: M=Model(X,Y,'Transition' if kind=='One' else kind,seed)
            for i,t in enumerate(tr):
                if kind=='Screen':V=pool[np.argsort(np.linalg.norm((phat-t)/sd,axis=1))]
                elif kind=='Search':V,_=opt(t,B,qmc.Sobol(2,seed=seed).random_base2(3))
                else: V=M.predict(t,1 if kind=='One' else 12)
                P=unique(V,B,0)
                seen=set()
                for rank,x in enumerate(P,1):
                    e=np.sqrt(np.mean(((x**2-t)/sd)**2))
                    if e<=.5:seen.add(tuple(np.sign(x)))
                    samples.append([r,i,kind,rank,*t,*x,e])
                hits.append([r,i,kind,len(P),len(seen),int(bool(seen)),int(len(seen)==4)])
    pd.DataFrame(samples,columns=['rep','target','method','rank','y1','y2','x1','x2','error']).to_csv('branch_candidates.csv',index=False)
    tab=pd.DataFrame(hits,columns=['rep','target','method','issued','branches','any','all'])
    tab.to_csv('branches.csv',index=False)
    print(tab.groupby('method')[['issued','branches','any','all']].sum())
if __name__=='__main__':
    with threadpool_limits(1):branch_check()
