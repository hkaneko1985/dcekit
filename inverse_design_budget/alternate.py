"""Post hoc control: replace direct first slot by the top prediction from an
independently scrambled 4096-point Sobol pool, with the same forward model."""
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from compare import fit_forward,unique
from systems import setup,bounds
from pathlib import Path

def extra():
    rows=[]
    for s in (1,6):
        for r in range(4,8):
            check=pd.read_csv(f'holdout/check_{s}_{r}.csv',float_precision='round_trip')
            d=pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,1:].to_numpy()
            X=d[:120,:5];Y=d[:120,5:];sd=Y.std(0,ddof=1)
            pred,_=fit_forward(X,Y); b=bounds(s)[0]
            pool=qmc.scale(qmc.Sobol(5,seed=998820+100*s+r).random_base2(12),*b.T)
            if s==6:pool[:,-1]=np.rint(pool[:,-1])
            h=pred(pool)
            sim=setup(s,r)
            for i,g in check[check.method=='Screen'].groupby('target'):
                t=d[120+i,5:]
                x=pool[np.argmin(np.linalg.norm((h-t)/sd,axis=1))]
                out=sim(x)
                assert np.isfinite(out).all()
                e=np.sqrt(np.mean(((out-t)/sd)**2))
                Q=g[['x1','x2','x3','x4','x5']].to_numpy()
                plan=unique(np.vstack([x,Q]),b,s)
                assert len(plan)==5
                err=[e]+[g.error.to_numpy()[np.where((Q==z).all(1))[0][0]] for z in plan[1:]]
                rows.append([s,r,i,g.nearest.iloc[0],*x,*err])
    df=pd.DataFrame(rows,columns=['system','rep','target','nearest','x1','x2','x3','x4','x5','err1','err2','err3','err4','err5'])
    df.to_csv('alternate.csv',index=False)
    for eps in [.5,1.]:
        for s in [1,6,0]:
            sub=df[df.nearest>eps]
            if s:sub=sub[sub.system==s]
            passed=sub.iloc[:,-5:].to_numpy()<=eps
            print(eps,s,len(sub),passed[:,0].sum(),passed[:,:3].any(1).sum(),passed.any(1).sum(),np.where(passed.any(1),1+passed.argmax(1),5).sum())
if __name__=='__main__':
    with threadpool_limits(1):extra()
