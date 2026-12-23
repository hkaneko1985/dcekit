"""Holdout stage: fix one direct proposal from Absolute7 then fill with Screen.
Also retain Transition-first as a secondary policy. All three compete on
new draws r=4..7 at epsilon=.5 with 1.0 as sensitivity. No retuning.
Generate full slates without seeing their simulated responses.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from scipy.stats import qmc
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from systems import generate,bounds,setup
from compare import Model,fit_forward,unique
from verify import evaluate

def lists(s,r):
    b,_=bounds(s); seed=98220+100*s+r
    data=pd.read_csv('data/D%d_%d.csv'%(s,r)).iloc[:,1:].to_numpy()
    X=data[:120,:5]; Y=data[:120,5:]; T=data[120:,5:]
    std=Y.std(0,ddof=1)
    dist=cdist(T/std,Y/std)/np.sqrt(T.shape[1])
    pred,_=fit_forward(X,Y)
    pool=qmc.scale(qmc.Sobol(5,scramble=True,seed=seed).random_base2(12),*b.T)
    if s==6:pool[:,-1]=np.rint(pool[:,-1])
    phat=pred(pool)
    models={m: Model(X,Y,m,seed) for m in ('Absolute7','Transition')}
    rows=[]
    for i,t in enumerate(T):
        screen=unique(pool[np.argsort(np.linalg.norm((phat-t)/std,axis=1))],b,s)
        for m in ('Screen','Absolute7','Transition'):
            first=unique(models[m].predict(t),b,s)[:1] if m!='Screen' else []
            plan=unique(np.vstack([first,screen]) if len(first) else screen,b,s)
            assert len(plan)==5
            for j,x in enumerate(plan):
                rows.append([s,r,i,dist[i].min(),m,j+1,bool(len(first) and j==0),*x])
    out=pd.DataFrame(rows,columns=['system','rep','target','nearest','method','rank','direct','x1','x2','x3','x4','x5'])
    out.to_csv(f'holdout/issued_{s}_{r}.csv',index=False)
    return out

def run(s,r,pool):
    df=lists(s,r)
    a=df[df.nearest>.5].copy()
    z=pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,6:].to_numpy()
    key=['x1','x2','x3','x4','x5']
    q=a[key].drop_duplicates()
    X=q.to_numpy(); sim=[]
    tasks=[(s,r,i,X[i:i+6]) for i in range(0,len(X),6)]
    for i,rows in pool.map(evaluate,tasks):sim.extend(rows)
    y=np.array(sim)[:,2:]
    assert np.isfinite(y).all()
    cols=['out'+str(i+1) for i in range(y.shape[1])]
    q[cols]=y
    a=a.merge(q,on=key,how='left',validate='many_to_one')
    a['error']=np.sqrt(np.mean(((a[cols].to_numpy()-z[120+a.target.to_numpy()])/z[:120].std(0,ddof=1))**2,axis=1))
    a.to_csv(f'holdout/check_{s}_{r}.csv',index=False)
    print('checked new designs',s,r,len(q),flush=True)
if __name__=='__main__':
    Path('holdout').mkdir(exist_ok=True)
    with threadpool_limits(1),ProcessPoolExecutor(5) as pool:
        jobs=[(s,r) for s in (1,6) for r in range(4,8)]
        init=[pool.submit(generate,s,r) for s,r in jobs]
        for j,(s,r) in zip(init,jobs):
            j.result()
            run(s,r,pool)
