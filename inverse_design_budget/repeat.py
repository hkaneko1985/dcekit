"""Counterbalanced serial campaigns for the primary five-slot comparison.
Fitting, listing and simulation are timed separately. Includes both setup costs
in the hybrid. Excludes file I/O, design generation and common retrieval.
"""
from time import perf_counter as now
from extend import names,box,simulator,shortlist,folder
from compare import Model,fit_forward
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
def run():
    rows=[]; check=[]
    for s,sys in names.items():
        for r in range(4,8):
            d=pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,1:].to_numpy()
            X=d[:120,:5];Y=d[:120,5:];T=d[120:,5:];sd=Y.std(0,ddof=1)
            B,_=box(s);seed=98220+100*s+r
            u=pd.read_csv(folder/f'near_{s}_{r}.csv')
            ids=u.loc[u.nearest>.5,'target'].tolist()
            l=pd.read_csv(folder/f'lists_{s}_{r}.csv')
            xs=pd.read_csv(folder/f'inputs_{s}_{r}.csv',float_precision='round_trip').iloc[:,1:].to_numpy()
            for rep in range(3):
              sequence=['Pair','Point7','Screen']
              k=(rep+r)%3
              for method in sequence[k:]+sequence[:k]:
                sim=simulator(s,r)
                start=now()
                predict,_=fit_forward(X,Y)
                pool=qmc.scale(qmc.Sobol(5,seed=seed).random_base2(12),*B.T)
                if s==6:pool[:,-1]=np.rint(pool[:,-1])
                phat=predict(pool)
                if method!='Screen':m=Model(X,Y,'Transition' if method=='Pair' else 'Absolute7',seed)
                fit=now()-start
                lists=[]
                start=now()
                for i in ids:
                    t=T[i]
                    ranked=pool[np.argsort(np.linalg.norm((phat-t)/sd,axis=1))]
                    direct=shortlist(m.predict(t),B,s,n=1) if method!='Screen' else []
                    lists.append(shortlist(ranked,B,s,init=direct,n=5))
                propose=now()-start
                frozen=l[(l.method==method)&(l.quota==int(method!='Screen'))]
                assert ids==frozen.target.tolist()
                np.testing.assert_allclose(lists,xs[frozen.loc[:,'p1':'p5'].to_numpy()],atol=1e-10)
                n=0;wins=0
                start=now()
                for i,p in zip(ids,lists):
                    for j,x in enumerate(p,1):
                        error=np.sqrt(np.mean(((sim(x)-T[i])/sd)**2))
                        n+=1
                        check.append((sys,r,rep,i,method,j,error))
                        if error<=.5:
                            wins+=1;break
                verify=now()-start
                rows.append([sys,r,rep,method,len(ids),wins,n,fit,propose,verify,fit+propose+verify])
            print(sys,r,flush=True)
    a=pd.DataFrame(rows,columns='system draw repeat method n hits checks fit_s list_s simulation_s total_s'.split())
    a.to_csv('timed.csv',index=False)
    pd.DataFrame(check,columns='system draw repeat target method rank error'.split()).to_csv('timed_checks.csv',index=False)
    print(a.groupby(['system','method','repeat']).sum().groupby(level=[0,1]).median().round(4).to_string())
if __name__=='__main__':
    with threadpool_limits(1):run()
