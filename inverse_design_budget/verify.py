"""Verify issued designs, preserving all failures. Run after compare.py.
For partial runs one may name paths to completed plan CSVs on the command line.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
import pandas as pd
from systems import setup,bounds

def evaluate(task):
    s,r,ix,X=task
    sim=setup(s,r)
    ys=[]
    for x in X:
        start=perf_counter(); tc=process_time()
        y=sim(x)
        ys.append([process_time()-tc,perf_counter()-start,*y])
    return ix,ys

def verify(f,pool):
    tab=pd.read_csv(f,float_precision='round_trip')
    s=int(tab.system.iloc[0]); r=int(tab.rep.iloc[0]); b,_=bounds(s)
    X=tab[['x1','x2','x3','x4','x5']].to_numpy()
    assert np.all((X>=b[:,0])&(X<=b[:,1]))
    queries=pd.read_csv('data/D%d_%d.csv'%(s,r)).iloc[:,6:].to_numpy()
    std=queries[:120].std(0,ddof=1)
    count=len(X); rows=np.zeros((count,2+len(std)))
    tasks=[(s,r,i,X[i:i+8]) for i in range(0,len(tab),8)]
    for i,y in pool.map(evaluate,tasks):
        rows[i:i+len(y)]=y
    tab['cpu_s']=rows[:,0];tab['wall_s']=rows[:,1]
    Y=rows[:,2:]
    for j in range(Y.shape[1]):tab['out'+str(j+1)]=Y[:,j]
    tab['error']=np.sqrt(np.mean(((Y-queries[120+tab.target.to_numpy()])/std)**2,axis=1))
    tab.to_csv('runs/verified_%d_%d.csv'%(s,r),index=False)
    print('Verified',s,r,count,tab.error.notna().sum(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        files=sys.argv[1:] or sorted(Path('runs').glob('plan_*.csv'))
        for f in files: verify(f,pool)
