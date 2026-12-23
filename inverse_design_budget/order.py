"""Exploratory reorderings. No extra simulations or adaptation."""
import pandas as pd
import numpy as np
from pathlib import Path
def order():
    d=pd.concat([pd.read_csv(f) for f in sorted(Path('holdout').glob('check*.csv'))])
    rows=[]
    for (s,r,i,m),g in d.groupby(['system','rep','target','method']):
        g=g.sort_values('rank')
        for eps in [.5,1.]:
            if g.nearest.iloc[0]<=eps:continue
            for mode in ['as_ranked','direct_last']:
                x=g.sort_values(['direct','rank']) if mode=='direct_last' else g
                ok=x.error.to_numpy()<=eps
                rows.append([eps,s,r,i,m,mode,int(ok.any()),np.argmax(ok)+1 if ok.any() else 5])
    a=pd.DataFrame(rows,columns=['eps','system','rep','target','method','order','success','checks'])
    a.to_csv('order.csv',index=False)
    print(a[a.eps==.5].groupby(['method','system','order']).checks.sum())
    print(a.groupby(['eps','method','order']).checks.sum())
if __name__=='__main__':order()
