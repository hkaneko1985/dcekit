from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def collect():
    base=Path('holdout')
    assert len(list(base.glob('check*.csv')))==8
    rows=[]; count=0
    for f in sorted(base.glob('check*.csv')):
        s,r=map(int,f.stem.split('_')[1:])
        data=pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,6:].to_numpy()
        sd=data[:120].std(0,ddof=1)
        d=cdist(data[120:]/sd,data[:120]/sd).min(1)/np.sqrt(len(sd))
        q=pd.read_csv(f)
        count+=len(q[['x1','x2','x3','x4','x5']].drop_duplicates())
        np.testing.assert_allclose(q.nearest,d[q.target])
        assert set(q.target)==set(np.where(d>.5)[0]) and len(q)==15*sum(d>.5)
        assert q.error.notna().all()
        for (m,i),g in q.groupby(['method','target']):
            g=g.sort_values('rank')
            assert g['rank'].tolist()==[1,2,3,4,5] and g.direct.sum()<=1
            for eps in [.5,1.]:
                if d[i]<=eps:continue
                hits=g.loc[g.error<=eps,'rank']
                first=hits.min() if len(hits) else 6
                rows.append((s,r,i,m,eps,d[i],first==1,first<=3,first<=5,min(first,5),bool(g.direct.iloc[0])))
    u=pd.DataFrame(rows,columns=['system','rep','target','method','eps','nearest','top1','top3','top5','calls','direct'])
    u.to_csv('holdout_results.csv',index=False)
    print('unique simulator runs within splits:',count)
    for e,h in u.groupby('eps'):
        print('Threshold',e)
        print(h.groupby(['system','method']).agg(N=('target','size'),first=('top1','sum'),top3=('top3','sum'),top5=('top5','sum'),calls=('calls','sum'),direct=('direct','sum')))
        print(h.groupby(['method'])[['top1','top3','top5','calls']].sum())
        for m in ['Absolute7','Transition']:
            p=h.pivot(index=['system','rep','target'],columns='method',values='top5').astype(int)
            q=h.pivot(index=['system','rep','target'],columns='method',values='calls')
            a=p[m]-p.Screen
            print(m,'hits gained/lost',a.value_counts().to_dict(),'split changes',a.groupby(level=[0,1]).sum().values,'calls',(q[m]-q.Screen).groupby(level=[0,1]).sum().values)
if __name__=='__main__':collect()
