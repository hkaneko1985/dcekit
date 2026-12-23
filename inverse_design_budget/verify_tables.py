"""Independently check published counts and normalized errors using saved responses."""
from pathlib import Path
import pandas as pd
import numpy as np

def read(p):
    return pd.read_csv(p,float_precision="round_trip")

def check(stage):
    counts = 0
    rows=[]
    unseen=0
    distinct=0
    for s in (1,6):
        for r in (range(4) if stage=='dev' else range(4,8)):
            data=read(f'data/D{s}_{r}.csv')
            assert data.split.tolist()==['train']*120+['test']*48
            y=data.iloc[:,6:].to_numpy()
            sd=y[:120].std(axis=0,ddof=1)
            near=np.sqrt(np.mean(((y[120:,None]-y[None,:120])/sd)**2,axis=2)).min(1)
            unseen+=sum(near>.5)
            if stage=='dev':
                plan=read(f'runs/plan_{s}_{r}.csv')
                df=read(f'runs/verified_{s}_{r}.csv')
            else:
                plan=read(f'holdout/issued_{s}_{r}.csv')
                assert len(plan)==48*3*5
                plan=plan[plan.nearest>.5].reset_index(drop=True)
                df=read(f'holdout/check_{s}_{r}.csv')
                distinct+=len(df[['x1','x2','x3','x4','x5']].drop_duplicates())
            pd.testing.assert_frame_equal(plan,df[plan.columns])
            out=df.filter(regex=r'^out[0-9]+$').to_numpy()
            score=np.sqrt(np.mean(((out-y[120+df.target.to_numpy()])/sd)**2,axis=1))
            np.testing.assert_allclose(score,df.error,rtol=1e-10,atol=1e-11)
            df['ok']=score<=.5
            df['unmet']=near[df.target]>.5
            counts+=len(df)
            rows.append(df[df.unmet])
    q=pd.concat(rows,ignore_index=True)
    counts5=q[q.ok].groupby('method').apply(lambda g:len(g[['system','rep','target']].drop_duplicates()),include_groups=False).to_dict()
    if stage=='dev':
        assert (counts,unseen)==(11871,153)
        assert counts5==dict(Absolute=50,Absolute7=67,Transition=67,One=63,Endpoint=57,Shuffle=55,Screen=89,Search=69),counts5
        print('Development:',counts,'verified,',unseen,'unmet.',counts5)
        return
    assert (counts,unseen,distinct)==(2010,134,800)
    expected={'Screen':(58,81,88,375),'Absolute7':(51,85,94,367),'Transition':(67,93,98,326)}
    for m,ref in expected.items():
        g=q[q.method==m].copy()
        g['hit_rank']=np.where(g.ok,g['rank'],6)
        first=g.groupby(['system','rep','target']).hit_rank.min()
        assert len(first)==134
        result=tuple(int((first<=k).sum()) for k in (1,3,5))+(int(first.clip(upper=5).sum()),)
        assert ref==result,(m,result)
        print('Holdout:',m,'top 1/3/5 and checks',result)
    a=read('alternate.csv')
    assert len(a)==134 and (a.filter(regex=r'^err[1-5]$').min(axis=1)<=.5).sum()==85
    o=read('order.csv')
    assert (o.query('eps==0.5 and order=="direct_last"').groupby('method').checks.sum()==375).all()
    b=read('branches.csv').query('method=="Transition"')
    assert len(b)==64 and b.issued.sum()==319 and b.branches.sum()==0
    sym=read('symmetry.csv')
    assert sym.branches.sum()==255 and (sym.branches==4).sum()==63

if __name__=='__main__':
    check('dev')
    check('holdout')
    print('Archived numerical claims checked against the supplied simulation records.')
