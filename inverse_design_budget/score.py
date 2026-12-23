"""Score prefixes of each frozen list and its direct-last permutation."""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from extend import names, box, folder
def score():
    rows=[];cases=[]
    for s,name in names.items():
        for r in range(4,8):
            def read(k):return pd.read_csv(folder/f'{k}_{s}_{r}.csv',float_precision='round_trip')
            xx=read('inputs').iloc[:,1:].to_numpy()
            yy=read('outputs').iloc[:,1:].to_numpy()
            q=read('lists')
            table=pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,6:].to_numpy()
            std=table[:120].std(0,ddof=1)
            near=cdist(table[120:]/std,table[:120]/std).min(1)/np.sqrt(len(std))
            np.testing.assert_allclose(read('near').nearest,near)
            cases.append([name,r,len(xx),sum(near>.5),sum(near>1)])
            assert len(q)==22*sum(near>.5)
            assert len(xx)==len(yy) and np.isfinite(yy).all()
            B=box(s)[0]
            assert ((xx>=B[:,0])&(xx<=B[:,1])).all()
            if s in (1,6):
                old=pd.read_csv(f'holdout/check_{s}_{r}.csv').replace({'method':{'Transition':'Pair','Absolute7':'Point7'}})
                old={(m,i):g.sort_values('rank') for (m,i),g in old.groupby(['method','target'])}
            for v in q.itertuples(index=False,name=None):
                i,m,a,d=v[:4]
                ids=list(v[4:])
                assert len(set(ids))==10
                e=np.sqrt(np.mean(((yy[ids]-table[120+i])/std)**2,axis=1))
                if s in (1,6) and a<=1 and m!='Spread':
                    cp=old[m,i]
                    np.testing.assert_allclose(xx[ids[:5]],cp[['x1','x2','x3','x4','x5']],atol=1e-10)
                    np.testing.assert_allclose(e[:5],cp.error,atol=1e-8)
                for tol in (.5,1.):
                    if near[i]<=tol:continue
                    passed=e<=tol
                    for b in range(max(1,a),11):
                        h=passed[:b]
                        late=np.r_[h[d:],h[:d]]
                        rows.append([name,r,i,tol,b,m,a,d,int(h.any()),np.argmax(h)+1 if h.any() else b,
                            np.argmax(late)+1 if late.any() else b,int(h[:d].any()),float(e[:b].min())])
    u=pd.DataFrame(rows,columns='system draw target tol budget method quota supplied hit checks late direct_hit best'.split())
    k=['system','draw','target','tol','budget']
    u=u.join(u[u.method=='Screen'].set_index(k)[['hit','checks']].add_prefix('base_'),on=k,validate='many_to_one')
    u['gain']=(u.hit>u.base_hit).astype(int);u['loss']=(u.hit<u.base_hit).astype(int)
    u['saved']=u.base_checks-u.checks
    u.to_csv('quota_records.csv',index=False)
    groups=['system','tol','budget','method','quota']
    def agg(q):
        return q.groupby(groups).agg(n=('hit','size'),success=('hit','sum'),checks=('checks','sum'),last=('late','sum'),gain=('gain','sum'),loss=('loss','sum'),direct_count=('supplied','sum'),direct_hits=('direct_hit','sum'),saved=('saved','sum')).reset_index()
    result=pd.concat([agg(u),agg(u.assign(system='All')),agg(u[u.system.isin(['Exchanger','Sorption'])].assign(system='New'))],ignore_index=True)
    result.to_csv('quota_summary.csv',index=False)
    sp=u[(u.quota<=1)&(u.budget==5)].groupby(groups+['draw']).agg(n=('hit','size'),hits=('hit','sum'),gain=('gain','sum'),loss=('loss','sum'),saved=('saved','sum')).reset_index()
    sp.to_csv('paired_draws.csv',index=False)
    print(pd.DataFrame(cases).groupby(0).sum())
    print(result.query('tol==0.5 and budget==5 and quota<=1').to_string(index=False))
if __name__=='__main__':score()
