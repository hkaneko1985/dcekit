"""Join all attempts to simulations, reconstruct retrieval and stopping at first hit."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
from scipy.spatial.distance import cdist
def summary():
    files=sorted(Path('runs').glob('verified*.csv'))
    assert len(files)==8 or '--partial' in sys.argv
    t=pd.concat([pd.read_csv(str(f).replace('verified','timing')) for f in files],ignore_index=True)
    v=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    key=['system','rep','target','method']
    assert len(t)==48*8*len(files) and not t.duplicated(key).any()
    assert int(t.n.sum())==len(v) and not v.duplicated(key+['rank']).any()
    assert v.error.notna().all() and t.max_identity_error.max()<1e-7
    assert (v.groupby(key)['rank'].agg('max').sort_index()==t[t.n>0].set_index(key).n.sort_index()).all()
    for (s,r),g in t.groupby(['system','rep']):
        df=pd.read_csv(f'data/D{s}_{r}.csv')
        y=df.iloc[:,6:].to_numpy()
        tr=y[:120]; te=y[120:];std=tr.std(0,ddof=1)
        dist=cdist(te/std,tr/std)/np.sqrt(y.shape[1])
        np.testing.assert_allclose(dist.min(axis=1)[g.target],g.nearest)
        X=df.iloc[:,1:6].to_numpy()
        Z=(X-X[:120].mean(0))/X[:120].std(0)
        cutoff=np.quantile(np.sort(cdist(Z[:120],Z[:120]),axis=1)[:,1:6].mean(axis=1),.9)
        t.loc[g.index,'rho']=np.sort(cdist(Z[120:],Z[:120]),axis=1)[:,:5].mean(axis=1)[g.target]/cutoff
        t.loc[g.index,'outside_y']=np.any((te<tr.min(0))|(te>tr.max(0)),axis=1)[g.target]
    v['cumulative_cpu']=v.groupby(key).cpu_s.cumsum()
    v['cumulative_wall']=v.groupby(key).wall_s.cumsum()
    for k in [1,3,5]:
        t=t.merge(v[v['rank']<=k].groupby(key)['error'].min().rename('e'+str(k)).reset_index(),on=key,how='left')
    tbl=[];split=[];joint=[]
    for eps in [.5,1.]:
        first=v[v.error<=eps].groupby(key)['rank'].min().rename('hit')
        u=t.join(first,on=key)
        u['calls']=u['hit'].fillna(u.n)
        cr=v.join(u.set_index(key).calls,on=key)
        cr=cr.loc[cr['rank']==cr.calls]
        u=u.join(cr.set_index(key)[['cumulative_cpu','cumulative_wall']],on=key)
        for s in [1,6,0]:
            sub=u if not s else u[u.system==s]
            if not len(sub):continue
            misses=sub[sub.nearest>eps]
            for m,g in misses.groupby('method'):
                group=sub[sub.method==m]
                wins=(g.e5<=eps)
                tbl.append(dict(system=s,eps=eps,method=m,Nall=len(group),N=len(g),issued=(g.n>0).sum(),
                    first=(g.e1<=eps).sum(),top3=(g.e3<=eps).sum(),top5=wins.sum(),gain=((g.e5<=eps)&(g.e1.fillna(np.inf)>eps)).sum(),
                    success_all=(group.e5<=eps).sum(),reuse_plus_inversion=len(group)-len(g)+wins.sum(),
                    issued_count=g.n.sum(),calls=int(g.calls.sum()),cpu_s=g.cumulative_cpu.sum(),verify_s=g.cumulative_wall.sum(),
                    all_queries_ms=1000*group.seconds.median(),query_ms=1000*g.seconds.median(),fit_ms=1000*group.drop_duplicates(['system','rep']).fit.median(),
                    total_proposal_s=g.seconds.sum()+g.drop_duplicates(['system','rep']).fit.sum(),
                    median_nfev=group.nfev.median(),cpu_per_success=g.cumulative_cpu.sum()/wins.sum() if wins.sum() else np.nan))
                if s:
                    for r,h in g.groupby('rep'):
                        split.append(dict(system=s,rep=r,eps=eps,method=m,N=len(h),first=(h.e1<=eps).sum(),top5=(h.e5<=eps).sum(),K=h.K.iloc[0],calls=h.calls.sum()))
            for k in (1,3,5):
                p=misses.pivot(index=key[:3],columns='method',values='e'+str(k))<=eps
                for m in p.columns:
                    joint.append(dict(system=s,eps=eps,k=k,against=m,N=len(p),both=sum(p.Transition&p[m]),T_only=sum(p.Transition&~p[m]),other_only=sum(p[m]&~p.Transition),neither=sum(~p.Transition&~p[m])))
    table=pd.DataFrame(tbl)
    print(table.query('system!=0')[['system','eps','method','N','issued','first','top3','top5','calls','cpu_s','query_ms','fit_ms']].round(3).to_string(index=False))
    if len(files)==8:
        t.to_csv('attempts.csv',index=False)
        table.to_csv('methods.csv',index=False)
        pd.DataFrame(joint).to_csv('overlap.csv',index=False)
        pd.DataFrame(split).to_csv('replicates.csv',index=False)
        print('Verified designs:',len(v),'max transform error:',t.max_identity_error.max())
if __name__=='__main__':summary()
