"""Reconstruct the post hoc, paired comparisons from the frozen benchmark (S2).
Execute from the release root without python -O. No simulator calls are made.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from extend import box, shortlist
from compare import fit_forward

out = Path('paired')
out.mkdir(exist_ok=True)
names = {1:'Reactor', 6:'Grains', 8:'Exchanger', 9:'Sorption'}
def read(path):
    return pd.read_csv(path, float_precision='round_trip')
def write(frame, name):
    frame.to_csv(out/(name+'.csv'), index=False)
def evaluate(e):
    yes = e <= .5
    return int(yes.any()), int(yes.argmax())+1 if yes.any() else len(e)

base = read('quota_records.csv').query('budget==5 and tol==0.5').set_index(
    ['system','draw','target','method','quota'])
rows, responses, orders, roles, records = [], [], [], [], []
with threadpool_limits(limits=1):
    for s in names:
        for r in range(4,8):
            train = pd.read_csv(f'data/D{s}_{r}.csv').iloc[:,1:].to_numpy()
            X,Y,T = train[:120,:5],train[:120,5:],train[120:,5:]
            sd = Y.std(axis=0,ddof=1)
            model,_ = fit_forward(X,Y)
            B,_ = box(s)
            pool = qmc.scale(qmc.Sobol(5,seed=98220+100*s+r).random_base2(12),*B.T)
            if s==6:
                pool[:,-1] = np.rint(pool[:,-1])
            forecasts = model(pool)
            def dataset(tag):
                return read(f'extension/{tag}_{s}_{r}.csv')
            def by_id(tag):
                z = dataset(tag).set_index('id')
                np.testing.assert_array_equal(z.index,np.arange(len(z)))
                return z.to_numpy()
            xx, yy = by_id('inputs'),by_id('outputs')
            pred = model(xx)
            lists = dataset('lists')
            needed = np.sqrt(np.mean(((Y[None,:,:]-T[:,None,:])/sd)**2,axis=2)).min(axis=1)>.5
            np.testing.assert_array_equal(np.unique(lists.target),np.flatnonzero(needed))
            for i,group in lists.groupby('target'):
                key = dict(system=s,draw=r,target=i)
                t = T[i]
                def ids(m,q):
                    row = group.set_index(['method','quota']).loc[(m,q)]
                    return row[[f'p{v}' for v in range(1,6)]].to_numpy(dtype=int),int(row.supplied)
                sc,_ = ids('Screen',0)
                ranked = pool[np.argsort(np.linalg.norm((forecasts-t)/sd,axis=1))]
                np.testing.assert_allclose(shortlist(ranked,B,s,n=5),xx[sc],atol=1e-9,rtol=0)
                row = dict(key)
                for m,q in [('Screen',0),('Point7',1),('Pair',1)]:
                    loc,a = ids(m,q)
                    if m!='Screen':
                        five,n = ids(m,5)
                        assert a==int(n>0) and n<=5
                        np.testing.assert_array_equal(loc[a:],sc[:5-a])
                        np.testing.assert_array_equal(loc[:a],five[:a])
                        only = np.sqrt(np.mean(((yy[five[:n]]-t)/sd)**2,axis=1))
                    # Order by the fitted response only; preserve original order for ties.
                    pe = np.sqrt(np.mean(((pred[loc]-t)/sd)**2,axis=1))
                    rank = np.argsort(pe, kind='stable')
                    delta = yy[loc]-t
                    e = np.sqrt(np.mean((delta/sd)**2,axis=1))
                    h,c = evaluate(e)
                    ref = base.loc[(names[s],r,i,m,q)]
                    assert h==ref.hit and c==ref.checks and abs(ref.best-e.min())<1e-9
                    row[m] = e.min()
                    for k,j in enumerate(loc):
                        records.append(dict(**key,method=m,slot=k+1,candidate_id=j,direct=int(k<a),
                                            predicted_rms=pe[k],predicted_rank=rank.argsort()[k]+1,verified_rms=e[k]))
                        for v in range(len(t)):
                            responses.append(dict(**key,method=m,slot=k+1,response=v+1,
                                target_y=t[v],simulated_y=yy[j,v],train_sd=sd[v],
                                residual=delta[k,v],z=delta[k,v]/sd[v]))
                    if m=='Screen':
                        row['Screen_checks'] = c
                        h0,c0 = h,c
                        screen = e.copy()
                        orderings = {'original':np.arange(5)}
                    else:
                        orderings = {'first':np.arange(5),'ranked':rank,'last':np.roll(np.arange(5),-a)}
                        row[m+'_minus_screen'] = e.min()-screen.min()
                        row[m+'_available'] = n
                        row[m+'_only_hit'] = int((only<=.5).any())
                        row[m+'_change'] = h-h0
                        assert h-h0==(int(e[0]<=.5)-int(screen[-1]<=.5) if a and min(screen[:4])>.5 else 0)
                        roles.append(dict(**key,method=m,supplied=a,direct_pass=int(a and e[0]<=.5),
                            screen_part_pass=int(min(e[a:])<=.5),screen_pass=h0,change=h-h0,
                            direct_rank=rank.argsort()[0]+1 if a else 0))
                    for policy,order in orderings.items():
                        hh,cc = evaluate(e[order])
                        assert hh==h
                        if m!='Screen':
                            row[m+'_'+policy] = cc
                            if policy=='last':
                                assert cc==c0
                        orders.append(dict(**key,method=m,policy=policy,checks=cc,**{
                            'by'+str(k):int(min(e[order][:k])<=.5) for k in range(1,6)}))
                rows.append(row)
df = pd.DataFrame(rows)
assert len(df)==322 and not df.duplicated(['system','draw','target']).any()
write(df,'matched')
write(pd.DataFrame(records),'predictions')
write(pd.DataFrame(roles),'roles')
oo = pd.DataFrame(orders)
write(oo,'orders')
ct = oo.groupby(['method','policy'],sort=False)[['by1','by2','by3','by4','by5','checks']].sum().reset_index()
assert (ct.checks==len(df)*5-ct[['by1','by2','by3','by4']].sum(axis=1)).all()
write(ct,'cumulative')
print(ct.to_string(index=False))
cols = ['Screen','Point7','Pair','Point7_minus_screen','Pair_minus_screen']
write(pd.DataFrame(dict(rank=np.arange(1,len(df)+1),**{x:np.sort(df[x]) for x in cols})),'profiles')
groups = dict(all=np.ones(len(df),bool),early=df.system.isin([1,6]),late=df.system.isin([8,9]))
groups.update({'D'+str(i):df.system==i for i in names})
summary,sensitivity = [],[]
for m in ['Point7','Pair']:
    n = df[m+'_available']
    for g,mask in dict(groups,full5=n==5,short=n<5,issued=n>0,no_direct=n==0).items():
        d = df[mask]
        delta = d[m+'_change']
        first,ranked = d[m+'_first'],d[m+'_ranked']
        summary.append(dict(method=m,group=g,n=len(d),screen=(d.Screen<=.5).sum(),
            inverse_only=d[m+'_only_hit'].sum(),mixed=(d[m]<=.5).sum(),gain=(delta>0).sum(),
            loss=(delta<0).sum(),first_checks=first.sum(),ranked_checks=ranked.sum(),
            last_checks=d[m+'_last'].sum(),screen_checks=d.Screen_checks.sum(),
            first_earlier=(first<ranked).sum(),first_later=(first>ranked).sum()))
write(pd.DataFrame(summary),'controls')
for g,mask in groups.items():
    for tol in [.2,.25,.3,.4,.5,.6,.75,1.,1.5]:
        ok = df.loc[mask,cols[:3]]<=tol
        sensitivity.append(dict(group=g,n=len(ok),tol=tol,**ok.sum().to_dict(),
             gain=(ok.Pair&~ok.Screen).sum(),loss=(ok.Screen&~ok.Pair).sum()))
write(pd.DataFrame(sensitivity),'fixed_targets')
raw = pd.DataFrame(responses)
write(raw,'responses')
bins = []
for system,v,unit,cut in [('all','all','z',[-1.25,-.75,-.25,.25,.75,1.25]),
    (1,2,'K',[-7.5,-2.5,2.5,7.5]),(8,1,'K',[-7.5,-2.5,2.5,7.5])]:
    for m in cols[:3]:
        d = raw[(raw.method==m)&(raw.slot==1)]
        values = d.z if unit=='z' else d[(d.system==system)&(d.response==v)].residual
        edges = [-np.inf,*cut,np.inf]
        counts = np.histogram(values,edges)[0]
        for left,right,count in zip(edges,edges[1:],counts):
            bins.append(dict(system=system,response=v,unit=unit,method=m,lower=left,
                             upper=right,n=len(values),count=count,share=count/len(values)))
write(pd.DataFrame(bins),'response_bins')

