"""Secondary audit: measured catalogue, order effects, draw-level summaries."""
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from compare import Model, fit_forward
from extend import names,folder
from threadpoolctl import threadpool_limits
def catalogue():
    raw=pd.read_csv('archive/datasets/D7_data.csv')
    assert len(raw)==93 and (raw.split=='train').sum()==72
    a=raw[raw.split=='train'].iloc[:,1:].to_numpy()
    b=raw[raw.split=='test'].iloc[:,1:].to_numpy()
    X=a[:,:7];Y=a[:,7:];P=b[:,:7];T=b[:,7:]
    predict,_=fit_forward(X,Y);s=Y.std(0,ddof=1)
    H=predict(P)
    models={'Point7':Model(X,Y,'Absolute7',98924),'Pair':Model(X,Y,'Transition',98924)}
    rows=[]
    for i,t in enumerate(T):
        near=np.linalg.norm((Y-t)/s,axis=1).min()/np.sqrt(3)
        if near<=.5:continue
        screen=np.argsort(np.linalg.norm((H-t)/s,axis=1))
        for hide in [False,True]:
            allowed=screen[screen!=i] if hide else screen
            for k in ['Screen','Point7','Pair']:
                if k=='Screen':order=allowed
                else:
                    p=models[k].predict(t)[0]
                    j=allowed[np.argmin(np.linalg.norm((P[allowed]-p)/X.std(0,ddof=1),axis=1))]
                    order=np.r_[j,allowed[allowed!=j]]
                err=np.sqrt(np.mean(((T[order]-t)/s)**2,axis=1))
                for rank,(j,e) in enumerate(zip(order,err),1):
                    rows.append([i,near,hide,k,rank,j,e,int(e<=.5)])
    z=pd.DataFrame(rows,columns='target nearest remove_source method rank proposal error hit'.split())
    z.to_csv('catalogue.csv',index=False)
    print(z.groupby(['remove_source','method','target']).hit.max().groupby(level=[0,1]).agg(['sum','size']))
    for cap in [1,3,5,10]:
        print(cap,z[z['rank']<=cap].groupby(['remove_source','method','target']).hit.max().groupby(level=[0,1]).sum().to_dict())
def detail():
    records=pd.read_csv('quota_records.csv')
    p=records.query("tol==.5 and budget==5 and quota==1 and method=='Pair'").copy()
    a=[]
    for (s,r),g in p.groupby(['system','draw']):
        j=list(names.keys())[list(names.values()).index(s)]
        w=pd.read_csv(folder/f'lists_{j}_{r}.csv')
        screen=w[w.method=='Screen'].set_index('target')
        pair=w[(w.method=='Pair')&(w.quota==1)].set_index('target')
        for v in g.itertuples():
            ids=screen.loc[v.target,'p1':'p5'].to_numpy()
            new=pair.loc[v.target,'p1':'p5'].to_numpy()
            assert np.all((new[1:]==ids[:-1]) if v.supplied else (new==ids))
            saving=v.base_checks-1 if v.direct_hit else -int(v.supplied and v.base_checks<5)
            assert saving==v.saved and v.late==v.base_checks
            a.append([s,r,v.target,v.supplied,v.direct_hit,v.base_hit,v.hit,v.base_checks,v.checks,v.saved])
    df=pd.DataFrame(a,columns='system draw target supplied direct_hit screen_hit hit screen_checks checks saved'.split())
    df.to_csv('attribution.csv',index=False)
    print(df.groupby('system').agg(gain=('hit','sum'),saved=('saved','sum')))
    rng=np.random.default_rng(120442)
    v=df.assign(delta=df.hit-df.screen_hit)
    out=[]
    for label,keys in [('All',list(names.values())),('New',['Exchanger','Sorption'])]:
        ss=0
        for s in keys:
            z=v[v.system==s].groupby('draw').agg(n=('target','size'),hits=('delta','sum'),saving=('saved','sum')).to_numpy()
            ss=ss+z[rng.integers(0,4,(20000,4))].sum(axis=1)
        for i,m in enumerate(['success difference (points)','checks saved per target'],1):
            x=ss[:,i]/ss[:,0]*(100 if i==1 else 1)
            out.append((label,m,*np.quantile(x,[.025,.5,.975])))
    z=pd.DataFrame(out,columns=['scope','measure','p025','p500','p975'])
    print(z);z.to_csv('resampling.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):
        catalogue();detail()
