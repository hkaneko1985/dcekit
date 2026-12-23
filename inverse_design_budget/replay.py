"""Post hoc policy: offer up to one direct proposal first, fill from the
existing five-member screening shortlist. Do not use response labels to rank.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from systems import bounds
def replay():
    tab=pd.read_csv('attempts.csv')
    all_v=pd.concat([pd.read_csv(f) for f in sorted(Path('runs').glob('verified*.csv'))])
    maps={k:g.sort_values('rank') for k,g in all_v.groupby(['system','rep','target','method'])}
    res=[]; details=[]
    for a in tab[tab.method=='Screen'].itertuples():
        key=(a.system,a.rep,a.target); b=bounds(a.system)[0]; w=np.ptp(b,axis=1)
        for m in ['Transition','Absolute7','Absolute','Screen']:
            direct=maps.get(key+(m,),pd.DataFrame())
            first=None if m=='Screen' or direct.empty else next(direct.itertuples())
            pool=maps[key+('Screen',)]
            plan=([first] if first is not None else [])+list(pool.itertuples())
            selected=[];errors=[]
            for row in plan:
                x=np.array([getattr(row,f'x{i}') for i in range(1,6)])
                if selected and np.min(np.linalg.norm((x-selected)/w,axis=1))<=.025:continue
                selected.append(x);errors.append(row.error)
                details.append([*key,m,len(selected),row.method,row.rank,row.error])
                if len(selected)==5:break
            for eps in [.5,1.]:
                if a.nearest<=eps:continue
                k=next((j+1 for j,e in enumerate(errors) if e<=eps),None)
                res.append([*key,m,eps,k or len(errors),int(k is not None),int(k==1),len(errors)])
    pd.DataFrame(details,columns=['system','rep','target','method','rank','source','original_rank','error']).to_csv('replay_candidates.csv',index=False)
    r=pd.DataFrame(res,columns=['system','rep','target','method','eps','calls','success','first','length'])
    r.to_csv('replay.csv',index=False)
    print(r.groupby(['eps','system','method'])[['calls','success','first','length']].sum())
    print(r.groupby(['eps','method'])[['calls','success','first','length']].sum())
    for thr,g in r.groupby('eps'):
        p=g.pivot(index=['system','rep','target'],columns='method',values='success')
        print('T ahead of screening:',thr,(p.Transition-p.Screen).value_counts().to_dict())
        print('changes by replicate:',(p.Transition-p.Screen).groupby(level=[0,1]).sum().to_numpy())
if __name__=='__main__':replay()
