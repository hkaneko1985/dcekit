"""Reproduce the descriptive contrasts in the Japanese report. Run after both checks."""
from pathlib import Path
import pandas as pd
import numpy as np
z=pd.read_csv('target_audit.csv')
rows=[]
for tol in [0.5,1.]:
    for name,d in [('all',z),('not_met',z[z.nearest_y_error>tol]),('not_met_excluding_D6',z[(z.nearest_y_error>tol)&(z.dataset!='D6')])]:
        for k in [1,3,5]:
            A,T,E=[d[f'{m}_top{k}']<=tol for m in ('Absolute','Transition','EGC')]
            rows.append(dict(threshold=tol,subset=name,k=k,N=len(d),Absolute=sum(A),Transition=sum(T),EGC=sum(E),
                A_only_vs_T=sum(A&~T),T_only_vs_A=sum(T&~A),T_only_vs_E=sum(T&~E),E_only_vs_T=sum(E&~T),
                E_and_T=sum(E&T),both_miss_ET=sum(~E&~T),A_union_T=sum(A|T),E_but_not_A_or_T=sum(E&~A&~T)))
pd.DataFrame(rows).to_csv('paired_audit.csv',index=False)
summary=z.groupby('dataset').agg(n=('dataset','size'),unique_idx=('target_index','nunique'),y_outside_box=('target_y_outside_box','sum'),
    y_5NN_outside=('target_y_5nn',lambda x:(x>1).sum()),test_x_outside=('test_x_ad',lambda x:(x>1).sum()),EGC_first_x_outside=('EGC_first_x_ad',lambda x:(x>1).sum()))
summary.to_csv('domain_audit.csv')
b=pd.read_csv('bo_run_summary.csv').query('dataset!="D5" and regime=="sequential"').copy()
b['n_deep']=np.rint(b.deep_extrapolation_rate*b.selected_count).astype(int)
assert len(b)==120 and (b.selected_count==9).all()
b.groupby('method').agg(N=('selected_count','sum'),rho_gt_2=('n_deep','sum'),rate=('deep_extrapolation_rate','mean'),median_attainment=('final_quality','median'),runs_hit_top10=('top10_hit','sum')).to_csv('bo_audit.csv')
df=pd.read_csv('forward_diagnostic.csv')
for a,b in [('Ridge_check','Tuned-Ridge'),('RBF_check','Tuned-RBF-GPR')]:
    np.testing.assert_allclose(df[a],df[b],atol=1e-7,rtol=1e-7)
print('All control values agree with the archived data.')
