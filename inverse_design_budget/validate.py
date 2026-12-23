"""Read-only consistency checks for the quota study. Run without -O."""
from pathlib import Path
import numpy as np
import pandas as pd

def check():
    z = pd.read_csv("quota_records.csv")
    assert len(z) == (322 + 130) * 130
    assert (z.hit - z.base_hit == z.gain - z.loss).all()
    assert (z.checks + z.saved == z.base_checks).all()
    assert (z.supplied <= z.quota).all() and (z.quota <= z.budget).all()
    assert (z.checks <= z.budget).all() and (z.checks > 0).all()
    assert not z.duplicated(["system","draw","target","tol","budget","method","quota"]).any()
    n = sum(len(pd.read_csv(p)) for p in Path("extension").glob("outputs_*.csv"))
    assert n == 6121
    w = z.query('budget==5 and tol==0.5')
    q = w.query('method=="Pair"')
    expected = np.array([[272,170,14,2,268,689],[541,190,15,7,264,719],
                 [805,198,17,12,261,746],[1064,205,18,18,256,764],[1320,208,19,37,238,764]])
    fields = ["supplied","direct_hit","gain","loss","hit","checks"]
    np.testing.assert_array_equal(q.groupby("quota")[fields].sum(), expected)
    p = q[q.quota==1]
    assert (p.late==p.base_checks).all() and (p.late-p.checks).sum()==78
    assert ((p.saved>0).sum(),p.saved.clip(lower=0).sum(),(p.saved<0).sum()) == (68,149,71)
    new = p[p.system.isin(["Sorption","Exchanger"])]
    assert (len(new),new.base_hit.sum(),new.hit.sum(),new.gain.sum(),new.loss.sum()) == (188,168,170,4,2)
    t = pd.read_csv("timed.csv")
    a = pd.read_csv("timed_checks.csv")
    assert len(t)==144 and len(a)==3*(767+712+689)
    np.testing.assert_allclose(t.fit_s+t.list_s+t.simulation_s,t.total_s)
    keys = ["system","draw","method","target"]
    v = w[(w.quota<=1)&(w.method!="Spread")][keys+["hit","checks"]]
    assert len(v)==3*322
    b = a.merge(v,on=keys,validate="many_to_one")
    assert len(b)==len(a)
    assert (b["rank"]<=b.checks).all()
    assert ((b.error<=.5)==((b["rank"]==b.checks)&(b.hit==1))).all()
    assert not b.duplicated(keys+["repeat","rank"]).any()
    counts = b.assign(passed=(b.error<=.5)).groupby(keys[:3]+["repeat"]).agg(
        calls=("error","size"), nhit=("passed","sum"),nt=("target","nunique")).reset_index()
    u = t.merge(counts,on=keys[:3]+["repeat"],validate="one_to_one")
    assert len(u)==144 and (u.calls==u.checks).all() and (u.nhit==u.hits).all() and (u.nt==u.n).all()
    for m,g in t.groupby("method"):
        totals = g.groupby("repeat")[["hits","checks","total_s"]].sum()
        ref = {"Screen":(256,767),"Point7":(265,712),"Pair":(268,689)}[m]
        assert (totals.hits==ref[0]).all() and (totals.checks==ref[1]).all()
        print(m,ref,"median campaign time (s)",round(totals.total_s.median(),3))
    c = pd.read_csv("catalogue.csv")
    assert c.target.nunique()==2 and not c[c.remove_source].hit.any()
    assert c[(~c.remove_source)&(c['rank']<=3)].groupby(["method","target"]).hit.max().sum()==6
    print("Verified",len(z),"target-policy rows;",n,"simulated designs;",len(a),"live checks.")
if __name__=="__main__":
    check()
