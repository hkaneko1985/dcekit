"""Read-only check of the exported files (standard library only, Python 3.10+).
Run before regenerating any outputs. This does not call a simulator.
"""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent

def verify(condition, message):
    if not condition:
        raise SystemExit("FAIL: "+message)

def read(table):
    with (root / "paired" / (table+".csv")).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def main():
    paths = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        wanted, name = line.split("  ", 1)
        path = (root / name).resolve()
        verify(root in path.parents and path not in paths and path.is_file(), name)
        paths.add(path)
        verify(hashlib.sha256(path.read_bytes()).hexdigest() == wanted, "checksum "+name)
    verify(len(paths)>200, "manifest length")
    print("SHA-256 OK:",len(paths),"files")
    rows=read("matched")
    verify(len(rows)==len({(v["system"], v["draw"], v["target"]) for v in rows})==322,"target keys")
    for row in rows:
        change=int(float(row["Pair"])<=.5)-int(float(row["Screen"])<=.5)
        verify(change==int(row["Pair_change"]),"replacement identity")
        verify(row["Pair_last"]==row["Screen_checks"],"same prefix")
    for label, group, tol, values in [
        ("all",rows,.5,(256,268,14,2)),
        ("five direct",[x for x in rows if int(x["Pair_available"])==5],.5,(217,229,13,1)),
        ("transfer",[x for x in rows if x["system"] in ("8","9")],.5,(168,170,4,2)),
        ("transfer",[x for x in rows if x["system"] in ("8","9")],.4,(154,152,3,5))]:
        h=[(float(x["Screen"])<=tol,float(x["Pair"])<=tol) for x in group]
        stats=(sum(a for a,b in h),sum(b for a,b in h),h.count((False,True)),h.count((True,False)))
        verify(stats==values,"coverage "+label)
        print(label,len(h),"threshold",tol,"Screen / Pair / gains / losses:",*stats)
    cumulative=read("cumulative")
    orders=read("orders")
    verify(len(orders)==7*322 and len(cumulative)==7,"ordering rows")
    for rec in cumulative:
        m,p=rec["method"],rec["policy"]
        sample=[x for x in orders if (x["method"],x["policy"])==(m,p)]
        verify(len(sample)==322,"order "+m+" "+p)
        counts=[sum(int(x[k]) for x in sample) for k in ("by1","by2","by3","by4","by5","checks")]
        verify(counts==[int(rec[k]) for k in ("by1","by2","by3","by4","by5","checks")],"Table 4")
        verify(counts[-1]==5*len(sample)-sum(counts[:4]),"Equation (5)")
        verify(counts[4]==sum(float(x[m])<=.5 for x in rows),"terminal coverage")
        print(m,p,"targets / checks:",counts[4],counts[5])
    print("PASS: inverse_design_budget 1.2")
if __name__=="__main__":
    main()

