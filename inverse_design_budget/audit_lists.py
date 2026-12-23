"""Recompute the one-slot results from raw targets, lists and responses.
Run from the extracted S2 root. No training, file writes or network access.
"""
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

def read(path):
    return pd.read_csv(path, float_precision="round_trip")

def main():
    total = Counter()
    joint = Counter()
    lost = []
    transfer = Counter()
    for s in (1, 6, 8, 9):
        for r in range(4, 8):
            data = read(f"data/D{s}_{r}.csv")
            calibration = data.iloc[:120, 6:].to_numpy()
            target = data.iloc[120:, 6:].to_numpy()
            sd = calibration.std(axis=0, ddof=1)
            folder = Path("extension")
            ranked = read(folder / f"lists_{s}_{r}.csv")
            outputs = read(folder / f"outputs_{s}_{r}.csv").set_index("id")
            for i, t in enumerate(target):
                def err(y):
                    return np.sqrt(np.mean(((y-t)/sd)**2,axis=1))
                if min(err(calibration)) <= 0.5:
                    total["retrieved"] += 1
                    continue
                total["unmet"] += 1
                w = ranked[(ranked.target == i) & (ranked.quota <= 1)].set_index("method")
                ids = {m:w.loc[m,"p1":"p5"].to_numpy(dtype=int) for m in ("Screen","Pair","Point7")}
                errors = {m:err(outputs.loc[x].to_numpy()) for m,x in ids.items()}
                solved = {m:int(v.min() <= 0.5) for m,v in errors.items()}
                total.update(solved)
                joint[(solved['Pair'],solved['Point7'])] += 1
                if s in (8,9):
                    transfer.update(solved)
                def calls(v):
                    return next((j for j,a in enumerate(v,1) if a<=0.5),5)
                for m,v in errors.items():
                    total[m+"_calls"] += calls(v)
                supplied = int(w.loc["Pair","supplied"])
                if supplied:
                    assert np.array_equal(ids['Pair'][1:],ids['Screen'][:4])
                    total['supplied'] += 1
                    unit = errors['Pair'][0] <= 0.5
                    total['direct_pass'] += int(unit)
                    total['both_first'] += int(unit and errors['Screen'][0]<=0.5)
                else:
                    assert np.array_equal(ids['Pair'],ids['Screen'])
                late = np.roll(errors['Pair'],-supplied)
                assert calls(late)==calls(errors['Screen'])
                total['Pair_last_calls'] += calls(late)
                if solved['Screen'] > solved['Pair']:
                    assert errors['Screen'][-1] <= .5 < min(errors['Screen'][:-1])
                    lost.append((s,r,i,int(ids['Screen'][-1]),int(ids['Pair'][0])))
                    print('Loss: system, draw, target, displaced, inserted',lost[-1],
                          'best errors', round(min(errors['Screen']),6),round(min(errors['Pair']),6))
    assert lost == [(8,4,18,167,174),(9,7,42,160,382)]
    assert joint == {(0,0):47,(1,0):10,(0,1):7,(1,1):258}
    assert transfer == {'Screen':168, 'Pair':170, 'Point7':171}
    assert total == dict(retrieved=446,unmet=322,Screen=256,Pair=268,Point7=265,
                         Screen_calls=767,Pair_calls=689,Point7_calls=712,Pair_last_calls=767,
                         supplied=272,direct_pass=170,both_first=102)
    print('Pair and Point7 (0=miss, 1=hit):', dict(joint))
    print('Transfer:',dict(transfer))
    print('All:',dict(total))

if __name__ == "__main__":
    main()
