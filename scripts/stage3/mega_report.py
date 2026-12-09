"""Summarize the five completed MegaDepth runs without invoking a matcher."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsvi_pose_report import auc

PRESETS=("affineloma","mega1500","precise","fast","turbo")
OUT=Path("results/stage3_megadepth")


def report():
    rows=[]
    configs={}
    identifiers={}
    for preset in PRESETS:
        cell=Path("outputs/stage3-mega")/preset
        assert int((cell/"complete").read_text())==1500
        configs[preset]=json.loads((cell/"config.json").read_text())
        cases=("all","raw","student","patch2pix","correction","gate") if preset=="affineloma" else ("all","raw")
        for i in range(1500):
            obj=json.loads((cell/f"{i:04d}.json").read_text())
            key=obj["key"]
            assert identifiers.setdefault(i,key)==key and key[1]==i%300
            assert len(obj["rows"])==5*len(cases) and {(v["method"],v["trial"]) for v in obj["rows"]}=={
                (c,t) for c in cases for t in range(5)}
            for row in obj["rows"]:
                cost=obj["components_ms"]
                extra=cost.get("patch2pix",0.) if row["method"]=="patch2pix" else (
                    cost.get("student",0.) if row["method"] in ("student","correction","gate") else 0.)
                rows.append(dict(i=i,stratum=key[0],pair=key[1],preset=preset,**row,angle=max(row["et"],row["er"]),
                                 match_ms=cost["match"],refiner_ms=extra))
    trials=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    trials.to_csv(OUT/"trials.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    (OUT/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    pd.DataFrame([dict(i=i,stratum=k[0],pair=k[1],image1=k[2],image2=k[3]) for i,k in identifiers.items()]).to_csv(
        OUT/"manifest.csv",index=False)
    metrics=[]
    for (preset,method),g in trials.groupby(["preset","method"]):
        assert g.i.nunique()==1500 and len(g)==7500 and np.isfinite(g.angle).all()
        for name,z in [("all",g),*g.groupby("stratum")]:
            metrics.append(dict(preset=preset,method=method,stratum=name,pairs=z.i.nunique(),trials=len(z),
                failures=int((~z.valid).sum()),median_points=z.n.median(),**{f"auc{k}":auc(z.angle,k) for k in (5,10,20)},
                **{k:z[k].median() for k in ("match_ms","refiner_ms","sample_ms","solve_ms")}))
    s=pd.DataFrame(metrics)
    s.to_csv(OUT/"scores.csv",index=False)
    print(s[s.stratum=="all"][["preset","method","auc5","auc10","auc20","failures"]].round(5).to_string(index=False))


if __name__=="__main__":report()
