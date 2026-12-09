"""Retain published Dai controls on both physical cameras and identical 500 RoMa points."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rsvi_pose_report import auc
from rsvi_two_frame_report import IDS


def run(a):
    rows,configs=[],{}
    for seq in a.sequences:
        for cam in ("cam0","cam1"):
            for gap in (10,20):
                tag=f"seq{seq}/{cam}/stride{gap}"
                folder=a.root/"rsvi-solver"/tag/"MAGSAC"
                cfg=json.loads((folder/"config.json").read_text())
                configs[tag]=cfg
                for i,ids in enumerate(cfg["extractor"]["pairs"]):
                    for method in ("gs_5pt","dai_20pt","dai_44pt"):
                        r=json.loads((folder/f"{i:03d}-{method}.json").read_text())
                        assert tuple(r[k] for k in IDS)==(seq,cam,gap,i,*[int(s.split("_")[1]) for s in ids])
                        assert r["method"]==method and r["scoring"]=="MAGSAC"
                        t=r["physical_time"]
                        rows.append(dict(**{k:r[k] for k in IDS},method=method,clock="center",truth_available=t is not None,
                            rotation=t["rotation"] if t else 180.,translation_axis=t["translation_axis"] if t else 180.,
                            valid=r["valid"],n_acs=r["n_acs"],model=json.dumps(r["model"]),match_gpu=r["gpu"],
                            match_ms=r["match_ms"],fit_ms=r["solver_ms"],pipeline_ms=r["match_ms"]+r["solver_ms"]))
    d=pd.DataFrame(rows)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    d["angle"]=d[["rotation","translation_axis"]].max(axis=1)
    assert np.isfinite(d.angle).all()
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    scores=[]
    for (seq,cam,gap,name),g in d.groupby(["sequence","camera","stride","method"]):
        assert len(g)==100
        f=g[g.truth_available]
        scores.append(dict(sequence=seq,camera=cam,stride=gap,method=name,scored=len(f),failures=int((~f.valid).sum()),
                  **{f"auc{k}":auc(f.angle,k) for k in (5,10,20)}))
    pd.DataFrame(scores).to_csv(out/"scores.csv",index=False)
    d.groupby(["camera","method","match_gpu"])[["match_ms","fit_ms","pipeline_ms"]].median().to_csv(out/"timing.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sequences",nargs="+",type=int,required=True)
    run(p.parse_args())
