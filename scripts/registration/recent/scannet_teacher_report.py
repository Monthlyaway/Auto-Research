"""Score fixed-source transfer, count controls and student agreement with its teacher."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scannet_transfer_report import THRESHOLDS,bootstrap_auc,loma_auc,loma_pose_error

METHODS=("raw","teacher_all","student_correction","teacher_gate","teacher_both","teacher_random_raw",
         "teacher_random_dense","student_gate","student_both","student_random_raw")


def report(a):
    assert int((a.root/"complete").read_text())==1500
    with np.load("data/scannet1500/test.npz") as z:names,gt=z["name"],z["rel_pose"].reshape(-1,3,4)
    rows=[];support=[]
    for i,(key,tr) in enumerate(zip(names,gt,strict=True)):
        obj=json.loads((a.root/f"{i:04d}.json").read_text())
        assert (obj["i"],obj["key"])==(i,key.tolist())
        with np.load(Path("outputs/scannet1500-teacher")/f"{i:04d}.npz") as t, np.load(Path("outputs/scannet1500-matches/affineloma")/f"{i:04d}.npz") as s:
            np.testing.assert_array_equal(s["idx"],t["idx"])
            idx=s["idx"]; original=s["q"][idx]
            disp=t["target"]-original
            teacher=(t["overlap"]>=.5)&(np.linalg.norm(disp,axis=1)<=5)
            student=s["student"]
            accepts=student[:,2]>=.5
            for lbl,mask in (("teacher",teacher),("student",accepts)):
                info=obj["support"][lbl]
                assert idx[mask].tolist()==info["indices"] and int(mask.sum())==info["count"] and info["fallback"]==(mask.sum()<12)
                assert len(set(info["random_indices"]))==mask.sum() and set(info["random_indices"]).issubset(idx)
            support.append(dict(i=i,scene=int(key[0]),initial=len(idx),teacher=int(teacher.sum()),student=int(accepts.sum()),
                both=int(np.sum(teacher&accepts)),teacher_fallback=teacher.sum()<12,student_fallback=accepts.sum()<12,
                median_teacher_delta_px=np.median(np.linalg.norm(disp[teacher],axis=1)) if teacher.any() else np.nan,
                median_student_error_px=np.median(np.linalg.norm((student[:,:2]-disp)[teacher],axis=1)) if teacher.any() else np.nan))
        assert len(obj["rows"])==len(METHODS)*5 and {(r["method"],r["trial"]) for r in obj["rows"]}=={(m,t) for m in METHODS for t in range(5)}
        for r in obj["rows"]:
            m=r["model"]
            axis,rot=loma_pose_error(np.asarray(m)[:3],np.asarray(m)[3],tr[:,:3],tr[:,3]) if m is not None else (90.,90.)
            rows.append(dict(i=i,scene=int(key[0]),frame1=int(key[2]),frame2=int(key[3]),valid=m is not None,
                             **dict(r,model=json.dumps(m)),rotation=rot,translation_axis=axis,angle=max(rot,axis)))
    d=pd.DataFrame(rows)
    archived=pd.read_csv("results/scannet1500_transfer/trials.csv.gz")
    keys=["scene","i","trial","frame1","frame2"]
    for name,ref in (("raw","raw_central"),("student_both","student_central")):
        p=d[d.method==name].set_index(keys).sort_index()
        q=archived[(archived.family=="affineloma")&(archived.method==ref)].set_index(keys).sort_index()
        pd.testing.assert_index_equal(p.index,q.index)
        np.testing.assert_allclose(p.angle,q.angle,atol=1e-6,rtol=0)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text((a.root/"config.json").read_text())
    d.to_csv(out/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(support).to_csv(out/"support.csv",index=False)
    weights=np.random.default_rng(248).multinomial(100,np.full(100,.01),size=5000)
    summary=[];boot={};score={}
    for method,g in d.groupby("method"):
        e=g.angle.to_numpy()
        assert len(e)==7500
        score[method]=np.asarray(loma_auc(e,THRESHOLDS))
        boot[method]=np.array([bootstrap_auc(e,g.scene.to_numpy(),weights,k) for k in THRESHOLDS])
        summary.append(dict(method=method,**dict(zip(("auc5","auc10","auc20"),score[method],strict=True)),failures=int((~g.valid).sum()),
                            median_used=g.n.median(),feature_ms=g.feature_ms.median(),fit_ms=g.fit_ms.median()))
    contrasts=[]
    for method in METHODS:
        for ref in METHODS:
            if method==ref:continue
            for j,k in enumerate(THRESHOLDS):
                lo,hi=np.quantile(boot[method][j]-boot[ref][j],[.025,.975])
                contrasts.append(dict(method=method,reference=ref,threshold=k,gain=score[method][j]-score[ref][j],lo=lo,hi=hi))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    s=pd.DataFrame(summary).sort_values("auc5")
    s.to_csv(out/"scores.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4.5),layout="constrained")
    ax.barh(s.method.str.replace("_"," "),100*s.auc5,color=["#427a83" if m.startswith("teacher") else "#98614b" for m in s.method])
    ax.set(xlabel="ScanNet-1500 pose AUC@5° (%) with identical sparse five-point starts")
    fig.savefig(out/"attribution.png",dpi=165)
    print(s.round(3).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/scannet1500-teacher-solvers"))
    p.add_argument("--output",type=Path,default=Path("results/scannet1500_teacher"))
    report(p.parse_args())
