"""Score signed translations and disambiguate them with the predicted scanline geometry."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from openloris_office import digest
from rsvi_initialization import physical_rows
from rsvi_pose_report import auc
from rsvi_solve import CENTER_NS, TumRS, _load_mocap, release, truth_at
from rsvi_two_frame import bearings


def depths(a,b,t,check=False):
    """Least-squares depths in a*d1 + t = b*d2."""
    ab=np.sum(a*b,axis=1)
    aa=np.sum(a*a,axis=1)
    bb=np.sum(b*b,axis=1)
    at=np.sum(a*t,axis=1)
    bt=np.sum(b*t,axis=1)
    det=aa*bb-ab**2
    ok=det>1e-12*aa*bb
    z=np.full((len(a),2),np.nan)
    z[ok,0]=(ab*bt-bb*at)[ok]/det[ok]
    z[ok,1]=(aa*bt-ab*at)[ok]/det[ok]
    if check:
        for i in np.flatnonzero(ok)[:12]:
            sol=np.linalg.lstsq(np.column_stack((a[i],-b[i])),-t[i],rcond=None)[0]
            np.testing.assert_allclose(sol,z[i],rtol=5e-5,atol=1e-6)
    return z


def orient(model,x,y,kind,tau,omega,check):
    r,t=model[:3],model[3]
    if kind=="central":
        a,b,move=x@r.T,y,np.broadcast_to(t,x.shape)
    elif kind=="angular":
        a=Rotation.from_rotvec(-tau[:,0,None]*omega[0]).apply(x)@r.T
        b=Rotation.from_rotvec(-tau[:,1,None]*omega[1]).apply(y)
        move=np.broadcast_to(t,x.shape)
    else:
        assert kind=="release" and model.shape==(8,3)
        left,right=tau[:,0,None],tau[:,1,None]
        def apply(v):
            q=(v-left*np.cross(model[4],v))@r.T
            return q+right*np.cross(model[6],q)
        a,b=apply(x),y
        move=t+right*model[7]-left*apply(model[5])
    z=depths(a,b,move,check)
    pos=int((z>0).all(axis=1).sum())
    neg=int((z<0).all(axis=1).sum())
    return -1 if neg>pos else 1,pos,neg


def synthetic_check():
    rng=np.random.default_rng(811)
    points=rng.normal(size=(100,3))
    points[:,2]=rng.uniform(3,40,size=100)
    r=Rotation.from_rotvec([.03,.02,-.01]).as_matrix()
    t=np.array([.21,-.02,.03])
    target=points@r.T+t
    rays=points/points[:,2,None]
    obs=target/target[:,2,None]
    for s in (-1,1):
        sign,pos,neg=orient(np.vstack((r,s*t)),rays,obs,"central",None,None,True)
        assert sign==s and max(pos,neg)==100


def collect(seqs):
    rows,configs=[],{}
    for seq in seqs:
        mocap=_load_mocap(f"data/tum-rsvi/dataset-seq{seq}/mav0/mocap0/data.csv")
        for gap in (10,20):
            tag=f"seq{seq}/cam1/stride{gap}"
            paths=[Path("outputs")/base/tag for base in ("rsvi-romav2","rsvi-covariance","rsvi-romav2-affine-lm","rsvi-romav2-solver")]
            acs,fit,lm,init=paths
            ds=TumRS("outputs/rsvi-fit-romav2/views/cam1",sequences=[seq],strides=[gap],max_pairs=100)
            parents=[json.loads((p/"config.json").read_text()) for p in (fit,lm/"MAGSAC",init/"MSAC")]
            with h5py.File(acs/"acs.h5") as f:
                cfg=json.loads(f.attrs["config"])
                assert f.attrs["complete"] and len(ds)==len(f["acs"])==100
                assert cfg==parents[0]["matcher"]==parents[1]["extractor"]==parents[2]["extractor"]
                configs[tag]=dict(fit=parents[0],lm=parents[1],start=parents[2],audit=digest(Path(__file__)))
                for i,pair in enumerate(ds.data):
                    obj=json.loads((fit/f"{i:03d}.json").read_text())
                    e=f["acs"][str(i)]
                    ids=[pair["id1"],pair["id2"]]
                    assert ids==obj["ids"]==cfg["pairs"][i]==[e.attrs["id1"],e.attrs["id2"]]
                    data=e[:]
                    x,y=bearings(data[:,:2]),bearings(data[:,2:4])
                    physical=physical_rows(x,y,ds.K_dist,ds.dist)
                    stamps=[int(k.split("_")[1]) for k in ids]
                    gt=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS)
                    assert gt is not None and obj["truth_available"]
                    estimates=[]
                    for v in obj["rows"]:
                        if v["method"] not in ("central_cov","angular_cov"):continue
                        estimates.append((v["method"],v["model"],np.asarray(v["omega"]).reshape(-1,3) if v["valid"] else None,
                                          v["rotation"],v["translation_axis"],"central" if v["method"]=="central_cov" else "angular"))
                    for name,p in (("7ac_affine_lm",lm/"MAGSAC"),("7ac_example",init/"MSAC")):
                        v=json.loads((p/f"{i:03d}-ac_rs_7direct.json").read_text())
                        assert stamps==[v["source_ns"],v["target_ns"]]
                        saved=v["physical_time"]
                        estimates.append((name,v["model"],None,saved["rotation"],saved["translation_axis"],"release"))
                    for name,m,w,rot,axis,kind in estimates:
                        info=dict(sequence=seq,stride=gap,pair=i,source_ns=stamps[0],target_ns=stamps[1],method=name,
                                  valid=m is not None,baseline_m=gt[2],rotation=rot,axis=axis,model=json.dumps(m))
                        if m is not None:
                            m=np.array(m)
                            np.testing.assert_allclose(release.evaluate_R_t(*gt[:2],m[:3],m[3]),[rot,axis],rtol=0,atol=1e-7)
                            dot=(m[3]/np.linalg.norm(m[3]))@gt[1]
                            angle=float(np.rad2deg(np.arccos(np.clip(dot,-1,1))))
                            np.testing.assert_allclose(min(angle,180-angle),axis,rtol=0,atol=1e-5)
                        else:angle=180.
                        for vote in ("returned","central","model"):
                            sign,pos,neg=1,0,0
                            tic=perf_counter()
                            if vote!="returned" and m is not None:
                                sign,pos,neg=orient(m,x,y,"central" if vote=="central" else kind,
                                    data[:,4:6] if kind=="release" else physical,w,i%25==0)
                            ms=1000*(perf_counter()-tic)
                            signed=angle if sign==1 else 180-angle
                            rows.append(dict(info,vote=vote,sign=sign,positive=pos,negative=neg,oriented=signed,
                                original_direction=angle,pose=max(rot,signed),unsigned_pose=max(rot,axis),vote_ms=ms))
    d=pd.DataFrame(rows)
    assert len(d)==len(seqs)*200*4*3 and not d.duplicated(["sequence","stride","pair","method","vote"]).any()
    return d,configs


def report(split):
    synthetic_check()
    seqs=(1,2) if split=="dev" else range(3,11)
    d,c=collect(seqs)
    out=Path("results/rsvi_signed_"+split)
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"pairs.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (out/"configs.json").write_text(json.dumps(c,indent=2)+"\n")
    cells=[]
    for (seq,gap,m,vote),g in d.groupby(["sequence","stride","method","vote"]):
        assert len(g)==100
        row=dict(sequence=seq,stride=gap,method=m,vote=vote,failures=int((~g.valid).sum()),flipped=int((g.sign<0).sum()),
            wrong_halfspace=int((g.valid & g.oriented.gt(90)).sum()),median_vote_ms=g.vote_ms.median())
        for k in (5,10,20):
            row[f"auc{k}"]=auc(g.pose,k)
            row[f"axis_auc{k}"]=auc(g.unsigned_pose,k)
        cells.append(row)
    s=pd.DataFrame(cells)
    s.to_csv(out/"recording_stride.csv",index=False)
    g=s.groupby(["method","vote"])
    sums=g[["auc5","auc10","auc20","axis_auc5","axis_auc10","axis_auc20"]].mean().join(g[["wrong_halfspace","flipped","failures"]].sum())
    sums.to_csv(out/"summary.csv")
    contrasts=[]
    for k in (5,10,20):
        w=s.groupby(["sequence","method","vote"])[f"auc{k}"].mean().unstack(["method","vote"])
        for m,v in w:
            for ref,rv in ((m,"returned"),("central_cov",v),("7ac_affine_lm",v)):
                if (m,v)==(ref,rv):continue
                diff=(w[m,v]-w[ref,rv]).to_numpy()
                draws=np.random.default_rng(248).integers(len(seqs),size=(5000,len(seqs)))
                lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
                contrasts.append(dict(threshold=k,method=m,vote=v,baseline=ref,baseline_vote=rv,gain=diff.mean(),lo=lo,hi=hi,wins=int((diff>0).sum())))
    pd.DataFrame(contrasts).to_csv(out/"contrasts.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    w=sums.auc5.unstack().copy()
    w["official unsigned"]=sums.axis_auc5.xs("returned",level="vote")
    (100*w[["official unsigned","returned","central","model"]]).plot.barh(ax=ax)
    ax.set(xlabel="Pose AUC@5° (%)",ylabel="")
    fig.savefig(out/"direction.png",dpi=160)
    print(sums.round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("dev","confirm"))
    report(p.parse_args().split)
