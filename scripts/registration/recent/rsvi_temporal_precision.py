"""Restore endpoints with published DFRSC and compare strong precise RoMa v2 pose pipelines."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch
import yaml

from openloris_office import digest,freeze
from rsvi_affine_tangent import row_value_grad
from rsvi_covariance import fit
from rsvi_dfrsc import ROOT,DFRSC,distortion_map
from rsvi_gap_cheirality import decompose
from rsvi_roma import TumRS,setup_view
from rsvi_romav2 import RoMaV2,MatchedJacobians,get_normalized_grid
from rsvi_solve import CENTER_NS,_load_mocap,release,truth_at
from rsvi_two_frame import bearings

WEIGHTS=Path("checkpoints/dfrsc/bsrsc-3f.pth")
TIMED=("raw_7ac_angular_cov","raw_5pt_angular_cov","restored_7ac_central_cov","restored_7ac_angular_cov")


def networks():
    cfg=yaml.safe_load((ROOT/"source/configs/test_DFRSC_3F_BSRSC.yml").read_text().split("\npath:\n",1)[0])["network_g"]
    assert cfg.pop("type")=="DFRSC"
    dfrsc=DFRSC(**cfg)
    dfrsc.load_state_dict(torch.load(WEIGHTS,weights_only=True,map_location="cpu")["params_ema"],strict=True)
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    return dfrsc.eval().cuda(),RoMaV2(RoMaV2.Cfg(setting="precise")).eval()


def restore(net,src,names,i,ds,time_map):
    start=perf_counter()
    indices=np.clip([i-1,i,i+1],0,len(names)-1)
    images=[cv2.imread(str(src/"data"/names[j]),cv2.IMREAD_GRAYSCALE) for j in indices]
    assert all(im.shape==(ds.height,ds.width) for im in images)
    x=torch.from_numpy(np.stack(images)).cuda().float().div(255.)
    pred,_=net(x[None,:,None].expand(1,3,3,ds.height,ds.width),time_map=time_map)
    assert pred.isfinite().all()
    restored=pred[0].clamp(0,1).permute(1,2,0).mul(255).round().byte().cpu().numpy()
    gray=cv2.cvtColor(restored,cv2.COLOR_RGB2GRAY)
    mae=np.mean(np.abs(gray.astype(float)-images[1]))
    return cv2.remap(gray,ds._map1,ds._map2,cv2.INTER_LINEAR),float(mae),1000*(perf_counter()-start)


def observe(matcher,images,ds,seed,with_affine=True):
    k=ds.K_undist;f=k.diagonal()[:2]
    torch.manual_seed(seed)
    field=matcher.match(*[cv2.cvtColor(im,cv2.COLOR_GRAY2RGB) for im in images])
    pts,_,prec_a,prec_b=matcher.sample(field,500)
    p,q=[v.cpu().numpy() for v in matcher.to_pixel_coordinates(pts,ds.height,ds.width,ds.height,ds.width)]
    ac=np.zeros((500,12))
    ac[:,:4]=np.column_stack([(v-k[:2,2])/f for v in (p,q)])
    ac[:,4:6]=np.column_stack([v[:,1]/ds.height-.5 for v in (p,q)])
    if with_affine:
        ab,ba=field["warp_AB"][0],field["warp_BA"][0]
        grid=get_normalized_grid(1,*ab.shape[:2])[0]
        tr=MatchedJacobians(matcher)
        tr.warp=torch.cat((torch.cat((grid,ab),-1),torch.cat((ba,grid),-1)),dim=1)
        tr.pts=pts.cpu().numpy()
        _,jac,_,_=tr.corrected(ds.width,ds.height)
        ac[:,[6,9,7,10]]=(jac*f[None,None,:]/f[None,:,None]).reshape(-1,4)
    precision=torch.stack((prec_a,prec_b),dim=1).float().cpu().numpy()
    return ac,precision


def initial(ac,k,size,mode,seed):
    tol=2/(k[0,0]+k[1,1])
    if mode=="5pt":
        cv2.setRNGSeed(seed)
        p,q=np.ascontiguousarray(ac[:,:2]),np.ascontiguousarray(ac[:,2:4])
        e,mask=cv2.findEssentialMat(p,q,np.eye(3),method=cv2.RANSAC,prob=.99999,threshold=tol)
        m,_,_=decompose(e,p,q,mask,1e9)
        return m
    lm=mode=="affine_lm"
    cfg=SimpleNamespace(sampler="PROSAC",scoring="MAGSAC" if lm else "MSAC",lo="NestedRANSAC",fo="LSQ",
                        min_iterations=50,max_iterations=1000)
    m,ins,_=release.run_rs_ac_7direct(ac,k[1,1]/size[1],list(size)*2,release.build_config(cfg,tol),float(lm),"ba" if lm else "pc")
    return m[:4] if m is not None and len(ins)>=7 and np.isfinite(m).all() and np.linalg.norm(m[3])>1e-12 else None


def refine_mode(m,ac,prec,k,kd,dist,size,mode):
    if m is None:return None
    x,y=bearings(ac[:,:2]),bearings(ac[:,2:4])
    if mode.startswith("central"):
        times=np.zeros((len(x),2));grad=np.zeros((len(x),2,2));typ="central"
    else:
        times,grad=row_value_grad(x,y,k,kd,dist);typ="angular"
    if mode.endswith("identity"):
        cov=np.broadcast_to(np.eye(2),prec.shape)
    else:
        aspect=np.array(size)/max(size)
        cov=np.linalg.inv(prec.astype(float))*aspect[:,None]*aspect[None,:]
    return fit(m,x,y,times,grad,k.diagonal()[:2],cov,typ)[0]


def score(method,m,gt,**cost):
    ok=m is not None and np.isfinite(m).all()
    r,t=release.evaluate_R_t(*gt[:2],m[:3],m[3]) if ok else (180.,180.)
    return dict(method=method,valid=bool(ok),rotation=r,translation_axis=t,model=m.tolist() if ok else None,**cost)


def run(a):
    seq=a.sequence
    restorer,matcher=networks()
    root=Path("data/tum-rsvi")
    view=a.output/"views/cam1"
    setup_view(root,view,"cam1",seq)
    src=root/f"dataset-seq{seq}/mav0/cam1"
    mocap=_load_mocap(str(src.parent/"mocap0/data.csv"))
    names=np.loadtxt(src/"data.csv",dtype=str,delimiter=",")[:,1]
    idx={name:i for i,name in enumerate(names)}
    cfg=dict(code=digest(Path(__file__)),dfrsc=digest(WEIGHTS),precise=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
             covariance=digest(Path(fit.__code__.co_filename)),jacobian=digest(Path(MatchedJacobians.corrected.__code__.co_filename)),
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),opencv=cv2.__version__,timed=TIMED,solver=digest(Path(release.pysuperansac.__file__)))
    freeze(a.output/"config.json",cfg)
    for gap in (10,20):
        tag=f"seq{seq}/cam1/stride{gap}"
        cell=a.output/tag
        cell.mkdir(exist_ok=True,parents=True)
        ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
        assert len(ds)==100
        k,kd,dist=ds.K_undist,ds.K_dist,ds.dist
        size=(ds.width,ds.height)
        time_map=distortion_map(ds.height,ds.width,(ds.height-1)*.5).cuda().view(1,1,1,ds.height,ds.width)
        def rendered(i):return restore(restorer,src,names,i,ds,time_map)
        cache=lru_cache(100)(rendered)
        first=912+10000*seq+100*gap
        def timed(mode,i,seed):
            torch.cuda.synchronize()
            start=perf_counter()
            paths=[ds.data[i]["img_path"+str(j)] for j in (1,2)]
            if mode.startswith("restored"):
                ims=[rendered(idx[Path(p).name])[0] for p in paths]
            else:
                ims=[ds._load_and_undistort(p) for p in paths]
            loaded=perf_counter()
            init="5pt" if "_5pt_" in mode else "7ac"
            ac,prec=observe(matcher,ims,ds,seed,with_affine=init=="7ac")
            torch.cuda.synchronize()
            matched=perf_counter()
            m=initial(ac,k,size,init,seed)
            started=perf_counter()
            m=refine_mode(m,ac,prec,k,kd,dist,size,"central_cov" if "central" in mode else "angular_cov")
            end=perf_counter()
            return m,ac,dict(decode_restore_ms=1000*(loaded-start),match_ms=1000*(matched-loaded),
                             initial_ms=1000*(started-matched),fit_ms=1000*(end-started),wall_ms=1000*(end-start))
        if a.stage=="timing" and gap==10:
            for mode in TIMED:timed(mode,1,first+1)
        with h5py.File(Path("outputs/rsvi-dfrsc")/tag/"acs.h5") as previous, h5py.File(Path("outputs/rsvi-romav2")/tag/"acs.h5") as raw:
            for i,pair in enumerate(ds.data):
                if a.stage=="timing" and i%10:continue
                out=cell/f"{i:03d}.json"
                if out.exists():continue
                ids=[pair["id1"],pair["id2"]]
                assert ids==[raw["acs"][str(i)].attrs[k] for k in ("id1","id2")]
                gt=truth_at([int(v.split("_")[1]) for v in ids],mocap,ds.T_cam_imu,CENTER_NS)
                assert gt is not None
                rows=[];diag={}
                if a.stage=="accuracy":
                    ims=[cache(idx[Path(pair["img_path"+str(j)]).name]) for j in (1,2)]
                    restored_ms=sum(v[2] for v in ims)
                    entry=previous["acs"][str(i)]
                    assert ids==[entry.attrs[k] for k in ("id1","id2")]
                    diag["mae_difference"]=[float(v[1]-entry.attrs[f"sensor_mae{j}"]) for j,v in enumerate(ims)]
                    start=perf_counter()
                    ac,prec=observe(matcher,[v[0] for v in ims],ds,first+i)
                    match_ms=1000*(perf_counter()-start)
                    point_file=cell/f"{i:03d}.npz"
                    tmp=point_file.with_suffix(".partial")
                    with tmp.open("wb") as f:np.savez_compressed(f,ids=ids,ac=ac,precision=prec)
                    tmp.replace(point_file)
                    m=None;init_ms=0.
                    for init in ("affine_lm","7ac"):
                        tic=perf_counter()
                        m=initial(ac,k,size,init,first+i)
                        init_ms=1000*(perf_counter()-tic)
                        rows.append(score("restored_"+init,m,gt,decode_restore_ms=restored_ms,match_ms=match_ms,initial_ms=init_ms,fit_ms=0.))
                    for mode in ("central_identity","central_cov","angular_cov"):
                        tic=perf_counter()
                        pose=refine_mode(m,ac,prec,k,kd,dist,size,mode)
                        rows.append(score("restored_7ac_"+mode,pose,gt,decode_restore_ms=restored_ms,match_ms=match_ms,
                                          initial_ms=init_ms,fit_ms=1000*(perf_counter()-tic)))
                    ar=raw["acs"][str(i)][:]
                    d=raw["diagnostics"][str(i)]
                    pr=np.stack([d[t][:] for t in ("precision_a","precision_b")],axis=1)
                    tic=perf_counter()
                    m=initial(ar,k,size,"5pt",first+i)
                    t1=perf_counter()
                    pose=refine_mode(m,ar,pr,k,kd,dist,size,"angular_cov")
                    rows.append(score("raw_5pt_angular_cov",pose,gt,decode_restore_ms=0.,match_ms=raw["acs"][str(i)].attrs["ms"],
                                      initial_ms=1000*(t1-tic),fit_ms=1000*(perf_counter()-t1)))
                else:
                    for mode in np.random.default_rng(3517+seq*1000+gap*10+i).permutation(TIMED):
                        m,ac,ms=timed(str(mode),i,first+i)
                        if mode.startswith("restored"):
                            with np.load(Path("outputs/rsvi-dfrsc-precision")/tag/f"{i:03d}.npz") as v:saved=v["ac"]
                        else:saved=raw["acs"][str(i)][:]
                        rows.append(score(str(mode),m,gt,**ms,exact_coordinates=bool(np.array_equal(saved[:,:4],ac[:,:4]))))
                tmp=out.with_suffix(".partial")
                tmp.write_text(json.dumps(dict(seq=seq,gap=gap,i=i,ids=ids,rows=rows,**diag),allow_nan=False)+"\n")
                tmp.replace(out)
                if a.smoke:
                    print(a.stage,tag,i,len(rows),flush=True)
                    return
            n=100 if a.stage=="accuracy" else 10
            assert len(list(cell.glob("???.json")))==n
            (cell/"complete").write_text(f"{n}\n")
            print(a.stage,tag,n,flush=True)
        cache.cache_clear()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("accuracy","timing"))
    p.add_argument("--sequence",type=int,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():run(p.parse_args())
