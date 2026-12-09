"""Time complete, independent two-image pose predictions on a single workstation."""
import argparse
import json
from pathlib import Path
import socket
import tempfile
from time import perf_counter
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import torch
from torchvision.transforms.functional import normalize, to_tensor

from openloris_office import digest, freeze
from rsvi_hp_student import student_models
from rsvi_initialization import patch_update, physical_rows
from rsvi_loma import LoMa, AffineLoMaB
from rsvi_patch2pix import load as load_p2p
from rsvi_patch_data import encode_patches
from rsvi_romav2 import RoMaV2, MatchedJacobians, get_normalized_grid
from rsvi_solve import release, CENTER_NS, truth_at, _load_mocap
from rsvi_roma import setup_view, TumRS
from rsvi_two_frame import bearings, refine

METHODS=("loma_affine_lm","loma_physical","romav2_physical","lk_updated","p2p_confident","single47","ensemble_both")


def match(name,images,models,seed,folder,k):
    f=k.diagonal()[:2]
    h,w=images[0].shape
    torch.manual_seed(seed)
    if name=="romav2_physical":
        net=models["dense"]
        pred=net.match(*[cv2.cvtColor(im,cv2.COLOR_GRAY2RGB) for im in images])
        samples,_,_,_=net.sample(pred,500)
        p,q=[v.cpu().numpy() for v in net.to_pixel_coordinates(samples,h,w,h,w)]
        ab,ba=pred["warp_AB"][0],pred["warp_BA"][0]
        grid=get_normalized_grid(1,*ab.shape[:2])[0]
        traced=MatchedJacobians(net)
        traced.warp=torch.cat((torch.cat((grid,ab),-1),torch.cat((ba,grid),-1)),dim=1)
        traced.pts=samples.cpu().numpy()
        _,jac,_,_=traced.corrected(w,h)
    else:
        files=[str(folder/f"{j}.png") for j in (1,2)]
        for file,im in zip(files,images,strict=True):
            if not cv2.imwrite(file,im):raise OSError(file)
        p,q,jac=models["sparse"].match(*files,return_affine=True)
        take=np.sort(np.random.default_rng(seed).choice(len(p),min(len(p),500),replace=False))
        p,q,jac=p[take],q[take],jac[take]
    ac=np.zeros((len(p),12),np.float64)
    for j,xy in enumerate((p,q)):
        ac[:,2*j:2*j+2]=(xy-k[:2,2])/f
        ac[:,4+j]=xy[:,1]/h-.5
    ac[:,[6,9,7,10]]=(jac*f[None,None,:]/f[None,:,None]).reshape(-1,4)
    # Use the exact double-precision round trip used by the archival inference jobs.
    orig=[ac[:,j:j+2]*f+k[:2,2] for j in (0,2)]
    return ac,*orig,jac


def revise(name,images,p,q,jac,models):
    if name=="lk_updated":
        shift,keep=patch_update(images,p,q)
        return (p[keep],(q+shift)[keep]) if keep.sum()>=12 else (p,q)
    if name=="p2p_confident":
        ims=[normalize(to_tensor(cv2.cvtColor(im,cv2.COLOR_GRAY2RGB)),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0).cuda()
             for im in images]
        fine,prob,_=models["p2p"].refine_matches(*ims,np.column_stack((p,q)).astype(np.float32),0.)
        keep=prob.reshape(-1)>.5
        return (fine[keep,:2],fine[keep,2:]) if keep.sum()>=12 else (p,q)
    if name in ("single47","ensemble_both"):
        patches=torch.from_numpy(encode_patches(images,(p,q),jac)).cuda()
        aff=torch.from_numpy(jac.astype(np.float32)).cuda()
        preds=[]
        for label,net in models["students"].items():
            if name=="single47" and not label.startswith("seed47-"):continue
            if len(p):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    delta,logits=net(patches,aff)
                preds.append(torch.cat((delta,torch.sigmoid(logits)[:,None]),1).cpu().numpy())
            else:
                preds.append(np.empty((0,3),np.float32))
        out=np.mean(preds,axis=0)
        keep=out[:,2]>=.5
        return (p[keep],(q+out[:,:2])[keep]) if keep.sum()>=12 else (p,q)
    return p,q


def predict(name,ds,i,models,seed,folder):
    k=ds.K_undist
    d=ds.data[i]
    torch.cuda.synchronize()
    tic=perf_counter()
    images=[ds._load_and_undistort(d["img_path"+str(j)]) for j in (1,2)]
    decoded=perf_counter()
    ac,p,q,jac=match(name,images,models,seed,folder,k)
    torch.cuda.synchronize()
    matched=perf_counter()
    lm=name=="loma_affine_lm"
    opt=SimpleNamespace(sampler="PROSAC",scoring="MAGSAC" if lm else "MSAC",lo="NestedRANSAC",fo="LSQ",
                        min_iterations=50,max_iterations=1000)
    cfg=release.build_config(opt,2/(k[0,0]+k[1,1]))
    m,inliers,_=release.run_rs_ac_7direct(ac,k[1,1]/ds.height,[ds.width,ds.height]*2,cfg,1. if lm else 0.,"ba" if lm else "pc")
    valid=m is not None and len(inliers)>=7 and np.isfinite(m).all() and np.linalg.norm(m[3])>1e-12
    init=perf_counter()
    m=m[:4] if valid else None
    p,q=revise(name,images,p,q,jac,models) if not lm else (p,q)
    torch.cuda.synchronize()
    refined=perf_counter()
    if m is not None and not lm:
        x,y=[bearings((v-k[:2,2])/k.diagonal()[:2]) for v in (p,q)]
        times=physical_rows(x,y,ds.K_dist,ds.dist)
        m,_=refine(m,x,y,times,k) if len(p)>=7 else (None,{})
    torch.cuda.synchronize()
    end=perf_counter()
    valid=m is not None and np.isfinite(m).all()
    return dict(method=name,valid=bool(valid),model=m.tolist() if valid else None,n_initial=len(ac),n_final=len(p),
              decode_ms=(decoded-tic)*1000,match_ms=(matched-decoded)*1000,initial_ms=(init-matched)*1000,
              revise_ms=(refined-init)*1000,fit_ms=(end-refined)*1000,wall_ms=(end-tic)*1000),ac


def run(a):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    selection=json.loads(Path("outputs/rsvi-student-eval/selection.json").read_text())
    students,hashes=student_models(selection)
    models=dict(sparse=LoMa(AffineLoMaB()).eval(),dense=RoMaV2(RoMaV2.Cfg(setting="precise")).eval(),
                p2p=load_p2p(Path("checkpoints/modern/patch2pix/model.pth")),students=students)
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"config.json",dict(host=socket.gethostname(),gpu=torch.cuda.get_device_name(),source=digest(Path(__file__)),
            selection=selection,checkpoints=hashes,torch=str(torch.__version__),opencv=cv2.__version__,
            methods=METHODS,indices=list(range(0,100,10)),warmup_pair="recording 6 gap 10 index 1",
            repetitions=1,process_lock="outputs/edge-experiments.lock",matcher_budget=500,
            solver=digest(Path(release.pysuperansac.__file__)),fit=digest(Path(refine.__code__.co_filename))))
    root=Path("data/tum-rsvi")
    view=out/"views/cam1"
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for seq in range(6,11):
            setup_view(root,view,"cam1",seq)
            mocap=_load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
            for gap in (10,20):
                tag=f"seq{seq}/cam1/stride{gap}"
                ds=TumRS(str(view),sequences=[seq],strides=[gap],max_pairs=100)
                assert len(ds)==100
                if (seq,gap)==(6,10):
                    for method in METHODS:
                        predict(method,ds,1,models,912+seq*10000+gap*100+1,folder)
                for i in range(0,100,10):
                    target=out/tag/f"{i:03d}.json"
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if target.exists():continue
                    order=np.random.default_rng(3517+seq*1000+gap*10+i).permutation(METHODS)
                    seed=912+seq*10000+gap*100+i
                    ids=[ds.data[i]["id1"],ds.data[i]["id2"]]
                    stamps=[int(v.partition("_")[2]) for v in ids]
                    truth=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS)
                    assert truth is not None
                    rows=[]
                    for method in order:
                        r,ac=predict(str(method),ds,i,models,seed,folder)
                        family="rsvi-romav2" if method=="romav2_physical" else "rsvi-loma"
                        with h5py.File(Path("outputs")/family/tag/"acs.h5") as f:
                            cached=f["acs"][str(i)]
                            assert ids==[cached.attrs["id1"],cached.attrs["id2"]]
                            ref=cached[:]
                        r["replayed_count"]=len(ref)==len(ac)
                        r["max_abs_replayed_coord"]=float(np.max(abs(ref[:,:4]-ac[:,:4]))) if len(ref)==len(ac) and len(ac) else None
                        m=np.array(r["model"]) if r["valid"] else None
                        rot,axis=release.evaluate_R_t(truth[0],truth[1],m[:3],m[3]) if r["valid"] else (180.,180.)
                        rows.append(dict(r,rotation=rot,translation_axis=axis))
                    tmp_file=target.with_suffix(".partial")
                    tmp_file.write_text(json.dumps(dict(sequence=seq,gap=gap,i=i,ids=ids,rows=rows),allow_nan=False)+"\n")
                    tmp_file.replace(target)
                    if a.smoke:return
                print(tag,flush=True)
    assert len(list(out.glob("seq*/cam1/stride*/???.json")))==100
    (out/"complete").write_text("100\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-deployed-latency"))
    p.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():run(p.parse_args())
