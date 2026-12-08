"""Build native affine-LoMa caches for the same physical TUM-RSVI camera pairs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import cv2
import h5py
import numpy as np
import torch
from rsvi_roma import TumRS,setup_view

sys.path.insert(0,str(Path("artifacts/recent/LoMa/source/src").resolve()))
from loma import AffineLoMaB,LoMa


def run(a):
    hub=Path("checkpoints/modern/hub").resolve()
    torch.hub.set_dir(str(hub))
    model=LoMa(AffineLoMaB()).eval()
    for seq in a.sequences:
        for cam in ["cam0","cam1"]:
            view=a.output/"views"/cam
            manifest=setup_view(a.data,view,cam,seq)
            for step in [10,20]:
                ds=TumRS(str(view),sequences=[seq],strides=[step],max_pairs=100)
                assert len(ds)==100
                k=ds.K_undist
                src=a.output/f"seq{seq}"/cam/f"stride{step}"
                src.mkdir(parents=True,exist_ok=True)
                cfg=dict(camera=cam,seq=seq,stride=step,pairs=[[d["id1"],d["id2"]] for d in ds.data],
                         matcher="affine_loma_B",revision="ecc947d44ddc9d50387e887bbedc743d65ffac00",
                         code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),archive=manifest["sha256"],
                         detector_k=2048,budget=500,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
                with h5py.File(src/"acs.h5","a") as f,tempfile.TemporaryDirectory() as tmp:
                    cfg_txt=json.dumps(cfg,sort_keys=True)
                    if f.attrs.get("config",cfg_txt)!=cfg_txt: raise ValueError(src)
                    f.attrs["config"]=cfg_txt
                    g=f.require_group("acs")
                    for i,d in enumerate(ds.data[:1] if a.smoke else ds.data):
                        if str(i) in g: continue
                        data=ds[i]
                        seed=912+seq*10000+step*100+i
                        torch.manual_seed(seed)
                        start=perf_counter()
                        inputs=[str(Path(tmp)/f"{j}.png") for j in [1,2]]
                        for dest,im in zip(inputs,[data["img1_np"],data["img2_np"]]):
                            if not cv2.imwrite(dest,im): raise OSError(dest)
                        p,q,aff=model.match(*inputs,return_affine=True)
                        n=len(p)
                        assert aff.shape==(n,2,2)
                        ids=np.sort(np.random.default_rng(seed).choice(n,min(n,500),replace=False))
                        p,q,aff=p[ids],q[ids],aff[ids]
                        acc=np.zeros((len(ids),12),dtype=np.float64)
                        for j,xy in enumerate([p,q]):
                            acc[:,2*j:2*j+2]=(xy-k[:2,2])/k.diagonal()[:2]
                            acc[:,4+j]=xy[:,1]/ds.height-.5
                        jac=aff*k.diagonal()[:2][None,None,:]/k.diagonal()[:2][None,:,None]
                        acc[:,[6,9,7,10]]=jac.reshape(-1,4)
                        if not np.isfinite(acc).all(): raise ValueError((seq,cam,i))
                        ms=(perf_counter()-start)*1000
                        if "partial" in f: del f["partial"]
                        record=f.create_dataset("partial",data=acc,compression="gzip",shuffle=True)
                        record.attrs.update(dict(id1=d["id1"],id2=d["id2"],ms=ms,n_before_cap=n,seed=seed))
                        f.move("partial","acs/"+str(i)); f.flush()
                        if i%25==0: print(seq,cam,step,i,n,round(ms),flush=True)
                    f.attrs["complete"]=len(g)==100
                if a.smoke: return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-loma"))
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1); torch.set_num_threads(2)
    with torch.inference_mode():run(p.parse_args())
