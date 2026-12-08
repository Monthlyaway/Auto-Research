"""Evaluate released DFRSC restoration before matching physical rolling-camera images."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch
import yaml
from romatch import roma_outdoor
from rsvi_roma import TumRS,SinglePair,setup_view,extract_affine_correspondences_roma

ROOT=Path("artifacts/recent/DFRSC")
sys.path[:0]=[str(ROOT.resolve()),str((ROOT/"source/dataset").resolve())]
from dfrsc_inference import DFRSC
from augment import distortion_map


def run(a):
    config=(ROOT/"source/configs/test_DFRSC_3F_BSRSC.yml").read_text()
    # The release leaves an unquoted TODO with a colon in the checkpoint path.
    # Load the valid model section verbatim and supply our pinned weights below.
    opts=yaml.safe_load(config.split("\npath:\n",1)[0])["network_g"]
    assert opts.pop("type")=="DFRSC"
    restored=DFRSC(**opts)
    ck=Path("checkpoints/dfrsc/bsrsc-3f.pth")
    restored.load_state_dict(torch.load(ck,weights_only=True,map_location="cpu")["params_ema"],strict=True)
    restored=restored.eval().cuda()
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    matcher=SinglePair(roma_outdoor(device="cuda",use_custom_corr=False))
    for seq in a.sequences:
        cam="cam1"
        view=a.output/"views"/cam
        manifest=setup_view(a.data,view,cam,seq)
        sensor=a.data/f"dataset-seq{seq}/mav0/cam1"
        names=np.loadtxt(sensor/"data.csv",dtype=str,delimiter=",")[:,1]
        idx={v:i for i,v in enumerate(names)}
        template=TumRS(str(view),sequences=[seq],strides=[10],max_pairs=100)
        h,w=template.height,template.width
        tmap=distortion_map(h,w,(h-1)*.5).cuda().view(1,1,1,h,w)
        @lru_cache(128)
        def render(i):
            start=perf_counter()
            ids=np.clip([i-1,i,i+1],0,len(names)-1)
            imgs=[cv2.imread(str(sensor/"data"/names[k]),cv2.IMREAD_GRAYSCALE) for k in ids]
            if any(im is None or im.shape!=(h,w) for im in imgs):
                raise ValueError((seq,i))
            x=torch.from_numpy(np.stack(imgs)).cuda().float().div(255.)
            rgb=x[None,:,None].expand(1,3,3,h,w)
            pred,_=restored(rgb,time_map=tmap)
            if not pred.isfinite().all():
                raise ValueError((seq,i,"DFRSC nonfinite output"))
            full=pred[0].clamp(0,1).permute(1,2,0).mul(255).round().byte().cpu().numpy()
            gray=cv2.cvtColor(full,cv2.COLOR_RGB2GRAY)
            mae=np.abs(gray.astype(float)-imgs[1]).mean()
            im=cv2.remap(gray,template._map1,template._map2,interpolation=cv2.INTER_LINEAR)
            return im,(perf_counter()-start)*1e3,mae
        for step in [10,20]:
            ds=template if step==10 else TumRS(str(view),sequences=[seq],strides=[step],max_pairs=100)
            assert len(ds)==100
            out=a.output/f"seq{seq}/cam1/stride{step}"
            out.mkdir(parents=True,exist_ok=True)
            cfg=dict(pairs=[[d["id1"],d["id2"]] for d in ds.data],gpu=torch.cuda.get_device_name(),camera=cam,seq=seq,
                     stride=step,archive=manifest["sha256"],dfrsc_sha=sha256(ck.read_bytes()).hexdigest(),
                     code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),torch=str(torch.__version__),
                     dtype="float32",frames=3,checkpoint="params_ema",quantization="round clip 0:255 RGB->gray")
            with h5py.File(out/"acs.h5","a") as f:
                cfg_json=json.dumps(cfg,sort_keys=True)
                if f.attrs.get("config",cfg_json)!=cfg_json: raise ValueError(out)
                f.attrs["config"]=cfg_json
                grp=f.require_group("acs")
                for i,d in enumerate(ds.data[:1] if a.smoke else ds.data):
                    if str(i) in grp: continue
                    a0,t0,m0=render(idx[Path(d["img_path1"]).name])
                    a1,t1,m1=render(idx[Path(d["img_path2"]).name])
                    seed=912+seq*10000+step*100+i
                    torch.manual_seed(seed)
                    start=perf_counter()
                    acs=extract_affine_correspondences_roma(a0,a1,ds.K_undist,ds.K_undist,height=h,width=w,roma_model=matcher,num_samples=500,device="cuda")
                    ms=(perf_counter()-start)*1000
                    if acs.shape!=(500,12) or not np.isfinite(acs).all(): raise ValueError((seq,i))
                    if "partial" in f: del f["partial"]
                    entry=f.create_dataset("partial",data=acs,compression="gzip",shuffle=True)
                    entry.attrs.update(dict(id1=d["id1"],id2=d["id2"],seed=seed,ms=ms+t0+t1,match_only_ms=ms,
                                            restore0_ms=t0,restore1_ms=t1,sensor_mae0=m0,sensor_mae1=m1))
                    f.move("partial","acs/"+str(i)); f.flush()
                    if i%25==0: print(seq,step,i,round(t0+t1),round(ms),flush=True)
                f.attrs["complete"]=len(grp)==100
            if a.smoke: return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sequences",type=int,nargs="+",required=True)
    p.add_argument("--data",type=Path,default=Path("data/tum-rsvi"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-dfrsc"))
    p.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1); torch.set_num_threads(2)
    with torch.inference_mode(): run(p.parse_args())
