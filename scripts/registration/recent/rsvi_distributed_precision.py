"""Evaluate the preselected time-distributed pairs with all three dense presets."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_forward_precision import observe as observe_forward, solve_modes
from rsvi_roma import TumRS
from rsvi_romav2 import RoMaV2
from rsvi_solve import CENTER_NS, _load_mocap, truth_at
from rsvi_temporal_precision import initial, observe, refine_mode, score

ROOT=Path("outputs/rsvi-distributed-precision")
FORWARD=("target_cov","target_identity","target_shuffle","central_target_cov")
PRESETS=("precise","fast","turbo")


def dataset(seq,gap):
    base=Path("outputs/rsvi-duration/selection")
    sel=json.loads((base/f"seq{seq}-stride{gap}.json").read_text())
    folder=Path(f"data/tum-rsvi/dataset-seq{seq}")
    assert sel["archive"]==json.loads((folder/"manifest.json").read_text())["sha256"]
    ds=TumRS(str(base/"views/cam1"),sequences=[seq],strides=[gap],max_pairs=sel["frames"])
    lookup={(r["id1"],r["id2"]):r for r in ds.data}
    ds.data=[lookup[tuple(pair)] for pair in sel["pairs"]]
    ts={tuple(int(v.split("_")[1]) for v in pair) for pair in sel["pairs"]}
    assert len(ts)==len(ds)==100 and ts.isdisjoint(map(tuple,sel["release_pairs"]))
    return ds,sel


def precise(net,ds,i,seed):
    tic=perf_counter()
    path=ds.data[i]
    ims=[ds._load_and_undistort(path[f"img_path{j}"]) for j in (1,2)]
    loaded=perf_counter()
    ac,prec=observe(net,ims,ds,seed)
    torch.cuda.synchronize()
    return dict(ac=ac,precision=prec,decode_ms=1000*(loaded-tic),match_ms=1000*(perf_counter()-loaded))


def solve_precise(obs,ds,seed):
    k=ds.K_undist
    size=(ds.width,ds.height)
    rows=[]
    for init in ("affine_lm","7ac","5pt"):
        tic=perf_counter()
        m=initial(obs["ac"],k,size,init,seed)
        init_ms=1000*(perf_counter()-tic)
        modes=("raw","central_cov","angular_cov","angular_identity") if init=="7ac" else (
            ("raw","central_cov","angular_cov") if init=="5pt" else ("raw",))
        for mode in modes:
            tic=perf_counter()
            pose=m if mode=="raw" else refine_mode(m,obs["ac"],obs["precision"],k,ds.K_dist,ds.dist,size,mode)
            rows.append((init+"_"+mode,pose,init_ms,1000*(perf_counter()-tic)))
    return rows


def run(seq,smoke):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    net=RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    folder=Path(f"data/tum-rsvi/dataset-seq{seq}")
    mocap=_load_mocap(str(folder/"mav0/mocap0/data.csv"))
    for gap in (10,20):
        ds,sel=dataset(seq,gap)
        out=ROOT/f"seq{seq}/cam1/stride{gap}"
        out.mkdir(parents=True,exist_ok=True)
        freeze(out/"config.json",dict(selection=sel,source=digest(Path(__file__)),bidirectional=digest(Path(observe.__code__.co_filename)),
            forward=digest(Path(observe_forward.__code__.co_filename)),fitter=digest(Path(refine_mode.__globals__["fit"].__code__.co_filename)),
            sampling=digest(Path(net.sample.__code__.co_filename)),weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
            device=torch.cuda.get_device_name(),torch=str(torch.__version__),opencv=cv2.__version__,forward_modes=FORWARD,presets=PRESETS))
        for preset in PRESETS:
            net.apply_setting(preset)
            for i,pair in enumerate(ds.data):
                stem=f"{i:03d}-{preset}"
                dst=out/(stem+".json")
                if dst.exists():continue
                ids=[pair["id1"],pair["id2"]]
                assert ids==sel["pairs"][i]
                seed=912+10000*seq+100*gap+i
                cache=dst.with_suffix(".npz")
                if not cache.exists():
                    obs=precise(net,ds,i,seed) if preset=="precise" else observe_forward(net,ds,i,preset,seed)
                    tmp=cache.with_suffix(".partial")
                    with tmp.open("wb") as f:np.savez_compressed(f,**(obs|dict(ids=ids,seed=seed)))
                    tmp.replace(cache)
                with np.load(cache) as z:
                    assert z["ids"].tolist()==ids and int(z["seed"])==seed
                    obs=dict(z)
                if preset=="precise":
                    models=solve_precise(obs,ds,seed)
                else:
                    solved=solve_modes(obs,(ds.K_undist,ds.K_dist,ds.dist),(ds.width,ds.height),seed,FORWARD)
                    init_ms=float(obs["init_ms"])
                    models=[("5pt_raw",obs["model"] if obs["valid"] else None,init_ms,0.)]
                    models.extend((r["mode"],np.array(r["model"]) if r["model"] is not None else None,init_ms,r["fit_ms"]) for r in solved)
                stamps=[int(v.split("_")[1]) for v in ids]
                gt=truth_at(stamps,mocap,ds.T_cam_imu,CENTER_NS)
                rows=[]
                for name,m,init_ms,fit_ms in models:
                    r=dict(method=name,valid=m is not None,model=m.tolist() if m is not None else None,initial_ms=init_ms,fit_ms=fit_ms)
                    if gt is not None:r=score(name,m,gt,initial_ms=init_ms,fit_ms=fit_ms)
                    rows.append(r)
                freeze(dst,dict(ids=ids,seq=seq,gap=gap,pair=i,preset=preset,truth_available=gt is not None,
                    baseline_m=float(gt[2]) if gt is not None else None,rows=rows,
                    decode_ms=float(obs["decode_ms"]),match_ms=float(obs["match_ms"])))
                if smoke:break
        if smoke:
            print("smoke",seq,gap,flush=True)
            return
        assert len(list(out.glob("???-*.json")))==len(list(out.glob("???-*.npz")))==300
        (out/"complete").write_text("300\n")
        print(seq,gap,300,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("sequence",type=int)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():run(args.sequence,args.smoke)
