"""Transfer TUM-selected sparse patch corrections to the independent Bonn camera."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from bonn_geometry import K, rgb
from bonn_row_time import sensor_rows
from rsvi_gap_matches import digest, write_config
from rsvi_patch_data import encode_patches
from rsvi_solve import release
from rsvi_student_eval import load_models
from rsvi_two_frame import bearings, refine


def predict(a, models, hashes, folder, source, pairs, count):
    focal = K.diagonal()[:2]
    meta = dict(checkpoints=hashes, selection_sha=digest(a.output/"selection.json"), sparse_match=json.loads((source/"match-config.json").read_text()),
                pair_sha=digest(source/"selection.json"), gpu=torch.cuda.get_device_name(), opencv=cv2.__version__,
                torch=str(torch.__version__), source_sha=digest(Path(__file__)), patch_sha=digest(Path(encode_patches.__code__.co_filename)))
    write_config(folder/"predict-config.json", meta)
    for i, pair in enumerate(pairs[:count]):
        dst = folder/f"{i:03d}.npz"
        if dst.exists():
            continue
        with np.load(source/f"{i:03d}.npz") as data:
            assert [int(data[k]) for k in ("source","target")] == [pair[k] for k in ("source","target")]
            ac = data["acs"]
        tic = perf_counter()
        files = [a.data/("rgbd_bonn_"+a.sequence)/s for s in pair["images"]]
        images = [cv2.cvtColor(rgb(path),cv2.COLOR_BGR2GRAY) for path in files]
        points = [ac[:,2*j:2*j+2]*focal+K[:2,2] for j in (0,1)]
        jac = ac[:,[6,9,7,10]].reshape(-1,2,2)*focal[None,:,None]/focal[None,None,:]
        patches = encode_patches(images,points,jac)
        source_ms = 1000*(perf_counter()-tic)
        tic = perf_counter()
        patch = torch.from_numpy(patches).cuda()
        tangent = torch.from_numpy(jac.astype(np.float32)).cuda()
        torch.cuda.synchronize()
        transfer_ms = 1000*(perf_counter()-tic)
        preds, timings = [], []
        for name, net in models:
            tic = perf_counter()
            if len(ac):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    delta, logits = net(patch,tangent)
                output = torch.cat((delta,torch.sigmoid(logits)[:,None]),1).cpu().numpy()
            else:
                output = np.empty((0,3),np.float32)
            torch.cuda.synchronize()
            timings.append(1000*(perf_counter()-tic))
            preds.append(output)
        assert np.isfinite(preds).all()
        tmp = dst.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, pred=preds, network_ms=timings, extract_ms=source_ms, transfer_ms=transfer_ms,
                                source=pair["source"], target=pair["target"], labels=[name for name,net in models])
        tmp.replace(dst)


def fit_one(job):
    seq, gap, i, pair, source, folder = job
    prev = {v["method"]:v for v in json.loads((source/f"{i:03d}.json").read_text())}
    initial = prev["7ac_example"]
    start = np.array(initial["model"]) if initial["valid"] else None
    assert [initial[k] for k in ("source","target")] == [pair[k] for k in ("source","target")]
    with np.load(source/f"{i:03d}.npz") as sparse, np.load(folder/f"{i:03d}.npz") as data:
        assert [int(data[k]) for k in ("source","target")] == [int(sparse[k]) for k in ("source","target")] == [pair[k] for k in ("source","target")]
        ac, original_tau = sparse["acs"], sparse["tau"]
        pred = data["pred"]
        times = data["network_ms"]
        prepare_ms = float(data["extract_ms"]+data["transfer_ms"])
        variants = [(label,p,"both",ms) for label,p,ms in zip(data["labels"],pred,times,strict=True)]
    avg = np.mean(pred,axis=0)
    variants.extend([("ensemble_"+kind,avg,kind,times.sum()) for kind in ("both","gate","correction")])
    variants.append(("sparse_replay",avg,"replay",0.))
    focal = K.diagonal()[:2]
    truth = np.asarray(pair["truth_R"]), np.asarray(pair["truth_t"])
    rows = []
    for label, p, kind, network_ms in variants:
        tic = perf_counter()
        keep = p[:,2]>=.5 if kind in ("gate","both") else np.ones(len(ac),bool)
        fallback = keep.sum()<12
        chosen = np.ones(len(ac),bool) if fallback else keep
        x, y = bearings(ac[chosen,:2]), bearings(ac[chosen,2:4])
        tau = original_tau[chosen].copy()
        if kind in ("both","correction") and not fallback:
            y[:,:2] += p[chosen,:2]/focal
            tau[:,1] = (sensor_rows(y[:,:2]*focal+K[:2,2]).astype(float)-239.5)/480.
        model, aux = refine(start,x,y,tau,K) if start is not None and len(x)>=7 else (None,{})
        elapsed = 1000*(perf_counter()-tic)
        valid = model is not None and np.isfinite(model).all()
        angles = release.evaluate_R_t(*truth,model[:3],model[3]) if valid else (180.,180.)
        if kind=="replay":
            assert valid==prev["physical"]["valid"]
            if valid:
                np.testing.assert_allclose(model,prev["physical"]["model"],atol=1e-7,rtol=0)
        rows.append(dict(method=str(label),sequence=seq,stride=gap,pair=i,source=pair["source"],target=pair["target"],
                         valid=bool(valid),rotation=angles[0],translation_axis=angles[1],n_acs=len(x),n_original=len(ac),
                         predicted_n=int(keep.sum()),fallback=bool(fallback),fit_ms=elapsed,network_ms=float(network_ms),
                         prepare_ms=prepare_ms if kind!="replay" else 0.,match_ms=initial["match_ms"],initial_ms=initial["ms"],
                         model=model.tolist() if valid else None,**aux))
    dst=folder/f"{i:03d}.json"
    tmp=dst.with_suffix(".partial")
    tmp.write_text(json.dumps(rows,allow_nan=False)+"\n")
    tmp.replace(dst)


def run(a):
    models, hashes = load_models(a) if a.stage=="predict" else (None,None)
    for gap in (10,20):
        tag = f"{a.sequence}/stride{gap}"
        source = Path("outputs/bonn-rs")/tag
        folder = a.dest/tag
        folder.mkdir(parents=True,exist_ok=True)
        pairs = json.loads((source/"selection.json").read_text())["pairs"]
        count = 1 if a.smoke else len(pairs)
        if a.stage=="predict":
            predict(a, models, hashes, folder, source, pairs, count)
        else:
            meta = json.loads((folder/"predict-config.json").read_text())
            assert meta["pair_sha"]==digest(source/"selection.json")
            write_config(folder/"fit-config.json",dict(prediction=meta,refine=digest(Path(refine.__code__.co_filename)),
                baseline=json.loads((source/"solve-config.json").read_text()),workers=a.workers))
            jobs = [(a.sequence,gap,i,p,source,folder) for i,p in enumerate(pairs[:count]) if not (folder/f"{i:03d}.json").exists()]
            with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
                for n,_ in enumerate(pool.map(fit_one,jobs),1):
                    if n%25==0 or a.smoke: print(tag,n,flush=True)
        if a.smoke: return
        (folder/(a.stage+".complete")).write_text(str(count)+"\n")
        print(a.stage,tag,count,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["predict","fit"])
    p.add_argument("--sequence",required=True)
    p.add_argument("--data",type=Path,default=Path("data/bonn"))
    p.add_argument("--output",type=Path,default=Path("outputs/rsvi-student-eval"),help="TUM checkpoint selection")
    p.add_argument("--train",type=Path,default=Path("outputs/rsvi-student-train"))
    p.add_argument("--dest",type=Path,default=Path("outputs/bonn-rs-student"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    a.split="test"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(a)
