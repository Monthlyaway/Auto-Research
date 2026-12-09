"""Resume the released MegaDepth-1500 pose protocol at pair boundaries."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter
from runpy import run_path

import cv2
import numpy as np
from PIL import Image
import torch

from openloris_office import digest, freeze
from rsvi_hp_student import student_models
from rsvi_loma import AffineLoMaB, LoMa
from rsvi_patch2pix import load as load_p2p, SHA
from rsvi_romav2 import RoMaV2
from scannet_transfer_match import sparse_updates
import romav2
from romav2.geometry import compute_relative_pose, compute_pose_error, estimate_pose_cv2_ransac

Mega1500 = run_path(str(Path(romav2.__file__).parent/"benchmarks/mega1500.py"))["Mega1500"]

ROOT = Path("data/megadepth")
OUTPUT = Path("outputs/stage3-mega")
PRESETS = ("affineloma","mega1500","fast","turbo","precise")


def elapsed(start):
    torch.cuda.synchronize()
    return 1000*(perf_counter()-start)


def sparse(model, nets, p2p, files, scales, seed, dst):
    start = perf_counter()
    p,q,jac = model.match(*map(str,files),return_affine=True)
    match_ms = elapsed(start)
    idx = np.sort(np.random.default_rng(seed+557).choice(len(p),min(500,len(p)),replace=False))
    update = sparse_updates(files,p[idx],q[idx],jac[idx],nets,p2p)
    # Canonical unmodified pixels are retained for future refiners.
    tmp = dst.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream,p=p,q=q,idx=idx,jac=jac[idx],**update)
    tmp.replace(dst.with_suffix(".npz"))
    xy = np.column_stack((p[idx],q[idx]))
    pred = update["student"]
    corrected = xy.copy()
    corrected[:,2:] += pred[:,:2]
    def select(value, keep):
        return value[keep] if keep.sum()>=12 else xy
    cases = dict(all=np.column_stack((p,q)),raw=xy,correction=corrected,
                 gate=select(xy,pred[:,2]>=.5),student=select(corrected,pred[:,2]>=.5),
                 patch2pix=select(update["patch2pix"],update["probability"]>.5))
    costs = dict(match=match_ms,student=update["student_ms"],patch2pix=update["patch2pix_ms"])
    return [({k:v*np.repeat(scales,2) for k,v in cases.items()},0.)]*5,costs


def dense(model, files, scaled_size, seed):
    tic = perf_counter()
    field = model.match(*map(str,files))
    match_ms = elapsed(tic)
    trials = []
    for trial in range(5):
        tic = perf_counter()
        matches,*_ = model.sample(field,5000)
        w1,h1,w2,h2 = scaled_size.ravel()
        p,q = model.to_pixel_coordinates(matches,h1,w1,h2,w2)
        full = torch.cat((p,q),1).cpu().numpy()
        cost = elapsed(tic)
        assert full.shape==(5000,4)
        idx = np.sort(np.random.default_rng(seed+557+trial).choice(len(full),500,replace=False))
        trials.append((dict(all=full,raw=full[idx]),cost))
    return trials,dict(match=match_ms)


def solve(dst, key, trials, costs, matrices, truth, seed):
    threshold = .5/sum(np.abs(m[:2,:2]).mean() for m in matrices)
    rows = []
    for trial,(cases,sample_ms) in enumerate(trials):
        for name,points in cases.items():
            assert np.isfinite(points).all()
            order = np.random.RandomState(seed+4001+trial).permutation(len(points))
            p,q = np.split(points[order],2,axis=1)
            cv2.setRNGSeed(seed+trial)
            start = perf_counter()
            try:
                pose = estimate_pose_cv2_ransac(p,q,*matrices,threshold,conf=.99999)
            except (cv2.error,AssertionError):
                pose = None
            ms = 1000*(perf_counter()-start)
            valid = pose is not None
            et,er = compute_pose_error(pose[0],pose[1][:,0],*truth) if valid else (90.,90.)
            rows.append(dict(trial=trial,method=name,n=len(points),valid=valid,et=float(et),er=float(er),
                             sample_ms=sample_ms,solve_ms=ms))
    tmp = dst.with_suffix(".json.partial")
    tmp.write_text(json.dumps(dict(key=key,seed=seed,components_ms=costs,rows=rows),allow_nan=False)+"\n")
    tmp.replace(dst)


def run(preset, smoke):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    bench = Mega1500(str(ROOT))
    out = OUTPUT/preset
    out.mkdir(parents=True,exist_ok=True)
    meta = dict(preset=preset,archive=json.loads((ROOT/"manifest.json").read_text()),
                implementation=digest(Path(__file__)),evaluator=digest(Path(Mega1500.benchmark.__code__.co_filename)),
                solver=digest(Path(estimate_pose_cv2_ransac.__code__.co_filename)),long_side=1200,threshold=.5,
                trials=5,seed_base=26701,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),opencv=cv2.__version__)
    if preset=="affineloma":
        model = LoMa(AffineLoMaB()).eval()
        selection = json.loads(Path("outputs/rsvi-student-eval/selection.json").read_text())
        nets,hashes = student_models(selection)
        p2p = load_p2p(Path("checkpoints/modern/patch2pix/model.pth"))
        meta.update(students=hashes,selection=selection,p2p=SHA,updater=digest(Path(sparse_updates.__code__.co_filename)),
                    weights={k:digest(Path("checkpoints/modern/hub/checkpoints")/k) for k in ("affine_loma_B.pth","dad.pth")},
                    model_code=digest(Path(model.match.__code__.co_filename)))
    else:
        model = RoMaV2().eval()
        model.apply_setting(preset)
        meta.update(model_code=digest(Path(model.match.__code__.co_filename)),
                    weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
                    setting={k:getattr(model,k) for k in ("H_lr","W_lr","H_hr","W_hr","threshold","bidirectional")})
    freeze(out/"config.json",meta)
    pending = deque()
    with ThreadPoolExecutor(max_workers=4) as pool:
        idx = 0
        for name,scene in zip(bench.scene_names,bench.scenes,strict=True):
            for pair,info in enumerate(scene["pair_infos"]):
                seed = 26701+idx
                dst = out/f"{idx:04d}.json"
                idx += 1
                if dst.is_file():
                    if smoke:return
                    continue
                ab = info[0]
                paths = [scene["image_paths"][i] for i in ab]
                files = [ROOT/path for path in paths]
                sizes = []
                for file in files:
                    with Image.open(file) as image:sizes.append(image.size)
                sizes = np.array(sizes)
                scale = 1200/sizes.max(axis=1)
                kk = [scene["intrinsics"][i].copy() for i in ab]
                for m,s in zip(kk,scale,strict=True):m[:2]*=s
                t1,t2 = [scene["poses"][i] for i in ab]
                truth = compute_relative_pose(t1[:3,:3],t1[:3,3],t2[:3,:3],t2[:3,3])
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                if preset=="affineloma":
                    trials,costs = sparse(model,nets,p2p,files,scale,seed,dst)
                else:
                    trials,costs = dense(model,files,sizes*scale[:,None],seed)
                pending.append(pool.submit(solve,dst,[name,pair,*paths],trials,costs,kk,truth,seed))
                if len(pending)>=8:pending.popleft().result()
                if idx%50==0 or smoke:print(preset,idx,costs,flush=True)
                if smoke:
                    pending.pop().result()
                    return
        for job in pending:job.result()
    assert idx==len(list(out.glob("????.json")))==1500
    (out/"complete").write_text("1500\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("preset",choices=PRESETS)
    parser.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args=parser.parse_args()
    with torch.inference_mode():run(args.preset,args.smoke)
