"""Transfer the frozen two-image rolling-shutter pose estimators to Bonn RGB-D."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
import json
import multiprocessing
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from bonn_geometry import K, records, relative, rgb
from bonn_row_time import sensor_rows
from fetch_bonn import DYNAMIC
from rsvi_loma import AffineLoMaB, LoMa
from loma.loma import filter_matches, to_pixel_coords
from rsvi_solve import release
from rsvi_two_frame import bearings, refine


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def choose_pairs(folder, gap):
    ts, images, _, poses, valid, _ = records(folder)
    pool = []
    for i in np.flatnonzero(valid[:-gap] & valid[gap:]):
        j = i + gap
        pose = relative(poses, i, j)
        if np.linalg.norm(pose[:3, 3]) > 1e-8:
            pool.append((int(i), int(j), pose))
    assert pool
    bins = np.array_split(np.arange(len(pool)), min(100, len(pool)))
    selected = []
    for group in bins:
        i, j, pose = pool[group[(len(group)-1)//2]]
        r = pose[:3, :3]
        u, _, vt = np.linalg.svd(r)
        rotation = u @ vt
        assert np.linalg.det(rotation) > 0
        selected.append(dict(source=i, target=j, timestamps=[ts[i], ts[j]], images=[images[i], images[j]],
            truth_R=rotation.tolist(), truth_t=pose[:3, 3].tolist(), baseline_m=np.linalg.norm(pose[:3, 3]),
            ortho_fro=np.linalg.norm(r.T @ r - np.eye(3)), projection_fro=np.linalg.norm(r-rotation)))
    return len(pool), selected


def ranked_loma(model, files):
    # The release's match() returns source index order. Keep its exact filtering
    # and pixel affine conversion, then use the mutual match certainty for PROSAC.
    a, da, ha, wa = model.detect_and_describe(files[0], 2048)
    b, db, hb, wb = model.detect_and_describe(files[1], 2048)
    pred = model(a, b, da, db)
    mapping, _, confidence, _ = filter_matches(pred["scores"], model.cfg.filter_threshold)
    good = torch.where(mapping[0] >= 0)[0]
    ordered = torch.argsort(confidence[0, good], descending=True, stable=True)
    i = good[ordered[:500]]
    j = mapping[0, i]
    p = to_pixel_coords(a[0, i], ha, wa).cpu().numpy()
    q = to_pixel_coords(b[0, j], hb, wb).cpu().numpy()
    jac = pred["affine_B"][0, j] @ torch.linalg.inv(pred["affine_A"][0, i])
    sizes = torch.tensor([wb, hb], device=jac.device)[:, None] / torch.tensor([wa, ha], device=jac.device)[None, :]
    return p, q, (jac * sizes).cpu().numpy(), confidence[0, i].cpu().numpy(), len(good)


def extract(model, folder, dest, info, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    tic = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, source in enumerate(info["images"]):
            path = str(Path(tmp) / f"{i}.png")
            if not cv2.imwrite(path, rgb(folder/source)):
                raise OSError(source)
            files.append(path)
        p, q, jac, confidence, available = ranked_loma(model, files)
    acs = np.zeros((len(p), 12))
    focal = K.diagonal()[:2]
    for endpoint, xy in enumerate((p, q)):
        acs[:, 2*endpoint:2*endpoint+2] = (xy-K[:2, 2])/focal
        acs[:, 4+endpoint] = xy[:, 1]/480-.5
    acs[:, [6, 9, 7, 10]] = (jac*focal[None,None,:]/focal[None,:,None]).reshape(-1, 4)
    tau = np.column_stack([sensor_rows(xy) for xy in (p, q)]) if len(p) else np.empty((0, 2))
    tau = (tau.astype(np.float64)-239.5)/480
    assert np.isfinite(acs).all() and np.isfinite(tau).all() and np.all(np.diff(confidence) <= 0)
    torch.cuda.synchronize()
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, acs=acs, tau=tau, confidence=confidence, available=available,
                            ms=(perf_counter()-tic)*1000, source=info["source"], target=info["target"], seed=seed)
    tmp.replace(dest)


def solve_pair(job):
    cache, dest, info, index = job
    with np.load(cache) as f:
        assert [int(f["source"]), int(f["target"])] == [info["source"], info["target"]]
        ac, tau = f["acs"], f["tau"]
        match_ms, available = float(f["ms"]), int(f["available"])
    x, y = bearings(ac[:, :2]), bearings(ac[:, 2:4])
    methods = {}
    size = [640., 480.]*2
    def config(score, threshold):
        return release.build_config(SimpleNamespace(sampler="PROSAC", scoring=score, lo="NestedRANSAC",
                    fo="LSQ", min_iterations=50, max_iterations=1000), threshold)
    for name, score, weight, nonmin in [("7ac_example","MSAC",0.,"pc"), ("7ac_affine_lm","MAGSAC",1.,"ba")]:
        model, ins, ms = release.run_rs_ac_7direct(ac, K[1,1]/480, size,
                            config(score, 2/(K[0,0]+K[1,1])), weight, nonmin)
        methods[name] = (model[:4] if model is not None and len(ins)>=7 else None, ms, 0., {})
    _, r, t, ms, ins = release.run_gs_5pt(ac, K, K, size, config("MSAC",1.))
    methods["gs_example"] = (np.vstack((r,t)) if r is not None and len(ins)>=5 else None, ms, 0., {})
    def usable(model):
        return model is not None and np.isfinite(model).all() and np.linalg.norm(model[3])>1e-12
    shuffled = tau[np.random.default_rng(811+index).permutation(len(tau))]
    for name, row, base in [("pose_only",np.zeros_like(tau),"7ac_example"), ("physical",tau,"7ac_example"),
                            ("permuted",shuffled,"7ac_example"), ("physical_gs",tau,"gs_example")]:
        start, initial_ms, _, _ = methods[base]
        tic = perf_counter()
        result, details = refine(start,x,y,row,K) if usable(start) else (None,{})
        methods[name] = (result, (perf_counter()-tic)*1000, initial_ms, details)
    gt = np.array(info["truth_R"]), np.array(info["truth_t"])
    result = []
    for name, (model, ms, initial, details) in methods.items():
        ok = usable(model)
        rot, axis = release.evaluate_R_t(*gt, model[:3], model[3]) if ok else (180.,180.)
        result.append(dict(method=name, valid=bool(ok), rotation=rot, translation_axis=axis,
                           ms=ms, initial_ms=initial, match_ms=match_ms, n_acs=len(ac), n_before_cap=available,
                           source=info["source"], target=info["target"], model=model.tolist() if ok else None, **details))
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(result,allow_nan=False)+"\n")
    tmp.replace(dest)


def run(a):
    root = Path("data/bonn")/("rgbd_bonn_"+a.sequence)
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    model = LoMa(AffineLoMaB()).eval() if a.stage=="match" else None
    for gap in (10,20):
        folder = a.output/a.sequence/f"stride{gap}"
        folder.mkdir(parents=True,exist_ok=True)
        manifest = folder/"selection.json"
        n, pairs = choose_pairs(root,gap)
        meta = dict(sequence=a.sequence, gap=gap, archive=(root/".ready").read_text().strip(),
                    pose_sha=digest(root/"groundtruth.txt"), eligible=n, pairs=pairs)
        # CPU BLAS implementations may differ at the last ULP across hosts.
        if manifest.exists():
            existing = json.loads(manifest.read_text())
            assert existing["pose_sha"] == meta["pose_sha"] and existing["archive"] == meta["archive"]
            assert existing["eligible"] == n and [r["images"] for r in existing["pairs"]]==[r["images"] for r in pairs]
            for old,new in zip(existing["pairs"],pairs,strict=True):
                for key in ("truth_R","truth_t"): np.testing.assert_allclose(old[key],new[key],atol=1e-11,rtol=0)
            pairs = existing["pairs"]
        else:
            manifest.write_text(json.dumps(meta,indent=2)+"\n")
        config = dict(source=digest(__file__), split_sha=digest(manifest), stage=a.stage, opencv=cv2.__version__,
                      host=__import__("socket").gethostname(), torch=str(torch.__version__))
        if a.stage=="match":
            config.update(gpu=torch.cuda.get_device_name(), loma_sha=digest(Path(torch.hub.get_dir())/"checkpoints/affine_loma_B.pth"),
                          loma_revision="ecc947d44ddc9d50387e887bbedc743d65ffac00", detections=2048, budget=500)
        else:
            config.update(binding=digest(release.pysuperansac.__file__), refine=digest(refine.__code__.co_filename),
                          workers=a.workers, scipy=__import__("scipy").__version__)
        path=folder/(a.stage+"-config.json")
        if path.exists() and json.loads(path.read_text())!=config: raise ValueError(path)
        path.write_text(json.dumps(config,indent=2)+"\n")
        jobs = []
        for i, info in enumerate(pairs[:1] if a.smoke else pairs):
            cache = folder/f"{i:03d}.npz"
            dest = folder/f"{i:03d}.json"
            if a.stage=="match" and not cache.exists():
                extract(model,root,cache,info,912+int.from_bytes(sha256(a.sequence.encode()).digest()[:3],"big")+100*gap+i)
                if i%25==0: print(a.stage,a.sequence,gap,i,flush=True)
            if a.stage=="solve" and not dest.exists():
                jobs.append((cache,dest,info,i))
        if a.stage=="solve":
            with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context("fork")) as pool:
                for n,_ in enumerate(pool.map(solve_pair,jobs),1):
                    if n%25==0 or a.smoke: print(a.stage,a.sequence,gap,n,flush=True)
        if a.smoke:return
        (folder/(a.stage+".complete")).write_text(str(len(pairs))+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["match","solve"])
    parser.add_argument("--sequence",choices=["static_close_far","static",*DYNAMIC],required=True)
    parser.add_argument("--output",default=Path("outputs/bonn-rs"),type=Path)
    parser.add_argument("--workers",default=4,type=int)
    parser.add_argument("--smoke",action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode(): run(parser.parse_args())
