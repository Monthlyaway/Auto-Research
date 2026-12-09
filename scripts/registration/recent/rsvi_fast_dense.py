"""Run released lower-resolution RoMa v2 presets with two solver starts."""
import argparse
import json
from pathlib import Path
import socket
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_affines import local_jac
from rsvi_gap_cheirality import decompose
from rsvi_initialization import physical_rows
from rsvi_roma import TumRS, setup_view
from rsvi_romav2 import RoMaV2
from rsvi_solve import CENTER_NS, _load_mocap, release, truth_at
from rsvi_two_frame import bearings, refine

MODES = [(setting, init) for setting in ("turbo", "fast") for init in ("7ac", "5pt")]


def predict(net, setting, init, ds, index, seed):
    net.apply_setting(setting)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    k = ds.K_undist
    focal = k.diagonal()[:2]
    torch.cuda.synchronize()
    start = perf_counter()
    images = [ds._load_and_undistort(ds.data[index]["img_path"+str(j)]) for j in (1, 2)]
    decode = perf_counter()
    pred = net.match(*[cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) for im in images])
    samples, _, _, _ = net.sample(pred, 500)
    uv = [a.cpu().numpy() for a in net.to_pixel_coordinates(samples, ds.height, ds.width, ds.height, ds.width)]
    rays = [(v-k[:2, 2])/focal for v in uv]
    if init == "7ac":
        jac = local_jac(pred["warp_AB"][0].cpu().numpy(), samples[:, :2].cpu().numpy(), ds.width, ds.height)
        ac = np.zeros((len(samples), 12))
        ac[:, :4] = np.column_stack(rays)
        ac[:, 4:6] = np.column_stack([v[:, 1]/ds.height-.5 for v in uv])
        ac[:, [6, 9, 7, 10]] = (jac*focal[None, None, :]/focal[None, :, None]).reshape(-1, 4)
    torch.cuda.synchronize()
    matched = perf_counter()
    tol = 2/sum(focal)
    if init == "7ac":
        opt = SimpleNamespace(sampler="PROSAC", scoring="MSAC", lo="NestedRANSAC", fo="LSQ",
                              min_iterations=50, max_iterations=1000)
        m, inliers, _ = release.run_rs_ac_7direct(ac, k[1, 1]/ds.height, [ds.width, ds.height]*2,
                                                  release.build_config(opt, tol), 0., "pc")
        m = m[:4] if m is not None and len(inliers) >= 7 else None
    else:
        e, mask = cv2.findEssentialMat(*rays, np.eye(3), method=cv2.RANSAC, prob=.99999, threshold=tol)
        m, _, _ = decompose(e, *rays, mask, 1e9)
    if m is not None and (not np.isfinite(m).all() or np.linalg.norm(m[3]) < 1e-12):
        m = None
    initial = perf_counter()
    refined = None
    if m is not None:
        x, y = [bearings(v) for v in rays]
        tau = physical_rows(x, y, ds.K_dist, ds.dist)
        refined, _ = refine(m, x, y, tau, k)
    torch.cuda.synchronize()
    end = perf_counter()
    return dict(method=f"{setting}_{init}", model=None if refined is None else refined.tolist(),
                initial_model=None if m is None else m.tolist(), count=len(samples),
                decode_ms=1000*(decode-start), match_ms=1000*(matched-decode), initial_ms=1000*(initial-matched),
                fit_ms=1000*(end-initial), wall_ms=1000*(end-start))


def run(a):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    net = RoMaV2(RoMaV2.Cfg(setting="turbo")).eval()
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    freeze(out/"config.json", dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(),
            source=digest(Path(__file__)), weights=digest(Path("checkpoints/modern/hub/checkpoints/romav2.0.1.pt")),
            matcher=digest(Path(RoMaV2.match.__code__.co_filename)), fit=digest(Path(refine.__code__.co_filename)),
            model_settings=MODES, torch=str(torch.__version__), opencv=cv2.__version__, budget=500,
            release_solver=digest(Path(release.pysuperansac.__file__)), timing="indices 0,10,...,90 on Edge-04"))
    root = Path("data/tum-rsvi")
    view = out/"views/cam1"
    for seq in a.sequences:
        setup_view(root, view, "cam1", seq)
        mocap = _load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
        for gap in (10, 20):
            ds = TumRS(str(view), sequences=[seq], strides=[gap], max_pairs=100)
            assert len(ds) == 100
            cell = out/f"seq{seq}/cam1/stride{gap}"
            cell.mkdir(exist_ok=True, parents=True)
            if gap == 10:
                for mode in MODES:
                    predict(net, *mode, ds, 1, 912+seq*10000+gap*100+1)
            for i, data in enumerate(ds.data):
                path = cell/f"{i:03d}.json"
                if path.exists():
                    continue
                ids = [data["id1"], data["id2"]]
                rows = []
                for j in np.random.default_rng(3517+seq*1000+gap*10+i).permutation(len(MODES)):
                    rows.append(predict(net, *MODES[j], ds, i, 912+seq*10000+gap*100+i))
                stamps = [int(s.split("_")[1]) for s in ids]
                gt = truth_at(stamps, mocap, ds.T_cam_imu, CENTER_NS)
                assert gt is not None
                for row in rows:
                    for key, prefix in (("model", ""), ("initial_model", "initial_")):
                        m = row[key]
                        rot, axis = (180., 180.) if m is None else release.evaluate_R_t(*gt[:2], np.array(m[:3]), np.array(m[3]))
                        row.update({prefix+"rotation":rot, prefix+"translation_axis":axis})
                tmp = path.with_suffix(".partial")
                tmp.write_text(json.dumps(dict(sequence=seq, gap=gap, i=i, ids=ids, rows=rows), allow_nan=False)+"\n")
                tmp.replace(path)
                if a.smoke:
                    print(rows[0]["method"], len(rows), flush=True)
                    return
            assert len(list(cell.glob("???.json"))) == 100
            print(seq, gap, flush=True)
            (cell/"complete").write_text("100\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequences", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/rsvi-fast-dense"))
    p.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        run(p.parse_args())
