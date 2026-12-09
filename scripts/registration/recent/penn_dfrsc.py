"""Restore native-color exposures and rematch the original Penn pair manifest."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from openloris_office import digest, freeze
from penn_camera import Camera, GAPS, SEQUENCES, SENSORS, SIZE, WH
from rsvi_dfrsc import DFRSC, ROOT, distortion_map
from rsvi_romav2 import MatchedJacobians, RoMaV2, get_normalized_grid

BASE = Path("outputs/penn-matches")
OUT = Path("outputs/penn-dfrsc")
HUB = Path("checkpoints/modern/hub")
CKPT = Path("checkpoints/dfrsc/bsrsc-3f.pth")


def matches(net, images, seed, idx):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    tic = perf_counter()
    field = net.match(*images)
    pts, _, pa, pb = net.sample(field, 5000)
    p, q = [v.cpu().numpy() - .5 for v in net.to_pixel_coordinates(pts, SIZE, SIZE, SIZE, SIZE)]
    precision = torch.stack((pa[idx], pb[idx]), dim=1).float().cpu().numpy()
    torch.cuda.synchronize()
    matched = perf_counter()
    ab, ba = field["warp_AB"][0], field["warp_BA"][0]
    grid = get_normalized_grid(1, *ab.shape[:2])[0]
    sampler = MatchedJacobians(net)
    sampler.warp = torch.cat((torch.cat((grid, ab), -1), torch.cat((ba, grid), -1)), dim=1)
    sampler.pts = pts[idx].cpu().numpy()
    _, jac, _, _ = sampler.corrected(SIZE, SIZE)
    torch.cuda.synchronize()
    assert np.isfinite(jac).all() and np.linalg.eigvalsh(precision.astype(float)).min() > 0
    return dict(p=p, q=q, precision=precision, jac=jac, match_ms=1000*(matched-tic),
                affine_ms=1000*(perf_counter()-matched))


def render(a, cam, src, cell, cfg, ids):
    selection = cfg["selection"]
    frame_dir = cell/"frames"
    frame_dir.mkdir(exist_ok=True)
    video = a.media/f"seq_{a.sequence}.mp4"
    assert digest(video) == selection["video"]
    dates = np.loadtxt(a.media/"timestamps.txt")
    assert digest(a.media/"timestamps.txt") == selection["timestamps"]
    assert len(dates) == selection["nominal_count"]
    audit = a.sequence == "as"
    witness = {selection["anchors"][0]+d for d in (0, GAPS[0])} if audit else set()
    pending = {i for i in ids if not (frame_dir/f"{i:06d}.json").exists()}
    if not pending:
        return
    opts = yaml.safe_load((ROOT/"source/configs/test_DFRSC_3F_BSRSC.yml").read_text().split("\npath:\n")[0])["network_g"]
    assert opts.pop("type") == "DFRSC"
    net = DFRSC(**opts)
    net.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True)["params_ema"], strict=True)
    net = net.eval().cuda()
    w, h = map(int, WH)
    time_map = F.pad(distortion_map(h, w, (h-1)/2).cuda(), (0,0,4,4), mode="replicate").unsqueeze(1)
    needed, ready = set(), {}
    for i in pending:
        triplet = [max(0,i-1), i, min(len(dates)-1,i+1)]
        needed.update(triplet)
        ready.setdefault(triplet[-1], []).append(triplet)
    ring = {}
    with av.open(str(video), options={"ignore_editlist":"1"}) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 3
        for j, frame in enumerate(container.decode(stream)):
            if j in needed:
                ring[j] = frame.to_ndarray(format="bgr24")
                assert ring[j].shape == (h,w,3)
            for triplet in ready.get(j, ()):
                i = triplet[1]
                assert dates[i] == selection["times"][str(i)]
                reference = cv2.remap(ring[i], cam.map, None, cv2.INTER_LINEAR)
                if i in witness:
                    archived = cv2.imread(str(a.media/f"{i:06d}.png"))
                    np.testing.assert_array_equal(reference, archived)
                torch.cuda.synchronize()
                tic = perf_counter()
                batch = np.stack([cv2.cvtColor(ring[k], cv2.COLOR_BGR2RGB) for k in triplet])
                tensor = torch.from_numpy(batch).permute(0,3,1,2).cuda().float().div_(255)
                pred, _ = net(F.pad(tensor, (0,0,4,4), mode="replicate")[None], time_map=time_map)
                assert pred.shape == (1,3,h+8,w) and pred.isfinite().all()
                restored = pred[0,:,4:4+h].clamp(0,1).permute(1,2,0).mul(255).round().byte().cpu().numpy()
                del pred, _, tensor
                image = cv2.remap(cv2.cvtColor(restored, cv2.COLOR_RGB2BGR), cam.map, None, cv2.INTER_LINEAR)
                ms = 1000*(perf_counter()-tic)
                file = frame_dir/f"{i:06d}.png"
                tmp = file.with_suffix(".tmp.png")
                assert cv2.imwrite(str(tmp), image)
                tmp.replace(file)
                freeze(file.with_suffix(".json"), dict(i=i, triplet=triplet, stamp=dates[i], restore_remap_ms=ms,
                    rgb_mae=float(cv2.absdiff(reference,image).mean()), sha256=digest(file), exact_raw_witness=i in witness))
                pending.remove(i)
            ring.pop(j-2,None)
            if not pending:
                break
    assert not pending


def run(a):
    tag = Path(a.sensor)/a.sequence
    src, cell = BASE/tag, OUT/tag
    cell.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((src/"config.json").read_text())
    sel = cfg["selection"]
    cam = Camera(a.sensor)
    assert (sel["sensor"], sel["sequence"], sel["focal"]) == (a.sensor, a.sequence, cam.focal)
    assert cfg["gpu"] == torch.cuda.get_device_name() and digest(HUB/"checkpoints/romav2.0.1.pt") == cfg["weights"]
    freeze(cell/"config.json",dict(parent=cfg, code=digest(Path(__file__)), checkpoint=digest(CKPT),
        architecture=digest(ROOT/"dfrsc_inference.py"), time_encoding=digest(ROOT/"source/dataset/augment.py"),
        av=av.__version__, torch=str(torch.__version__), opencv=cv2.__version__, gpu=cfg["gpu"],
        pad_top_bottom=[4,4], native_wh=WH.tolist(), protocol="13e70c0"))
    pairs = [(i,gap) for i in sel["anchors"] for gap in GAPS]
    if a.smoke:
        pairs = pairs[:1]
    ids = {t for i,gap in pairs for t in (i,i+gap)}
    render(a,cam,src,cell,cfg,ids)
    torch.cuda.empty_cache()
    torch.hub.set_dir(str(HUB.resolve()))
    matcher = RoMaV2(RoMaV2.Cfg(setting="precise")).eval()
    for i,gap in pairs:
        name = f"{i:06d}_{gap:02d}.npz"
        dst = cell/name
        if dst.exists():
            continue
        with np.load(src/name) as old:
            seed, idx = int(old["seed"]), old["idx"]
            frames = old["frames"]
            assert list(frames) == [i,i+gap]
            stamps = old["stamps"]
            assert stamps.tolist() == [sel["times"][str(t)] for t in frames]
            if a.sequence == "as" and (i,gap) == pairs[0]:
                witness = [cv2.cvtColor(cv2.imread(str(a.media/f"{t:06d}.png")),cv2.COLOR_BGR2RGB) for t in frames]
                obs = matches(matcher,witness,seed,idx)
                for key in ("p","q"):
                    np.testing.assert_array_equal(obs[key], old[key])
                with np.load(Path("outputs/penn-precision")/tag/name) as earlier:
                    for key in ("jac","precision"):
                        np.testing.assert_array_equal(obs[key], earlier[key])
                freeze(cell/"raw_replay.json",dict(frames=frames.tolist(),sampled=5000,precision=500,affines=500))
        images, costs = [], []
        for t in frames:
            path = cell/f"frames/{t:06d}.png"
            info = json.loads(path.with_suffix(".json").read_text())
            assert info["sha256"] == digest(path) and info["i"] == t
            images.append(cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB))
            costs.append(info["restore_remap_ms"])
        obs = matches(matcher,images,seed,idx)
        tmp = dst.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **obs, seed=seed, idx=idx, frames=frames, stamps=stamps,
                                parent_sha=digest(src/name), restore_remap_ms=costs)
        tmp.replace(dst)
    if not a.smoke:
        assert len(list(cell.glob("??????_??.npz"))) == len(pairs) == 288
        (cell/"complete").write_text("288\n")
    print(tag,"smoke" if a.smoke else "complete",len(pairs),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sensor",choices=SENSORS)
    parser.add_argument("sequence",choices=SEQUENCES)
    parser.add_argument("--media",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        run(parser.parse_args())
