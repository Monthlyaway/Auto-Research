"""Apply frozen TUM refiners to native HPatches matches without loading pose labels."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch

from common import read_image, scenes, warp
from openloris_office import digest, freeze
from rsvi_patch2pix import load as load_p2p, REV, SHA
from rsvi_patch_data import encode_patches
from rsvi_patch_lk import patch_update
from rsvi_patch_student import PatchStudent

AFFINE = Path("outputs/rsvi-hp-student-cache/outputs/matches/affine_loma_b_native/cuda")
WEIGHTS = Path("checkpoints/modern/patch2pix/model.pth")


def student_models(selection):
    manifest = pd.read_csv("results/rsvi_student_training/checkpoints.csv")
    models, hashes = {}, {}
    assert selection["training"] == [1, 2, 3] and selection["validation"] == [4, 5]
    assert set(selection["epochs"]) == {"47", "89", "131"}
    for seed, epoch in selection["epochs"].items():
        row, = manifest[(manifest.seed == int(seed)) & (manifest.epoch == epoch)].itertuples()
        path = Path(row.checkpoint)
        assert digest(path) == row.sha256
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert (state["epoch"], state["params"]["seed"]) == (epoch, int(seed))
        net = PatchStudent().to(device="cuda", memory_format=torch.channels_last).eval()
        net.load_state_dict(state["model"])
        name = f"seed{seed}-epoch{epoch:02d}"
        models[name], hashes[name] = net, row.sha256
    return models, hashes


def lk(images, source, target):
    # OpenCV requires equal pyramid sizes. Extend the right and bottom only,
    # preserve both pixel charts, and check the unextended target boundary.
    h, w = np.max([im.shape for im in images], axis=0)
    padded = [cv2.copyMakeBorder(im, 0, h-im.shape[0], 0, w-im.shape[1], cv2.BORDER_REFLECT_101)
              if im.shape != (h, w) else im for im in images]
    shift, keep = patch_update(padded, source, target)
    for im, pts in zip(images, (source, target+shift), strict=True):
        keep &= ((pts >= 0) & (pts <= np.array(im.shape[::-1])-1)).all(axis=1)
    return np.where(keep[:, None], shift, 0.), keep


def nested(cache, scene, frame, scales):
    n = len(cache["pts0"])
    seed = int.from_bytes(sha256(f"modern-hp/{scene.name}/{frame}".encode()).digest()[:4], "big")
    idx = np.sort(np.random.default_rng(seed).choice(n, min(n, 500), replace=False))
    p, q = [warp(cache[k][idx], np.linalg.inv(s)) for k, s in zip(("pts0","pts1"), scales, strict=True)]
    a, b = (s[:2, :2] for s in scales)
    jac = np.linalg.inv(b) @ cache["affine"][idx] @ a
    np.testing.assert_allclose(warp(p, scales[0]), cache["pts0"][idx], atol=1e-8)
    np.testing.assert_allclose(warp(q, scales[1]), cache["pts1"][idx], atol=1e-8)
    return idx, p, q, jac.astype(np.float32)


def pair(a, scene, frame, models, net, load_im_tensor):
    paths = [scene/f"{i}.ppm" for i in (1, frame)]
    images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
    scales = [read_image(scene, i)[1] for i in (1, frame)]
    cache_path = AFFINE/scene.name/f"{frame}.npz"
    with np.load(cache_path) as cache:
        idx, p, q, jac = nested(cache, scene, frame, scales)
    result = dict(idx=idx, cache_sha=digest(cache_path), source=p, target=q, scale=scales)
    if a.stage == "controls":
        start = perf_counter()
        shift, keep = lk(images, p, q)
        result.update(lk_delta=shift, lk_keep=keep, lk_ms=(perf_counter()-start)*1000)
        torch.cuda.synchronize()
        start = perf_counter()
        tensors = [load_im_tensor(str(path), net.device, with_gray=False) for path in paths]
        assert all(scale == (1., 1.) for _, scale in tensors)
        proposals = np.column_stack((p, q)).astype(np.float32)
        fine, prob, coarse = net.refine_matches(tensors[0][0], tensors[1][0], proposals, 0.)
        torch.cuda.synchronize()
        ms = (perf_counter()-start)*1000
        np.testing.assert_array_equal(proposals, coarse)
        assert fine.shape == coarse.shape and np.isfinite(fine).all()
        result.update(p2p=fine, p2p_prob=prob.reshape(-1), p2p_ms=ms)
    else:
        start = perf_counter()
        patches = encode_patches(images, (p, q), jac)
        patches = torch.from_numpy(patches).cuda()
        ac = torch.from_numpy(jac).cuda()
        torch.cuda.synchronize()
        result["encode_ms"] = (perf_counter()-start)*1000
        for name, model in models.items():
            start = perf_counter()
            pred = np.empty((0, 3), dtype=np.float32)
            if len(patches):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    delta, logits = model(patches, ac)
                pred = torch.cat((delta, torch.sigmoid(logits)[:, None]), dim=1).cpu().numpy()
            torch.cuda.synchronize()
            result[name+"_ms"] = (perf_counter()-start)*1000
            assert pred.shape == (len(idx), 3) and np.isfinite(pred).all()
            result[name] = pred
    return result


def run(a):
    out = a.output/a.stage/a.split
    out.mkdir(parents=True, exist_ok=True)
    selection, models, hashes, net, loader = None, {}, {}, None, None
    if a.stage == "controls":
        net = load_p2p(WEIGHTS)
        # Import only the release image loader, independent of MegaDepth training dependencies.
        source = Path(net.refine_matches.__code__.co_filename).parents[1]/"utils/datasets/preprocess.py"
        loader = runpy.run_path(str(source))["load_im_tensor"]
        # Verify the lightweight LK routine exactly matches the archived TUM implementation.
        funcs = []
        for name in ("rsvi_initialization.py","rsvi_patch_lk.py"):
            tree = ast.parse(Path(__file__).with_name(name).read_text())
            funcs.append(ast.dump(next(n for n in tree.body if getattr(n, "name", None) == "patch_update")))
        assert funcs[0] == funcs[1]
        hashes = {"Patch2Pix": SHA, "loader": digest(source), "release": REV}
    else:
        selection = json.loads(a.selection.read_text())
        models, hashes = student_models(selection)
    freeze(out/"config.json", dict(stage=a.stage, split=a.split, gpu=torch.cuda.get_device_name(),
           torch=str(torch.__version__), cv=cv2.__version__, source=digest(Path(__file__)), hashes=hashes,
           affine=json.loads((AFFINE/"run.json").read_text()), selection=selection,
           patch_source=digest(Path(encode_patches.__code__.co_filename)), lk_source=digest(Path(patch_update.__code__.co_filename))))
    count = 0
    for scene in scenes(a.split):
        for frame in range(2, 7):
            dst = out/scene.name/f"{frame}.npz"
            if not dst.exists():
                data = pair(a, scene, frame, models, net, loader)
                dst.parent.mkdir(exist_ok=True)
                tmp = dst.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **data)
                tmp.replace(dst)
            count += 1
            if a.smoke:
                print("smoke", scene.name, frame, flush=True)
                return
        print(a.stage, scene.name, count, flush=True)
    assert count == (120 if a.split == "dev" else 420)
    (out/"complete").write_text(str(count)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["controls", "student"])
    p.add_argument("--selection", type=Path, default=Path("outputs/rsvi-student-eval/selection.json"))
    p.add_argument("--output", type=Path, default=Path("outputs/rsvi-hp-transfer"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--split", required=True, choices=["dev", "test"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
