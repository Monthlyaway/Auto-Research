"""Transfer the three preselected TUM ensembles to Bonn without refitting."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from bonn_evaluate import rows
from ca_depth import WEIGHTS
from confirmation import write_rows
from fetch_bonn import DYNAMIC
from flow_baselines import predictor
from movi_learn import Blend
from movi_transfer import load_model
from tum_adapt_readout import FAMILIES, SEEDS
from tum_disparity_cache import FROZEN, camera_inputs


def make_predictor(folder):
    manifest = json.loads((folder / "complete.json").read_text())["selected"]
    config = json.loads((folder / "config.json").read_text())
    if config["smoke"] or config["families"] != list(FAMILIES) or config["seeds"] != list(SEEDS):
        raise ValueError(config)
    if config["frozen_sha"] != sha256((FROZEN / "best.pt").read_bytes()).hexdigest():
        raise ValueError("Synthetic checkpoint mismatch")
    models = {}
    for family in FAMILIES:
        models[family] = []
        for seed in SEEDS:
            key = f"{family}-{seed}"
            path = folder / key / "selected.pt"
            if sha256(path.read_bytes()).hexdigest() != manifest[key]:
                raise ValueError(path)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            model = Blend(saved["mode"])
            model.load_state_dict(saved["model"], strict=True)
            models[family].append(model.cuda().eval())
    original = load_model(FROZEN, "cuda")
    sea = predictor("sea_uncertainty")
    proc = AutoImageProcessor.from_pretrained(WEIGHTS, local_files_only=True, use_fast=False)
    depth = AutoModelForDepthEstimation.from_pretrained(WEIGHTS, local_files_only=True).cuda().eval()

    def predict(images):
        start = perf_counter()
        f, dense, plane, anchor, fail = camera_inputs(images, sea, proc, depth)
        x, d, p = [torch.from_numpy(t)[None].cuda() for t in (f, dense, plane)]
        anchor = torch.from_numpy(anchor)[None].cuda()
        torch.cuda.synchronize()
        front_ms = 1000 * (perf_counter() - start)

        def grid(v):
            return v[0].permute(1, 2, 0).cpu().numpy().reshape(-1, 2)

        # Each model set reuses the same measured RGB front end.
        results = [("anchor_replay", grid(anchor), front_ms, fail)]
        start = perf_counter()
        frozen = grid(anchor + original(x, d, p))
        results.append(("synthetic_replay", frozen, front_ms + 1000 * (perf_counter() - start), fail))
        for family, nets in models.items():
            start = perf_counter()
            vectors = [m(x, d, p) for m in nets]
            mean = grid(anchor + torch.stack(vectors).mean(0))
            elapsed = front_ms + (perf_counter() - start) * 1000
            results.append((family + "-ensemble", mean, elapsed, fail))
            for seed, field in zip(SEEDS, vectors):
                results.append((f"{family}-{seed}", grid(anchor + field), np.nan, fail))
        return results

    return predict, manifest


def run(a):
    predict, weights = make_predictor(a.models)
    a.output.mkdir(parents=True, exist_ok=True)
    config = dict(weights=weights, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  smoke=a.smoke, code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                  inputs_sha=sha256(Path(camera_inputs.__code__.co_filename).read_bytes()).hexdigest())
    meta = a.output / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError(meta)
    meta.write_text(json.dumps(config, indent=2) + "\n")
    for seq in a.sequences:
        dest = a.output / (seq + ".csv")
        base = a.baselines / (seq + ".csv")
        if not base.exists():
            raise FileNotFoundError(base)
        folder = a.data / ("rgbd_bonn_" + seq)
        if not (folder / ".ready").exists():
            raise FileNotFoundError(folder)
        if not dest.exists():
            # Check independently executed front ends before publishing this recording.
            candidate = dest.with_suffix(".checking.csv")
            write_rows(candidate, rows(folder, seq, predict, a.smoke))
            ref = pd.read_csv(base)
            current = pd.read_csv(candidate)
            for src, new in [("disparity", "anchor_replay"), ("disparity-89", "synthetic_replay")]:
                cols = ["sequence", "source", "target"]
                first = ref[ref.method == src].set_index(cols).sort_index()
                second = current[current.method == new].set_index(cols).sort_index()
                if a.smoke:
                    first = first.iloc[:2]
                if not len(second) or not first.index.equals(second.index) or not second.index.is_unique:
                    raise ValueError((seq, src, len(first), len(second)))
                for c in ("points", "visible_points", "source_time", "target_time",
                          "source_depth_time", "target_depth_time"):
                    np.testing.assert_array_equal(first[c], second[c])
                np.testing.assert_allclose(first.epe, second.epe, atol=0.003, rtol=1e-5)
            candidate.replace(dest)
        print(seq, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("outputs/tum-adapt-full"))
    p.add_argument("--data", type=Path, default=Path("data/bonn"))
    p.add_argument("--baselines", type=Path, default=Path("outputs/bonn-disparity-full"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sequences", nargs="+", choices=DYNAMIC, required=True)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    with torch.inference_mode():
        run(p.parse_args())
