"""Run the released estimators on a predeclared, time-distributed sample."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import rsvi_roma
from tum_rs import TumRS as ReleaseDataset


def ids(dataset):
    return [(row["id1"], row["id2"]) for row in dataset.data]


def timestamps(pairs):
    return [[int(label.split("_")[1]) for label in pair] for pair in pairs]


def prepare(a, stride):
    stage = a.root / "selection"
    path = stage / f"seq{a.sequence}-stride{stride}.json"
    streams, pools, exclusions = [], [], []
    for camera in ("cam0", "cam1"):
        view = stage / "views" / camera
        archive = rsvi_roma.setup_view(a.data, view, camera, a.sequence)
        frames = np.loadtxt(a.data / f"dataset-seq{a.sequence}/mav0/{camera}/data.csv",
                            delimiter=",", usecols=0, dtype=np.int64)
        streams.append(frames)
        opts = dict(sequences=[a.sequence], strides=[stride])
        pools.append(set(ids(ReleaseDataset(str(view), **opts, max_pairs=len(frames)))))
        exclusions.append(set(ids(ReleaseDataset(str(view), **opts, max_pairs=100))))
    np.testing.assert_array_equal(streams[0], streams[1])
    excluded = exclusions[0] | exclusions[1]
    pool = sorted(pools[0].intersection(pools[1]) - excluded, key=lambda x: int(x[0].split("_")[1]))
    if len(pool) < 100:
        raise ValueError((a.sequence, stride, len(pool)))
    bins = np.array_split(np.arange(len(pool)), 100)
    selected = [pool[group[(len(group)-1)//2]] for group in bins]
    assert len(set(selected)) == 100 and not excluded.intersection(selected)
    frames = streams[0]
    t = np.asarray(timestamps(selected), dtype=np.int64)
    assert np.all((np.searchsorted(frames, t[:, 1]) - np.searchsorted(frames, t[:, 0])) == stride)
    duration = (frames[-1]-frames[0])*1e-9
    cfg = dict(sequence=a.sequence, stride=stride, archive=archive["sha256"], frames=len(frames),
               n_joint_eligible=len(pools[0].intersection(pools[1])), remaining=len(pool),
               release_pairs=timestamps(sorted(excluded)), pairs=selected, duration_s=duration,
               before_s=(t[0, 0]-frames[0])*1e-9, after_s=(frames[-1]-t[-1, 1])*1e-9,
               span_fraction=(t[-1, 1]-t[0, 0])*1e-9/duration)
    payload = json.dumps(cfg, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Selection changed at {path}")
    else:
        pending = path.with_suffix(".tmp")
        pending.write_text(payload)
        pending.replace(path)
    print(path, cfg["remaining"], round(cfg["span_fraction"], 3), flush=True)


def run(a):
    if a.stage == "prepare":
        for stride in (10, 20):
            prepare(a, stride)
        return
    if a.stage == "match":
        module = rsvi_roma
    elif a.stage == "solver":
        import rsvi_solve as module
    elif a.stage == "visual":
        import rsvi_visual as module
    else:
        import rsvi_gyro as module

    # Keep the original extractor and solver entry points, replacing only their
    # dataset constructor. All image loading and intrinsics come from TumRS.
    def dataset(view, sequences, strides, max_pairs):
        seq, stride = sequences[0], strides[0]
        assert sequences == [a.sequence] and len(strides) == 1 and max_pairs == 100
        path = a.root / "selection" / f"seq{seq}-stride{stride}.json"
        selection = json.loads(path.read_text())
        full = ReleaseDataset(view, sequences=sequences, strides=strides, max_pairs=selection["frames"])
        lookup = dict(zip(ids(full), full.data, strict=True))
        full.data = [lookup[tuple(pair)] for pair in selection["pairs"]]
        assert len(full) == len(set(ids(full))) == 100
        return full

    module.TumRS = dataset
    a.cache = a.root / "rsvi-roma"
    a.solvers = a.root / "rsvi-solver"
    a.output = a.root / ("rsvi-roma" if a.stage == "match" else "rsvi-" + a.stage)
    a.sequences = [a.sequence]
    if a.stage == "solver":
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        jobs = module.jobs(a)
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for index, method in enumerate(pool.map(module.solve, jobs), 1):
                if index % 40 == 0 or a.smoke:
                    print(a.sequence, a.camera, a.stride, index, method, flush=True)
    else:
        module.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "match", "solver", "gyro", "visual"])
    p.add_argument("--sequence", type=int, required=True)
    p.add_argument("--data", type=Path, default=Path("data/tum-rsvi"))
    p.add_argument("--root", type=Path, default=Path("outputs/rsvi-duration"))
    p.add_argument("--cameras", nargs="+", choices=["cam0", "cam1"], default=["cam0", "cam1"])
    p.add_argument("--camera", choices=["cam0", "cam1"], default="cam1")
    p.add_argument("--stride", type=int, choices=[10, 20], default=10)
    p.add_argument("--scoring", choices=["MSAC", "MAGSAC"], default="MSAC")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode():
        run(p.parse_args())
