"""Measure the frozen sparse patch corrections with inexpensive five-point starts."""
import argparse
import json
from pathlib import Path
import socket
import tempfile
from time import perf_counter

import cv2
import h5py
import numpy as np
import torch

from openloris_office import digest, freeze
from rsvi_gap_cheirality import decompose
from rsvi_hp_student import student_models
from rsvi_initialization import physical_rows
from rsvi_latency import match, revise
from rsvi_loma import AffineLoMaB, LoMa
from rsvi_roma import TumRS, setup_view
from rsvi_solve import CENTER_NS, _load_mocap, release, truth_at
from rsvi_two_frame import bearings, refine

# Last field chooses the correspondence set passed to the five-point estimator.
MODES = (("raw", "raw", False), ("single47", "single47", False),
         ("ensemble", "ensemble_both", False), ("single47_revised_start", "single47", True))


def predict(mode, ds, index, models, seed, tmp):
    name, correction, revised_start = mode
    k = ds.K_undist
    focal = k.diagonal()[:2]
    cv2.setRNGSeed(seed)
    torch.cuda.synchronize()
    tic = perf_counter()
    images = [ds._load_and_undistort(ds.data[index]["img_path"+str(j)]) for j in (1, 2)]
    decoded = perf_counter()
    ac, p, q, jac = match("sparse", images, models, seed, tmp, k)
    torch.cuda.synchronize()
    matched = perf_counter()
    u, v = revise(correction, images, p, q, jac, models)
    torch.cuda.synchronize()
    revised = perf_counter()
    points = [(z-k[:2, 2])/focal for z in (u, v)]
    raw = (ac[:, :2], ac[:, 2:4])
    initial_points = points if revised_start else raw
    model = None
    if len(initial_points[0]) >= 5:
        essential, mask = cv2.findEssentialMat(*initial_points, np.eye(3), method=cv2.RANSAC,
                                                prob=.99999, threshold=2/sum(focal))
        model, _, _ = decompose(essential, *initial_points, mask, 1e9)
    initial = perf_counter()
    result = None
    if model is not None and len(u) >= 7:
        x, y = [bearings(z) for z in points]
        times = physical_rows(x, y, ds.K_dist, ds.dist)
        result, _ = refine(model, x, y, times, k)
    torch.cuda.synchronize()
    end = perf_counter()
    measurements = dict(method=name, count=len(ac), accepted=len(u), decode_ms=1000*(decoded-tic),
                        match_ms=1000*(matched-decoded), revise_ms=1000*(revised-matched),
                        initial_ms=1000*(initial-revised), fit_ms=1000*(end-initial),
                        wall_ms=1000*(end-tic))
    for label, m in (("initial_model", model), ("model", result)):
        measurements[label] = m.tolist() if m is not None and np.isfinite(m).all() else None
    return measurements, ac


def run(a):
    torch.hub.set_dir(str(Path("checkpoints/modern/hub").resolve()))
    torch.set_float32_matmul_precision("highest")
    selection = json.loads(Path("outputs/rsvi-student-eval/selection.json").read_text())
    nets, hashes = student_models(selection)
    models = dict(sparse=LoMa(AffineLoMaB()).eval(), students=nets)
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    freeze(out/"config.json", dict(host=socket.gethostname(), gpu=torch.cuda.get_device_name(),
           torch=str(torch.__version__), opencv=cv2.__version__, selection=selection, checkpoints=hashes,
           methods=[list(mode) for mode in MODES], code=digest(Path(__file__)),
           frontend=digest(Path(match.__code__.co_filename)), fit=digest(Path(refine.__code__.co_filename)),
           cheirality=digest(Path(decompose.__code__.co_filename)), timing_indices=list(range(0, 100, 10))))
    root = Path("data/tum-rsvi")
    view = out/"views/cam1"
    seq = a.sequence
    setup_view(root, view, "cam1", seq)
    mocap = _load_mocap(str(root/f"dataset-seq{seq}/mav0/mocap0/data.csv"))
    with tempfile.TemporaryDirectory() as folder:
        for gap in (10, 20):
            tag = f"seq{seq}/cam1/stride{gap}"
            cell = out/tag
            cell.mkdir(parents=True, exist_ok=True)
            ds = TumRS(str(view), sequences=[seq], strides=[gap], max_pairs=100)
            assert len(ds) == 100
            first_seed = 912+seq*10000+gap*100
            if gap == 10:
                for mode in MODES:
                    predict(mode, ds, 1, models, first_seed+1, Path(folder))
            with h5py.File(Path("outputs/rsvi-loma")/tag/"acs.h5") as archive:
                assert archive.attrs["complete"]
                for i, pair in enumerate(ds.data):
                    dst = cell/f"{i:03d}.json"
                    if dst.exists():
                        continue
                    ref = archive["acs"][str(i)]
                    ids = [pair["id1"], pair["id2"]]
                    assert ids == [ref.attrs["id1"], ref.attrs["id2"]]
                    raw = ref[:]
                    rows = []
                    for j in np.random.default_rng(3517+seq*1000+gap*10+i).permutation(len(MODES)):
                        row, ac = predict(MODES[j], ds, i, models, first_seed+i, Path(folder))
                        np.testing.assert_array_equal(ac[:, :4], raw[:, :4])
                        rows.append(row)
                    same_start = [r["initial_model"] for r in rows if r["method"] != "single47_revised_start"]
                    assert same_start[0] == same_start[1] == same_start[2]
                    stamps = [int(s.split("_")[1]) for s in ids]
                    gt = truth_at(stamps, mocap, ds.T_cam_imu, CENTER_NS)
                    assert gt is not None
                    for row in rows:
                        for prefix in ("initial_", ""):
                            m = row[prefix+"model"]
                            rot, axis = (180., 180.) if m is None else release.evaluate_R_t(
                                *gt[:2], np.array(m[:3]), np.array(m[3]))
                            row.update({prefix+"rotation":rot, prefix+"translation_axis":axis})
                    staged = dst.with_suffix(".partial")
                    staged.write_text(json.dumps(dict(sequence=seq, gap=gap, i=i, ids=ids, rows=rows), allow_nan=False)+"\n")
                    staged.replace(dst)
                    if a.smoke:
                        print("Verified four pipelines and sparse replay", ids, flush=True)
                        return
            assert len(list(cell.glob("???.json"))) == 100
            (cell/"complete").write_text("100\n")
            print(tag, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sequence", type=int, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/rsvi-sparse-five"))
    p.add_argument("--smoke", action="store_true")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        run(p.parse_args())
