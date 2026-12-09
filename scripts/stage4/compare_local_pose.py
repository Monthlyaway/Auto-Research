"""Measure the downstream cost and accuracy of the fast solver on archived RoMa v2 pairs."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from local_pose import refine_pose
from mega_dense_refit import OUT as DENSE, pairs
from mega_pose import compute_pose_error, estimate_pose_cv2_ransac
from mega_uncertainty import central
from openloris_office import digest, freeze
from rsvi_pose_report import auc
from slim_plan import save_json

OUT = Path("outputs/stage4-fast-solver-control")
RESULTS = Path("results/stage4_xfeat_local")


def evaluate(job):
    i, key, ks, truth = job
    dest = OUT/f"{i:04d}.json"
    if dest.exists():
        assert json.loads(dest.read_text())["key"] == key
        return
    parent = DENSE/"fast"/f"{i:04d}.npz"
    archived = json.loads(parent.with_suffix(".json").read_text())
    assert archived["key"] == key
    ref = {r["trial"]:r for r in archived["rows"] if r["method"] == "weight"}
    with np.load(parent) as z:
        size, seed = z["size"], int(z["seed"])
        matches, prec = z["matches"], z["precision"].astype(float)
    ks = ks.copy()
    ks[:, :2] *= (1200/size.max(1))[:, None, None]
    inv = [np.linalg.inv(k[:2, :2]) for k in ks]
    axes = size[1]/size[1].max()
    threshold = .5/sum(np.abs(k[:2, :2]).mean() for k in ks)
    rows = []
    for trial, (xy, pp) in enumerate(zip(matches, prec, strict=True)):
        p, q = np.split(xy, 2, axis=1)
        order = np.random.RandomState(seed+4001+trial).permutation(len(p))
        cv2.setRNGSeed(seed+trial)
        try:
            init = estimate_pose_cv2_ransac(p[order], q[order], *ks, threshold)
        except (cv2.error, AssertionError):
            init = None
        assert (init is not None) == ref[trial]["valid"]
        ang, ms = {}, {}
        if init is not None:
            start = init[0], init[1][:, 0]
            eig, vec = np.linalg.eigh(pp)
            cov = (vec*(1/eig.clip(1e-6))[:, None, :]) @ vec.transpose(0, 2, 1)
            cov *= axes[:, None]*axes[None, :]
            for arm in (("central", "local") if (i+trial)%2 else ("local", "central")):
                tick = perf_counter()
                if arm == "central":
                    rays = [np.column_stack(((pts-k[:2, 2])@ki.T, np.ones(len(p))))
                            for pts, k, ki in zip((p, q), ks, inv, strict=True)]
                    result = central(start, *rays, inv, cov)
                else:
                    result = refine_pose(start, p, q, ks, cov)
                ms[arm] = 1000*(perf_counter()-tick)
                ang[arm] = float(max(compute_pose_error(*truth, *result)))
            np.testing.assert_allclose(ang["central"], max(ref[trial]["er"], ref[trial]["et"]), atol=1.e-4)
        rows.append(dict(trial=trial, error=ang, solve_ms=ms))
    save_json(dest, dict(i=i, key=key, rows=rows))


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    config = dict(solver=digest(Path(refine_pose.__code__.co_filename)), control=digest(Path(central.__code__.co_filename)),
                  evaluator=digest(Path(__file__)), source=digest(DENSE/"fast"/"predict.json"),
                  matches="identical archived target covariances, 500 observations, raw OpenCV start, 5 trials",
                  timing="CPU refit only, geometry preparation for each solver; shared host, six single-threaded workers",
                  cpu=next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                           if s.startswith("model name")))
    freeze(OUT/"config.json", config)
    with ProcessPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(evaluate, pairs(), chunksize=2), 1):
            if i%250 == 0:
                print(i, "/ 1500 pairs", flush=True)
    import pandas as pd
    trials = []
    for i in range(1500):
        row = json.loads((OUT/f"{i:04d}.json").read_text())
        for r in row["rows"]:
            for arm in ("central", "local"):
                trials.append(dict(i=i, trial=r["trial"], arm=arm, error=r["error"].get(arm, 90.),
                                   success=arm in r["error"], solve_ms=r["solve_ms"].get(arm)))
    table = pd.DataFrame(trials)
    assert len(table) == 15000 and not table.duplicated(["i", "trial", "arm"]).any()
    table.to_csv(RESULTS/"dense-solver-trials.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    summary = [dict(arm=arm, pairs=1500, trials=len(g), failed=int((~g.success).sum()),
                    **{f"auc{k}":100*auc(g.error, k) for k in (5, 10, 20)},
                    median_refit_ms=g.solve_ms.median(), p90_refit_ms=g.solve_ms.quantile(.9))
               for arm, g in table.groupby("arm")]
    pd.DataFrame(summary).to_csv(RESULTS/"dense-solver.csv", index=False)
    freeze(RESULTS/"dense-solver-config.json", config)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
