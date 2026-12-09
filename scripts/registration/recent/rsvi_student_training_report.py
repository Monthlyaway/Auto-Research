"""Verify completed runs and preserve optimizer curves and checkpoint identities."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def run(root, out):
    histories, manifest, configs = [], [], {}
    for seed in (47, 89, 131):
        folder = root / f"seed{seed}"
        cfg = json.loads((folder / "config.json").read_text())
        assert cfg["seed"] == seed and cfg["train_recordings"] == [1, 2, 3]
        assert cfg["validation_recordings"] == [4, 5] and cfg["test_recordings"] == list(range(6, 11))
        assert not cfg["smoke"] and int((folder / "complete").read_text()) == cfg["epochs"] == 30
        df = pd.read_csv(folder / "curves.csv")
        assert df.epoch.tolist() == list(range(1, 31)) and np.isfinite(df.to_numpy()).all()
        for epoch in df.epoch:
            path = folder / f"epoch-{epoch:02d}.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            assert state["epoch"] == epoch and state["params"] == cfg
            assert state["optimizer"]["state"] and state["scheduler"]["last_epoch"] == epoch
            assert state["permutation_rng"].numel() and state["cuda_rng"].numel()
            assert sum(v.numel() for v in state["model"].values()) == cfg["weights"]
            pd.testing.assert_frame_equal(pd.DataFrame(state["curves"]), df.iloc[:epoch].reset_index(drop=True))
            with path.open("rb") as stream:
                manifest.append(dict(seed=seed, epoch=epoch, bytes=path.stat().st_size,
                                     sha256=file_digest(stream,"sha256").hexdigest(), checkpoint=str(path)))
        configs[seed] = cfg
        histories.append(df.assign(seed=seed))
    assert len({cfg["input_sha"] for cfg in configs.values()}) == 1
    out.mkdir(exist_ok=True, parents=True)
    (out / "configs.json").write_text(json.dumps(configs,indent=2)+"\n")
    pd.DataFrame(manifest).to_csv(out/"checkpoints.csv",index=False)
    combined = pd.concat(histories, ignore_index=True)
    combined.to_csv(out/"curves.csv",index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8,3.1), layout="constrained")
    for seed, frame in combined.groupby("seed"):
        axes[0].plot(frame.epoch,frame.accepted_epe,label=str(seed))
        axes[1].plot(frame.epoch,frame.loss,label=str(seed))
    axes[0].set(xlabel="Epoch",ylabel="Teacher-accepted training EPE (px)")
    axes[1].set(xlabel="Epoch",ylabel="Training loss")
    axes[1].legend(title="Seed", fontsize=8)
    fig.savefig(out/"training.png",dpi=170)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("outputs/rsvi-student-train"))
    p.add_argument("--output",type=Path,default=Path("results/rsvi_student_training"))
    a = p.parse_args()
    run(a.root,a.output)
