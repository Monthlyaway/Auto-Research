"""Plot all optimizer updates and held-out gyro error of the CamFlow fine-tune."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("curve", type=Path)
    p.add_argument("figure", type=Path)
    args = p.parse_args()
    d = pd.read_csv(args.curve)
    if not np.array_equal(d.step, np.arange(2666)):
        raise ValueError("Missing or repeated optimizer steps")
    va = d.dropna(subset=["val_epe"])
    if list(va.epoch) != list(range(6)):
        raise ValueError("Missing validation epochs")
    f, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
    axes[0].plot(d.step, d.train_loss.rolling(50, min_periods=1).mean(), color="#007c84")
    axes[0].set(xlabel="Optimizer update", ylabel="Training loss (50-update mean)")
    axes[0].axvline(2432, color="0.5", ls=":", label="Restored checkpoint")
    axes[0].legend(frameon=False)
    axes[1].plot(va.epoch, va.val_epe, "o-", color="#284b82")
    axes[1].set(xlabel="Epoch", ylabel="Validation gyro EPE (px)")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    f.savefig(args.figure, dpi=180)
