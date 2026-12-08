"""Two-frame inference with the frozen HomoGAN refinement.

The callable consumes only BGR frames. The command-line evaluation additionally
checks the original manual annotations and the frozen Coordinate-v2 outputs.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from ca_data import ROOT, frames, selected
from ca_homogan import model_and_basis
from ca_probe import fit_field, infer
from ca_tracks import tracks
from ca_update import design, point_error, update


class BackgroundMotion:
    def __init__(self):
        self.net, self.params, basis = model_and_basis()
        self.basis = basis.permute(2, 3, 1, 0).cpu().numpy()
        y, x = np.mgrid[:360, :640].astype(np.float32)
        self.grid = np.stack((x, y), axis=-1)
        self.points = self.grid[8::16, 8::16].reshape(-1, 2)
        self.B = design(self.basis, self.points)

    def prepare(self, bgr):
        image = cv2.resize(bgr, (640, 360))
        normalized = (image - np.array([118.93, 113.97, 102.60])) / np.array(
            [69.85, 68.81, 72.45]
        )
        full = normalized.mean(axis=2)
        patch = cv2.resize(full, tuple(reversed(self.params.crop_size)))
        tensor = torch.from_numpy(patch).to(device="cuda", dtype=torch.float32)[
            None, None
        ]
        feat = self.net.fea_extra(tensor)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), full.astype(np.float32), feat

    @torch.inference_mode()
    def __call__(self, source_bgr, target_bgr):
        from model.utils import get_warp_flow

        gray0, ref, feat0 = self.prepare(source_bgr)
        gray1, target, feat1 = self.prepare(target_bgr)
        weight = self.net.h_net(torch.cat([feat0, feat1], dim=1))
        prior = weight.view(8).cpu().numpy()
        # Reuse the one-direction features and initial estimate for the mask.
        patch_flow = (
            (self.net.basis * weight).sum(1).reshape(1, 2, *self.params.crop_size)
        )
        aligned_features = get_warp_flow(feat1, patch_flow, 0)
        mask = (
            self.net.mask_pred(torch.cat([feat0, aligned_features], dim=1))[0, 0]
            .cpu()
            .numpy()
        )
        mask = cv2.resize(mask, (640, 360))

        mapping = self.grid + self.basis @ prior
        aligned = cv2.remap(
            target, mapping, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        residual = infer(self.net, self.params, ref, aligned)
        u = self.B @ residual
        refined = fit_field(self.B, u + design(self.basis, self.points + u) @ prior)
        a, b = tracks(gray0, gray1, self.basis, prior, 17)
        if len(a):
            x, y = np.rint(a).astype(int).T
            ranks = np.argsort(np.argsort(mask[y, x])) / max(1, len(a) - 1)
            weights = (0.1 + ranks**2) / (0.1 + 1 / 3)
        else:
            weights = np.empty(0)
        result = update(
            self.basis, a, b, refined, scale=0.75, strength=0.05, depth=weights
        )
        return prior, result


def legacy_error(basis, coefficients, points):
    p, q = points[:6, 0], points[:6, 1]
    forward = np.linalg.norm(
        p + basis[p[:, 1].astype(int), p[:, 0].astype(int)] @ coefficients - q, axis=1
    )
    reverse = np.linalg.norm(
        q + basis[q[:, 1].astype(int), q[:, 0].astype(int)] @ coefficients - p, axis=1
    )
    return np.minimum(forward, reverse).mean()


def evaluate(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    method = BackgroundMotion()
    directory = ROOT / "Contant-Aware-DeepH-Data" / "Data" / "Coordinate"
    old = {p.name.replace(".jpgLM", ".jpg"): p for p in directory.glob("*.npy")}
    if len(old) != 4200:
        raise ValueError("Expected original annotation archive")
    output = Path(args.output)
    tmp = output.with_suffix(".partial.csv")
    with tmp.open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video",
                "group",
                "pair",
                "method",
                "error_px",
                "legacy_px",
                "end_to_end_ms",
            ],
        )
        writer.writeheader()
        for group, video, paths in selected(args.split, args.per_video):
            if args.video and video != args.video:
                continue
            records = [(p, np.load(p, allow_pickle=True).item()) for p in paths]
            folder = frames(
                video, {a[k] for _, a in records for k in ["path1", "path2"]}
            )
            for path, ann in records:
                images = [cv2.imread(str(folder / ann[k])) for k in ["path1", "path2"]]
                torch.cuda.synchronize()
                start = perf_counter()
                prior, coeff = method(*images)
                torch.cuda.synchronize()
                ms = (perf_counter() - start) * 1000
                v2 = np.asarray(ann["matche_pts"][:6])
                v1 = np.asarray(
                    np.load(old[path.name], allow_pickle=True).item()["matche_pts"]
                )
                for name, value in [("base", prior), ("res_mask_lk", coeff)]:
                    writer.writerow(
                        dict(
                            video=video,
                            group=group,
                            pair=path.stem,
                            method=name,
                            error_px=point_error(method.basis, value, v2),
                            legacy_px=legacy_error(method.basis, value, v1),
                            end_to_end_ms=round(ms, 3) if name == "res_mask_lk" else "",
                        )
                    )
            f.flush()
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--per-video", type=int, default=0)
    p.add_argument("--output", required=True)
    p.add_argument("--video", help="Process a single video from the selected split.")
    with torch.inference_mode():
        evaluate(p.parse_args())
