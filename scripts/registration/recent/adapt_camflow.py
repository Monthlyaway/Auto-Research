"""Fine-tune the released 24-basis CamFlow on independent GHOF gyro pairs."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from camera import load
from gyro_split import partition
from learn_tracks import save
from track_data import sensor_flow, train_examples

PATCH = (320, 576)
MEAN = np.array([118.93, 113.97, 102.60], np.float32)
STD = np.array([69.85, 68.81, 72.45], np.float32)


class GyroPairs(Dataset):
    def __init__(self, archive, ids, epoch, train):
        self.archive = archive
        self.ids = ids
        self.epoch = epoch
        self.train = train
        self.reader = None
        h, w = PATCH
        y, x = np.mgrid[:h, :w]
        self.grid = np.stack((x, y), -1).reshape(-1, 2).astype(np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if self.reader is None:
            self.reader = ZipFile(self.archive)
        i = int(self.ids[index])
        root = f"GHOF-Trainset/sample_{i}/"
        ims = [
            cv2.imdecode(
                np.frombuffer(self.reader.read(root + k), np.uint8), cv2.IMREAD_COLOR
            )
            for k in ["img1.png", "img2.png"]
        ]
        H = np.load(BytesIO(self.reader.read(root + "gyro_homo.npy"))).reshape(-1, 3, 3)
        h, w = ims[0].shape[:2]
        ph, pw = PATCH
        if self.train:
            rng = np.random.default_rng([23, self.epoch, i])
            x, y = (
                int(rng.integers(16, length - side - 15))
                for length, side in ((w, pw), (h, ph))
            )
            xy = self.grid + [x, y]
            crops = [im[y : y + ph, x : x + pw] for im in ims]
            scale = np.ones(2, np.float32)
        else:
            crops = [cv2.resize(im, (pw, ph)) for im in ims]
            scale = np.array([w / pw, h / ph], np.float32)
            xy = (self.grid + 0.5) * scale - 0.5
        gray = np.stack([((im - MEAN) / STD).mean(-1) for im in crops])
        truth = np.stack(
            [
                (sensor_flow(mat, xy, h) / scale).reshape(ph, pw, 2).transpose(2, 0, 1)
                for mat in (H, np.linalg.inv(H))
            ]
        )
        return i, gray, truth, scale


def get_split(args, path):
    if path.exists():
        return json.loads(path.read_text())
    hashes = {
        i: {sha256(im.tobytes()).hexdigest() for im in ims}
        for i, ims, _ in train_examples(args.archive)
    }
    if args.smoke:
        ids = sorted(hashes)
        train, val, audit = ids[:-2], ids[-2:], {}
    else:
        if set(hashes) != set(range(9568)):
            raise ValueError("Incomplete GHOF training archive")
        train, val, audit = partition(hashes, args.benchmark)
    split = dict(train=train, validation=val, **audit)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(split) + "\n")
    temp.replace(path)
    return split


def objective(output, truth):
    def laplace(residual, log_var):
        return (
            2**0.5 * torch.exp(-0.5 * log_var) * residual.abs() + 0.5 * log_var
        ).mean()

    motion = 0.0
    feature = 0.0
    feats = output["fil_features"]
    for j, (direction, src, dst) in enumerate(
        [("f", "img1", "img2"), ("b", "img2", "img1")]
    ):
        lv = output["mask_" + direction]
        motion = motion + laplace(output["flow_" + direction] - truth[:, j], lv)
        feature = feature + laplace(
            feats[src + "_patch_fea"] - feats[dst + "_patch_fea_warp"], lv
        )
    return motion, feature


def inputs(gray):
    # The released 24-basis forward reads these unused RGB channels for its output dictionary.
    return dict(
        imgs_gray_patch=gray,
        imgs_gray_full=gray,
        imgs_rgb_full=gray[:, :1].expand(-1, 6, -1, -1),
    )


@torch.no_grad()
def validate(net, args, ids):
    net.eval()
    ds = GyroPairs(args.archive, ids, 0, False)
    err = []
    for _, gray, truth, scale in DataLoader(
        ds, batch_size=args.micro, num_workers=args.workers
    ):
        gray = gray.cuda()
        pred = net(inputs(gray))["flow_f"].permute(0, 3, 1, 2)
        delta = (pred - truth[:, 0].cuda()) * scale.cuda()[:, :, None, None]
        err.extend(delta[:, :, : PATCH[0] // 2].norm(dim=1).mean((1, 2)).cpu().tolist())
    return float(np.mean(err))


def log_curve(path, rows):
    if rows:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)


def train(args):
    torch.manual_seed(23)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    split = get_split(args, out / "split.json")
    net, _ = load("camflow")
    epochs = 2 if args.smoke else 5
    batch = args.micro * 2 if args.smoke else 16
    if batch % args.micro:
        raise ValueError("Effective batch must divide evenly")
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=1e-5, betas=(0.9, 0.99)
    )
    cfg = dict(
        epochs=epochs,
        batch=batch,
        micro=args.micro,
        seed=23,
        learning_rate=1e-5,
        decay=0.8,
        betas=[0.9, 0.99],
        loss=[1, 10, 0],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        split_sha=sha256((out / "split.json").read_bytes()).hexdigest(),
        code_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        archive_bytes=Path(args.archive).stat().st_size,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        smoke=args.smoke,
    )
    config = out / "config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Conflicting run config")
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    latest = out / "latest.pt"
    epoch, offset, step, best, history = 0, 0, 0, float("inf"), []
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        epoch, offset, step, best, history = (
            state[k] for k in ["epoch", "offset", "step", "best", "history"]
        )
        torch.cuda.set_rng_state(state["rng"])
        del state

    def persist():
        save(
            latest,
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                epoch=epoch,
                offset=offset,
                step=step,
                best=best,
                history=history,
                rng=torch.cuda.get_rng_state(),
            ),
        )
        log_curve(out / "curve.csv", history)

    if not history:
        base = validate(net, args, split["validation"])
        history.append(
            dict(
                step=0,
                epoch=0,
                train_loss=None,
                motion_nll=None,
                feature_nll=None,
                val_epe=base,
                learning_rate=1e-5,
                step_s=None,
            )
        )
        print("Initial validation EPE", base, flush=True)
        persist()
    while epoch < epochs:
        rng = np.random.default_rng([23, epoch])
        order = rng.permutation(split["train"])
        ds = GyroPairs(args.archive, order[offset:], epoch, True)
        net.train()
        net.fea_extra.eval()
        for group in opt.param_groups:
            group["lr"] = 1e-5 * 0.8**epoch
        opt.zero_grad(set_to_none=True)
        partial = 0
        totals = np.zeros(3)
        start = perf_counter()
        for _, gray, truth, _ in DataLoader(
            ds, batch_size=args.micro, num_workers=args.workers, pin_memory=True
        ):
            if partial == 0:
                current = min(batch, len(order) - offset)
            gray = gray.cuda(non_blocking=True)
            truth = truth.cuda(non_blocking=True)
            # Use a nonzero step to disable upstream image-dump side effects.
            mo, fe = objective(net(inputs(gray), step=1), truth)
            loss = mo + 10 * fe
            if not torch.isfinite(loss):
                raise ValueError((epoch, step))
            n = len(gray)
            (loss * (n / current)).backward()
            partial += n
            totals += n * np.array(
                [loss.detach().item(), mo.detach().item(), fe.detach().item()]
            )
            if partial == current:
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), max_norm=float("inf"), error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                offset += partial
                metrics = totals / partial
                history.append(
                    dict(
                        step=step,
                        epoch=epoch + 1,
                        train_loss=metrics[0].item(),
                        motion_nll=metrics[1].item(),
                        feature_nll=metrics[2].item(),
                        val_epe=None,
                        learning_rate=opt.param_groups[0]["lr"],
                        step_s=perf_counter() - start,
                    )
                )
                if step % 32 == 0 or args.smoke:
                    print(
                        "Step",
                        step,
                        "epoch",
                        epoch + 1,
                        "pairs",
                        offset,
                        "loss",
                        metrics[0],
                        flush=True,
                    )
                    log_curve(out / "curve.csv", history)
                if step % 128 == 0 or step == args.stop_after_step:
                    persist()
                if step == args.stop_after_step:
                    return
                partial = 0
                totals.fill(0)
                start = perf_counter()
        value = validate(net, args, split["validation"])
        history[-1]["val_epe"] = value
        if value < best:
            best = value
            save(
                out / "best.pt",
                dict(epoch=epoch + 1, val_epe=value, net=net.state_dict()),
            )
        print("Validation", epoch + 1, value, flush=True)
        epoch += 1
        offset = 0
        persist()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="data/modern/ghof_train/GHOF-Trainset.zip")
    p.add_argument("--benchmark", default="data/modern/camflow/GHOF-Cam.npy")
    p.add_argument("--output", required=True)
    p.add_argument("--micro", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stop-after-step", type=int)
    p.add_argument("--smoke", action="store_true")
    train(p.parse_args())
