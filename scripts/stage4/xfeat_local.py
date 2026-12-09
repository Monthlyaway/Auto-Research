"""Target-side refinement using local features from the frozen XFeat* forward pass."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from modules.xfeat import XFeat


@dataclass
class Proposals:
    p: torch.Tensor
    q: torch.Tensor
    descriptors: tuple
    scales: tuple
    context: torch.Tensor
    maps: tuple
    shapes: tuple


class Frontend:
    def __init__(self):
        self.parent = XFeat(weights=str(Path("artifacts/upstream/xfeat/weights/xfeat.pt"))).eval()
        self.parent.requires_grad_(False)

    @torch.no_grad()
    def match(self, images, valid_wh, seed, budget=500, features=True):
        # The release extracts both scales of each image in order. A forward hook
        # exposes its stride-four maps without an extra image encoder pass.
        maps = []
        hook = None
        if features:
            hook = self.parent.net.block2.register_forward_hook(lambda _, args, out: maps.append(out))
        try:
            desc = [self.parent.detectAndComputeDense(torch.from_numpy(im).cuda()[None, None].float()/255,
                                                       top_k=4096) for im in images]
        finally:
            if hook is not None:
                hook.remove()
        matches = self.parent.batch_match(desc[0]["descriptors"], desc[1]["descriptors"])
        logits = []
        hook = self.parent.net.fine_matcher.register_forward_hook(lambda _, args, out: logits.append(out))
        try:
            xy = self.parent.refine_matches(*desc, matches, batch_idx=0)
        finally:
            hook.remove()
        confidence = (3*logits[0]).softmax(-1).amax(-1)
        accepted = confidence > .25
        idx0, idx1 = (idx[accepted] for idx in matches[0])
        assert len(xy) == len(idx0)
        valid = torch.isfinite(xy).all(1)
        for pts, wh in zip(xy.split(2, 1), valid_wh, strict=True):
            valid &= ((pts >= 0) & (pts < pts.new_tensor(wh))).all(1)
        indices = valid.nonzero().flatten()
        if len(indices) > budget:
            order = np.sort(np.random.default_rng(seed+557).choice(len(indices), budget, replace=False))
            indices = indices[torch.from_numpy(order).to(indices.device)]
        p, q = xy[indices].split(2, 1)
        if not features:
            return p, q
        idx0, idx1 = idx0[indices], idx1[indices]
        d0, d1 = (d["descriptors"][0, i] for d, i in zip(desc, (idx0, idx1), strict=True))
        s0, s1 = (d["scales"][0, i] for d, i in zip(desc, (idx0, idx1), strict=True))
        ctx = torch.column_stack((s0, s1, confidence[accepted][indices],
                                 (p-desc[0]["keypoints"][0, idx0])/s0[:, None]))
        return Proposals(p, q, (d0, d1), (s0, s1), ctx, (maps[:2], maps[2:]),
                         tuple(im.shape for im in images))


@torch.no_grad()
def neighborhood(points, scales, maps, shape, radius):
    """Bilinear samples at native feature-cell spacings around each proposal."""
    d = torch.arange(-radius, radius+1, dtype=points.dtype, device=points.device)
    oy, ox = torch.meshgrid(d, d, indexing="ij")
    offsets = torch.stack((ox, oy), -1).reshape(1, -1, 2)
    samples = points.new_empty(len(points), offsets.shape[1], 24)
    for level, (scale, fmap) in enumerate(zip((.6, 1.3), maps, strict=True)):
        keep = scales > 1 if level == 0 else scales < 1
        # extract_dualscale uses scale_factor then preprocess_tensor resizes
        # again to a multiple of 32. The cell centers here are stride-four
        # convolution sites, with site zero at input coordinate zero.
        h, w = shape
        hw = points.new_tensor([int(w*scale), int(h*scale)])
        feature_wh = points.new_tensor([fmap.shape[-1], fmap.shape[-2]])
        centers = ((points[keep]+.5)*scale * (4*feature_wh/hw) - .5)/4
        grid = 2*(centers[:, None]+offsets+.5)/feature_wh-1
        patch = F.grid_sample(fmap, grid[None], mode="bilinear", align_corners=False)
        samples[keep] = patch[0].permute(1, 2, 0)
    return samples


class LocalRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(24, 32, bias=False)
        self.context = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 64), nn.GELU())
        self.head = nn.Sequential(nn.Linear(9*25+64+5, 192), nn.LayerNorm(192), nn.GELU(),
                                  nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, match):
        local = [neighborhood(p, scale, maps, shape, radius)
                 for p, scale, maps, shape, radius in zip((match.p, match.q), match.scales, match.maps,
                                                         match.shapes, (1, 2), strict=True)]
        left, right = [F.normalize(self.project(x), dim=-1) for x in local]
        correlation = torch.bmm(left, right.transpose(1, 2)).flatten(1)
        context = self.context(torch.cat(match.descriptors, -1))
        out = self.head(torch.cat((correlation, context, match.context), 1)).float()
        return (8*torch.tanh(out[:, :2]), out[:, 2], .05+F.softplus(out[:, 3:5].clamp(-9, 9)),
                .95*torch.tanh(out[:, 5]))
