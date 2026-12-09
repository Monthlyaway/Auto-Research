"""Trainable re-ranking of frozen XFeat* descriptor alternatives at the same source points."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from xfeat_local import Frontend, neighborhood


@dataclass
class Alternatives:
    p: torch.Tensor
    q: torch.Tensor
    targets: torch.Tensor
    src_patches: torch.Tensor
    dst_patches: torch.Tensor
    context: torch.Tensor
    descriptors: torch.Tensor


class SearchFrontend(Frontend):
    @torch.no_grad()
    def match(self, images, valid_wh, seed, budget=500, features=True):
        maps = []
        handle = self.parent.net.block2.register_forward_hook(lambda mod, args, out: maps.append(out))
        try:
            desc = [self.parent.detectAndComputeDense(torch.from_numpy(im).cuda()[None, None].float()/255,
                                                       top_k=4096) for im in images]
        finally:
            handle.remove()
        left, right = (row["descriptors"][0] for row in desc)
        similarity = left @ right.T
        target_idx = similarity.argmax(1)
        source_idx = torch.arange(len(left), device=left.device)
        mutual = similarity.argmax(0)[target_idx] == source_idx
        ii, jj = source_idx[mutual], target_idx[mutual]
        # Call the unmodified fine matcher to preserve the parent's source coordinates and confidence filter.
        logits = []
        handle = self.parent.net.fine_matcher.register_forward_hook(lambda mod, args, out: logits.append(out))
        try:
            xy = self.parent.refine_matches(*desc, [(ii, jj)], batch_idx=0)
        finally:
            handle.remove()
        confidence = logits[0].mul(3).softmax(-1).amax(-1)
        ii, jj = ii[confidence > .25], jj[confidence > .25]
        valid = torch.isfinite(xy).all(1)
        for pts, wh in zip(xy.split(2, 1), valid_wh, strict=True):
            valid &= ((pts>=0) & (pts<pts.new_tensor(wh))).all(1)
        keep = valid.nonzero().flatten()
        if len(keep) > budget:
            keep = keep[np.sort(np.random.default_rng(seed+557).choice(len(keep), budget, replace=False))]
        p, q = xy[keep].split(2, 1)
        if not features:
            return p, q
        if not len(p):
            empty = p.new_empty
            return Alternatives(p, q, empty((0,1,2)), empty((0,9,24)), empty((0,1,25,24)),
                                empty((0,1,8)), empty((0,1,128)))
        ii, jj = ii[keep], jj[keep]
        target_points = desc[1]["keypoints"][0]
        legal = ((target_points>=0) & (target_points<q.new_tensor(valid_wh[1]))).all(1)
        affinity = similarity[ii].masked_fill(~legal[None], -torch.inf)
        # Keep the original exact winner in column zero, also for descriptor ties.
        affinity.scatter_(1, jj[:,None], -torch.inf)
        count = min(3, int(legal.sum())-1)
        others = affinity.topk(count, 1).indices
        ids = torch.cat((jj[:,None], others), 1)
        n, k = ids.shape
        ss = desc[0]["scales"][0, ii]
        ts = desc[1]["scales"][0, ids]
        targets = target_points[ids]
        src = neighborhood(p, ss, maps[:2], images[0].shape, 1)
        dst = neighborhood(targets.reshape(-1,2), ts.flatten(), maps[2:], images[1].shape, 2)
        src_desc = left[ii, None].expand(-1,k,-1)
        tgt_desc = right[ids]
        winner = torch.zeros((n,k), device=p.device)
        winner[:,0] = 1.
        original_score = confidence[confidence > .25][keep]
        sim = similarity[ii[:,None], ids]
        scale = p.new_tensor(valid_wh[1])
        context = torch.cat((winner[...,None], sim[...,None], (sim-sim[:,:1])[...,None],
                            original_score[:,None,None].expand(-1,k,1), ss[:,None,None].expand(-1,k,1),
                            ts[...,None], (targets-q[:,None])/scale), -1)
        return Alternatives(p, q, targets, src, dst.reshape(n,k,25,24), context, torch.cat((src_desc,tgt_desc), -1))


class SearchRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(24, 32, bias=False)
        self.context = nn.Sequential(nn.LayerNorm(128), nn.Linear(128,64), nn.GELU())
        self.encoder = nn.Sequential(nn.Linear(225+64+8, 160), nn.LayerNorm(160), nn.GELU(), nn.Linear(160,96), nn.GELU())
        self.readout = nn.Sequential(nn.Linear(192,96), nn.GELU(), nn.Linear(96,6))
        self.reject = nn.Linear(96,1)
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        nn.init.zeros_(self.reject.weight)
        nn.init.zeros_(self.reject.bias)

    def components(self, m):
        a = F.normalize(self.project(m.src_patches), dim=-1)
        b = F.normalize(self.project(m.dst_patches), dim=-1)
        corr = (a[:,None] @ b.transpose(-2,-1)).flatten(2)
        h = self.encoder(torch.cat((corr, self.context(m.descriptors), m.context), -1))
        pool = h.amax(1, keepdim=True)
        out = self.readout(torch.cat((h, pool.expand_as(h)), -1)).float()
        score = out[...,2] + 1.5*m.context[...,0]
        reject = self.reject(pool[:,0]).float()
        return (m.targets+8*out[...,:2].tanh(), torch.cat((score,reject), 1),
                .05+F.softplus(out[...,3:5].clamp(-9,9)), .95*out[...,5].tanh())

    def forward(self, m):
        targets, logits, sigma, rho = self.components(m)
        k = logits[:,:-1].argmax(1)
        ids = torch.arange(len(k), device=k.device)
        prob = logits.softmax(1)[ids,k].clamp(1.e-6,1-1.e-6)
        return targets[ids,k]-m.q, torch.logit(prob), sigma[ids,k], rho[ids,k]


def search_loss(outputs, truth, proposals, known):
    centers, logits, sigma, rho = (v[known] for v in outputs)
    distance = (truth[:,None]-proposals[known]).norm(dim=-1)
    best = distance.amin(1)
    good = best <= 8.
    # Give indistinguishably close alternatives smooth labels. The rejection
    # class has unit target mass when every hypothesis lies outside the head's support.
    target = (-.5*(distance-distance.amin(1,keepdim=True)).square()).masked_fill(distance>8., -1.e5).softmax(1)
    target = torch.cat((target*good[:,None], (~good).float()[:,None]), 1)
    classification = -(target*logits.log_softmax(1)).sum(1).mean()
    u, v = ((centers-truth[:,None])/sigma).unbind(-1)
    det = 1-rho.square()
    err = (u.square()-2*rho*u*v+v.square()).clamp_min(0)/det
    nll = sigma.log().sum(-1)+.5*det.log()+2.5*torch.log1p(err/3)
    return (nll*target[:,:-1]).sum()/good.sum().clamp_min(1), classification, good
