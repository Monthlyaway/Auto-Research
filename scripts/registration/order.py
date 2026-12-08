"""Model selection from spatially clustered residuals of the sparse inlier pool."""
import cv2
import numpy as np

from common import warp


def models(a, b, H):
    ident = np.eye(3)
    translation = ident.copy()
    translation[:2, 2] = np.median(b-a, axis=0)
    # Use robust fits for lower-order motion candidates on the same point pool.
    sim, _ = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5,
                                          maxIters=1000,confidence=0.99,refineIters=10)
    aff, _ = cv2.estimateAffine2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5,
                                   maxIters=1000,confidence=0.99,refineIters=10)
    result = [ident, translation]
    for model in (sim, aff):
        if model is not None and np.isfinite(model).all():
            result.append(np.vstack((model, [0,0,1.])))
    return result + [H]


def select_order(pts0, pts1, H, shape, identity=True):
    keep = np.linalg.norm(warp(pts0,H)-pts1,axis=1) < 3
    a,b = pts0[keep],pts1[keep]
    if len(a)<12:
        return H
    candidates = models(a,b,H)
    if not identity:
        candidates = candidates[1:]
    h,w=shape
    index = np.minimum((a / [w,h] * 6).astype(int), 5)
    _,group=np.unique(index,axis=0,return_inverse=True)
    counts=np.bincount(group)
    # Paired block differences discount correlated residuals and feature bursts.
    losses = []
    for model in candidates:
        e = np.linalg.norm(warp(a,model)-b,axis=1)
        point_loss = np.minimum(e**2,4)
        losses.append(np.bincount(group,weights=point_loss)/counts)
    best = np.argmin(np.mean(losses,axis=1))
    for model, loss in zip(candidates, losses):
        d = loss-losses[best]
        se = np.std(d) / np.sqrt(len(counts))
        if d.mean() <= se + 0.01:
            return model
    return candidates[best]
