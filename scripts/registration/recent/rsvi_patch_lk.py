"""Bidirectional initialized LK as deployed in the TUM sparse experiments."""
import cv2
import numpy as np


def patch_update(images, p, q):
    zero = np.zeros_like(q)
    if not len(q):
        return zero, np.zeros(0,dtype=bool)
    opts = dict(winSize=(21,21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,30,.01))
    src, target = [z.astype(np.float32).reshape(-1,1,2) for z in (p,q)]
    forward, ok, err = cv2.calcOpticalFlowPyrLK(*images,src,target.copy(),**opts)
    back, ret, _ = cv2.calcOpticalFlowPyrLK(*images[::-1],forward,src.copy(),**opts)
    delta = forward[:,0].astype(float)-q
    keep = ok[:,0].astype(bool) & ret[:,0].astype(bool) & (err[:,0]<15)
    keep &= np.linalg.norm(back[:,0]-p,axis=1)<.35
    keep &= np.linalg.norm(delta,axis=1)<=5
    for im, pts in zip(images,(p,forward[:,0]),strict=True):
        keep &= ((pts>=0) & (pts<=np.array(im.shape[::-1])-1)).all(axis=1)
    zero[keep] = delta[keep]
    return zero, keep
