"""Robust patch-normalized direct alignment and a sparse geometric prior.

The direct comparator uses the normalized least-squares residual of Woodford
(2018). This implementation uses regular blocks and a forward additive update.
"""
import cv2
import numpy as np

from common import corners, warp


def sample(image, pts):
    x, y = np.moveaxis(pts.astype(np.float32), -1, 0)
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def normalize(vals):
    centered = vals - vals.mean(axis=1, keepdims=True)
    scale = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-4)
    return centered / scale, scale


def blocks(image, base, target_shape, step=12):
    h, w = image.shape
    centers_y, centers_x = np.mgrid[5:h-5:step, 5:w-5:step]
    dy, dx = np.mgrid[-4:5:2, -4:5:2]
    centers = np.stack([centers_x.ravel(), centers_y.ravel()], axis=-1)
    offsets = np.column_stack([dx.ravel(), dy.ravel()])
    pts = centers[:, None] + offsets
    h1, w1 = target_shape
    mapped = warp(pts.reshape(-1, 2), base).reshape(pts.shape)
    inside = ((mapped > 3) & (mapped < np.array([w1-4, h1-4]))).all(axis=(1,2))
    vals = image[pts[:,:,1], pts[:,:,0]]
    keep = inside & (vals.std(axis=1) > 5)
    return pts[keep], normalize(vals[keep])[0]


def parameterize(shape):
    h, w = shape
    s = max(h, w) / 2
    return np.array([[1/s, 0, -w/2/s], [0, 1/s, -h/2/s], [0, 0, 1.]])


def jacobian(src, dst, matrix, coord):
    # Additive Jacobian for 8 parameters in normalized target/source coordinates.
    xy = warp(src, coord)
    z = xy @ matrix[2, :2] + matrix[2, 2]
    xy1 = np.column_stack([xy, np.ones(len(xy))]) / z[:, None] / coord[0, 0]
    uv = warp(dst, coord)
    J = np.zeros((len(src), 2, 8))
    J[:, 0, :3] = xy1
    J[:, 1, 3:6] = xy1
    J[:, :, 6:] = -uv[:, :, None] * xy1[:, None, :2]
    return J


def direct_ncc(ref, target, base, pts0=None, pts1=None, *, prior=False, iterations=10):
    src = cv2.GaussianBlur(ref.astype(np.float32), (3, 3), 0.7)
    dst = cv2.GaussianBlur(target.astype(np.float32), (3, 3), 0.7)
    pts, x = blocks(src, base, dst.shape)
    if len(pts) < 12:
        return base
    gx = cv2.Sobel(dst, cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(dst, cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    shape = pts.shape
    flat = pts.reshape(-1, 2)
    coord = parameterize(ref.shape)
    inv = np.linalg.inv(coord)
    model = coord @ base @ inv
    model /= model[2, 2]
    best, best_cost = base, np.inf
    c2 = 0.25  # Geman-McClure scale in squared unit-vector distance.
    if prior:
        # Fix the inlier pool before updating. The geometric term constrains
        # poorly observed directions when the useful image patches are clustered.
        err = np.linalg.norm(warp(pts0, base) - pts1, axis=1)
        keep = err < 3
        pts0, pts1 = pts0[keep], pts1[keep]
    for _ in range(iterations):
        H = inv @ model @ coord
        projected = warp(flat, H)
        u = projected.reshape(shape)
        y, sigma = normalize(sample(dst, u))
        r = y - x
        r2 = (r*r).sum(axis=1)
        cost = (c2*r2 / (c2+r2)).mean()
        J = jacobian(flat, projected, model, coord)
        grad = np.stack([sample(gx, u), sample(gy, u)], axis=-1)
        jac = np.einsum('bpk,bpkd->bpd', grad, J.reshape(*shape, 8))
        jac -= jac.mean(axis=1, keepdims=True)
        jac -= y[:,:,None] * np.einsum('bp,bpd->bd', y, jac)[:,None,:]
        jac /= sigma[:,:,None]
        weight = c2 / (r2 + c2) / np.sqrt(len(pts))
        A = (weight[:,None,None] * jac).reshape(-1,8)
        b = (weight[:,None] * r).ravel()
        lhs, rhs = A.T @ A, A.T @ b
        if prior and len(pts0) >= 8:
            q = warp(pts0, H)
            residual = q - pts1
            distance = np.linalg.norm(residual, axis=1)
            # A robust sparse correspondence anchors large departures. Average
            # per modality so that resolution and scene texture do not set its weight.
            weights = 0.05 / (1 + (distance/1.5)**2) / len(q)
            G = jacobian(pts0, q, model, coord)
            lhs += np.einsum('n,nka,nkb->ab', weights, G, G)
            rhs += np.einsum('n,nka,nk->a', weights, G, residual)
            cost += 0.05 * 1.5**2 / 2 * np.log1p((distance/1.5)**2).mean() * 2
        if not np.isfinite(cost) or cost >= best_cost:
            break
        best, best_cost = H.copy(), cost
        delta = -np.linalg.lstsq(lhs, rhs, rcond=1e-9)[0]
        proposal = model.copy()
        proposal.flat[:8] += delta
        new = inv @ proposal @ coord
        drift = np.linalg.norm(warp(corners(ref.shape), new) - warp(corners(ref.shape), H), axis=1)
        if not np.isfinite(drift).all() or drift.max() < 0.01:
            break
        model = proposal
    return best
