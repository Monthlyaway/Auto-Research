"""Robust local five-DoF calibrated pose update with a target uncertainty model."""
import cv2
import numpy as np


def refine_pose(start, p, q, cameras, covariance):
    """Iteratively reweight signed epipolar errors around a common five-point start."""
    rot, t = start
    t = np.asarray(t).reshape(3)
    if len(p) < 7 or np.linalg.norm(t) < 1.e-12:
        return rot, t
    t = t / np.linalg.norm(t)
    kinv = [np.linalg.inv(K[:2, :2]) for K in cameras]
    x, y = [np.column_stack(((pts-K[:2, 2])@inv.T, np.ones(len(pts))))
            for pts, K, inv in zip((p, q), cameras, kinv, strict=True)]

    def geometry(r, direction):
        rotated = x @ r.T
        line = np.cross(direction, rotated)
        grad_y = line[:, :2] @ kinv[1]
        var = ((grad_y[:, None] @ covariance)[:, 0]*grad_y).sum(1).clip(1.e-16)
        return rotated, (line*y).sum(1), grad_y, var

    _, _, gy, var = geometry(rot, t)
    gx = (np.cross(y, t) @ rot)[:, :2] @ kinv[0]
    normalization = np.median(var / (gx*gx+gy*gy).sum(1).clip(1.e-16))
    for width in (3., 1.):
        for _ in range(5):
            rx, residual, _, variance = geometry(rot, t)
            precision = normalization / variance
            error = residual**2 * precision / width**2
            u = np.eye(3)[np.argmin(abs(t))]
            u -= t * (u @ t)
            u /= np.linalg.norm(u)
            basis = np.column_stack((u, np.cross(t, u)))
            jac = np.column_stack((np.cross(rx, np.cross(y, t)), np.cross(rx, y) @ basis))
            weighted = jac.T * (precision/(1+error))
            hess = weighted @ jac
            damping = np.maximum(np.diag(hess), 1.) * 1.e-6
            step = np.linalg.solve(hess + np.diag(damping), -(weighted @ residual))
            if np.linalg.norm(step) < 1.e-7:
                break
            cost = np.log1p(error).sum()
            for multiplier in (1., .5, .25, .125):
                trial = step * multiplier
                r1 = cv2.Rodrigues(trial[:3])[0] @ rot
                t1 = t + basis @ trial[3:]
                t1 /= np.linalg.norm(t1)
                _, e1, _, v1 = geometry(r1, t1)
                if np.log1p(e1**2 * normalization / (v1*width**2)).sum() < cost:
                    rot, t = r1, t1
                    break
            else:
                break
    return rot, t
