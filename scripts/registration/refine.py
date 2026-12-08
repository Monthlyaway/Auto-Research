"""Pair-only refinements initialized by a matcher and robust homography fit."""
import cv2
import numpy as np



def direct_ecc(ref, target, base):
    try:
        _, H = cv2.findTransformECC(ref, target, np.array(base, dtype=np.float32, order="C", copy=True), cv2.MOTION_HOMOGRAPHY,
                                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6),
                                    None, 5)
        return H if np.isfinite(H).all() else base
    except cv2.error as exc:
        if exc.code != cv2.Error.StsNoConv:
            raise
        return base


def normalize_patch_contrast(image):
    x = image.astype(np.float32)
    mean = cv2.GaussianBlur(x, (0, 0), 4)
    variance = cv2.GaussianBlur(x*x, (0, 0), 4) - mean*mean
    z = (x - mean) / np.sqrt(np.maximum(variance, 0) + 6**2)
    return np.uint8(np.clip(128 + 48*z, 0, 255))


def patch_update(ref, target, base):
    h, w = ref.shape
    # Rectify the overlapping target into the reference before tracking local translations.
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    rectified = cv2.warpPerspective(target, base, (w, h), flags=flags)
    ones = np.full_like(target, 255)
    valid = cv2.warpPerspective(ones, base, (w, h), flags=flags)
    mask = cv2.erode(np.uint8(valid > 250), np.ones((25, 25), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    src = normalize_patch_contrast(ref)
    dst = normalize_patch_contrast(rectified)
    points = cv2.goodFeaturesToTrack(src, 800, 0.006, 12, mask=mask, blockSize=5)
    if points is None or len(points) < 12:
        return base
    opts = dict(winSize=(17, 17), maxLevel=1,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.01))
    end, status, err = cv2.calcOpticalFlowPyrLK(src, dst, points, None, **opts)
    back, status_b, _ = cv2.calcOpticalFlowPyrLK(dst, src, end, None, **opts)
    cycle = np.linalg.norm((points - back)[:, 0], axis=1)
    keep = (status[:, 0] > 0) & (status_b[:, 0] > 0) & (cycle < 0.75) & (err[:, 0] < 26)
    if keep.sum() < 12:
        return base
    a = points[keep, 0]
    b = end[keep, 0]
    update, inliers = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.5, maxIters=2000)
    if update is None or inliers.sum() < 12:
        return base
    return base @ update
