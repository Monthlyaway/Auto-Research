"""Rectify Bonn RGB-D and transform its published marker poses into camera geometry."""

from pathlib import Path

import cv2
import numpy as np

from tum import PIXELS, X, Y, depth_image, records as association

K = np.array([[542.822841, 0, 315.593520], [0, 542.576870, 237.756098], [0, 0, 1.0]])
DIST = np.array([0.039903, -0.099343, -0.000730, -0.000144, 0.0])
ROS = np.array([[-1.0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
MARKER_FROM_CAMERA = np.array(
    [
        [1.0157, 0.1828, -0.2389, 0.0113],
        [0.0009, -0.8431, -0.6413, -0.0098],
        [-0.3009, 0.6147, -0.8085, 0.0111],
        [0, 0, 0, 1.0],
    ]
)
MAPS = cv2.initUndistortRectifyMap(K, DIST, np.eye(3), K, (640, 480), cv2.CV_32FC1)


def records(folder, pose_offset=0.0):
    times, colors, depths, poses, valid_pose, valid_depth = association(folder, pose_offset)
    # Preserve the RGB indices and nearest-timestamp association. Some listed
    # depth images are missing from the CRC-verified Bonn archive.
    images = {str(p.relative_to(folder)) for p in (folder / "rgb").glob("*.png")}
    measured = {str(p.relative_to(folder)) for p in (folder / "depth").glob("*.png")}
    valid_pose &= np.fromiter((c in images for c in colors), dtype=bool, count=len(colors))
    valid_depth &= np.fromiter((d in measured for d in depths), dtype=bool, count=len(depths))
    return times, colors, depths, poses, valid_pose, valid_depth


def rectify(im, interpolation):
    if im is None or im.shape[:2] != (480, 640):
        raise ValueError("Expected 480×640 source")
    return cv2.remap(im, *MAPS, interpolation)


def rgb(path):
    return rectify(cv2.imread(str(path)), cv2.INTER_LINEAR)


def depth(path):
    return rectify(depth_image(path), cv2.INTER_NEAREST)


def relative(poses, i, j, convention="published"):
    # The left world-frame factor in the release's T_g cancels in a relative pose.
    q = np.linalg.solve(poses[j], poses[i])
    if convention == "raw":
        return q
    if convention == "ros":
        return ROS @ q @ ROS
    if convention != "published":
        raise ValueError(convention)
    camera_to_marker = ROS @ MARKER_FROM_CAMERA
    return np.linalg.solve(camera_to_marker, q @ camera_to_marker)


def points(xy, z):
    return (np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(K).T) * z[:, None]


def project(xyz, transform):
    target = xyz @ transform[:3, :3].T + transform[:3, 3]
    homogeneous = target @ K.T
    return homogeneous[:, :2] / homogeneous[:, 2:].clip(min=1e-8), target[:, 2]


def pairs(folder, gap=3):
    times, colors, depths, poses, valid_pose, valid_depth = records(folder)
    for i in range(0, len(times) - gap, gap + 1):
        j = i + gap
        if not (valid_pose[i] and valid_pose[j] and valid_depth[i]):
            continue
        z = depth(folder / depths[i])[Y, X].ravel()
        xyz = points(PIXELS, z)
        uv, target_z = project(xyz, relative(poses, i, j))
        valid = (
            (z >= 0.4)
            & (z <= 6)
            & (target_z > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < 640)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < 480)
        )
        if valid.sum() < 8:
            continue
        vis = np.zeros(len(valid), bool)
        if valid_depth[j]:
            x, y = np.rint(np.clip(uv, [0, 0], [639, 479])).astype(int).T
            z1 = depth(folder / depths[j])[y, x]
            vis = valid & (abs(z1 - target_z) <= np.maximum(0.04, 0.02 * target_z))
        yield (
            i,
            j,
            times[i],
            times[j],
            float(Path(depths[i]).stem),
            float(Path(depths[j]).stem),
            [folder / colors[k] for k in (i, j)],
            xyz,
            uv - PIXELS,
            valid,
            vis,
        )
