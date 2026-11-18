from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _skew(v: np.ndarray) -> np.ndarray:
    """Return the (3, 3) skew-symmetric cross-product matrix [v]_x."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


@dataclass
class CameraModel:
    """Pinhole camera parameterized by intrinsics K and world-to-camera extrinsics (R, t)."""

    name: str
    image_size: tuple[int, int]
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        if len(self.image_size) != 2:
            raise ValueError("image_size must be a (width, height) tuple.")
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.K = np.asarray(self.K, dtype=np.float64)
        self.R = np.asarray(self.R, dtype=np.float64)
        t_arr = np.asarray(self.t, dtype=np.float64)
        if self.K.shape != (3, 3):
            raise ValueError(f"K must have shape (3, 3), got {self.K.shape}.")
        if self.R.shape != (3, 3):
            raise ValueError(f"R must have shape (3, 3), got {self.R.shape}.")
        if t_arr.shape not in ((3,), (3, 1), (1, 3)):
            raise ValueError(f"t must have shape (3,), got {t_arr.shape}.")
        self.t = t_arr.reshape(3)

    @property
    def P(self) -> np.ndarray:
        """Return the (3, 4) projection matrix P = K @ [R | t]."""
        return self.K @ np.hstack((self.R, self.t[:, None]))

    @property
    def center(self) -> np.ndarray:
        """Return the (3,) camera optical center in world coordinates (-R.T @ t)."""
        return -self.R.T @ self.t

    def world_to_camera(self, points_3d: np.ndarray) -> np.ndarray:
        """Transform (3,) or (N, 3) world coordinates into the camera frame X_cam = R @ X_w + t."""
        pts = np.asarray(points_3d, dtype=np.float64)
        if pts.ndim == 1:
            if pts.shape != (3,):
                raise ValueError(f"Single 3D point must have shape (3,), got {pts.shape}.")
            return self.R @ pts + self.t
        if pts.ndim == 2 and pts.shape[1] == 3:
            return pts @ self.R.T + self.t
        raise ValueError(f"points_3d must have shape (3,) or (N, 3), got {pts.shape}.")

    def project(self, points_3d: np.ndarray) -> np.ndarray:
        """Project (3,) or (N, 3) world points to (2,) or (N, 2) pixel coordinates (u, v)."""
        return project_with_matrix(self.P, points_3d)


@dataclass
class StereoRig:
    """Calibrated two-camera stereo rig with epipolar geometry utilities."""

    cam1: CameraModel
    cam2: CameraModel

    @property
    def F(self) -> np.ndarray:
        """Compute the Frobenius-normalized (3, 3) fundamental matrix F satisfying x2_h.T @ F @ x1_h = 0."""
        r_21 = self.cam2.R @ self.cam1.R.T
        t_21 = self.cam2.t - r_21 @ self.cam1.t
        essential = _skew(t_21) @ r_21
        k1_inv = np.linalg.inv(self.cam1.K)
        k2_inv = np.linalg.inv(self.cam2.K)
        fundamental = k2_inv.T @ essential @ k1_inv
        f_norm = float(np.linalg.norm(fundamental, ord="fro"))
        if f_norm < 1e-15:
            raise ValueError("Degenerate stereo rig with zero baseline.")
        return fundamental / f_norm

    def epipolar_line_in_cam2(self, pt_cam1: np.ndarray | tuple[float, float]) -> np.ndarray:
        """Return normalized line [a, b, c] with hypot(a, b) == 1 in cam2 induced by pt_cam1."""
        uv1 = np.asarray(pt_cam1, dtype=np.float64)
        if uv1.shape != (2,):
            raise ValueError(f"pt_cam1 must have shape (2,), got {uv1.shape}.")
        x1_h = np.array([uv1[0], uv1[1], 1.0], dtype=np.float64)
        line = self.F @ x1_h
        ab_norm = math.hypot(float(line[0]), float(line[1]))
        if ab_norm < 1e-15:
            raise ValueError("Point coincides with epipole; epipolar line is undefined.")
        return line / ab_norm

    def epipolar_line_in_cam1(self, pt_cam2: np.ndarray | tuple[float, float]) -> np.ndarray:
        """Return normalized line [a, b, c] with hypot(a, b) == 1 in cam1 induced by pt_cam2."""
        uv2 = np.asarray(pt_cam2, dtype=np.float64)
        if uv2.shape != (2,):
            raise ValueError(f"pt_cam2 must have shape (2,), got {uv2.shape}.")
        x2_h = np.array([uv2[0], uv2[1], 1.0], dtype=np.float64)
        line = self.F.T @ x2_h
        ab_norm = math.hypot(float(line[0]), float(line[1]))
        if ab_norm < 1e-15:
            raise ValueError("Point coincides with epipole; epipolar line is undefined.")
        return line / ab_norm

    def symmetric_epipolar_distance(self, pt1: np.ndarray, pt2: np.ndarray) -> float:
        """Return mean perpendicular point-to-epipolar-line distance in pixels across both views."""
        uv1 = np.asarray(pt1, dtype=np.float64)
        uv2 = np.asarray(pt2, dtype=np.float64)
        if uv1.shape != (2,) or uv2.shape != (2,):
            raise ValueError("pt1 and pt2 must both have shape (2,).")
        l2 = self.epipolar_line_in_cam2(uv1)
        l1 = self.epipolar_line_in_cam1(uv2)
        d2 = abs(float(l2[0] * uv2[0] + l2[1] * uv2[1] + l2[2]))
        d1 = abs(float(l1[0] * uv1[0] + l1[1] * uv1[1] + l1[2]))
        return 0.5 * (d1 + d2)


def look_at_extrinsics(
    camera_pos: np.ndarray,
    target: np.ndarray,
    world_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute right-handed OpenCV world-to-camera extrinsics (R, t) with +Z forward and +Y down."""
    pos = np.asarray(camera_pos, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if world_up is None else np.asarray(world_up, dtype=np.float64)
    if pos.shape != (3,) or tgt.shape != (3,) or up.shape != (3,):
        raise ValueError("camera_pos, target, and world_up must have shape (3,).")

    forward = tgt - pos
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-12:
        raise ValueError("camera_pos and target must be distinct.")
    z_cam = forward / forward_norm

    right = np.cross(z_cam, up)
    right_norm = float(np.linalg.norm(right))
    if right_norm < 1e-12:
        raise ValueError("Viewing direction is collinear with world_up.")
    x_cam = right / right_norm

    y_cam = np.cross(z_cam, x_cam)
    y_cam = y_cam / float(np.linalg.norm(y_cam))

    R = np.vstack((x_cam, y_cam, z_cam))
    t = -R @ pos
    return R, t


def calibrate_dlt_3d(points_3d: np.ndarray, points_2d: np.ndarray) -> np.ndarray:
    """Estimate (3, 4) projection matrix P from N >= 6 non-coplanar 3D-2D pairs via normalized DLT."""
    pts_3d = np.asarray(points_3d, dtype=np.float64)
    pts_2d = np.asarray(points_2d, dtype=np.float64)
    if pts_3d.ndim != 2 or pts_3d.shape[1] != 3:
        raise ValueError(f"points_3d must have shape (N, 3), got {pts_3d.shape}.")
    if pts_2d.ndim != 2 or pts_2d.shape[1] != 2:
        raise ValueError(f"points_2d must have shape (N, 2), got {pts_2d.shape}.")
    if pts_3d.shape[0] != pts_2d.shape[0]:
        raise ValueError("points_3d and points_2d must contain the same number of correspondences.")

    n_pts = pts_3d.shape[0]
    if n_pts < 6:
        raise ValueError(f"At least 6 correspondences are required for 3D DLT, got {n_pts}.")

    c_3d = np.mean(pts_3d, axis=0)
    shifted_3d = pts_3d - c_3d
    singular_vals_3d = np.linalg.svd(shifted_3d, compute_uv=False)
    if singular_vals_3d[0] < 1e-12 or singular_vals_3d[2] <= 1e-8 * singular_vals_3d[0]:
        raise ValueError("3D calibration points must be non-coplanar.")

    mean_dist_3d = float(np.mean(np.linalg.norm(shifted_3d, axis=1)))
    scale_3d = math.sqrt(3.0) / mean_dist_3d
    u_3d = np.array(
        [
            [scale_3d, 0.0, 0.0, -scale_3d * c_3d[0]],
            [0.0, scale_3d, 0.0, -scale_3d * c_3d[1]],
            [0.0, 0.0, scale_3d, -scale_3d * c_3d[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    c_2d = np.mean(pts_2d, axis=0)
    shifted_2d = pts_2d - c_2d
    mean_dist_2d = float(np.mean(np.linalg.norm(shifted_2d, axis=1)))
    if mean_dist_2d < 1e-12:
        raise ValueError("2D calibration points are degenerate.")
    scale_2d = math.sqrt(2.0) / mean_dist_2d
    t_2d_inv = np.array(
        [
            [1.0 / scale_2d, 0.0, c_2d[0]],
            [0.0, 1.0 / scale_2d, c_2d[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    x_norm_h = np.hstack((shifted_3d * scale_3d, np.ones((n_pts, 1), dtype=np.float64)))
    uv_norm = shifted_2d * scale_2d

    design = np.zeros((2 * n_pts, 12), dtype=np.float64)
    design[0::2, 0:4] = x_norm_h
    design[0::2, 8:12] = -uv_norm[:, 0:1] * x_norm_h
    design[1::2, 4:8] = x_norm_h
    design[1::2, 8:12] = -uv_norm[:, 1:2] * x_norm_h

    _, _, vt = np.linalg.svd(design)
    p_norm = vt[-1].reshape(3, 4)
    P = t_2d_inv @ p_norm @ u_3d

    p3_norm = float(np.linalg.norm(P[2, :3]))
    if p3_norm < 1e-12:
        raise ValueError("Estimated projection matrix has degenerate third row.")
    P = P / p3_norm

    depths = pts_3d @ P[2, :3] + P[2, 3]
    if float(np.median(depths)) < 0.0:
        P = -P
    return P


def project_with_matrix(P: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    """Project (3,) or (N, 3) 3D points to (2,) or (N, 2) pixels using a (3, 4) projection matrix P."""
    p_mat = np.asarray(P, dtype=np.float64)
    if p_mat.shape != (3, 4):
        raise ValueError(f"P must have shape (3, 4), got {p_mat.shape}.")

    pts = np.asarray(points_3d, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape != (3,):
            raise ValueError(f"Single 3D point must have shape (3,), got {pts.shape}.")
        homog = p_mat[:, :3] @ pts + p_mat[:, 3]
        if abs(float(homog[2])) < 1e-12:
            raise ValueError("Point lies on camera principal plane (w = 0).")
        return homog[:2] / homog[2]

    if pts.ndim == 2 and pts.shape[1] == 3:
        if pts.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float64)
        homog = pts @ p_mat[:, :3].T + p_mat[:, 3]
        if np.any(np.abs(homog[:, 2]) < 1e-12):
            raise ValueError("One or more points lie on camera principal plane (w = 0).")
        return homog[:, :2] / homog[:, 2:3]

    raise ValueError(f"points_3d must have shape (3,) or (N, 3), got {pts.shape}.")


def create_default_stereo_rig(image_size: tuple[int, int] = (800, 600)) -> StereoRig:
    """Construct the default synthetic biomechanics two-camera stereo rig."""
    width, height = int(image_size[0]), int(image_size[1])
    focal = 740.0 * (width / 800.0)
    cx = width / 2.0
    cy = height / 2.0
    K = np.array(
        [
            [focal, 0.0, cx],
            [0.0, focal, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    target = np.array([0.0, 0.0, 0.95], dtype=np.float64)
    pos1 = np.array([-1.65, -2.85, 1.25], dtype=np.float64)
    pos2 = np.array([1.65, -2.70, 1.75], dtype=np.float64)
    r1, t1 = look_at_extrinsics(pos1, target)
    r2, t2 = look_at_extrinsics(pos2, target)

    cam1 = CameraModel(name="cam1", image_size=(width, height), K=K.copy(), R=r1, t=t1)
    cam2 = CameraModel(name="cam2", image_size=(width, height), K=K.copy(), R=r2, t=t2)
    return StereoRig(cam1=cam1, cam2=cam2)


def _camera_to_dict(cam: CameraModel) -> dict[str, Any]:
    """Serialize a CameraModel into a JSON-compatible dictionary."""
    return {
        "name": cam.name,
        "image_size": [int(cam.image_size[0]), int(cam.image_size[1])],
        "K": cam.K.tolist(),
        "R": cam.R.tolist(),
        "t": cam.t.tolist(),
    }


def _camera_from_dict(data: dict[str, Any]) -> CameraModel:
    """Deserialize a CameraModel from a parsed JSON dictionary."""
    return CameraModel(
        name=str(data["name"]),
        image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
        K=np.asarray(data["K"], dtype=np.float64),
        R=np.asarray(data["R"], dtype=np.float64),
        t=np.asarray(data["t"], dtype=np.float64),
    )


def save_stereo_rig(rig: StereoRig, path: str | Path) -> None:
    """Save a StereoRig calibration to a JSON file."""
    payload = {
        "cam1": _camera_to_dict(rig.cam1),
        "cam2": _camera_to_dict(rig.cam2),
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_stereo_rig(path: str | Path) -> StereoRig:
    """Load a StereoRig calibration from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return StereoRig(
        cam1=_camera_from_dict(data["cam1"]),
        cam2=_camera_from_dict(data["cam2"]),
    )
