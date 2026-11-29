from __future__ import annotations

"""Synthetic 3D human motion sequences and calibrated stereo pair rendering."""

import math
from typing import Any

import cv2
import numpy as np

from src.biomechanics import JOINT_GROUPS, JOINT_NAMES, SKELETON_EDGES
from src.calibration import CameraModel, StereoRig
from src.image_processing import MARKER_GROUPS_BGR

MOTION_TYPES: dict[str, str] = {
    "squat": "Athletic Squat",
    "jump": "Vertical Jump",
    "stride": "Running Stride",
}

_STUDIO_BG_BGR: tuple[int, int, int] = (28, 30, 34)
_GRID_BGR: tuple[int, int, int] = (48, 52, 58)
_LIMB_BGR: tuple[int, int, int] = (95, 100, 108)
_MARKER_HIGHLIGHT_BGR: dict[str, tuple[int, int, int]] = {
    "right": (45, 55, 255),
    "left": (255, 215, 35),
    "center": (65, 250, 55),
}


def _unit(vec: list[float] | np.ndarray) -> np.ndarray:
    """Normalize a 3D direction vector to unit length."""
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize zero-length direction vector.")
    return arr / norm


def _build_squat_frame(progress: float) -> dict[str, np.ndarray]:
    """Construct exact-bone-length 15-joint pose for an athletic squat at cycle progress in [0, 1]."""
    phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * progress))
    hip_flex = 0.08 + 0.88 * phase
    shank_tilt = 0.05 + 0.55 * phase
    trunk_lean = 0.04 + 0.30 * phase

    u_thigh_r = _unit([-0.18, -math.sin(hip_flex), -math.cos(hip_flex)])
    u_shank_r = _unit([-0.06, math.sin(shank_tilt), -math.cos(shank_tilt)])
    u_thigh_l = _unit([0.18, -math.sin(hip_flex), -math.cos(hip_flex)])
    u_shank_l = _unit([0.06, math.sin(shank_tilt), -math.cos(shank_tilt)])

    rel_ankle = 0.42 * u_thigh_r + 0.41 * u_shank_r
    pelvis = np.array([0.0, -rel_ankle[1], 0.08 - rel_ankle[2]], dtype=float)
    r_hip = pelvis + np.array([-0.12, 0.0, 0.0], dtype=float)
    l_hip = pelvis + np.array([0.12, 0.0, 0.0], dtype=float)
    r_knee = r_hip + 0.42 * u_thigh_r
    r_ankle = r_knee + 0.41 * u_shank_r
    l_knee = l_hip + 0.42 * u_thigh_l
    l_ankle = l_knee + 0.41 * u_shank_l

    u_trunk = _unit([0.0, -math.sin(trunk_lean), math.cos(trunk_lean)])
    neck = pelvis + 0.50 * u_trunk
    head = neck + 0.22 * _unit([0.0, -math.sin(0.35 * trunk_lean), math.cos(0.35 * trunk_lean)])

    r_shoulder = neck + np.array([-0.20, 0.0, 0.0], dtype=float)
    l_shoulder = neck + np.array([0.20, 0.0, 0.0], dtype=float)

    u_ua_r = _unit([-0.80, -0.10 - 0.15 * phase, -0.58 + 0.35 * phase])
    u_fa_r = _unit([-0.68, -0.12, -0.50 + 1.15 * phase])
    u_ua_l = _unit([0.80, -0.10 - 0.15 * phase, -0.58 + 0.35 * phase])
    u_fa_l = _unit([0.68, -0.12, -0.50 + 1.15 * phase])

    r_elbow = r_shoulder + 0.29 * u_ua_r
    r_wrist = r_elbow + 0.26 * u_fa_r
    l_elbow = l_shoulder + 0.29 * u_ua_l
    l_wrist = l_elbow + 0.26 * u_fa_l

    return {
        "Head": head,
        "Neck": neck,
        "Pelvis": pelvis,
        "R_Shoulder": r_shoulder,
        "R_Elbow": r_elbow,
        "R_Wrist": r_wrist,
        "R_Hip": r_hip,
        "R_Knee": r_knee,
        "R_Ankle": r_ankle,
        "L_Shoulder": l_shoulder,
        "L_Elbow": l_elbow,
        "L_Wrist": l_wrist,
        "L_Hip": l_hip,
        "L_Knee": l_knee,
        "L_Ankle": l_ankle,
    }


def _build_jump_frame(progress: float) -> dict[str, np.ndarray]:
    """Construct exact-bone-length 15-joint pose for a countermovement vertical jump."""
    if progress < 0.30:
        crouch = math.sin(math.pi * (progress / 0.30) * 0.85)
        z_air = 0.0
        arm_alpha = -0.35 * crouch
    elif progress < 0.72:
        u = (progress - 0.30) / 0.42
        crouch = max(0.0, (1.0 - u * 3.5) * math.sin(math.pi * 0.85))
        z_air = 0.24 * 4.0 * u * (1.0 - u)
        arm_alpha = math.sin(math.pi * min(1.0, u * 1.10))
    else:
        u = (progress - 0.72) / 0.28
        crouch = 0.50 * math.sin(math.pi * u)
        z_air = 0.0
        arm_alpha = -0.20 * math.sin(math.pi * u)

    hip_flex = 0.08 + 0.65 * crouch
    shank_tilt = 0.05 + 0.45 * crouch
    trunk_lean = 0.04 + 0.24 * crouch

    u_thigh_r = _unit([-0.18, -math.sin(hip_flex), -math.cos(hip_flex)])
    u_shank_r = _unit([-0.06, math.sin(shank_tilt), -math.cos(shank_tilt)])
    u_thigh_l = _unit([0.18, -math.sin(hip_flex), -math.cos(hip_flex)])
    u_shank_l = _unit([0.06, math.sin(shank_tilt), -math.cos(shank_tilt)])

    rel_ankle = 0.42 * u_thigh_r + 0.41 * u_shank_r
    pelvis = np.array([0.0, -rel_ankle[1], 0.08 + z_air - rel_ankle[2]], dtype=float)
    r_hip = pelvis + np.array([-0.12, 0.0, 0.0], dtype=float)
    l_hip = pelvis + np.array([0.12, 0.0, 0.0], dtype=float)
    r_knee = r_hip + 0.42 * u_thigh_r
    r_ankle = r_knee + 0.41 * u_shank_r
    l_knee = l_hip + 0.42 * u_thigh_l
    l_ankle = l_knee + 0.41 * u_shank_l

    u_trunk = _unit([0.0, -math.sin(trunk_lean), math.cos(trunk_lean)])
    neck = pelvis + 0.50 * u_trunk
    head = neck + 0.22 * _unit([0.0, -math.sin(0.30 * trunk_lean), math.cos(0.30 * trunk_lean)])

    r_shoulder = neck + np.array([-0.20, 0.0, 0.0], dtype=float)
    l_shoulder = neck + np.array([0.20, 0.0, 0.0], dtype=float)

    uz_ua = -0.62 + 1.15 * max(0.0, arm_alpha) - 0.15 * max(0.0, -arm_alpha)
    uz_fa = -0.45 + 1.20 * max(0.0, arm_alpha) - 0.20 * max(0.0, -arm_alpha)
    vy = -0.10 + 0.22 * max(0.0, -arm_alpha)

    u_ua_r = _unit([-0.78, vy, uz_ua])
    u_fa_r = _unit([-0.68, vy - 0.08, uz_fa])
    u_ua_l = _unit([0.78, vy, uz_ua])
    u_fa_l = _unit([0.68, vy - 0.08, uz_fa])

    r_elbow = r_shoulder + 0.29 * u_ua_r
    r_wrist = r_elbow + 0.26 * u_fa_r
    l_elbow = l_shoulder + 0.29 * u_ua_l
    l_wrist = l_elbow + 0.26 * u_fa_l

    return {
        "Head": head,
        "Neck": neck,
        "Pelvis": pelvis,
        "R_Shoulder": r_shoulder,
        "R_Elbow": r_elbow,
        "R_Wrist": r_wrist,
        "R_Hip": r_hip,
        "R_Knee": r_knee,
        "R_Ankle": r_ankle,
        "L_Shoulder": l_shoulder,
        "L_Elbow": l_elbow,
        "L_Wrist": l_wrist,
        "L_Hip": l_hip,
        "L_Knee": l_knee,
        "L_Ankle": l_ankle,
    }


def _build_stride_frame(progress: float) -> dict[str, np.ndarray]:
    """Construct exact-bone-length 15-joint pose for an in-place athletic running stride."""
    phi = 2.0 * math.pi * progress
    bob = 0.028 * math.cos(2.0 * phi)
    pelvis = np.array([0.0, 0.0, 0.89 + bob], dtype=float)

    yaw_pelvis = 0.04 * math.sin(phi)
    hip_r_dir = np.array([-math.cos(yaw_pelvis), -math.sin(yaw_pelvis), 0.0], dtype=float)
    r_hip = pelvis + 0.12 * hip_r_dir
    l_hip = pelvis - 0.12 * hip_r_dir

    sw_r = math.sin(phi)
    sw_l = -math.sin(phi)
    hip_ang_r = 0.25 * sw_r + 0.08
    knee_flex_r = 0.22 + 0.28 * max(0.0, -sw_r) + 0.10 * max(0.0, sw_r)
    shank_ang_r = hip_ang_r - knee_flex_r

    hip_ang_l = 0.25 * sw_l + 0.08
    knee_flex_l = 0.22 + 0.28 * max(0.0, -sw_l) + 0.10 * max(0.0, sw_l)
    shank_ang_l = hip_ang_l - knee_flex_l

    u_thigh_r = _unit([-0.24, -math.sin(hip_ang_r), -math.cos(hip_ang_r)])
    u_shank_r = _unit([-0.14, -math.sin(shank_ang_r), -math.cos(shank_ang_r)])
    u_thigh_l = _unit([0.24, -math.sin(hip_ang_l), -math.cos(hip_ang_l)])
    u_shank_l = _unit([0.14, -math.sin(shank_ang_l), -math.cos(shank_ang_l)])

    r_knee = r_hip + 0.42 * u_thigh_r
    r_ankle = r_knee + 0.41 * u_shank_r
    l_knee = l_hip + 0.42 * u_thigh_l
    l_ankle = l_knee + 0.41 * u_shank_l

    trunk_lean = 0.10
    neck = pelvis + 0.50 * _unit([0.0, -math.sin(trunk_lean), math.cos(trunk_lean)])
    head = neck + 0.22 * _unit([0.0, -math.sin(0.04), math.cos(0.04)])

    yaw_shoulder = -0.05 * math.sin(phi)
    sh_r_dir = np.array([-math.cos(yaw_shoulder), -math.sin(yaw_shoulder), 0.0], dtype=float)
    r_shoulder = neck + 0.20 * sh_r_dir
    l_shoulder = neck - 0.20 * sh_r_dir

    arm_r = -0.35 * sw_r
    arm_l = -0.35 * sw_l
    u_ua_r = _unit([-0.78, -0.45 * arm_r, -0.62])
    u_fa_r = _unit([-0.68, -0.15 - 0.35 * arm_r, 0.35 + 0.30 * arm_r])
    u_ua_l = _unit([0.78, -0.45 * arm_l, -0.62])
    u_fa_l = _unit([0.68, -0.15 - 0.35 * arm_l, 0.35 + 0.30 * arm_l])

    r_elbow = r_shoulder + 0.29 * u_ua_r
    r_wrist = r_elbow + 0.26 * u_fa_r
    l_elbow = l_shoulder + 0.29 * u_ua_l
    l_wrist = l_elbow + 0.26 * u_fa_l

    return {
        "Head": head,
        "Neck": neck,
        "Pelvis": pelvis,
        "R_Shoulder": r_shoulder,
        "R_Elbow": r_elbow,
        "R_Wrist": r_wrist,
        "R_Hip": r_hip,
        "R_Knee": r_knee,
        "R_Ankle": r_ankle,
        "L_Shoulder": l_shoulder,
        "L_Elbow": l_elbow,
        "L_Wrist": l_wrist,
        "L_Hip": l_hip,
        "L_Knee": l_knee,
        "L_Ankle": l_ankle,
    }


def generate_motion_sequence_3d(
    motion: str = "squat",
    num_frames: int = 45,
    fps: float = 30.0,
) -> list[dict[str, np.ndarray]]:
    """Generate a sequence of 3D 15-joint poses with exact canonical bone lengths."""
    if motion not in MOTION_TYPES:
        raise ValueError(f"Unsupported motion '{motion}'. Expected one of {sorted(MOTION_TYPES)}.")
    if num_frames < 1:
        raise ValueError("num_frames must be at least 1.")
    if fps <= 0.0:
        raise ValueError("fps must be strictly positive.")

    builders = {
        "squat": _build_squat_frame,
        "jump": _build_jump_frame,
        "stride": _build_stride_frame,
    }
    builder = builders[motion]

    frames: list[dict[str, np.ndarray]] = []
    denom = float(max(1, num_frames - 1))
    for idx in range(num_frames):
        progress = idx / denom if num_frames > 1 else 0.0
        pose = builder(progress)
        frames.append({j: pose[j].copy() for j in JOINT_NAMES})
    return frames


def _draw_floor_grid(img: np.ndarray, cam: CameraModel) -> None:
    """Project and draw a low-saturation 3D perspective studio floor grid at Z = 0."""
    coords = np.linspace(-1.2, 1.2, 9)
    samples = np.linspace(-1.2, 1.2, 17)

    lines_3d: list[np.ndarray] = []
    for x_val in coords:
        lines_3d.append(np.column_stack([np.full_like(samples, x_val), samples, np.zeros_like(samples)]))
    for y_val in coords:
        lines_3d.append(np.column_stack([samples, np.full_like(samples, y_val), np.zeros_like(samples)]))

    for pts_3d in lines_3d:
        cam_pts = np.asarray(cam.world_to_camera(pts_3d), dtype=float)
        uv_pts = np.asarray(cam.project(pts_3d), dtype=float)
        for k in range(len(pts_3d) - 1):
            if cam_pts[k, 2] > 0.20 and cam_pts[k + 1, 2] > 0.20:
                p1 = (int(round(uv_pts[k, 0])), int(round(uv_pts[k, 1])))
                p2 = (int(round(uv_pts[k + 1, 0])), int(round(uv_pts[k + 1, 1])))
                cv2.line(img, p1, p2, _GRID_BGR, 1, lineType=cv2.LINE_AA)


def _render_single_camera(
    cam: CameraModel,
    joints_3d: dict[str, np.ndarray],
    noise_std: float,
    marker_radius_px: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render floor grid, neutral skeleton limbs, sensor noise, and sub-pixel colored markers."""
    width, height = int(cam.image_size[0]), int(cam.image_size[1])
    img = np.full((height, width, 3), _STUDIO_BG_BGR, dtype=np.uint8)

    _draw_floor_grid(img, cam)

    present_names = [j for j in JOINT_NAMES if j in joints_3d]
    if not present_names:
        if noise_std > 0.0:
            noisy = img.astype(np.float32) + rng.normal(0.0, float(noise_std), size=img.shape)
            img = np.clip(noisy, 0.0, 255.0).astype(np.uint8)
        return img

    pts_world = np.array([np.asarray(joints_3d[j], dtype=float) for j in present_names], dtype=float)
    pts_cam = np.asarray(cam.world_to_camera(pts_world), dtype=float).reshape(-1, 3)
    pts_uv = np.asarray(cam.project(pts_world), dtype=float).reshape(-1, 2)
    name_to_idx = {name: idx for idx, name in enumerate(present_names)}

    shift = 4
    scale = 1 << shift
    radius = max(2, int(marker_radius_px))
    inner_radius = max(1, radius // 2)

    for j_a, j_b in SKELETON_EDGES:
        if j_a in name_to_idx and j_b in name_to_idx:
            ia, ib = name_to_idx[j_a], name_to_idx[j_b]
            if pts_cam[ia, 2] > 0.15 and pts_cam[ib, 2] > 0.15:
                pa = (int(round(pts_uv[ia, 0] * scale)), int(round(pts_uv[ia, 1] * scale)))
                pb = (int(round(pts_uv[ib, 0] * scale)), int(round(pts_uv[ib, 1] * scale)))
                cv2.line(img, pa, pb, _LIMB_BGR, 3, lineType=cv2.LINE_AA, shift=shift)

    for idx in range(len(present_names)):
        if pts_cam[idx, 2] > 0.15:
            center_sub = (int(round(pts_uv[idx, 0] * scale)), int(round(pts_uv[idx, 1] * scale)))
            cv2.circle(img, center_sub, (radius + 2) * scale, _STUDIO_BG_BGR, -1, lineType=cv2.LINE_AA, shift=shift)

    depth_order = np.argsort(-pts_cam[:, 2])
    for idx in depth_order:
        if pts_cam[idx, 2] <= 0.15:
            continue
        joint_name = present_names[int(idx)]
        group = JOINT_GROUPS[joint_name]
        outer_bgr = MARKER_GROUPS_BGR[group]
        inner_bgr = _MARKER_HIGHLIGHT_BGR[group]
        center_sub = (int(round(pts_uv[idx, 0] * scale)), int(round(pts_uv[idx, 1] * scale)))
        cv2.circle(img, center_sub, radius * scale, outer_bgr, -1, lineType=cv2.LINE_AA, shift=shift)
        cv2.circle(img, center_sub, inner_radius * scale, inner_bgr, -1, lineType=cv2.LINE_AA, shift=shift)

    if noise_std > 0.0:
        noisy = img.astype(np.float32) + rng.normal(0.0, float(noise_std), size=img.shape)
        img = np.clip(noisy, 0.0, 255.0).astype(np.uint8)

    return img


def render_stereo_pair(
    rig: StereoRig,
    joints_3d: dict[str, np.ndarray],
    noise_std: float = 2.0,
    marker_radius_px: int = 7,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render synchronized left/right studio camera views of a 3D 15-joint pose."""
    rng = np.random.default_rng(seed)
    img_cam1 = _render_single_camera(rig.cam1, joints_3d, noise_std, marker_radius_px, rng)
    img_cam2 = _render_single_camera(rig.cam2, joints_3d, noise_std, marker_radius_px, rng)
    return img_cam1, img_cam2
