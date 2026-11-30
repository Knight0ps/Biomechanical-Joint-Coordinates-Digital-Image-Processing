from __future__ import annotations

"""Self-contained unit tests for 2D marker detection, 3D biomechanics, and synthetic motions."""

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.biomechanics import (
    ANATOMICAL_BONE_LENGTHS,
    JOINT_ANGLE_DEFINITIONS,
    JOINT_GROUPS,
    JOINT_NAMES,
    WINTER_SEGMENT_PARAMS,
    compute_all_joint_angles,
    compute_center_of_mass,
    compute_joint_angle_deg,
    compute_reconstruction_rmse_mm,
    export_coordinates_csv,
    label_anatomical_joints,
    smooth_trajectories,
)
from src.image_processing import MARKER_GROUPS_BGR, MarkerDetectionResult, detect_joint_markers
from src.synthetic_dataset import MOTION_TYPES, generate_motion_sequence_3d, render_stereo_pair


@dataclass
class _PinholeCameraStub:
    """Minimal pinhole camera stub matching the peer CameraModel interface for isolated testing."""

    position: np.ndarray
    look_at: np.ndarray
    focal_px: float = 700.0
    image_size: tuple[int, int] = (800, 600)

    def _rotation(self) -> np.ndarray:
        forward = self.look_at - self.position
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=float))
        right = right / np.linalg.norm(right)
        down = np.cross(forward, right)
        return np.vstack([right, down, forward])

    def world_to_camera(self, points_3d: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_3d, dtype=float)
        rot = self._rotation()
        if pts.ndim == 1:
            return rot @ (pts - self.position)
        return (pts - self.position) @ rot.T

    def project(self, points_3d: np.ndarray) -> np.ndarray:
        cam_pts = self.world_to_camera(points_3d)
        cx, cy = self.image_size[0] * 0.5, self.image_size[1] * 0.5
        if cam_pts.ndim == 1:
            return np.array(
                [self.focal_px * cam_pts[0] / cam_pts[2] + cx, self.focal_px * cam_pts[1] / cam_pts[2] + cy],
                dtype=float,
            )
        return np.column_stack(
            [
                self.focal_px * cam_pts[:, 0] / cam_pts[:, 2] + cx,
                self.focal_px * cam_pts[:, 1] / cam_pts[:, 2] + cy,
            ]
        )


@dataclass
class _StereoRigStub:
    """Minimal stereo rig stub matching the peer StereoRig interface."""

    cam1: _PinholeCameraStub
    cam2: _PinholeCameraStub


def _make_default_rig_stub() -> _StereoRigStub:
    target = np.array([0.0, 0.0, 0.95], dtype=float)
    return _StereoRigStub(
        cam1=_PinholeCameraStub(np.array([-1.65, -2.85, 1.25], dtype=float), target),
        cam2=_PinholeCameraStub(np.array([1.65, -2.70, 1.75], dtype=float), target),
    )


def test_detect_joint_markers_subpixel_and_groups() -> None:
    """Verify sub-pixel accuracy (< 0.5 px) across all three color groups including red wraparound."""
    img = np.full((320, 420, 3), (28, 30, 34), dtype=np.uint8)
    shift = 4
    scale = 1 << shift

    wrap_red_hsv = np.uint8([[[175, 225, 235]]])
    wrap_red_bgr = tuple(int(c) for c in cv2.cvtColor(wrap_red_hsv, cv2.COLOR_HSV2BGR)[0, 0])

    ground_truth = [
        ("right", (75.25, 82.75), MARKER_GROUPS_BGR["right"]),
        ("right", (165.60, 95.30), wrap_red_bgr),
        ("left", (260.35, 150.65), MARKER_GROUPS_BGR["left"]),
        ("center", (340.80, 235.20), MARKER_GROUPS_BGR["center"]),
    ]

    for _, (u, v), bgr in ground_truth:
        center_sub = (int(round(u * scale)), int(round(v * scale)))
        cv2.circle(img, center_sub, 8 * scale, bgr, -1, lineType=cv2.LINE_AA, shift=shift)

    res = detect_joint_markers(img)
    assert isinstance(res, MarkerDetectionResult)
    assert res.hsv_mask.shape == (320, 420)
    assert res.cleaned_mask.shape == (320, 420)
    assert res.annotated_bgr.shape == (320, 420, 3)
    assert len(res.detections) == 4

    for expected_group, (gt_u, gt_v), _ in ground_truth:
        group_matches = [d for d in res.detections if d["group"] == expected_group]
        dists = [float(np.hypot(d["uv"][0] - gt_u, d["uv"][1] - gt_v)) for d in group_matches]
        assert min(dists) < 0.50


def test_detect_joint_markers_noise_rejection_and_morphology() -> None:
    """Verify rejection of neutral clutter, salt-and-pepper specks, streaks, and closing of pinholes."""
    img = np.full((300, 360, 3), (28, 30, 34), dtype=np.uint8)

    cv2.line(img, (10, 20), (340, 20), (95, 100, 108), 4, lineType=cv2.LINE_AA)
    cv2.circle(img, (60, 220), 10, (120, 122, 125), -1, lineType=cv2.LINE_AA)

    for su, sv in [(30, 60), (45, 75), (80, 55), (110, 90)]:
        img[sv, su] = MARKER_GROUPS_BGR["right"]

    cv2.line(img, (180, 240), (290, 242), MARKER_GROUPS_BGR["left"], 2)

    cv2.circle(img, (200, 120), 9, MARKER_GROUPS_BGR["center"], -1, lineType=cv2.LINE_AA)
    img[120, 200] = (28, 30, 34)

    res = detect_joint_markers(img)
    assert len(res.detections) == 1
    det = res.detections[0]
    assert det["group"] == "center"
    assert float(np.hypot(det["uv"][0] - 200.0, det["uv"][1] - 120.0)) < 0.50
    assert det["circularity"] >= 0.40


def test_detect_joint_markers_invalid_input() -> None:
    """Reject empty or non-3-channel image inputs with ValueError."""
    with pytest.raises(ValueError):
        detect_joint_markers(np.zeros((100, 100), dtype=np.uint8))


def test_compute_joint_angle_deg_and_all_angles() -> None:
    """Verify 3D interior joint angle geometry across canonical and general poses."""
    origin = np.array([0.0, 0.0, 0.0])
    assert pytest.approx(compute_joint_angle_deg(np.array([0.0, 0.0, 1.0]), origin, np.array([0.0, 0.0, -1.0]))) == 180.0
    assert pytest.approx(compute_joint_angle_deg(np.array([1.0, 0.0, 0.0]), origin, np.array([0.0, 1.0, 0.0]))) == 90.0
    assert pytest.approx(compute_joint_angle_deg(np.array([1.0, 0.0, 0.0]), origin, np.array([0.5, np.sqrt(3) / 2, 0.0]))) == 60.0
    assert pytest.approx(compute_joint_angle_deg(np.array([2.0, 0.0, 0.0]), origin, np.array([0.5, 0.0, 0.0]))) == 0.0

    with pytest.raises(ValueError):
        compute_joint_angle_deg(origin, origin, np.array([1.0, 0.0, 0.0]))

    squat_seq = generate_motion_sequence_3d("squat", num_frames=21)
    top_angles = compute_all_joint_angles(squat_seq[0])
    bottom_angles = compute_all_joint_angles(squat_seq[10])
    assert set(top_angles.keys()) == set(JOINT_ANGLE_DEFINITIONS.keys())
    assert bottom_angles["R_Knee"] < top_angles["R_Knee"] - 40.0
    assert bottom_angles["L_Knee"] < top_angles["L_Knee"] - 40.0


def test_label_anatomical_joints_single_frame_and_temporal() -> None:
    """Verify exact 15-joint permutation labeling for shuffled poses including overhead jump frames."""
    rng = np.random.default_rng(7)
    for motion in ("squat", "jump", "stride"):
        seq = generate_motion_sequence_3d(motion, num_frames=19)
        prev_labeled: dict[str, np.ndarray] | None = None
        for fi, gt_pose in enumerate(seq):
            order = rng.permutation(len(JOINT_NAMES))
            shuffled_markers = [
                {
                    "point_3d": gt_pose[JOINT_NAMES[idx]].copy(),
                    "group": JOINT_GROUPS[JOINT_NAMES[idx]],
                    "reproj_error": 0.10 + 0.01 * idx,
                }
                for idx in order
            ]

            single_labeled, single_errs = label_anatomical_joints(shuffled_markers, prev_joints_3d=None)
            assert list(single_labeled.keys()) == JOINT_NAMES
            for j_idx, j_name in enumerate(JOINT_NAMES):
                assert np.allclose(single_labeled[j_name], gt_pose[j_name], atol=1e-9)
                assert pytest.approx(single_errs[j_name]) == 0.10 + 0.01 * j_idx

            if prev_labeled is not None:
                tracked, _ = label_anatomical_joints(shuffled_markers, prev_joints_3d=prev_labeled)
                for j_name in JOINT_NAMES:
                    assert np.allclose(tracked[j_name], gt_pose[j_name], atol=1e-9)
            prev_labeled = single_labeled


def test_center_of_mass_and_rmse() -> None:
    """Verify Winter anthropometric mass sum, symmetry, translation equivariance, and RMSE in mm."""
    total_mass = sum(item[2] for item in WINTER_SEGMENT_PARAMS)
    assert pytest.approx(total_mass, abs=1e-9) == 1.0

    pose = generate_motion_sequence_3d("squat", num_frames=5)[2]
    com = compute_center_of_mass(pose)
    assert abs(float(com[0])) < 1e-12
    assert 0.40 < float(com[2]) < 1.30

    shift = np.array([0.35, -0.20, 0.15])
    shifted_pose = {k: v + shift for k, v in pose.items()}
    assert np.allclose(compute_center_of_mass(shifted_pose), com + shift, atol=1e-12)

    perturbed = {k: v + np.array([0.003, -0.004, 0.0]) for k, v in pose.items()}
    assert pytest.approx(compute_reconstruction_rmse_mm(perturbed, pose), rel=1e-9) == 5.0


def test_smooth_trajectories_and_csv_export(tmp_path: Path) -> None:
    """Verify reflected-padding binomial smoothing variance reduction and CSV export schema."""
    base_pose = generate_motion_sequence_3d("squat", num_frames=1)[0]
    const_frames = [{k: v.copy() for k, v in base_pose.items()} for _ in range(12)]
    smoothed_const = smooth_trajectories(const_frames, window=5)
    for frame in smoothed_const:
        for k in JOINT_NAMES:
            assert np.allclose(frame[k], base_pose[k], atol=1e-12)

    rng = np.random.default_rng(123)
    clean_seq = generate_motion_sequence_3d("squat", num_frames=25)
    noisy_seq = [
        {k: v + rng.normal(0.0, 0.015, size=3) for k, v in frame.items()}
        for frame in clean_seq
    ]
    smoothed_seq = smooth_trajectories(noisy_seq, window=5)

    raw_rmse = np.mean([compute_reconstruction_rmse_mm(n, c) for n, c in zip(noisy_seq, clean_seq)])
    smooth_rmse = np.mean([compute_reconstruction_rmse_mm(s, c) for s, c in zip(smoothed_seq, clean_seq)])
    assert smooth_rmse < raw_rmse * 0.65

    csv_path = tmp_path / "exports" / "coords.csv"
    reproj = [{j: 0.25 for j in JOINT_NAMES} for _ in range(3)]
    export_coordinates_csv(csv_path, clean_seq[:3], reproj_errors=reproj, fps=30.0)
    assert csv_path.is_file()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 3 * (len(JOINT_NAMES) + 1)
    first = rows[0]
    assert list(first.keys()) == [
        "frame",
        "time_s",
        "joint",
        "X_m",
        "Y_m",
        "Z_m",
        "X_mm",
        "Y_mm",
        "Z_mm",
        "reproj_error_px",
    ]
    assert pytest.approx(float(first["Z_m"]) * 1000.0, abs=1e-2) == float(first["Z_mm"])


def test_synthetic_dataset_visibility_and_rendering() -> None:
    """Verify exact bone lengths, >= 16 px 2D separation, and 15-marker sub-pixel detection."""
    rig = _make_default_rig_stub()
    for motion in MOTION_TYPES:
        seq = generate_motion_sequence_3d(motion=motion, num_frames=20, fps=30.0)
        for fi, pose in enumerate(seq):
            assert pose["R_Shoulder"][0] < 0.0 < pose["L_Shoulder"][0]
            assert pose["R_Hip"][0] < 0.0 < pose["L_Hip"][0]
            for (j_a, j_b), target_len in ANATOMICAL_BONE_LENGTHS.items():
                actual_len = float(np.linalg.norm(pose[j_a] - pose[j_b]))
                assert pytest.approx(actual_len, abs=1e-9) == target_len

            pts = np.array([pose[j] for j in JOINT_NAMES], dtype=float)
            for cam in (rig.cam1, rig.cam2):
                uv = cam.project(pts)
                dmat = np.linalg.norm(uv[:, None, :] - uv[None, :, :], axis=-1)
                np.fill_diagonal(dmat, np.inf)
                assert float(np.min(dmat)) >= 16.0

            if fi in (0, 10, 19):
                img1, img2 = render_stereo_pair(rig, pose, noise_std=2.0, marker_radius_px=7, seed=fi)
                for cam, img in ((rig.cam1, img1), (rig.cam2, img2)):
                    det_res = detect_joint_markers(img)
                    assert len(det_res.detections) == 15
                    for j_name in JOINT_NAMES:
                        gt_uv = cam.project(pose[j_name])
                        grp_uvs = [d["uv"] for d in det_res.detections if d["group"] == JOINT_GROUPS[j_name]]
                        assert min(float(np.linalg.norm(u - gt_uv)) for u in grp_uvs) < 0.50
