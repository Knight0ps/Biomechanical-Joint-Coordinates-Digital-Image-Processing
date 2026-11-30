from __future__ import annotations

"""End-to-end integration tests for calibrated stereo 3D biomechanical reconstruction."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.biomechanics import (
    ANATOMICAL_BONE_LENGTHS,
    JOINT_ANGLE_DEFINITIONS,
    JOINT_NAMES,
    compute_all_joint_angles,
    compute_center_of_mass,
    compute_reconstruction_rmse_mm,
    export_coordinates_csv,
    label_anatomical_joints,
    smooth_trajectories,
)
from src.calibration import (
    StereoRig,
    calibrate_dlt_3d,
    create_default_stereo_rig,
    load_stereo_rig,
)
from src.image_processing import detect_joint_markers
from src.synthetic_dataset import generate_motion_sequence_3d, render_stereo_pair
from src.triangulation import match_stereo_detections, triangulate_point_svd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"


def _reconstruct_sequence_blind(
    rig: StereoRig,
    ground_truth_seq: list[dict[str, np.ndarray]],
    noise_std: float = 2.5,
    base_seed: int = 500,
    smooth_window: int = 5,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], list[dict[str, float]]]:
    """Render noisy stereo pairs and reconstruct 3D joint trajectories without ground-truth hints."""
    raw_frames: list[dict[str, np.ndarray]] = []
    reproj_frames: list[dict[str, float]] = []
    prev_joints: dict[str, np.ndarray] | None = None

    for frame_idx, gt_pose in enumerate(ground_truth_seq):
        img1, img2 = render_stereo_pair(
            rig,
            gt_pose,
            noise_std=noise_std,
            seed=base_seed + frame_idx,
        )
        det1 = detect_joint_markers(img1)
        det2 = detect_joint_markers(img2)
        matched = match_stereo_detections(rig, det1.detections, det2.detections)
        joints_3d, reproj_errs = label_anatomical_joints(matched, prev_joints_3d=prev_joints)

        raw_frames.append(joints_3d)
        reproj_frames.append(reproj_errs)
        prev_joints = joints_3d

    smoothed_frames = smooth_trajectories(raw_frames, window=smooth_window)
    return raw_frames, smoothed_frames, reproj_frames


@pytest.mark.parametrize(
    ("motion", "seed_offset"),
    [
        ("squat", 1000),
        ("jump", 2000),
        ("stride", 3000),
    ],
)
def test_blind_end_to_end_stereo_pipeline_across_motions(motion: str, seed_offset: int) -> None:
    """Verify 15/15 joint recovery and < 2.5 mm 3D RMSE across squat, jump, and stride sequences."""
    rig = create_default_stereo_rig()
    num_frames = 45
    gt_seq = generate_motion_sequence_3d(motion=motion, num_frames=num_frames, fps=30.0)

    raw_seq, smoothed_seq, reproj_seq = _reconstruct_sequence_blind(
        rig,
        gt_seq,
        noise_std=2.5,
        base_seed=seed_offset,
        smooth_window=5,
    )

    assert len(raw_seq) == num_frames
    assert len(smoothed_seq) == num_frames
    assert len(reproj_seq) == num_frames

    raw_rmses_mm: list[float] = []
    for frame_idx in range(num_frames):
        raw_pose = raw_seq[frame_idx]
        smooth_pose = smoothed_seq[frame_idx]
        frame_errs = reproj_seq[frame_idx]
        gt_pose = gt_seq[frame_idx]

        assert list(raw_pose.keys()) == JOINT_NAMES
        assert set(smooth_pose.keys()) == set(JOINT_NAMES)
        assert max(frame_errs.values()) < 1.0

        for joint_name in JOINT_NAMES:
            assert raw_pose[joint_name].shape == (3,)
            assert smooth_pose[joint_name].shape == (3,)
            assert np.all(np.isfinite(raw_pose[joint_name]))
            assert np.all(np.isfinite(smooth_pose[joint_name]))

        for (j_a, j_b), expected_len in ANATOMICAL_BONE_LENGTHS.items():
            rec_len = float(np.linalg.norm(raw_pose[j_a] - raw_pose[j_b]))
            assert abs(rec_len - expected_len) < 0.005

        raw_rmses_mm.append(compute_reconstruction_rmse_mm(raw_pose, gt_pose))

    mean_raw_rmse_mm = float(np.mean(raw_rmses_mm))
    assert mean_raw_rmse_mm < 2.5
    assert float(np.max(raw_rmses_mm)) < 2.5

    gt_filtered = smooth_trajectories(gt_seq, window=5)
    filtered_noise_rmse_mm = float(
        np.mean([compute_reconstruction_rmse_mm(s, g) for s, g in zip(smoothed_seq, gt_filtered)])
    )
    assert filtered_noise_rmse_mm < mean_raw_rmse_mm

    if motion in ("squat", "stride"):
        mean_smoothed_rmse_mm = float(
            np.mean([compute_reconstruction_rmse_mm(s, g) for s, g in zip(smoothed_seq, gt_seq)])
        )
        assert mean_smoothed_rmse_mm < 2.5


def test_squat_flexion_angles_com_and_csv_export(tmp_path: Path) -> None:
    """Verify knee/hip flexion drop at peak squat, CoM descent, and end-to-end CSV export."""
    rig = create_default_stereo_rig()
    gt_seq = generate_motion_sequence_3d("squat", num_frames=45, fps=30.0)
    raw_seq, smoothed_seq, reproj_seq = _reconstruct_sequence_blind(
        rig,
        gt_seq,
        noise_std=2.5,
        base_seed=4100,
        smooth_window=5,
    )

    for seq in (raw_seq, smoothed_seq):
        start_angles = compute_all_joint_angles(seq[0])
        peak_angles = compute_all_joint_angles(seq[22])
        end_angles = compute_all_joint_angles(seq[-1])

        assert set(start_angles.keys()) == set(JOINT_ANGLE_DEFINITIONS.keys())
        assert set(peak_angles.keys()) == set(JOINT_ANGLE_DEFINITIONS.keys())

        assert start_angles["R_Knee"] > 160.0
        assert start_angles["L_Knee"] > 160.0
        assert peak_angles["R_Knee"] < 105.0
        assert peak_angles["L_Knee"] < 105.0
        assert end_angles["R_Knee"] > 160.0

        assert start_angles["R_Hip"] - peak_angles["R_Hip"] > 45.0
        assert start_angles["L_Hip"] - peak_angles["L_Hip"] > 45.0
        assert abs(peak_angles["R_Knee"] - peak_angles["L_Knee"]) < 2.0
        assert abs(peak_angles["R_Hip"] - peak_angles["L_Hip"]) < 2.0

    com_start = compute_center_of_mass(smoothed_seq[0])
    com_peak = compute_center_of_mass(smoothed_seq[22])
    com_end = compute_center_of_mass(smoothed_seq[-1])
    assert float(com_start[2] - com_peak[2]) > 0.15
    assert abs(float(com_start[2] - com_end[2])) < 0.01

    csv_path = tmp_path / "squat_3d_reconstruction.csv"
    export_coordinates_csv(csv_path, smoothed_seq, reproj_errors=reproj_seq, fps=30.0)
    assert csv_path.is_file()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 45 * (len(JOINT_NAMES) + 1)


def test_jump_and_stride_kinematic_signatures() -> None:
    """Verify flight-phase CoM elevation in jump and contralateral ankle alternation in stride."""
    rig = create_default_stereo_rig()

    jump_gt = generate_motion_sequence_3d("jump", num_frames=35, fps=30.0)
    jump_raw, _, _ = _reconstruct_sequence_blind(rig, jump_gt, noise_std=2.5, base_seed=5100)
    jump_com_z = [float(compute_center_of_mass(pose)[2]) for pose in jump_raw]
    assert max(jump_com_z) - jump_com_z[0] > 0.18
    apex_idx = int(np.argmax(jump_com_z))
    assert float(jump_raw[apex_idx]["R_Ankle"][2]) > 0.20
    assert float(jump_raw[apex_idx]["L_Ankle"][2]) > 0.20

    stride_gt = generate_motion_sequence_3d("stride", num_frames=35, fps=30.0)
    stride_raw, _, _ = _reconstruct_sequence_blind(rig, stride_gt, noise_std=2.5, base_seed=6100)
    ankle_dy = [float(pose["R_Ankle"][1] - pose["L_Ankle"][1]) for pose in stride_raw]
    assert min(ankle_dy) < -0.10
    assert max(ankle_dy) > 0.10


def test_dlt_calibration_to_3d_pose_reconstruction() -> None:
    """Verify normalized 3D DLT camera calibration paired with blind 2D marker detection."""
    rig = create_default_stereo_rig()
    xs = np.linspace(-0.7, 0.7, 3)
    ys = np.linspace(-0.7, 0.7, 3)
    zs = np.linspace(0.2, 1.7, 3)
    calib_pts_3d = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)

    p1_dlt = calibrate_dlt_3d(calib_pts_3d, rig.cam1.project(calib_pts_3d))
    p2_dlt = calibrate_dlt_3d(calib_pts_3d, rig.cam2.project(calib_pts_3d))

    gt_pose = generate_motion_sequence_3d("squat", num_frames=45)[15]
    img1, img2 = render_stereo_pair(rig, gt_pose, noise_std=2.0, seed=77)
    dets1 = detect_joint_markers(img1).detections
    dets2 = detect_joint_markers(img2).detections
    matched = match_stereo_detections(rig, dets1, dets2)
    assert len(matched) == 15

    dlt_markers = []
    for item in matched:
        pt_3d, reproj_err = triangulate_point_svd(p1_dlt, p2_dlt, item["uv1"], item["uv2"])
        dlt_markers.append(
            {
                "point_3d": pt_3d,
                "group": item["group"],
                "reproj_error": reproj_err,
            }
        )

    joints_3d, _ = label_anatomical_joints(dlt_markers, prev_joints_3d=None)
    assert list(joints_3d.keys()) == JOINT_NAMES
    assert compute_reconstruction_rmse_mm(joints_3d, gt_pose) < 2.5


def test_sample_data_assets_load_and_reconstruct_all_joints() -> None:
    """Verify loading sample_data calibration JSON and PNG pair and reconstructing all 15 joints."""
    calib_path = SAMPLE_DATA_DIR / "stereo_calibration.json"
    cam1_path = SAMPLE_DATA_DIR / "cam1_sample.png"
    cam2_path = SAMPLE_DATA_DIR / "cam2_sample.png"

    assert calib_path.is_file()
    assert cam1_path.is_file()
    assert cam2_path.is_file()

    rig = load_stereo_rig(calib_path)
    img1 = cv2.imread(str(cam1_path), cv2.IMREAD_COLOR)
    img2 = cv2.imread(str(cam2_path), cv2.IMREAD_COLOR)

    assert img1 is not None
    assert img2 is not None
    assert (img1.shape[1], img1.shape[0]) == rig.cam1.image_size
    assert (img2.shape[1], img2.shape[0]) == rig.cam2.image_size

    det1 = detect_joint_markers(img1)
    det2 = detect_joint_markers(img2)
    assert len(det1.detections) == 15
    assert len(det2.detections) == 15

    matched = match_stereo_detections(rig, det1.detections, det2.detections)
    assert len(matched) == 15

    joints_3d, reproj_errors = label_anatomical_joints(matched, prev_joints_3d=None)
    assert list(joints_3d.keys()) == JOINT_NAMES
    assert max(reproj_errors.values()) < 0.5

    expected_pose = generate_motion_sequence_3d("squat", num_frames=45)[22]
    rmse_mm = compute_reconstruction_rmse_mm(joints_3d, expected_pose)
    assert rmse_mm < 2.5

    angles = compute_all_joint_angles(joints_3d)
    assert angles["R_Knee"] < 105.0
    assert angles["L_Knee"] < 105.0
    com = compute_center_of_mass(joints_3d)
    assert com.shape == (3,)
    assert np.all(np.isfinite(com))
