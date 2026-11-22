from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.calibration import (
    CameraModel,
    StereoRig,
    calibrate_dlt_3d,
    create_default_stereo_rig,
    load_stereo_rig,
    look_at_extrinsics,
    project_with_matrix,
    save_stereo_rig,
)
from src.triangulation import (
    match_stereo_detections,
    triangulate_point_svd,
    triangulate_points,
)


def test_look_at_extrinsics_right_handed_and_center_recovery() -> None:
    """Verify SO(3) right-handedness, optical axis orientation, and camera center recovery."""
    rig = create_default_stereo_rig(image_size=(800, 600))
    expected_centers = [
        np.array([-1.65, -2.85, 1.25], dtype=np.float64),
        np.array([1.65, -2.70, 1.75], dtype=np.float64),
    ]
    target = np.array([0.0, 0.0, 0.95], dtype=np.float64)

    for cam, expected_pos in zip((rig.cam1, rig.cam2), expected_centers):
        np.testing.assert_allclose(cam.R @ cam.R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(cam.R) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(cam.center, expected_pos, atol=1e-12)

        target_cam = cam.world_to_camera(target)
        expected_dist = float(np.linalg.norm(target - expected_pos))
        np.testing.assert_allclose(target_cam, np.array([0.0, 0.0, expected_dist]), atol=1e-12)

        uv_target = cam.project(target)
        np.testing.assert_allclose(uv_target, np.array([400.0, 300.0]), atol=1e-10)

        uv_above = cam.project(target + np.array([0.0, 0.0, 0.25]))
        assert uv_above[1] < uv_target[1]

        right_world = cam.R[0]
        uv_right = cam.project(target + 0.25 * right_world)
        assert uv_right[0] > uv_target[0]


def test_camera_projection_single_and_batch() -> None:
    """Verify single-point and batch world-to-camera transformations and pixel projections."""
    rig = create_default_stereo_rig()
    rng = np.random.default_rng(101)
    pts_3d = rng.uniform(low=[-0.8, -0.8, 0.2], high=[0.8, 0.8, 1.8], size=(25, 3))

    batch_cam = rig.cam1.world_to_camera(pts_3d)
    batch_uv = rig.cam1.project(pts_3d)
    assert batch_cam.shape == (25, 3)
    assert batch_uv.shape == (25, 2)

    for idx in range(pts_3d.shape[0]):
        np.testing.assert_allclose(rig.cam1.world_to_camera(pts_3d[idx]), batch_cam[idx], atol=1e-12)
        np.testing.assert_allclose(rig.cam1.project(pts_3d[idx]), batch_uv[idx], atol=1e-12)
        np.testing.assert_allclose(project_with_matrix(rig.cam1.P, pts_3d[idx]), batch_uv[idx], atol=1e-12)

    empty_uv = project_with_matrix(rig.cam1.P, np.empty((0, 3), dtype=np.float64))
    assert empty_uv.shape == (0, 2)


def test_fundamental_matrix_and_epipolar_geometry() -> None:
    """Verify x2_h.T @ F @ x1_h = 0, normalized epipolar lines, and symmetric epipolar distance."""
    rig = create_default_stereo_rig()
    F = rig.F
    assert F.shape == (3, 3)
    assert np.linalg.norm(F, ord="fro") == pytest.approx(1.0, abs=1e-12)
    assert abs(float(np.linalg.det(F))) < 1e-12

    rng = np.random.default_rng(202)
    pts_3d = rng.uniform(low=[-1.1, -1.1, 0.1], high=[1.1, 1.1, 2.0], size=(60, 3))
    uvs1 = rig.cam1.project(pts_3d)
    uvs2 = rig.cam2.project(pts_3d)

    for uv1, uv2 in zip(uvs1, uvs2):
        x1_h = np.array([uv1[0], uv1[1], 1.0], dtype=np.float64)
        x2_h = np.array([uv2[0], uv2[1], 1.0], dtype=np.float64)
        algebraic_err = abs(float(x2_h @ F @ x1_h))
        assert algebraic_err < 1e-9

        l2 = rig.epipolar_line_in_cam2(uv1)
        l1 = rig.epipolar_line_in_cam1(uv2)
        assert math.hypot(float(l2[0]), float(l2[1])) == pytest.approx(1.0, abs=1e-12)
        assert math.hypot(float(l1[0]), float(l1[1])) == pytest.approx(1.0, abs=1e-12)
        assert abs(float(l2 @ x2_h)) < 1e-7
        assert abs(float(l1 @ x1_h)) < 1e-7
        assert rig.symmetric_epipolar_distance(uv1, uv2) < 1e-7

    perturbed_uv2 = uvs2[0] + np.array([0.0, 25.0], dtype=np.float64)
    assert rig.symmetric_epipolar_distance(uvs1[0], perturbed_uv2) > 5.0


def test_calibrate_dlt_3d_accuracy_and_dlt_triangulation() -> None:
    """Verify normalized 3D DLT projection matrix estimation (< 1e-5 px) and DLT triangulation."""
    rig = create_default_stereo_rig()
    xs = np.linspace(-0.7, 0.7, 3)
    ys = np.linspace(-0.7, 0.7, 3)
    zs = np.linspace(0.2, 1.7, 3)
    grid = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)

    uv1_cal = rig.cam1.project(grid)
    uv2_cal = rig.cam2.project(grid)

    p1_dlt = calibrate_dlt_3d(grid, uv1_cal)
    p2_dlt = calibrate_dlt_3d(grid, uv2_cal)

    for p_dlt, cam_true in ((p1_dlt, rig.cam1), (p2_dlt, rig.cam2)):
        assert p_dlt.shape == (3, 4)
        assert np.linalg.norm(p_dlt[2, :3]) == pytest.approx(1.0, abs=1e-12)
        depths = grid @ p_dlt[2, :3] + p_dlt[2, 3]
        assert np.all(depths > 0.0)
        np.testing.assert_allclose(p_dlt, cam_true.P, atol=1e-8)

    reproj1 = project_with_matrix(p1_dlt, grid)
    reproj2 = project_with_matrix(p2_dlt, grid)
    assert float(np.max(np.linalg.norm(reproj1 - uv1_cal, axis=1))) < 1e-5
    assert float(np.max(np.linalg.norm(reproj2 - uv2_cal, axis=1))) < 1e-5

    minimal_6 = np.array(
        [
            [-0.6, -0.5, 0.2],
            [0.6, -0.4, 0.3],
            [-0.5, 0.6, 0.4],
            [0.5, 0.5, 1.6],
            [0.0, -0.6, 1.5],
            [0.1, 0.2, 0.9],
        ],
        dtype=np.float64,
    )
    p1_min = calibrate_dlt_3d(minimal_6, rig.cam1.project(minimal_6))
    min_res = np.linalg.norm(project_with_matrix(p1_min, minimal_6) - rig.cam1.project(minimal_6), axis=1)
    assert float(np.max(min_res)) < 1e-5

    rng = np.random.default_rng(303)
    test_pts = rng.uniform(low=[-0.9, -0.9, 0.1], high=[0.9, 0.9, 1.9], size=(30, 3))
    test_uv1 = rig.cam1.project(test_pts)
    test_uv2 = rig.cam2.project(test_pts)

    for idx in range(test_pts.shape[0]):
        rec_3d, reproj_err = triangulate_point_svd(p1_dlt, p2_dlt, test_uv1[idx], test_uv2[idx])
        assert float(np.linalg.norm(rec_3d - test_pts[idx])) < 1e-9
        assert reproj_err < 1e-5

    with pytest.raises(ValueError):
        calibrate_dlt_3d(minimal_6[:5], rig.cam1.project(minimal_6[:5]))

    coplanar_pts = np.column_stack((grid[:9, :2], np.full(9, 1.0, dtype=np.float64)))
    with pytest.raises(ValueError):
        calibrate_dlt_3d(coplanar_pts, rig.cam1.project(coplanar_pts))


def test_triangulate_point_svd_exact_and_noisy_recovery() -> None:
    """Verify exact (< 1e-9 m) and 0.5 px noisy (< 4 mm) 3D triangulation accuracy."""
    rig = create_default_stereo_rig()
    rng = np.random.default_rng(42)
    pts_3d = rng.uniform(low=[-0.8, -0.8, 0.2], high=[0.8, 0.8, 1.8], size=(120, 3))

    uv1_clean = rig.cam1.project(pts_3d)
    uv2_clean = rig.cam2.project(pts_3d)

    rec_batch, err_batch = triangulate_points(rig, uv1_clean, uv2_clean)
    assert rec_batch.shape == (120, 3)
    assert err_batch.shape == (120,)
    assert float(np.max(np.linalg.norm(rec_batch - pts_3d, axis=1))) < 1e-9
    assert float(np.max(err_batch)) < 1e-9

    angles1 = rng.uniform(0.0, 2.0 * math.pi, size=120)
    angles2 = rng.uniform(0.0, 2.0 * math.pi, size=120)
    uv1_fixed_noise = uv1_clean + 0.5 * np.column_stack((np.cos(angles1), np.sin(angles1)))
    uv2_fixed_noise = uv2_clean + 0.5 * np.column_stack((np.cos(angles2), np.sin(angles2)))
    rec_fixed, _ = triangulate_points(rig, uv1_fixed_noise, uv2_fixed_noise)
    errors_fixed_m = np.linalg.norm(rec_fixed - pts_3d, axis=1)
    assert float(np.mean(errors_fixed_m)) < 0.004

    uv1_gauss = uv1_clean + rng.normal(0.0, 0.5, size=uv1_clean.shape)
    uv2_gauss = uv2_clean + rng.normal(0.0, 0.5, size=uv2_clean.shape)
    rec_gauss, _ = triangulate_points(rig, uv1_gauss, uv2_gauss)
    errors_gauss_m = np.linalg.norm(rec_gauss - pts_3d, axis=1)
    assert float(np.mean(errors_gauss_m)) < 0.004
    assert float(np.median(errors_gauss_m)) < 0.004


def test_match_stereo_detections_shuffled_multigroup_and_outliers() -> None:
    """Verify 100% correspondence accuracy on shuffled multi-group markers and outlier rejection."""
    rig = create_default_stereo_rig()
    marker_groups: dict[str, np.ndarray] = {
        "red": np.array(
            [
                [-0.35, -0.10, 1.45],
                [0.35, -0.08, 1.44],
                [-0.42, 0.12, 1.15],
                [0.44, 0.10, 1.14],
                [-0.22, -0.05, 0.88],
                [0.24, -0.04, 0.87],
            ],
            dtype=np.float64,
        ),
        "green": np.array(
            [
                [-0.20, 0.05, 0.52],
                [0.21, 0.04, 0.51],
                [-0.23, 0.15, 0.16],
                [0.22, 0.14, 0.15],
                [0.00, -0.12, 1.62],
            ],
            dtype=np.float64,
        ),
        "blue": np.array(
            [
                [0.00, 0.00, 1.20],
                [-0.18, -0.25, 1.02],
                [0.19, -0.24, 1.01],
                [0.02, 0.28, 0.72],
            ],
            dtype=np.float64,
        ),
    }

    total_true = sum(pts.shape[0] for pts in marker_groups.values())
    rng = np.random.default_rng(777)

    for _ in range(8):
        dets1: list[dict] = []
        dets2: list[dict] = []
        expected_pairs: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for grp, pts in marker_groups.items():
            uv1 = rig.cam1.project(pts) + rng.normal(0.0, 0.15, size=(pts.shape[0], 2))
            uv2 = rig.cam2.project(pts) + rng.normal(0.0, 0.15, size=(pts.shape[0], 2))
            expected_pairs[grp] = []
            for idx in range(pts.shape[0]):
                dets1.append({"uv": uv1[idx], "group": grp})
                dets2.append({"uv": uv2[idx], "group": grp})
                expected_pairs[grp].append((pts[idx], uv1[idx], uv2[idx]))

        dets1.append({"uv": np.array([30.0, 580.0], dtype=np.float64), "group": "red"})
        far_pt = np.array([3.2, 3.2, 1.0], dtype=np.float64)
        dets1.append({"uv": rig.cam1.project(far_pt), "group": "blue"})
        dets2.append({"uv": rig.cam2.project(far_pt), "group": "blue"})

        perm1 = rng.permutation(len(dets1))
        perm2 = rng.permutation(len(dets2))
        shuffled1 = [dets1[i] for i in perm1]
        shuffled2 = [dets2[i] for i in perm2]

        matched = match_stereo_detections(rig, shuffled1, shuffled2)
        assert len(matched) == total_true

        for grp, gt_list in expected_pairs.items():
            grp_matches = [m for m in matched if m["group"] == grp]
            assert len(grp_matches) == len(gt_list)

            used = set()
            for true_pt, exp_uv1, exp_uv2 in gt_list:
                found_idx = None
                for m_idx, m in enumerate(grp_matches):
                    if np.allclose(m["uv1"], exp_uv1, atol=1e-12) and np.allclose(m["uv2"], exp_uv2, atol=1e-12):
                        found_idx = m_idx
                        break
                assert found_idx is not None
                assert found_idx not in used
                assert float(np.linalg.norm(grp_matches[found_idx]["point_3d"] - true_pt)) < 0.004
                used.add(found_idx)


def test_match_stereo_detections_partial_occlusion_and_empty() -> None:
    """Verify matching when markers are partially occluded across views or inputs are empty."""
    rig = create_default_stereo_rig()
    assert match_stereo_detections(rig, [], []) == []

    pts = np.array(
        [
            [-0.30, -0.10, 1.30],
            [0.25, 0.05, 1.10],
            [-0.15, 0.20, 0.75],
            [0.30, -0.20, 0.55],
        ],
        dtype=np.float64,
    )
    uv1 = rig.cam1.project(pts)
    uv2 = rig.cam2.project(pts)

    dets1 = [{"uv": uv1[i], "group": "yellow"} for i in (0, 1, 2)]
    dets2 = [{"uv": uv2[j], "group": "yellow"} for j in (1, 2, 3)]

    matched = match_stereo_detections(rig, dets1, dets2)
    assert len(matched) == 2
    rec_pts = np.array([m["point_3d"] for m in matched], dtype=np.float64)
    for expected_pt in (pts[1], pts[2]):
        assert float(np.min(np.linalg.norm(rec_pts - expected_pt, axis=1))) < 1e-9


def test_stereo_rig_json_roundtrip(tmp_path: Path) -> None:
    """Verify lossless JSON serialization and deserialization of StereoRig."""
    rig = create_default_stereo_rig(image_size=(1280, 960))
    json_path = tmp_path / "calib" / "stereo_rig.json"
    save_stereo_rig(rig, json_path)
    assert json_path.is_file()

    loaded = load_stereo_rig(json_path)
    assert isinstance(loaded, StereoRig)
    for orig_cam, load_cam in ((rig.cam1, loaded.cam1), (rig.cam2, loaded.cam2)):
        assert isinstance(load_cam, CameraModel)
        assert load_cam.name == orig_cam.name
        assert load_cam.image_size == orig_cam.image_size
        np.testing.assert_allclose(load_cam.K, orig_cam.K, atol=1e-15)
        np.testing.assert_allclose(load_cam.R, orig_cam.R, atol=1e-15)
        np.testing.assert_allclose(load_cam.t, orig_cam.t, atol=1e-15)
        np.testing.assert_allclose(load_cam.P, orig_cam.P, atol=1e-14)
        np.testing.assert_allclose(load_cam.center, orig_cam.center, atol=1e-14)

    np.testing.assert_allclose(loaded.F, rig.F, atol=1e-14)
