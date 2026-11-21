from __future__ import annotations

from typing import Any

import numpy as np

from src.calibration import StereoRig, project_with_matrix


def triangulate_point_svd(
    P1: np.ndarray,
    P2: np.ndarray,
    pt1: np.ndarray,
    pt2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Triangulate a 3D point from two (3, 4) projection matrices and 2D pixels via linear SVD."""
    p1 = np.asarray(P1, dtype=np.float64)
    p2 = np.asarray(P2, dtype=np.float64)
    if p1.shape != (3, 4) or p2.shape != (3, 4):
        raise ValueError("P1 and P2 must both have shape (3, 4).")

    uv1 = np.asarray(pt1, dtype=np.float64)
    uv2 = np.asarray(pt2, dtype=np.float64)
    if uv1.shape != (2,) or uv2.shape != (2,):
        raise ValueError("pt1 and pt2 must both have shape (2,).")

    system = np.vstack(
        (
            uv1[0] * p1[2] - p1[0],
            uv1[1] * p1[2] - p1[1],
            uv2[0] * p2[2] - p2[0],
            uv2[1] * p2[2] - p2[1],
        )
    )
    row_norms = np.linalg.norm(system, axis=1, keepdims=True)
    if np.any(row_norms < 1e-15):
        raise ValueError("Degenerate linear system row in SVD triangulation.")
    system = system / row_norms

    _, _, vt = np.linalg.svd(system)
    x_homog = vt[-1]
    if abs(float(x_homog[3])) < 1e-12:
        raise ValueError("Triangulated point lies at infinity (parallel rays).")

    point_3d = x_homog[:3] / x_homog[3]
    proj1 = project_with_matrix(p1, point_3d)
    proj2 = project_with_matrix(p2, point_3d)
    err1 = float(np.linalg.norm(proj1 - uv1))
    err2 = float(np.linalg.norm(proj2 - uv2))
    mean_reproj_error_px = 0.5 * (err1 + err2)
    return point_3d, mean_reproj_error_px


def triangulate_points(
    rig: StereoRig,
    pts1: np.ndarray,
    pts2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-triangulate (N, 2) matched stereo pixel arrays into (N, 3) 3D points and (N,) errors."""
    arr1 = np.asarray(pts1, dtype=np.float64)
    arr2 = np.asarray(pts2, dtype=np.float64)
    if arr1.ndim != 2 or arr1.shape[1] != 2 or arr2.ndim != 2 or arr2.shape[1] != 2:
        raise ValueError("pts1 and pts2 must both have shape (N, 2).")
    if arr1.shape[0] != arr2.shape[0]:
        raise ValueError("pts1 and pts2 must contain the same number of points.")

    n_pts = arr1.shape[0]
    if n_pts == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64)

    p1 = rig.cam1.P
    p2 = rig.cam2.P
    points_3d = np.empty((n_pts, 3), dtype=np.float64)
    reproj_errors = np.empty((n_pts,), dtype=np.float64)
    for idx in range(n_pts):
        points_3d[idx], reproj_errors[idx] = triangulate_point_svd(p1, p2, arr1[idx], arr2[idx])
    return points_3d, reproj_errors


def _solve_min_cost_bipartite(
    adj: list[list[tuple[int, float]]],
    n_right: int,
) -> list[tuple[int, int]]:
    """Find a maximum-cardinality, minimum-cost one-to-one bipartite assignment via branch-and-bound."""
    n_left = len(adj)
    if n_left == 0 or n_right == 0:
        return []

    used_right = [False] * n_right
    current_pairs: list[tuple[int, int]] = []
    best_count = 0
    best_cost = 0.0
    best_pairs: list[tuple[int, int]] = []

    def backtrack(idx: int, matched_count: int, current_cost: float) -> None:
        nonlocal best_count, best_cost, best_pairs

        if idx == n_left or matched_count == n_right:
            if matched_count > best_count or (matched_count == best_count and current_cost < best_cost):
                best_count = matched_count
                best_cost = current_cost
                best_pairs = list(current_pairs)
            return

        avail_mins: list[float] = []
        for row_idx in range(idx, n_left):
            for col_idx, edge_cost in adj[row_idx]:
                if not used_right[col_idx]:
                    avail_mins.append(edge_cost)
                    break

        max_add = min(len(avail_mins), n_right - matched_count)
        if matched_count + max_add < best_count:
            return
        if max_add == 0:
            if matched_count > best_count or (matched_count == best_count and current_cost < best_cost):
                best_count = matched_count
                best_cost = current_cost
                best_pairs = list(current_pairs)
            return
        if matched_count + max_add == best_count:
            avail_mins.sort()
            optimistic_cost = current_cost + sum(avail_mins[:max_add])
            if optimistic_cost >= best_cost + 1e-12:
                return

        for col_idx, edge_cost in adj[idx]:
            if not used_right[col_idx]:
                used_right[col_idx] = True
                current_pairs.append((idx, col_idx))
                backtrack(idx + 1, matched_count + 1, current_cost + edge_cost)
                current_pairs.pop()
                used_right[col_idx] = False

        backtrack(idx + 1, matched_count, current_cost)

    backtrack(0, 0, 0.0)
    return best_pairs


def match_stereo_detections(
    rig: StereoRig,
    detections_cam1: list[dict],
    detections_cam2: list[dict],
    max_epipolar_px: float = 8.0,
    max_reproj_px: float = 8.0,
    volume_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-1.6, 1.6),
        (-1.6, 1.6),
        (-0.2, 2.7),
    ),
) -> list[dict]:
    """Match unordered 2D marker detections per color group via epipolar gating and min-cost assignment."""
    if not detections_cam1 or not detections_cam2:
        return []

    by_group_1: dict[str, list[dict[str, Any]]] = {}
    for det in detections_cam1:
        by_group_1.setdefault(str(det["group"]), []).append(det)

    by_group_2: dict[str, list[dict[str, Any]]] = {}
    for det in detections_cam2:
        by_group_2.setdefault(str(det["group"]), []).append(det)

    common_groups = sorted(set(by_group_1.keys()) & set(by_group_2.keys()))
    if not common_groups:
        return []

    p1 = rig.cam1.P
    p2 = rig.cam2.P
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = volume_bounds
    matched_results: list[dict[str, Any]] = []

    for grp in common_groups:
        dets1 = by_group_1[grp]
        dets2 = by_group_2[grp]
        uvs1 = [np.asarray(d["uv"], dtype=np.float64).reshape(2) for d in dets1]
        uvs2 = [np.asarray(d["uv"], dtype=np.float64).reshape(2) for d in dets2]

        adj: list[list[tuple[int, float]]] = [[] for _ in range(len(dets1))]
        candidates: dict[tuple[int, int], dict[str, Any]] = {}

        for i, uv1 in enumerate(uvs1):
            for j, uv2 in enumerate(uvs2):
                try:
                    epi_dist = rig.symmetric_epipolar_distance(uv1, uv2)
                except ValueError:
                    continue
                if epi_dist > max_epipolar_px:
                    continue

                try:
                    xyz, reproj_err = triangulate_point_svd(p1, p2, uv1, uv2)
                except ValueError:
                    continue
                if reproj_err > max_reproj_px:
                    continue

                if rig.cam1.world_to_camera(xyz)[2] <= 0.0 or rig.cam2.world_to_camera(xyz)[2] <= 0.0:
                    continue
                if not (x_min <= xyz[0] <= x_max and y_min <= xyz[1] <= y_max and z_min <= xyz[2] <= z_max):
                    continue

                cost = epi_dist + reproj_err
                adj[i].append((j, cost))
                candidates[(i, j)] = {
                    "point_3d": xyz,
                    "uv1": uv1.copy(),
                    "uv2": uv2.copy(),
                    "group": grp,
                    "reproj_error": reproj_err,
                    "epipolar_dist": epi_dist,
                }

        for row_edges in adj:
            row_edges.sort(key=lambda item: (item[1], item[0]))

        assignment = _solve_min_cost_bipartite(adj, len(dets2))
        for pair in assignment:
            matched_results.append(candidates[pair])

    return matched_results
