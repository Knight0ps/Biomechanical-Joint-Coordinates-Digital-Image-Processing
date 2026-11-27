from __future__ import annotations

"""Anatomical 15-joint labeling, 3D joint angles, center of mass, smoothing, and CSV export."""

import csv
import itertools
import math
from pathlib import Path

import numpy as np

JOINT_NAMES: list[str] = [
    "Head",
    "Neck",
    "Pelvis",
    "R_Shoulder",
    "R_Elbow",
    "R_Wrist",
    "R_Hip",
    "R_Knee",
    "R_Ankle",
    "L_Shoulder",
    "L_Elbow",
    "L_Wrist",
    "L_Hip",
    "L_Knee",
    "L_Ankle",
]

JOINT_GROUPS: dict[str, str] = {
    "Head": "center",
    "Neck": "center",
    "Pelvis": "center",
    "R_Shoulder": "right",
    "R_Elbow": "right",
    "R_Wrist": "right",
    "R_Hip": "right",
    "R_Knee": "right",
    "R_Ankle": "right",
    "L_Shoulder": "left",
    "L_Elbow": "left",
    "L_Wrist": "left",
    "L_Hip": "left",
    "L_Knee": "left",
    "L_Ankle": "left",
}

SKELETON_EDGES: list[tuple[str, str]] = [
    ("Head", "Neck"),
    ("Neck", "Pelvis"),
    ("Neck", "R_Shoulder"),
    ("R_Shoulder", "R_Elbow"),
    ("R_Elbow", "R_Wrist"),
    ("Pelvis", "R_Hip"),
    ("R_Hip", "R_Knee"),
    ("R_Knee", "R_Ankle"),
    ("Neck", "L_Shoulder"),
    ("L_Shoulder", "L_Elbow"),
    ("L_Elbow", "L_Wrist"),
    ("Pelvis", "L_Hip"),
    ("L_Hip", "L_Knee"),
    ("L_Knee", "L_Ankle"),
]

ANATOMICAL_BONE_LENGTHS: dict[tuple[str, str], float] = {
    ("Head", "Neck"): 0.22,
    ("Neck", "Pelvis"): 0.50,
    ("Neck", "R_Shoulder"): 0.20,
    ("R_Shoulder", "R_Elbow"): 0.29,
    ("R_Elbow", "R_Wrist"): 0.26,
    ("Pelvis", "R_Hip"): 0.12,
    ("R_Hip", "R_Knee"): 0.42,
    ("R_Knee", "R_Ankle"): 0.41,
    ("Neck", "L_Shoulder"): 0.20,
    ("L_Shoulder", "L_Elbow"): 0.29,
    ("L_Elbow", "L_Wrist"): 0.26,
    ("Pelvis", "L_Hip"): 0.12,
    ("L_Hip", "L_Knee"): 0.42,
    ("L_Knee", "L_Ankle"): 0.41,
}

JOINT_ANGLE_DEFINITIONS: dict[str, tuple[str, str, str]] = {
    "R_Knee": ("R_Hip", "R_Knee", "R_Ankle"),
    "L_Knee": ("L_Hip", "L_Knee", "L_Ankle"),
    "R_Hip": ("R_Shoulder", "R_Hip", "R_Knee"),
    "L_Hip": ("L_Shoulder", "L_Hip", "L_Knee"),
    "R_Elbow": ("R_Shoulder", "R_Elbow", "R_Wrist"),
    "L_Elbow": ("L_Shoulder", "L_Elbow", "L_Wrist"),
    "R_Shoulder": ("R_Hip", "R_Shoulder", "R_Elbow"),
    "L_Shoulder": ("L_Hip", "L_Shoulder", "L_Elbow"),
}

WINTER_SEGMENT_PARAMS: list[tuple[str, str, float, float]] = [
    ("Neck", "Head", 0.081, 0.500),
    ("Neck", "Pelvis", 0.497, 0.500),
    ("R_Shoulder", "R_Elbow", 0.028, 0.436),
    ("L_Shoulder", "L_Elbow", 0.028, 0.436),
    ("R_Elbow", "R_Wrist", 0.022, 0.430),
    ("L_Elbow", "L_Wrist", 0.022, 0.430),
    ("R_Hip", "R_Knee", 0.100, 0.433),
    ("L_Hip", "L_Knee", 0.100, 0.433),
    ("R_Knee", "R_Ankle", 0.061, 0.433),
    ("L_Knee", "L_Ankle", 0.061, 0.433),
]


def _extract_marker_fields(marker: dict) -> tuple[np.ndarray, str, float]:
    """Extract 3D point, color group, and reprojection error from a triangulated marker dict."""
    if "point_3d" not in marker:
        raise KeyError("Marker dictionary must contain 'point_3d'.")
    if "group" not in marker:
        raise KeyError("Marker dictionary must contain 'group'.")
    err_val = float(marker.get("reproj_error", 0.0) or 0.0)
    return np.asarray(marker["point_3d"], dtype=float).reshape(3), str(marker["group"]), err_val


def _label_side_single_frame(
    cands: list[tuple[np.ndarray, float]],
    prefix: str,
    neck_pt: np.ndarray | None,
    pelvis_pt: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Assign up to six ipsilateral markers to Shoulder, Elbow, Wrist, Hip, Knee, Ankle."""
    side_slots = [
        f"{prefix}_Shoulder",
        f"{prefix}_Elbow",
        f"{prefix}_Wrist",
        f"{prefix}_Hip",
        f"{prefix}_Knee",
        f"{prefix}_Ankle",
    ]
    if not cands:
        return {}, {}

    if len(cands) > 8:
        anchor = pelvis_pt if pelvis_pt is not None else np.mean([c[0] for c in cands], axis=0)
        cands = sorted(cands, key=lambda c: float(np.linalg.norm(c[0] - anchor)))[:8]

    pts = np.array([c[0] for c in cands], dtype=float)
    errs = [c[1] for c in cands]
    dist_mat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    d_neck = np.linalg.norm(pts - neck_pt[None, :], axis=-1) if neck_pt is not None else None
    d_pelvis = np.linalg.norm(pts - pelvis_pt[None, :], axis=-1) if pelvis_pt is not None else None
    z_vals = pts[:, 2]

    len_se = ANATOMICAL_BONE_LENGTHS[(f"{prefix}_Shoulder", f"{prefix}_Elbow")]
    len_ew = ANATOMICAL_BONE_LENGTHS[(f"{prefix}_Elbow", f"{prefix}_Wrist")]
    len_hk = ANATOMICAL_BONE_LENGTHS[(f"{prefix}_Hip", f"{prefix}_Knee")]
    len_ka = ANATOMICAL_BONE_LENGTHS[(f"{prefix}_Knee", f"{prefix}_Ankle")]
    len_ns = ANATOMICAL_BONE_LENGTHS[("Neck", f"{prefix}_Shoulder")]
    len_ph = ANATOMICAL_BONE_LENGTHS[("Pelvis", f"{prefix}_Hip")]

    if len(cands) >= 6:
        best_cost = float("inf")
        best_perm: tuple[int, ...] | None = None
        for perm in itertools.permutations(range(len(cands)), 6):
            i_s, i_e, i_w, i_h, i_k, i_a = perm
            cost = (
                abs(float(dist_mat[i_s, i_e]) - len_se)
                + abs(float(dist_mat[i_e, i_w]) - len_ew)
                + abs(float(dist_mat[i_h, i_k]) - len_hk)
                + abs(float(dist_mat[i_k, i_a]) - len_ka)
            )
            if d_neck is not None:
                cost += abs(float(d_neck[i_s]) - len_ns)
            if d_pelvis is not None:
                cost += abs(float(d_pelvis[i_h]) - len_ph)
            if d_neck is None and d_pelvis is None:
                cost += 0.5 * abs(float(dist_mat[i_s, i_h]) - 0.50)

            if z_vals[i_s] <= z_vals[i_h]:
                cost += 2.0 + 4.0 * float(z_vals[i_h] - z_vals[i_s])
            if z_vals[i_h] < z_vals[i_k] - 0.05:
                cost += 2.0 + 4.0 * float(z_vals[i_k] - 0.05 - z_vals[i_h])
            if z_vals[i_k] <= z_vals[i_a]:
                cost += 2.0 + 4.0 * float(z_vals[i_a] - z_vals[i_k])

            if cost < best_cost:
                best_cost = cost
                best_perm = perm

        assert best_perm is not None
        out_pts = {side_slots[slot]: pts[idx].copy() for slot, idx in enumerate(best_perm)}
        out_err = {side_slots[slot]: float(errs[idx]) for slot, idx in enumerate(best_perm)}
        return out_pts, out_err

    z_shift = float(pelvis_pt[2] - 0.91) if pelvis_pt is not None else 0.0
    nominal_z = [1.41 + z_shift, 1.15 + z_shift, 0.92 + z_shift, 0.91 + z_shift, 0.49 + z_shift, 0.08 + z_shift]
    best_cost = float("inf")
    best_slot_perm: tuple[int, ...] | None = None
    for slot_perm in itertools.permutations(range(6), len(cands)):
        slot_to_cand = {slot: cand_idx for cand_idx, slot in enumerate(slot_perm)}
        cost = 0.0
        for slot, cand_idx in slot_to_cand.items():
            cost += 0.15 * abs(float(z_vals[cand_idx]) - nominal_z[slot])
        if 0 in slot_to_cand and d_neck is not None:
            cost += abs(float(d_neck[slot_to_cand[0]]) - len_ns)
        if 3 in slot_to_cand and d_pelvis is not None:
            cost += abs(float(d_pelvis[slot_to_cand[3]]) - len_ph)
        for s_a, s_b, target_len in ((0, 1, len_se), (1, 2, len_ew), (3, 4, len_hk), (4, 5, len_ka)):
            if s_a in slot_to_cand and s_b in slot_to_cand:
                cost += abs(float(dist_mat[slot_to_cand[s_a], slot_to_cand[s_b]]) - target_len)
        if 0 in slot_to_cand and 3 in slot_to_cand and z_vals[slot_to_cand[0]] <= z_vals[slot_to_cand[3]]:
            cost += 2.0
        if 3 in slot_to_cand and 4 in slot_to_cand and z_vals[slot_to_cand[3]] < z_vals[slot_to_cand[4]] - 0.05:
            cost += 2.0
        if 4 in slot_to_cand and 5 in slot_to_cand and z_vals[slot_to_cand[4]] <= z_vals[slot_to_cand[5]]:
            cost += 2.0
        if cost < best_cost:
            best_cost = cost
            best_slot_perm = slot_perm

    assert best_slot_perm is not None
    out_pts = {side_slots[slot]: pts[cand_idx].copy() for cand_idx, slot in enumerate(best_slot_perm)}
    out_err = {side_slots[slot]: float(errs[cand_idx]) for cand_idx, slot in enumerate(best_slot_perm)}
    return out_pts, out_err


def label_anatomical_joints(
    matched_markers: list[dict],
    prev_joints_3d: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Assign unlabeled 3D markers to the 15 anatomical joints via geometry or temporal tracking."""
    grouped: dict[str, list[tuple[np.ndarray, float]]] = {"center": [], "right": [], "left": []}
    for marker in matched_markers:
        pt, grp, err = _extract_marker_fields(marker)
        if grp in grouped:
            grouped[grp].append((pt, err))

    joints_3d: dict[str, np.ndarray] = {}
    reproj_errors: dict[str, float] = {}

    if prev_joints_3d is not None and all(j in prev_joints_3d for j in JOINT_NAMES):
        group_targets = {
            "center": ["Head", "Neck", "Pelvis"],
            "right": ["R_Shoulder", "R_Elbow", "R_Wrist", "R_Hip", "R_Knee", "R_Ankle"],
            "left": ["L_Shoulder", "L_Elbow", "L_Wrist", "L_Hip", "L_Knee", "L_Ankle"],
        }
        for grp, targets in group_targets.items():
            cands = grouped[grp]
            if not cands:
                continue
            prev_pts = np.array([np.asarray(prev_joints_3d[t], dtype=float) for t in targets], dtype=float)
            if len(cands) > 8:
                cands = sorted(
                    cands,
                    key=lambda c: float(np.min(np.linalg.norm(prev_pts - c[0][None, :], axis=-1))),
                )[:8]
            cand_pts = np.array([c[0] for c in cands], dtype=float)
            dmat = np.linalg.norm(cand_pts[:, None, :] - prev_pts[None, :, :], axis=-1)

            if len(cands) <= len(targets):
                best_perm = min(
                    itertools.permutations(range(len(targets)), len(cands)),
                    key=lambda perm: sum(float(dmat[c_i, slot]) for c_i, slot in enumerate(perm)),
                )
                for c_i, slot in enumerate(best_perm):
                    joints_3d[targets[slot]] = cand_pts[c_i].copy()
                    reproj_errors[targets[slot]] = float(cands[c_i][1])
            else:
                best_perm = min(
                    itertools.permutations(range(len(cands)), len(targets)),
                    key=lambda perm: sum(float(dmat[c_i, slot]) for slot, c_i in enumerate(perm)),
                )
                for slot, c_i in enumerate(best_perm):
                    joints_3d[targets[slot]] = cand_pts[c_i].copy()
                    reproj_errors[targets[slot]] = float(cands[c_i][1])
    else:
        cands_c = grouped["center"]
        if len(cands_c) == 3:
            cands_sorted = sorted(cands_c, key=lambda c: float(c[0][2]), reverse=True)
            for name, (pt, err) in zip(("Head", "Neck", "Pelvis"), cands_sorted):
                joints_3d[name] = pt.copy()
                reproj_errors[name] = float(err)
        elif len(cands_c) > 3:
            cands_sorted = sorted(cands_c, key=lambda c: float(c[0][2]), reverse=True)
            best_combo = min(
                itertools.combinations(range(len(cands_sorted)), 3),
                key=lambda tri: (
                    abs(float(np.linalg.norm(cands_sorted[tri[0]][0] - cands_sorted[tri[1]][0])) - 0.22)
                    + abs(float(np.linalg.norm(cands_sorted[tri[1]][0] - cands_sorted[tri[2]][0])) - 0.50)
                ),
            )
            for name, idx in zip(("Head", "Neck", "Pelvis"), best_combo):
                joints_3d[name] = cands_sorted[idx][0].copy()
                reproj_errors[name] = float(cands_sorted[idx][1])
        elif len(cands_c) == 2:
            cands_sorted = sorted(cands_c, key=lambda c: float(c[0][2]), reverse=True)
            dist = float(np.linalg.norm(cands_sorted[0][0] - cands_sorted[1][0]))
            pair_names = min(
                [(("Head", "Neck"), 0.22), (("Neck", "Pelvis"), 0.50), (("Head", "Pelvis"), 0.72)],
                key=lambda item: abs(dist - item[1]),
            )[0]
            for name, (pt, err) in zip(pair_names, cands_sorted):
                joints_3d[name] = pt.copy()
                reproj_errors[name] = float(err)
        elif len(cands_c) == 1:
            pt, err = cands_c[0]
            name = "Head" if pt[2] > 1.50 else ("Neck" if pt[2] >= 1.15 else "Pelvis")
            joints_3d[name] = pt.copy()
            reproj_errors[name] = float(err)

        neck_pt = joints_3d.get("Neck")
        pelvis_pt = joints_3d.get("Pelvis")
        for grp, prefix in (("right", "R"), ("left", "L")):
            side_pts, side_errs = _label_side_single_frame(grouped[grp], prefix, neck_pt, pelvis_pt)
            joints_3d.update(side_pts)
            reproj_errors.update(side_errs)

    ordered_joints = {j: joints_3d[j] for j in JOINT_NAMES if j in joints_3d}
    ordered_errors = {j: reproj_errors[j] for j in JOINT_NAMES if j in reproj_errors}
    return ordered_joints, ordered_errors


def compute_joint_angle_deg(
    p_prox: np.ndarray,
    p_center: np.ndarray,
    p_dist: np.ndarray,
) -> float:
    """Compute the 3D interior joint angle in [0, 180] degrees at p_center."""
    v1 = np.asarray(p_prox, dtype=float) - np.asarray(p_center, dtype=float)
    v2 = np.asarray(p_dist, dtype=float) - np.asarray(p_center, dtype=float)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        raise ValueError("Cannot compute joint angle for zero-length limb segment.")
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_all_joint_angles(joints_3d: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute all configured anatomical 3D joint angles available in joints_3d."""
    angles: dict[str, float] = {}
    for joint_name, (prox, center, dist) in JOINT_ANGLE_DEFINITIONS.items():
        if prox in joints_3d and center in joints_3d and dist in joints_3d:
            angles[joint_name] = compute_joint_angle_deg(
                joints_3d[prox], joints_3d[center], joints_3d[dist]
            )
    return angles


def compute_center_of_mass(joints_3d: dict[str, np.ndarray]) -> np.ndarray:
    """Estimate whole-body 3D center of mass using Winter anthropometric segment proportions."""
    weighted_sum = np.zeros(3, dtype=float)
    total_mass = 0.0
    for prox, dist, mass_frac, com_ratio in WINTER_SEGMENT_PARAMS:
        if prox in joints_3d and dist in joints_3d:
            p_prox = np.asarray(joints_3d[prox], dtype=float)
            p_dist = np.asarray(joints_3d[dist], dtype=float)
            seg_com = p_prox + com_ratio * (p_dist - p_prox)
            weighted_sum += mass_frac * seg_com
            total_mass += mass_frac

    if total_mass > 0.0:
        return weighted_sum / total_mass
    if not joints_3d:
        raise ValueError("joints_3d must contain at least one joint to compute center of mass.")
    return np.mean([np.asarray(pt, dtype=float) for pt in joints_3d.values()], axis=0)


def smooth_trajectories(
    frames_3d: list[dict[str, np.ndarray]],
    window: int = 5,
) -> list[dict[str, np.ndarray]]:
    """Apply symmetric zero-phase binomial temporal smoothing with reflected edge padding."""
    if not frames_3d:
        return []

    num_frames = len(frames_3d)
    w = max(1, int(window))
    if w % 2 == 0:
        w += 1
    if w <= 1 or num_frames <= 1:
        return [{k: np.array(v, dtype=float, copy=True) for k, v in frame.items()} for frame in frames_3d]

    coeffs = np.array([math.comb(w - 1, k) for k in range(w)], dtype=float)
    coeffs /= np.sum(coeffs)
    pad = w // 2

    all_keys: list[str] = []
    seen: set[str] = set()
    for frame in frames_3d:
        for k in frame:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    smoothed_frames: list[dict[str, np.ndarray]] = [{} for _ in range(num_frames)]
    for joint in all_keys:
        present_indices = [idx for idx, frame in enumerate(frames_3d) if joint in frame]
        if len(present_indices) <= 1:
            for idx in present_indices:
                smoothed_frames[idx][joint] = np.array(frames_3d[idx][joint], dtype=float, copy=True)
            continue

        seq = np.array([np.asarray(frames_3d[idx][joint], dtype=float) for idx in present_indices], dtype=float)
        padded = np.pad(seq, ((pad, pad), (0, 0)), mode="reflect")
        filt = np.zeros_like(seq)
        for dim in range(3):
            filt[:, dim] = np.convolve(padded[:, dim], coeffs, mode="valid")
        for local_i, frame_idx in enumerate(present_indices):
            smoothed_frames[frame_idx][joint] = filt[local_i].copy()

    return smoothed_frames


def compute_reconstruction_rmse_mm(
    reconstructed: dict[str, np.ndarray],
    ground_truth: dict[str, np.ndarray],
) -> float:
    """Compute root-mean-square 3D Euclidean joint position error in millimeters."""
    common = [j for j in ground_truth if j in reconstructed]
    if not common:
        raise ValueError("No common joints found between reconstructed and ground_truth.")
    sq_errors = [
        float(np.sum((np.asarray(reconstructed[j], dtype=float) - np.asarray(ground_truth[j], dtype=float)) ** 2))
        for j in common
    ]
    return float(np.sqrt(np.mean(sq_errors)) * 1000.0)


def export_coordinates_csv(
    filepath: str | Path,
    frames_3d: list[dict[str, np.ndarray]],
    reproj_errors: list[dict[str, float]] | None = None,
    fps: float = 30.0,
) -> None:
    """Export per-frame 3D joint and center-of-mass coordinates in meters and millimeters to CSV."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / float(fps) if fps > 0.0 else 0.0

    header = [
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

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for frame_idx, joints_3d in enumerate(frames_3d):
            time_s = frame_idx * dt
            frame_errs = (
                reproj_errors[frame_idx]
                if reproj_errors is not None and frame_idx < len(reproj_errors)
                else {}
            )
            ordered_keys = [j for j in JOINT_NAMES if j in joints_3d] + sorted(
                k for k in joints_3d if k not in JOINT_GROUPS
            )
            err_vals: list[float] = []
            for joint in ordered_keys:
                pt = np.asarray(joints_3d[joint], dtype=float)
                err = float(frame_errs.get(joint, 0.0))
                err_vals.append(err)
                writer.writerow(
                    [
                        frame_idx,
                        f"{time_s:.6f}",
                        joint,
                        f"{pt[0]:.6f}",
                        f"{pt[1]:.6f}",
                        f"{pt[2]:.6f}",
                        f"{pt[0] * 1000.0:.3f}",
                        f"{pt[1] * 1000.0:.3f}",
                        f"{pt[2] * 1000.0:.3f}",
                        f"{err:.4f}",
                    ]
                )

            if joints_3d:
                com = compute_center_of_mass(joints_3d)
                mean_err = float(np.mean(err_vals)) if err_vals else 0.0
                writer.writerow(
                    [
                        frame_idx,
                        f"{time_s:.6f}",
                        "CoM",
                        f"{com[0]:.6f}",
                        f"{com[1]:.6f}",
                        f"{com[2]:.6f}",
                        f"{com[0] * 1000.0:.3f}",
                        f"{com[1] * 1000.0:.3f}",
                        f"{com[2] * 1000.0:.3f}",
                        f"{mean_err:.4f}",
                    ]
                )
