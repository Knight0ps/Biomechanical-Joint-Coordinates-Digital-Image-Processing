from __future__ import annotations

"""Application entry point for 3D Biomechanical Joint Coordinate Reconstruction."""

import multiprocessing
from pathlib import Path
import sys


def _ensure_project_path() -> None:
    """Ensure source root is importable for both direct execution and PyInstaller bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    root_dir = Path(meipass) if meipass is not None else Path(__file__).resolve().parent
    root_str = str(root_dir)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


_ensure_project_path()

from src.gui import BiomechanicalApp, launch_gui, resource_path

__all__ = ["BiomechanicalApp", "launch_gui", "main", "resource_path"]


def _run_self_test() -> int:
    """Execute a lightweight headless verification of bundled data and 3D reconstruction."""
    from src.biomechanics import label_anatomical_joints
    from src.calibration import create_default_stereo_rig
    from src.image_processing import detect_joint_markers
    from src.synthetic_dataset import generate_motion_sequence_3d, render_stereo_pair
    from src.triangulation import match_stereo_detections

    calib_path = resource_path("sample_data/stereo_calibration.json")
    if not calib_path.is_file():
        return 1

    rig = create_default_stereo_rig()
    frames = generate_motion_sequence_3d(motion="squat", num_frames=3, fps=30.0)
    img1, img2 = render_stereo_pair(rig, frames[1], noise_std=1.5, seed=42)
    det1 = detect_joint_markers(img1).detections
    det2 = detect_joint_markers(img2).detections
    matched = match_stereo_detections(rig, det1, det2)
    joints_3d, _ = label_anatomical_joints(matched)
    return 0 if len(joints_3d) == 15 else 1


def main() -> int:
    """Launch the desktop 3D Biomechanical Joint Coordinate Reconstruction GUI."""
    multiprocessing.freeze_support()
    if "--self-test" in sys.argv:
        try:
            return _run_self_test()
        except Exception:
            return 1
    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
