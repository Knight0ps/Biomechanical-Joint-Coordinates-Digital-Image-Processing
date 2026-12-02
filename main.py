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


def main() -> int:
    """Launch the desktop 3D Biomechanical Joint Coordinate Reconstruction GUI."""
    multiprocessing.freeze_support()
    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
