from __future__ import annotations

"""Build standalone single-file executable using PyInstaller."""

import os
from pathlib import Path
import subprocess
import sys


APP_NAME = "BiomechanicalJoint3D"


def build_executable() -> None:
    root_dir = Path(__file__).resolve().parent
    entry_script = root_dir / "main.py"
    sample_dir = root_dir / "sample_data"

    if not entry_script.exists():
        raise FileNotFoundError(f"Entry point not found: {entry_script}")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--noupx",
        "--windowed",
        "--name",
        APP_NAME,
        "--hidden-import=PIL._tkinter_finder",
        "--hidden-import=matplotlib.backends.backend_tkagg",
        "--exclude-module=pytest",
        "--exclude-module=IPython",
        "--exclude-module=PyQt5",
        "--exclude-module=PyQt6",
        "--exclude-module=PySide2",
        "--exclude-module=PySide6",
    ]

    if sample_dir.exists():
        cmd.extend(["--add-data", f"{sample_dir}{os.pathsep}sample_data"])

    cmd.append(str(entry_script))
    subprocess.run(cmd, cwd=str(root_dir), check=True)


if __name__ == "__main__":
    build_executable()
