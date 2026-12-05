from __future__ import annotations

"""Build standalone single-file executable using PyInstaller."""

from pathlib import Path
import subprocess
import sys


APP_NAME = "BiomechanicalJoint3D"

EXCLUDED_MODULES = [
    "pytest",
    "IPython",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "PIL.AvifImagePlugin",
    "PIL._avif",
    "PIL.WebPImagePlugin",
    "PIL._webp",
    "PIL.ImageQt",
    "matplotlib.tests",
    "numpy.tests",
    "scipy",
    "pandas",
    "pydoc",
    "doctest",
    "lib2to3",
    "test",
]

UPX_EXCLUDE = [
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "ucrtbase.dll",
    "python311.dll",
    "libcrypto-3.dll",
    "libssl-3.dll",
]


def _render_spec(root_dir: Path, entry_script: Path, sample_dir: Path) -> str:
    """Render a PyInstaller spec that trims unused codecs, DLLs, and extra fonts."""
    datas_list = [(str(sample_dir), "sample_data")] if sample_dir.exists() else []
    return f"""# -*- mode: python ; coding: utf-8 -*-

a = Analysis(
    [{repr(str(entry_script))}],
    pathex=[{repr(str(root_dir))}],
    binaries=[],
    datas={repr(datas_list)},
    hiddenimports=['PIL._tkinter_finder', 'matplotlib.backends.backend_tkagg'],
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={repr(EXCLUDED_MODULES)},
    noarchive=False,
)

def _keep_binary(item):
    norm = item[0].replace('\\\\', '/').lower()
    dropped = ('opencv_videoio_ffmpeg', 'pil/_avif', 'pil/_webp')
    return not any(tok in norm for tok in dropped)

def _keep_data(item):
    norm = item[0].replace('\\\\', '/').lower()
    if any(tok in norm for tok in ('mpl-data/fonts/afm', 'mpl-data/fonts/pdfcorefonts', 'mpl-data/sample_data')):
        return False
    if 'mpl-data/fonts/ttf/' in norm:
        font_name = norm.rsplit('/', 1)[-1]
        return font_name.startswith('dejavusans')
    return True

a.binaries = [b for b in a.binaries if _keep_binary(b)]
a.datas = [d for d in a.datas if _keep_data(d)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name={repr(APP_NAME)},
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude={repr(UPX_EXCLUDE)},
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
"""


def build_executable() -> None:
    root_dir = Path(__file__).resolve().parent
    entry_script = root_dir / "main.py"
    sample_dir = root_dir / "sample_data"

    if not entry_script.exists():
        raise FileNotFoundError(f"Entry point not found: {entry_script}")

    build_dir = root_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    spec_path = build_dir / f"{APP_NAME}.spec"
    spec_path.write_text(_render_spec(root_dir, entry_script, sample_dir), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        str(spec_path),
    ]
    subprocess.run(cmd, cwd=str(root_dir), check=True)


if __name__ == "__main__":
    build_executable()
