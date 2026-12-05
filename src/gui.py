from __future__ import annotations

"""Desktop Tkinter and Matplotlib GUI for 3D biomechanical joint reconstruction."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, cast


def _configure_runtime_environment() -> None:
    """Configure Tk deprecation silencing and a writable Matplotlib cache directory."""
    os.environ.setdefault("TK_SILENCE_DEPRECATION", "1")
    if "MPLCONFIGDIR" in os.environ:
        return
    default_mpl = Path.home() / ".matplotlib"
    if default_mpl.is_dir() and os.access(default_mpl, os.W_OK):
        return
    if not default_mpl.exists() and os.access(Path.home(), os.W_OK):
        return
    cache_dir = Path(tempfile.gettempdir()) / "biomech_joint_mpl_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache_dir)


_configure_runtime_environment()

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from PIL import Image, ImageTk

from src.biomechanics import (
    JOINT_GROUPS,
    JOINT_NAMES,
    SKELETON_EDGES,
    compute_all_joint_angles,
    compute_center_of_mass,
    compute_reconstruction_rmse_mm,
    export_coordinates_csv,
    label_anatomical_joints,
    smooth_trajectories,
)
from src.calibration import StereoRig, create_default_stereo_rig, load_stereo_rig
from src.image_processing import MARKER_GROUPS_BGR, MarkerDetectionResult, detect_joint_markers
from src.synthetic_dataset import MOTION_TYPES, generate_motion_sequence_3d, render_stereo_pair
from src.triangulation import match_stereo_detections, triangulate_point_svd

WINDOW_TITLE = "Biomechanical Joint 3D Reconstruction"
DEFAULT_FPS = 30.0
DEFAULT_NUM_FRAMES = 45

VIEW_STAGES: tuple[str, ...] = (
    "Detected Centroids",
    "Epipolar Correspondences",
    "Raw Camera Views",
    "HSV Threshold Mask",
    "Morphological Mask",
)

STAGE_ALIASES: dict[str, str] = {
    "annotated": "Detected Centroids",
    "centroids": "Detected Centroids",
    "epipolar": "Epipolar Correspondences",
    "raw": "Raw Camera Views",
    "hsv": "HSV Threshold Mask",
    "morph": "Morphological Mask",
    "morphological": "Morphological Mask",
}

PLOT_ANGLE_SERIES: tuple[tuple[str, str], ...] = (
    ("R_Knee", "#dc2626"),
    ("L_Knee", "#0284c7"),
    ("R_Hip", "#16a34a"),
    ("R_Elbow", "#d97706"),
)

TRACE_JOINTS_COLORS: tuple[tuple[str, str], ...] = (
    ("Pelvis", "#16a34a"),
    ("R_Wrist", "#dc2626"),
    ("R_Knee", "#ea580c"),
)

GROUP_PLOT_HEX: dict[str, str] = {
    "right": "#dc2626",
    "left": "#0284c7",
    "center": "#16a34a",
}


def resource_path(rel_path: str) -> Path:
    """Resolve a relative resource path for source execution and PyInstaller bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        bundled = Path(meipass) / rel_path
        if bundled.exists():
            return bundled
        adjacent = Path(sys.executable).resolve().parent / rel_path
        if adjacent.exists():
            return adjacent
        return bundled
    return Path(__file__).resolve().parent.parent / rel_path


@dataclass
class FrameRecord:
    """Stereo images, cached masks, 2D detections, matched markers, and raw 3D joints."""

    cam1_bgr: np.ndarray
    cam2_bgr: np.ndarray
    annotated_cam1: np.ndarray
    annotated_cam2: np.ndarray
    hsv_mask_cam1: np.ndarray
    hsv_mask_cam2: np.ndarray
    cleaned_mask_cam1: np.ndarray
    cleaned_mask_cam2: np.ndarray
    detections_cam1: list[dict[str, Any]]
    detections_cam2: list[dict[str, Any]]
    matched_markers: list[dict[str, Any]]
    raw_joints_3d: dict[str, np.ndarray]
    reproj_errors: dict[str, float]


@dataclass
class ManualOverride:
    """Manually digitized stereo point correspondence and triangulated 3D joint."""

    joint_name: str
    point_3d: np.ndarray
    uv1: np.ndarray
    uv2: np.ndarray
    reproj_error: float
    epipolar_error: float


@dataclass
class CanvasTransform:
    """Aspect-preserving mapping between image pixels (u, v) and canvas coordinates (x, y)."""

    img_w: int = 800
    img_h: int = 600
    disp_w: int = 384
    disp_h: int = 288
    pad_x: int = 0
    pad_y: int = 0

    def to_image_uv(self, canvas_x: float, canvas_y: float) -> tuple[float, float]:
        """Map canvas (x, y) coordinates to clamped image pixel coordinates (u, v)."""
        u_raw = (float(canvas_x) - self.pad_x) * (self.img_w / max(1.0, float(self.disp_w)))
        v_raw = (float(canvas_y) - self.pad_y) * (self.img_h / max(1.0, float(self.disp_h)))
        u_clamped = float(np.clip(u_raw, 0.0, float(max(0, self.img_w - 1))))
        v_clamped = float(np.clip(v_raw, 0.0, float(max(0, self.img_h - 1))))
        return u_clamped, v_clamped

    def to_canvas_xy(self, u: float, v: float) -> tuple[float, float]:
        """Map image pixel (u, v) coordinates to canvas (x, y) coordinates."""
        cx = self.pad_x + float(u) * (float(self.disp_w) / max(1.0, float(self.img_w)))
        cy = self.pad_y + float(v) * (float(self.disp_h) / max(1.0, float(self.img_h)))
        return cx, cy


def clip_epipolar_line(
    line_abc: np.ndarray,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Clip homogeneous 2D line a*u + b*v + c = 0 to image bounds [0, width-1] x [0, height-1]."""
    a, b, c = float(line_abc[0]), float(line_abc[1]), float(line_abc[2])
    w_max = float(max(1, width - 1))
    h_max = float(max(1, height - 1))
    eps = 1e-6
    pts: list[tuple[float, float]] = []

    if abs(b) > 1e-12:
        for u_val in (0.0, w_max):
            v_val = -(a * u_val + c) / b
            if -eps <= v_val <= h_max + eps:
                pts.append((u_val, float(np.clip(v_val, 0.0, h_max))))
    if abs(a) > 1e-12:
        for v_val in (0.0, h_max):
            u_val = -(b * v_val + c) / a
            if -eps <= u_val <= w_max + eps:
                pts.append((float(np.clip(u_val, 0.0, w_max)), v_val))

    unique_pts: list[tuple[float, float]] = []
    for cand in pts:
        if all( np.hypot(cand[0] - p[0], cand[1] - p[1]) > 0.5 for p in unique_pts ):
            unique_pts.append(cand)
    if len(unique_pts) < 2:
        return None

    best_pair = max(
        ((unique_pts[i], unique_pts[j]) for i in range(len(unique_pts)) for j in range(i + 1, len(unique_pts))),
        key=lambda pair: np.hypot(pair[0][0] - pair[1][0], pair[0][1] - pair[1][1]),
    )
    p1 = (int(round(best_pair[0][0])), int(round(best_pair[0][1])))
    p2 = (int(round(best_pair[1][0])), int(round(best_pair[1][1])))
    return p1, p2


def _render_epipolar_correspondences(
    rig: StereoRig,
    frame: FrameRecord,
    joints_3d: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Draw matched stereo 2D centroids and reciprocal epipolar lines across both camera views."""
    vis1 = frame.cam1_bgr.copy()
    vis2 = frame.cam2_bgr.copy()
    h1, w1 = vis1.shape[:2]
    h2, w2 = vis2.shape[:2]

    for match in frame.matched_markers:
        uv1 = np.asarray(match["uv1"], dtype=float)
        uv2 = np.asarray(match["uv2"], dtype=float)
        color = MARKER_GROUPS_BGR.get(str(match["group"]), (200, 200, 200))
        line_color = tuple(max(45, int(c * 0.62)) for c in color)

        try:
            seg2 = clip_epipolar_line(rig.epipolar_line_in_cam2(uv1), w2, h2)
            if seg2 is not None:
                cv2.line(vis2, seg2[0], seg2[1], line_color, 1, lineType=cv2.LINE_AA)
            seg1 = clip_epipolar_line(rig.epipolar_line_in_cam1(uv2), w1, h1)
            if seg1 is not None:
                cv2.line(vis1, seg1[0], seg1[1], line_color, 1, lineType=cv2.LINE_AA)
        except ValueError:
            pass

        p1_i = (int(round(uv1[0])), int(round(uv1[1])))
        p2_i = (int(round(uv2[0])), int(round(uv2[1])))
        cv2.circle(vis1, p1_i, 9, color, 2, lineType=cv2.LINE_AA)
        cv2.circle(vis2, p2_i, 9, color, 2, lineType=cv2.LINE_AA)
        cv2.drawMarker(vis1, p1_i, (245, 245, 245), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
        cv2.drawMarker(vis2, p2_i, (245, 245, 245), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)

    for joint_name, xyz in joints_3d.items():
        short_lbl = joint_name.replace("_Shoulder", "Sh").replace("_Elbow", "El").replace("_Wrist", "Wr")
        short_lbl = short_lbl.replace("_Ankle", "An").replace("_Knee", "Kn").replace("_Hip", "Hp")[:4]
        for cam, canvas_img in ((rig.cam1, vis1), (rig.cam2, vis2)):
            if cam.world_to_camera(xyz)[2] > 0.15:
                uv = cam.project(xyz)
                pos = (int(round(uv[0])) + 9, int(round(uv[1])) - 5)
                cv2.putText(canvas_img, short_lbl, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 238, 242), 1, cv2.LINE_AA)

    return vis1, vis2


def _overlay_manual_digitize(
    vis1: np.ndarray,
    vis2: np.ndarray,
    rig: StereoRig,
    overrides: dict[str, ManualOverride],
    pending_uv1: np.ndarray | None,
    pending_joint: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay active manual epipolar line and digitized stereo joint markers."""
    out1 = vis1.copy()
    out2 = vis2.copy()
    h2, w2 = out2.shape[:2]
    manual_bgr = (0, 215, 255)
    active_bgr = (255, 85, 255)

    for item in overrides.values():
        try:
            seg = clip_epipolar_line(rig.epipolar_line_in_cam2(item.uv1), w2, h2)
            if seg is not None:
                cv2.line(out2, seg[0], seg[1], (0, 165, 215), 1, lineType=cv2.LINE_AA)
        except ValueError:
            pass
        p1 = (int(round(item.uv1[0])), int(round(item.uv1[1])))
        p2 = (int(round(item.uv2[0])), int(round(item.uv2[1])))
        for img, pt in ((out1, p1), (out2, p2)):
            cv2.circle(img, pt, 10, manual_bgr, 2, lineType=cv2.LINE_AA)
            cv2.drawMarker(img, pt, manual_bgr, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
            cv2.putText(img, item.joint_name, (pt[0] + 10, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, manual_bgr, 1, cv2.LINE_AA)

    if pending_uv1 is not None:
        p1 = (int(round(pending_uv1[0])), int(round(pending_uv1[1])))
        cv2.circle(out1, p1, 11, active_bgr, 2, lineType=cv2.LINE_AA)
        cv2.drawMarker(out1, p1, active_bgr, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        cv2.putText(out1, f"{pending_joint} (Cam 1)", (p1[0] + 10, p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, active_bgr, 1, cv2.LINE_AA)
        try:
            line2 = rig.epipolar_line_in_cam2(pending_uv1)
            seg2 = clip_epipolar_line(line2, w2, h2)
            if seg2 is not None:
                cv2.line(out2, seg2[0], seg2[1], active_bgr, 2, lineType=cv2.LINE_AA)
                mid = ((seg2[0][0] + seg2[1][0]) // 2, max(18, (seg2[0][1] + seg2[1][1]) // 2 - 8))
                cv2.putText(out2, f"Epipolar line: {pending_joint}", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.44, active_bgr, 1, cv2.LINE_AA)
        except ValueError:
            pass

    return out1, out2


def _resolve_sample_pair_files() -> tuple[Path | None, Path | None, Path | None]:
    """Locate sample Camera 1 image, Camera 2 image, and calibration JSON in sample_data."""
    sample_dir = resource_path("sample_data")
    if not sample_dir.is_dir():
        return None, None, None

    calib_path: Path | None = None
    for name in ("calibration.json", "stereo_rig.json", "stereo_calibration.json", "rig.json"):
        cand = sample_dir / name
        if cand.is_file():
            calib_path = cand
            break
    if calib_path is None:
        json_files = sorted(sample_dir.glob("*.json"))
        if json_files:
            calib_path = json_files[0]

    for n1, n2 in (
        ("cam1.png", "cam2.png"),
        ("sample_cam1.png", "sample_cam2.png"),
        ("camera1.png", "camera2.png"),
        ("cam1.jpg", "cam2.jpg"),
    ):
        p1, p2 = sample_dir / n1, sample_dir / n2
        if p1.is_file() and p2.is_file():
            return p1, p2, calib_path

    imgs = [p for p in sorted(sample_dir.iterdir()) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
    cam1_matches = [p for p in imgs if "cam1" in p.stem.lower() or "left" in p.stem.lower()]
    cam2_matches = [p for p in imgs if "cam2" in p.stem.lower() or "right" in p.stem.lower()]
    if cam1_matches and cam2_matches:
        return cam1_matches[0], cam2_matches[0], calib_path
    return None, None, calib_path


class BiomechanicalApp:
    """Main desktop GUI controller for stereo-vision 3D biomechanical joint reconstruction."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry("1360x840")
        self.root.minsize(1120, 720)

        self._init_state()
        self._configure_styles()
        self._build_layout()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Destroy>", self._on_root_destroy)
        self._bind_keyboard_shortcuts()
        if str(self.root.state()) != "withdrawn":
            self.status_var.set("Initializing stereo capture volume and 3D sequence...")
            self.root.update_idletasks()
        self.reconstruct_sequence("squat", num_frames=DEFAULT_NUM_FRAMES)

    def _init_state(self) -> None:
        """Initialize stereo rig, sequence buffers, Tk variables, and UI state."""
        self.rig: StereoRig = create_default_stereo_rig((800, 600))
        self.label_to_motion: dict[str, str] = {v: k for k, v in MOTION_TYPES.items()}
        self.frames: list[FrameRecord] = []
        self.gt_frames_3d: list[dict[str, np.ndarray]] | None = None
        self.effective_frames_3d: list[dict[str, np.ndarray]] = []
        self.effective_errors: list[dict[str, float]] = []
        self.angle_series: dict[str, list[float]] = {name: [] for name, _ in PLOT_ANGLE_SERIES}
        self.manual_overrides: dict[int, dict[str, ManualOverride]] = {}
        self.pending_uv1: np.ndarray | None = None
        self.pending_joint: str = JOINT_NAMES[0]
        self.custom_cam1_bgr: np.ndarray | None = None
        self.custom_cam2_bgr: np.ndarray | None = None
        self.source_label: str = MOTION_TYPES["squat"]

        self.current_frame: int = 0
        self.fps: float = DEFAULT_FPS
        self.is_playing: bool = False
        self._play_after_id: str | None = None
        self._resize_after_id: str | None = None
        self._slider_after_id: str | None = None
        self._closed: bool = False
        self._view_initialized: bool = False
        self._updating_slider: bool = False

        self._photo_cam1: ImageTk.PhotoImage | None = None
        self._photo_cam2: ImageTk.PhotoImage | None = None
        self._canvas_img_ids: dict[int, int | None] = {1: None, 2: None}
        self._tree_row_names: list[str] = []
        self._tree_row_ids: dict[str, str] = {}
        self._transforms: dict[int, CanvasTransform] = {1: CanvasTransform(), 2: CanvasTransform()}
        self._last_canvas_sizes: dict[int, tuple[int, int]] = {1: (0, 0), 2: (0, 0)}

        self.motion_var = tk.StringVar(master=self.root, value=MOTION_TYPES["squat"])
        self.stage_var = tk.StringVar(master=self.root, value=VIEW_STAGES[0])
        self.noise_var = tk.DoubleVar(master=self.root, value=2.0)
        self.sat_min_var = tk.IntVar(master=self.root, value=110)
        self.smooth_var = tk.BooleanVar(master=self.root, value=True)
        self.show_trace_var = tk.BooleanVar(master=self.root, value=True)
        self.mode_var = tk.StringVar(master=self.root, value="auto")
        self.manual_mode_var = tk.BooleanVar(master=self.root, value=False)
        self.target_joint_var = tk.StringVar(master=self.root, value="R_Knee")
        self.frame_label_var = tk.StringVar(master=self.root, value="Frame: 1 / 45 (0.00 s)")
        self.status_var = tk.StringVar(master=self.root, value="Ready.")

        self.detected_metric_var = tk.StringVar(master=self.root, value="0 / 15")
        self.reproj_metric_var = tk.StringVar(master=self.root, value="0.00 px")
        self.rmse_metric_var = tk.StringVar(master=self.root, value="0.00 mm")
        self.com_metric_var = tk.StringVar(master=self.root, value="(+0.000, +0.000, +0.000) m")
        self.knee_angle_var = tk.StringVar(master=self.root, value="-- / --")
        self.hip_angle_var = tk.StringVar(master=self.root, value="-- / --")
        self.elbow_angle_var = tk.StringVar(master=self.root, value="-- / --")

    def _configure_styles(self) -> None:
        """Apply cross-platform ttk theme and clean scientific typography."""
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        bg_color = "#f1f5f9"
        self.root.configure(bg=bg_color)
        style.configure(".", font=("Helvetica", 10))
        style.configure("TFrame", background=bg_color)
        style.configure("Toolbar.TFrame", background="#e2e8f0")
        style.configure("Toolbar.TLabel", background="#e2e8f0", foreground="#0f172a")
        style.configure("Toolbar.TCheckbutton", background="#e2e8f0", foreground="#0f172a")
        style.configure("Toolbar.TRadiobutton", background="#e2e8f0", foreground="#0f172a")
        style.configure("TLabelframe", background=bg_color)
        style.configure("TLabelframe.Label", background=bg_color, foreground="#0f172a", font=("Helvetica", 10, "bold"))
        style.configure("MetricKey.TLabel", background=bg_color, foreground="#334155", font=("Helvetica", 9, "bold"))
        style.configure("MetricVal.TLabel", background=bg_color, foreground="#0f172a", font=("Courier", 10))
        style.configure("Status.TLabel", background="#cbd5e1", foreground="#0f172a", font=("Helvetica", 9))
        style.configure("Treeview", rowheight=22, font=("Courier", 10), fieldbackground="#ffffff", background="#ffffff")
        style.configure("Treeview.Heading", font=("Helvetica", 9, "bold"))

    def _build_layout(self) -> None:
        """Assemble top control bars, main 3-column workspace, and status bar."""
        self._build_top_toolbar()
        self._build_mode_file_bar()

        workspace = ttk.Frame(self.root, padding=(6, 4, 6, 4))
        workspace.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        workspace.columnconfigure(0, weight=3, minsize=340)
        workspace.columnconfigure(1, weight=5, minsize=430)
        workspace.columnconfigure(2, weight=3, minsize=320)
        workspace.rowconfigure(0, weight=1)

        self._build_left_stereo_column(workspace)
        self._build_center_plot_column(workspace)
        self._build_right_metrics_column(workspace)

        status_bar = ttk.Frame(self.root, style="Toolbar.TFrame", padding=(8, 3))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(status_bar, textvariable=self.status_var, style="Status.TLabel", anchor=tk.W).pack(fill=tk.X)

    def _build_top_toolbar(self) -> None:
        """Create motion selector, frame playback controls, stage selector, and HSV/noise parameters."""
        bar = ttk.Frame(self.root, style="Toolbar.TFrame", padding=(8, 5))
        bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(bar, text="Motion:", style="Toolbar.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.motion_combo = ttk.Combobox(
            bar,
            textvariable=self.motion_var,
            values=list(MOTION_TYPES.values()),
            state="readonly",
            width=15,
        )
        self.motion_combo.pack(side=tk.LEFT, padx=(0, 4))
        self.motion_combo.bind("<<ComboboxSelected>>", lambda _e: self.reconstruct_sequence())

        ttk.Button(bar, text="Reconstruct Sequence", command=self.reconstruct_sequence).pack(side=tk.LEFT, padx=(0, 10))

        self.play_btn = ttk.Button(bar, text="Play / Pause", width=12, command=self.toggle_playback)
        self.play_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Prev", width=5, command=lambda: self.step_frame(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Next", width=5, command=lambda: self.step_frame(1)).pack(side=tk.LEFT, padx=(2, 6))

        self.frame_slider = ttk.Scale(
            bar,
            from_=0,
            to=DEFAULT_NUM_FRAMES - 1,
            orient=tk.HORIZONTAL,
            length=130,
            command=self._on_frame_slider,
        )
        self.frame_slider.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(bar, textvariable=self.frame_label_var, style="Toolbar.TLabel", width=21).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(bar, text="Stage:", style="Toolbar.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.stage_combo = ttk.Combobox(bar, textvariable=self.stage_var, values=list(VIEW_STAGES), state="readonly", width=21)
        self.stage_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.stage_combo.bind("<<ComboboxSelected>>", lambda _e: self.refresh_all_views())

        ttk.Label(bar, text="Noise:", style="Toolbar.TLabel").pack(side=tk.LEFT, padx=(0, 2))
        self.noise_spin = ttk.Spinbox(bar, from_=0.0, to=8.0, increment=0.5, textvariable=self.noise_var, width=4, format="%.1f")
        self.noise_spin.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(bar, text="Sat Min:", style="Toolbar.TLabel").pack(side=tk.LEFT, padx=(0, 2))
        self.sat_spin = ttk.Spinbox(
            bar,
            from_=60,
            to=180,
            increment=5,
            textvariable=self.sat_min_var,
            width=4,
            command=self.on_processing_params_changed,
        )
        self.sat_spin.pack(side=tk.LEFT, padx=(0, 6))
        self.sat_spin.bind("<Return>", lambda _e: self.on_processing_params_changed())

        ttk.Checkbutton(
            bar,
            text="Smooth 3D",
            variable=self.smooth_var,
            style="Toolbar.TCheckbutton",
            command=self._on_smooth_toggled,
        ).pack(side=tk.LEFT, padx=(2, 0))

    def _build_mode_file_bar(self) -> None:
        """Create stereo file loader controls, manual epipolar digitize mode switcher, and CSV export."""
        bar = ttk.Frame(self.root, style="Toolbar.TFrame", padding=(8, 4))
        bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(bar, text="Load Stereo Pair...", command=self.prompt_load_stereo_pair).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(bar, text="Load Cam 1", command=self.prompt_load_cam1).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Load Cam 2", command=self.prompt_load_cam2).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Load Calibration JSON", command=self.prompt_load_calibration).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Load Sample Pair", command=self.load_sample_pair).pack(side=tk.LEFT, padx=(2, 10))

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        ttk.Radiobutton(
            bar,
            text="Automated HSV Mode",
            value="auto",
            variable=self.mode_var,
            style="Toolbar.TRadiobutton",
            command=self._on_mode_radio_changed,
        ).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Radiobutton(
            bar,
            text="Manual Epipolar Digitize",
            value="manual",
            variable=self.mode_var,
            style="Toolbar.TRadiobutton",
            command=self._on_mode_radio_changed,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(bar, text="Target Joint:", style="Toolbar.TLabel").pack(side=tk.LEFT, padx=(2, 3))
        self.target_joint_combo = ttk.Combobox(
            bar,
            textvariable=self.target_joint_var,
            values=[*JOINT_NAMES, "Custom_Point"],
            width=12,
        )
        self.target_joint_combo.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="Clear Manual Points", command=self.clear_manual_points).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(bar, text="Export 3D CSV...", command=self.prompt_export_csv).pack(side=tk.RIGHT, padx=(4, 0))

    def _build_left_stereo_column(self, parent: ttk.Frame) -> None:
        """Build stacked 4:3 Camera 1 and Camera 2 canvases with click and resize bindings."""
        col = ttk.Frame(parent)
        col.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        col.columnconfigure(0, weight=1)
        col.rowconfigure(0, weight=1)
        col.rowconfigure(1, weight=1)

        cam1_box = ttk.LabelFrame(col, text="Camera 1 View (Left Calibrated Pinhole)", padding=4)
        cam1_box.grid(row=0, column=0, sticky="nsew", pady=(0, 3))
        self.cam1_canvas = tk.Canvas(cam1_box, width=384, height=288, bg="#1c1e22", highlightthickness=1, highlightbackground="#64748b")
        self.cam1_canvas.pack(fill=tk.BOTH, expand=True)
        self.cam1_canvas.bind("<Button-1>", self.on_cam1_click)
        self.cam1_canvas.bind("<Configure>", lambda e: self._on_canvas_configure(1, e))

        cam2_box = ttk.LabelFrame(col, text="Camera 2 View (Right Calibrated Pinhole)", padding=4)
        cam2_box.grid(row=1, column=0, sticky="nsew", pady=(3, 0))
        self.cam2_canvas = tk.Canvas(cam2_box, width=384, height=288, bg="#1c1e22", highlightthickness=1, highlightbackground="#64748b")
        self.cam2_canvas.pack(fill=tk.BOTH, expand=True)
        self.cam2_canvas.bind("<Button-1>", self.on_cam2_click)
        self.cam2_canvas.bind("<Configure>", lambda e: self._on_canvas_configure(2, e))

    def _build_center_plot_column(self, parent: ttk.Frame) -> None:
        """Build embedded Matplotlib 3D Cartesian skeleton axes and 2D joint angle timeline."""
        col = ttk.LabelFrame(parent, text="3D Cartesian Reconstruction & Biomechanical Joint Angles", padding=4)
        col.grid(row=0, column=1, sticky="nsew", padx=4)

        top_opts = ttk.Frame(col)
        top_opts.pack(side=tk.TOP, fill=tk.X, pady=(0, 2))
        ttk.Checkbutton(
            top_opts,
            text="Show 3D Trajectories (Pelvis / R_Wrist / R_Knee)",
            variable=self.show_trace_var,
            command=self._refresh_plots_only,
        ).pack(side=tk.LEFT)
        ttk.Label(top_opts, text="Drag 3D plot to rotate view", foreground="#475569").pack(side=tk.RIGHT)

        self.figure = Figure(figsize=(5.4, 5.8), dpi=88, facecolor="#f8fafc")
        gs = self.figure.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.28, left=0.11, right=0.96, top=0.96, bottom=0.08)
        self.ax3d: Axes3D = cast(Axes3D, self.figure.add_subplot(gs[0], projection="3d"))
        self.ax2d = self.figure.add_subplot(gs[1])

        self.mpl_canvas = FigureCanvasTkAgg(self.figure, master=col)
        self.mpl_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.ax3d.mouse_init()
        self._init_plot_artists()

    def _build_right_metrics_column(self, parent: ttk.Frame) -> None:
        """Build summary accuracy/angle metrics panel and 15-joint + CoM coordinate Treeview."""
        col = ttk.Frame(parent)
        col.grid(row=0, column=2, sticky="nsew", padx=(4, 0))
        col.columnconfigure(0, weight=1)
        col.rowconfigure(1, weight=1)

        metrics = ttk.LabelFrame(col, text="Accuracy & Biomechanical Summary", padding=6)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        metrics.columnconfigure(1, weight=1)

        rows = (
            ("Detected Joints:", self.detected_metric_var),
            ("Mean Reproj Error:", self.reproj_metric_var),
            ("3D RMSE vs GT:", self.rmse_metric_var),
            ("Center of Mass:", self.com_metric_var),
            ("Knee Angle (R / L):", self.knee_angle_var),
            ("Hip Angle (R / L):", self.hip_angle_var),
            ("Elbow Angle (R / L):", self.elbow_angle_var),
        )
        for idx, (label_txt, var) in enumerate(rows):
            ttk.Label(metrics, text=label_txt, style="MetricKey.TLabel").grid(row=idx, column=0, sticky="w", pady=1, padx=(0, 6))
            ttk.Label(metrics, textvariable=var, style="MetricVal.TLabel").grid(row=idx, column=1, sticky="e", pady=1)

        table_box = ttk.LabelFrame(col, text="3D Cartesian Joint Coordinates", padding=4)
        table_box.grid(row=1, column=0, sticky="nsew")
        table_box.columnconfigure(0, weight=1)
        table_box.rowconfigure(0, weight=1)

        cols = ("joint", "x_m", "y_m", "z_m", "err_px")
        self.tree = ttk.Treeview(table_box, columns=cols, show="headings", height=16, selectmode="browse")
        headings = (("joint", "Joint", 96, tk.W), ("x_m", "X (m)", 64, tk.E), ("y_m", "Y (m)", 64, tk.E), ("z_m", "Z (m)", 64, tk.E), ("err_px", "Err (px)", 58, tk.E))
        for col_id, title, width, anchor in headings:
            self.tree.heading(col_id, text=title, anchor=anchor)
            self.tree.column(col_id, width=width, minwidth=50, anchor=anchor, stretch=True)

        scroll = ttk.Scrollbar(table_box, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

    def _safe_noise_std(self) -> float:
        """Read sensor noise standard deviation clamped to [0.0, 8.0]."""
        try:
            return float(np.clip(float(self.noise_var.get()), 0.0, 8.0))
        except (tk.TclError, ValueError):
            return 2.0

    def _safe_sat_min(self) -> int:
        """Read minimum HSV saturation threshold clamped to [60, 180]."""
        try:
            return int(np.clip(int(float(self.sat_min_var.get())), 60, 180))
        except (tk.TclError, ValueError):
            return 110

    def reconstruct_sequence(self, motion: str | None = None, num_frames: int = DEFAULT_NUM_FRAMES) -> None:
        """Generate synthetic stereo motion sequence and run full 3D reconstruction pipeline."""
        self.stop_playback()
        if motion is None:
            selected_label = self.motion_var.get()
            motion_key = self.label_to_motion.get(selected_label, "squat")
        elif motion in MOTION_TYPES:
            motion_key = motion
            self.motion_var.set(MOTION_TYPES[motion_key])
        elif motion in self.label_to_motion:
            motion_key = self.label_to_motion[motion]
            self.motion_var.set(motion)
        else:
            raise ValueError(f"Unsupported motion '{motion}'.")

        noise_std = self._safe_noise_std()
        gt_frames = generate_motion_sequence_3d(motion=motion_key, num_frames=num_frames, fps=self.fps)
        raw_pairs = [
            render_stereo_pair(self.rig, gt_pose, noise_std=noise_std, seed=1000 + idx)
            for idx, gt_pose in enumerate(gt_frames)
        ]
        self.custom_cam1_bgr = None
        self.custom_cam2_bgr = None
        self._process_stereo_frames(raw_pairs, gt_frames, source_name=MOTION_TYPES[motion_key])

    def _process_stereo_frames(
        self,
        raw_pairs: list[tuple[np.ndarray, np.ndarray]],
        gt_frames: list[dict[str, np.ndarray]] | None,
        source_name: str,
    ) -> None:
        """Detect 2D markers, match via epipolar geometry, triangulate, and label 15 joints."""
        sat_min = self._safe_sat_min()
        records: list[FrameRecord] = []
        prev_joints: dict[str, np.ndarray] | None = None

        for img1, img2 in raw_pairs:
            det1 = detect_joint_markers(img1, sat_min=sat_min)
            det2 = detect_joint_markers(img2, sat_min=sat_min)
            matched = match_stereo_detections(self.rig, det1.detections, det2.detections)
            joints_3d, reproj_errs = label_anatomical_joints(matched, prev_joints_3d=prev_joints)
            if len(joints_3d) == len(JOINT_NAMES):
                prev_joints = joints_3d
            records.append(
                FrameRecord(
                    cam1_bgr=img1,
                    cam2_bgr=img2,
                    annotated_cam1=det1.annotated_bgr,
                    annotated_cam2=det2.annotated_bgr,
                    hsv_mask_cam1=det1.hsv_mask,
                    hsv_mask_cam2=det2.hsv_mask,
                    cleaned_mask_cam1=det1.cleaned_mask,
                    cleaned_mask_cam2=det2.cleaned_mask,
                    detections_cam1=det1.detections,
                    detections_cam2=det2.detections,
                    matched_markers=matched,
                    raw_joints_3d=joints_3d,
                    reproj_errors=reproj_errs,
                )
            )

        self.frames = records
        self.gt_frames_3d = gt_frames
        self.source_label = source_name
        self.manual_overrides.clear()
        self.pending_uv1 = None
        self.current_frame = 0

        max_idx = max(0, len(self.frames) - 1)
        self._updating_slider = True
        self.frame_slider.configure(from_=0, to=max(1, max_idx) if max_idx > 0 else 0)
        self.frame_slider.set(0)
        self._updating_slider = False

        self._recompute_effective_trajectories()
        self.status_var.set(f"Reconstructed {source_name} ({len(self.frames)} frame(s), Sat Min={sat_min}).")
        self.refresh_all_views()

    def _recompute_effective_trajectories(self) -> None:
        """Apply optional temporal smoothing and merge per-frame manual joint overrides."""
        raw_seq = [rec.raw_joints_3d for rec in self.frames]
        base_seq = (
            smooth_trajectories(raw_seq, window=5)
            if self.smooth_var.get() and len(raw_seq) > 1
            else [{k: v.copy() for k, v in frame.items()} for frame in raw_seq]
        )

        eff_frames: list[dict[str, np.ndarray]] = []
        eff_errors: list[dict[str, float]] = []
        for idx, joints in enumerate(base_seq):
            merged_j = {k: v.copy() for k, v in joints.items()}
            merged_e = dict(self.frames[idx].reproj_errors)
            for name, override in self.manual_overrides.get(idx, {}).items():
                merged_j[name] = override.point_3d.copy()
                merged_e[name] = float(override.reproj_error)
            eff_frames.append(merged_j)
            eff_errors.append(merged_e)

        self.effective_frames_3d = eff_frames
        self.effective_errors = eff_errors
        self.angle_series = {name: [] for name, _ in PLOT_ANGLE_SERIES}
        for joints in eff_frames:
            angs = compute_all_joint_angles(joints)
            for name, _ in PLOT_ANGLE_SERIES:
                self.angle_series[name].append(float(angs.get(name, np.nan)))
        self._sync_trajectory_and_angle_artists()

    def on_processing_params_changed(self) -> None:
        """Re-segment and re-triangulate current stereo images using updated HSV Sat Min."""
        if not self.frames:
            return
        saved_frame = self.current_frame
        saved_overrides = {k: dict(v) for k, v in self.manual_overrides.items()}
        raw_pairs = [(rec.cam1_bgr, rec.cam2_bgr) for rec in self.frames]
        self._process_stereo_frames(raw_pairs, self.gt_frames_3d, source_name=self.source_label)
        self.manual_overrides = saved_overrides
        self.current_frame = min(saved_frame, max(0, len(self.frames) - 1))
        self._recompute_effective_trajectories()
        self.set_frame(self.current_frame)

    def _on_smooth_toggled(self) -> None:
        """Recompute trajectories with or without zero-phase smoothing and refresh UI."""
        self._recompute_effective_trajectories()
        self.refresh_all_views()

    def set_view_stage(self, stage_name: str) -> None:
        """Switch camera visualization stage by display name or short alias."""
        resolved = STAGE_ALIASES.get(stage_name.lower(), stage_name)
        if resolved not in VIEW_STAGES:
            raise ValueError(f"Unknown view stage '{stage_name}'. Expected one of {VIEW_STAGES}.")
        self.stage_var.set(resolved)
        self.refresh_all_views()

    def _bind_keyboard_shortcuts(self) -> None:
        """Bind Left/Right frame stepping and Spacebar playback toggle on main window."""
        self.root.bind("<Left>", self._on_key_left)
        self.root.bind("<Right>", self._on_key_right)
        self.root.bind("<space>", self._on_key_space)

    @staticmethod
    def _is_text_input_widget(widget: Any) -> bool:
        if widget is None:
            return False
        cls_name = str(widget.winfo_class())
        return cls_name in {"Entry", "TEntry", "Spinbox", "TSpinbox", "TCombobox"}

    def _on_key_left(self, event: Any) -> None:
        if not self._is_text_input_widget(getattr(event, "widget", None)):
            self.step_frame(-1)

    def _on_key_right(self, event: Any) -> None:
        if not self._is_text_input_widget(getattr(event, "widget", None)):
            self.step_frame(1)

    def _on_key_space(self, event: Any) -> None:
        if not self._is_text_input_widget(getattr(event, "widget", None)):
            self.toggle_playback()

    def toggle_playback(self) -> None:
        """Start or pause 30 FPS motion sequence playback."""
        if len(self.frames) <= 1:
            return
        if self.is_playing:
            self.stop_playback()
        else:
            self.is_playing = True
            self._schedule_next_tick()

    def stop_playback(self) -> None:
        """Stop active playback timer cleanly."""
        self.is_playing = False
        if self._play_after_id is not None:
            try:
                self.root.after_cancel(self._play_after_id)
            except tk.TclError:
                pass
            self._play_after_id = None

    def _schedule_next_tick(self) -> None:
        """Schedule the next playback frame advance."""
        if self.is_playing and not self._closed:
            delay_ms = max(20, int(round(1000.0 / self.fps)))
            self._play_after_id = self.root.after(delay_ms, self._playback_tick)

    def _playback_tick(self) -> None:
        """Advance playback by one frame with wrap-around."""
        self._play_after_id = None
        if not self.is_playing or self._closed or len(self.frames) <= 1:
            return
        next_idx = (self.current_frame + 1) % len(self.frames)
        self.set_frame(next_idx)
        self._schedule_next_tick()

    def step_frame(self, delta: int) -> None:
        """Step backward or forward by delta frames."""
        if not self.frames:
            return
        self.stop_playback()
        new_idx = (self.current_frame + int(delta)) % len(self.frames)
        self.set_frame(new_idx)

    def set_frame(self, frame_idx: int) -> None:
        """Jump to a specific frame index and update canvases, plots, and coordinate table."""
        if not self.frames:
            return
        clamped = int(np.clip(frame_idx, 0, len(self.frames) - 1))
        self.current_frame = clamped
        self.pending_uv1 = None
        self._updating_slider = True
        self.frame_slider.set(clamped)
        self._updating_slider = False
        self.refresh_all_views()

    def _on_frame_slider(self, raw_value: str) -> None:
        """Coalesce rapid slider drag events so scrubbing stays responsive."""
        if self._updating_slider or not self.frames:
            return
        idx = int(np.clip(int(round(float(raw_value))), 0, len(self.frames) - 1))
        if idx != self.current_frame:
            self.stop_playback()
            self.current_frame = idx
            self.pending_uv1 = None
            if self._slider_after_id is None:
                self._slider_after_id = self.root.after(12, self._flush_slider_frame)

    def _flush_slider_frame(self) -> None:
        self._slider_after_id = None
        if not self._closed and self.frames:
            self.refresh_all_views()

    def prompt_load_stereo_pair(self) -> None:
        """Prompt user for Camera 1 and Camera 2 stereo image files."""
        types = [("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        p1 = filedialog.askopenfilename(parent=self.root, title="Select Camera 1 Image", filetypes=types)
        if not p1:
            return
        p2 = filedialog.askopenfilename(parent=self.root, title="Select Camera 2 Image", filetypes=types)
        if not p2:
            return
        self.load_custom_stereo_files(p1, p2)

    def prompt_load_cam1(self) -> None:
        """Prompt user to load Camera 1 image and reconstruct if Camera 2 is available."""
        types = [("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        path = filedialog.askopenfilename(parent=self.root, title="Select Camera 1 Image", filetypes=types)
        if not path:
            return
        img1 = cv2.imread(path, cv2.IMREAD_COLOR)
        if img1 is None:
            messagebox.showerror("Load Error", f"Could not read image file:\n{path}", parent=self.root)
            return
        self.custom_cam1_bgr = img1
        img2 = self.custom_cam2_bgr if self.custom_cam2_bgr is not None else (self.frames[self.current_frame].cam2_bgr if self.frames else img1.copy())
        self.load_custom_stereo_arrays(img1, img2, label=f"Cam1: {Path(path).name}")

    def prompt_load_cam2(self) -> None:
        """Prompt user to load Camera 2 image and reconstruct stereo pair."""
        types = [("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        path = filedialog.askopenfilename(parent=self.root, title="Select Camera 2 Image", filetypes=types)
        if not path:
            return
        img2 = cv2.imread(path, cv2.IMREAD_COLOR)
        if img2 is None:
            messagebox.showerror("Load Error", f"Could not read image file:\n{path}", parent=self.root)
            return
        self.custom_cam2_bgr = img2
        img1 = self.custom_cam1_bgr if self.custom_cam1_bgr is not None else (self.frames[self.current_frame].cam1_bgr if self.frames else img2.copy())
        self.load_custom_stereo_arrays(img1, img2, label=f"Stereo Pair ({Path(path).name})")

    def prompt_load_calibration(self) -> None:
        """Prompt user for a stereo calibration JSON file and re-triangulate."""
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Select Stereo Calibration JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.rig = load_stereo_rig(path)
        except Exception as exc:
            messagebox.showerror("Calibration Error", f"Invalid calibration JSON:\n{exc}", parent=self.root)
            return
        raw_pairs = [(rec.cam1_bgr, rec.cam2_bgr) for rec in self.frames]
        if raw_pairs:
            self._process_stereo_frames(raw_pairs, self.gt_frames_3d, source_name=self.source_label)
        self.status_var.set(f"Loaded stereo calibration from {Path(path).name}.")

    def load_custom_stereo_files(
        self,
        cam1_path: str | Path,
        cam2_path: str | Path,
        calib_path: str | Path | None = None,
    ) -> None:
        """Load Camera 1/2 images and optional calibration JSON from disk and reconstruct."""
        img1 = cv2.imread(str(cam1_path), cv2.IMREAD_COLOR)
        img2 = cv2.imread(str(cam2_path), cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise ValueError("Failed to load one or both stereo camera images.")
        rig = load_stereo_rig(calib_path) if calib_path is not None else None
        self.custom_cam1_bgr = img1
        self.custom_cam2_bgr = img2
        label = f"{Path(cam1_path).name} + {Path(cam2_path).name}"
        self.load_custom_stereo_arrays(img1, img2, rig=rig, label=label)

    def load_custom_stereo_arrays(
        self,
        img1_bgr: np.ndarray,
        img2_bgr: np.ndarray,
        rig: StereoRig | None = None,
        label: str = "Custom Stereo Pair",
    ) -> None:
        """Reconstruct a single external/sample stereo image pair without ground truth."""
        self.stop_playback()
        if rig is not None:
            self.rig = rig
        elif (img1_bgr.shape[1], img1_bgr.shape[0]) != self.rig.cam1.image_size:
            self.rig = create_default_stereo_rig((int(img1_bgr.shape[1]), int(img1_bgr.shape[0])))
        self._process_stereo_frames([(img1_bgr, img2_bgr)], gt_frames=None, source_name=label)

    def load_sample_pair(self) -> None:
        """Load bundled sample stereo pair via resource_path('sample_data/...') or synthesize fallback."""
        p1, p2, calib = _resolve_sample_pair_files()
        if p1 is not None and p2 is not None:
            self.load_custom_stereo_files(p1, p2, calib_path=calib)
            self.status_var.set(f"Loaded bundled sample stereo pair from {p1.parent.name}/ ({p1.name}, {p2.name}).")
            return

        sample_rig = load_stereo_rig(calib) if calib is not None else create_default_stereo_rig((800, 600))
        sample_pose = generate_motion_sequence_3d("squat", num_frames=23, fps=self.fps)[11]
        img1, img2 = render_stereo_pair(sample_rig, sample_pose, noise_std=self._safe_noise_std(), seed=42)
        self.custom_cam1_bgr = img1
        self.custom_cam2_bgr = img2
        self.load_custom_stereo_arrays(img1, img2, rig=sample_rig, label="Sample Stereo Pair")
        self.status_var.set("Loaded calibrated sample stereo pair.")

    def prompt_export_csv(self) -> None:
        """Open Save-As dialog and export 3D Cartesian coordinates to CSV."""
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export 3D Coordinates CSV",
            defaultextension=".csv",
            initialfile="reconstructed_joints_3d.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        self.export_csv(path)

    def export_csv(self, filepath: str | Path) -> None:
        """Export reconstructed per-frame 3D joint and CoM coordinates to CSV."""
        export_coordinates_csv(
            filepath=filepath,
            frames_3d=self.effective_frames_3d,
            reproj_errors=self.effective_errors,
            fps=self.fps,
        )
        self.status_var.set(f"Exported 3D coordinates ({len(self.effective_frames_3d)} frame(s)) to {Path(filepath).name}.")

    def set_manual_mode(self, enabled: bool) -> None:
        """Enable or disable interactive Manual Epipolar Digitize mode."""
        self.manual_mode_var.set(bool(enabled))
        self.mode_var.set("manual" if enabled else "auto")
        self.pending_uv1 = None
        if enabled:
            joint = self.target_joint_var.get().strip() or JOINT_NAMES[0]
            self.status_var.set(f"Manual Epipolar Digitize active: click '{joint}' on Camera 1, then along epipolar line on Camera 2.")
        else:
            self.status_var.set("Automated HSV segmentation and epipolar matching mode active.")
        self.refresh_all_views()

    def _on_mode_radio_changed(self) -> None:
        """Synchronize radio button mode change with Manual Epipolar Digitize state."""
        self.set_manual_mode(self.mode_var.get() == "manual")

    def canvas_to_image_uv(self, cam_index: int, canvas_x: float, canvas_y: float) -> tuple[float, float]:
        """Convert canvas click coordinates (x, y) into exact image pixel coordinates (u, v)."""
        return self._transforms[cam_index].to_image_uv(canvas_x, canvas_y)

    def image_to_canvas_xy(self, cam_index: int, u: float, v: float) -> tuple[float, float]:
        """Convert image pixel coordinates (u, v) into canvas coordinates (x, y)."""
        return self._transforms[cam_index].to_canvas_xy(u, v)

    def on_cam1_click(self, event: Any) -> None:
        """Handle mouse click on Camera 1 canvas in Manual Epipolar Digitize mode."""
        if not self.manual_mode_var.get() and self.mode_var.get() != "manual":
            return
        self.stop_playback()
        u1, v1 = self.canvas_to_image_uv(1, float(event.x), float(event.y))
        self.digitize_cam1_uv(u1, v1)

    def on_cam2_click(self, event: Any) -> None:
        """Handle mouse click on Camera 2 canvas in Manual Epipolar Digitize mode."""
        if not self.manual_mode_var.get() and self.mode_var.get() != "manual":
            return
        self.stop_playback()
        u2, v2 = self.canvas_to_image_uv(2, float(event.x), float(event.y))
        self.digitize_cam2_uv(u2, v2)

    def digitize_cam1_uv(self, u1: float, v1: float) -> np.ndarray:
        """Record Camera 1 pixel uv1 and draw induced epipolar line across Camera 2."""
        joint_name = self.target_joint_var.get().strip() or "Custom_Point"
        self.pending_joint = joint_name
        self.pending_uv1 = np.array([float(u1), float(v1)], dtype=float)
        epi_line = self.rig.epipolar_line_in_cam2(self.pending_uv1)
        self.status_var.set(
            f"Cam 1 '{joint_name}' at ({u1:.1f}, {v1:.1f}) px -> Epipolar line "
            f"({epi_line[0]:+.4f}*u {epi_line[1]:+.4f}*v {epi_line[2]:+.1f} = 0) drawn in Cam 2. Click Cam 2 to triangulate."
        )
        self.refresh_all_views()
        return epi_line

    def digitize_cam2_uv(self, u2: float, v2: float) -> dict[str, Any] | None:
        """Triangulate pending Camera 1 point with Camera 2 pixel uv2 via linear SVD."""
        if self.pending_uv1 is None:
            self.status_var.set("Manual Epipolar Digitize: click target joint on Camera 1 first.")
            return None

        uv1 = self.pending_uv1.copy()
        uv2 = np.array([float(u2), float(v2)], dtype=float)
        joint_name = self.pending_joint
        line2 = self.rig.epipolar_line_in_cam2(uv1)
        perp_epi_px = abs(float(line2[0] * uv2[0] + line2[1] * uv2[1] + line2[2]))
        xyz, reproj_px = triangulate_point_svd(self.rig.cam1.P, self.rig.cam2.P, uv1, uv2)

        override = ManualOverride(
            joint_name=joint_name,
            point_3d=xyz,
            uv1=uv1,
            uv2=uv2,
            reproj_error=reproj_px,
            epipolar_error=perp_epi_px,
        )
        self.manual_overrides.setdefault(self.current_frame, {})[joint_name] = override
        self.pending_uv1 = None

        self._recompute_effective_trajectories()
        self.status_var.set(
            f"Triangulated '{joint_name}': XYZ=({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f}) m | "
            f"Perp Epipolar Err={perp_epi_px:.2f} px | Reproj Err={reproj_px:.2f} px."
        )
        self.refresh_all_views()
        return {
            "joint": joint_name,
            "point_3d": xyz.copy(),
            "uv1": uv1,
            "uv2": uv2,
            "epipolar_error_px": perp_epi_px,
            "reproj_error_px": reproj_px,
        }

    def clear_manual_points(self) -> None:
        """Remove all manual epipolar digitized overrides and restore automated reconstruction."""
        self.pending_uv1 = None
        self.manual_overrides.clear()
        self._recompute_effective_trajectories()
        self.status_var.set("Cleared all manually digitized points.")
        self.refresh_all_views()

    def _on_tree_select(self, _event: Any) -> None:
        """Sync selected joint in coordinate table with target joint combobox."""
        sel = self.tree.selection()
        if not sel:
            return
        values = self.tree.item(sel[0], "values")
        if values and values[0] != "CoM":
            self.target_joint_var.set(str(values[0]))

    def _on_canvas_configure(self, cam_index: int, event: Any) -> None:
        """Debounce stereo canvas redraws when the user resizes the desktop window."""
        new_size = (int(event.width), int(event.height))
        old_size = self._last_canvas_sizes[cam_index]
        if abs(new_size[0] - old_size[0]) < 2 and abs(new_size[1] - old_size[1]) < 2:
            return
        self._last_canvas_sizes[cam_index] = new_size
        if self._resize_after_id is not None:
            try:
                self.root.after_cancel(self._resize_after_id)
            except tk.TclError:
                pass
        self._resize_after_id = self.root.after(40, self._redraw_canvases_only)

    def _redraw_canvases_only(self) -> None:
        """Redraw Camera 1 and Camera 2 canvases after window resize."""
        self._resize_after_id = None
        if self._closed or not self.frames:
            return
        img1, img2 = self._build_stage_images(self.current_frame)
        self._draw_image_on_canvas(1, self.cam1_canvas, img1)
        self._draw_image_on_canvas(2, self.cam2_canvas, img2)

    def _refresh_plots_only(self) -> None:
        """Refresh Matplotlib 3D skeleton, trajectory visibility, and 2D angle plots."""
        if not self.frames or self._closed:
            return
        self._sync_trajectory_and_angle_artists()
        joints = self.effective_frames_3d[self.current_frame]
        self._update_3d_skeleton_plot(joints)
        self._update_joint_angles_plot()
        self.mpl_canvas.draw_idle()

    def refresh_all_views(self) -> None:
        """Synchronize frame readout, stereo canvases, 3D/2D plots, metrics, and coordinate table."""
        if not self.frames or self._closed:
            return
        idx = self.current_frame
        total = len(self.frames)
        time_s = idx / self.fps
        self.frame_label_var.set(f"Frame: {idx + 1:02d} / {total:02d} ({time_s:.2f} s)")

        joints = self.effective_frames_3d[idx]
        errors = self.effective_errors[idx]

        img1, img2 = self._build_stage_images(idx)
        self._draw_image_on_canvas(1, self.cam1_canvas, img1)
        self._draw_image_on_canvas(2, self.cam2_canvas, img2)

        self._update_3d_skeleton_plot(joints)
        self._update_joint_angles_plot()
        self.mpl_canvas.draw_idle()
        self._update_metrics_and_table(joints, errors)

    def _build_stage_images(self, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Produce Camera 1 and Camera 2 BGR images for the selected visualization stage."""
        rec = self.frames[frame_idx]
        stage = self.stage_var.get()

        if stage == "Raw Camera Views":
            vis1, vis2 = rec.cam1_bgr, rec.cam2_bgr
        elif stage == "Epipolar Correspondences":
            vis1, vis2 = _render_epipolar_correspondences(self.rig, rec, self.effective_frames_3d[frame_idx])
        elif stage == "HSV Threshold Mask":
            vis1 = cv2.cvtColor(rec.hsv_mask_cam1, cv2.COLOR_GRAY2BGR)
            vis2 = cv2.cvtColor(rec.hsv_mask_cam2, cv2.COLOR_GRAY2BGR)
        elif stage == "Morphological Mask":
            vis1 = cv2.cvtColor(rec.cleaned_mask_cam1, cv2.COLOR_GRAY2BGR)
            vis2 = cv2.cvtColor(rec.cleaned_mask_cam2, cv2.COLOR_GRAY2BGR)
        else:
            vis1, vis2 = rec.annotated_cam1, rec.annotated_cam2

        frame_overrides = self.manual_overrides.get(frame_idx, {})
        if frame_overrides or self.pending_uv1 is not None:
            vis1, vis2 = _overlay_manual_digitize(
                vis1.copy(),
                vis2.copy(),
                self.rig,
                frame_overrides,
                self.pending_uv1,
                self.pending_joint,
            )
        return vis1, vis2

    def _draw_image_on_canvas(self, cam_index: int, canvas: tk.Canvas, img_bgr: np.ndarray) -> None:
        """Render BGR image onto a Tk canvas preserving exact aspect ratio and recording transform."""
        img_h, img_w = img_bgr.shape[:2]
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 20 or ch < 20:
            cw = int(canvas["width"])
            ch = int(canvas["height"])

        scale = min(cw / float(img_w), ch / float(img_h))
        disp_w = max(1, int(round(img_w * scale)))
        disp_h = max(1, int(round(img_h * scale)))
        pad_x = (cw - disp_w) // 2
        pad_y = (ch - disp_h) // 2
        self._transforms[cam_index] = CanvasTransform(img_w=img_w, img_h=img_h, disp_w=disp_w, disp_h=disp_h, pad_x=pad_x, pad_y=pad_y)

        resized_bgr = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.root)
        if cam_index == 1:
            self._photo_cam1 = photo
        else:
            self._photo_cam2 = photo

        item_id = self._canvas_img_ids[cam_index]
        if item_id is None:
            self._canvas_img_ids[cam_index] = canvas.create_image(pad_x, pad_y, anchor=tk.NW, image=photo)
        else:
            canvas.coords(item_id, pad_x, pad_y)
            canvas.itemconfigure(item_id, image=photo)

    def _init_plot_artists(self) -> None:
        """Create persistent 3D and 2D Matplotlib artists once so frame updates avoid cla()."""
        self.ax3d.set_facecolor("#f8fafc")
        self.ax3d.set_xlim(-0.8, 0.8)
        self.ax3d.set_ylim(-0.8, 0.8)
        self.ax3d.set_zlim(0.0, 1.9)
        self.ax3d.set_box_aspect((1.6, 1.6, 1.9))
        self.ax3d.set_xlabel("X [m]", fontsize=8, labelpad=2)
        self.ax3d.set_ylabel("Y [m]", fontsize=8, labelpad=2)
        self.ax3d.set_zlabel("Z [m]", fontsize=8, labelpad=2)
        self.ax3d.tick_params(labelsize=7)
        self.ax3d.view_init(elev=18.0, azim=-62.0)

        self._edge_lines = [
            self.ax3d.plot([], [], [], color="#334155", linewidth=2.3, zorder=3)[0]
            for _ in SKELETON_EDGES
        ]
        self._group_point_lines: dict[str, Any] = {}
        for grp, hex_col in (("right", "#dc2626"), ("left", "#0284c7"), ("center", "#16a34a"), ("extra", "#9333ea")):
            line_pts = self.ax3d.plot(
                [],
                [],
                [],
                linestyle="None",
                marker="o",
                markersize=5.8,
                markerfacecolor=hex_col,
                markeredgecolor="#0f172a",
                markeredgewidth=0.6,
                zorder=5,
            )[0]
            self._group_point_lines[grp] = line_pts

        self._com_point_line = self.ax3d.plot(
            [],
            [],
            [],
            linestyle="None",
            marker="D",
            markersize=7.5,
            markerfacecolor="#f59e0b",
            markeredgecolor="#111827",
            markeredgewidth=0.9,
            label="CoM",
            zorder=6,
        )[0]
        self._com_drop_line = self.ax3d.plot([], [], [], color="#d97706", linestyle=":", linewidth=1.1)[0]
        self._trace_lines: dict[str, Any] = {
            tr_joint: self.ax3d.plot([], [], [], color=tr_color, linewidth=1.2, alpha=0.65, label=f"{tr_joint} trace")[0]
            for tr_joint, tr_color in TRACE_JOINTS_COLORS
        }
        self.ax3d.legend(loc="upper right", fontsize=7, framealpha=0.85)

        self.ax2d.set_facecolor("#ffffff")
        self.ax2d.set_ylim(40.0, 185.0)
        self.ax2d.set_xlabel("Frame", fontsize=8)
        self.ax2d.set_ylabel("Angle [deg]", fontsize=8)
        self.ax2d.tick_params(labelsize=7)
        self.ax2d.grid(True, linestyle=":", alpha=0.45)
        self._angle_lines: dict[str, Any] = {
            joint_name: self.ax2d.plot([], [], linewidth=1.6, color=hex_color, label=joint_name)[0]
            for joint_name, hex_color in PLOT_ANGLE_SERIES
        }
        self._cursor_line = self.ax2d.axvline(0, color="#0f172a", linestyle="--", linewidth=1.3)
        self.ax2d.legend(loc="lower right", ncol=4, fontsize=7, framealpha=0.88)

    def _sync_trajectory_and_angle_artists(self) -> None:
        """Update static sequence-wide 3D trace lines and 2D angle curves when sequence changes."""
        show_traces = self.show_trace_var.get() and len(self.effective_frames_3d) > 1
        for tr_joint, line_3d in self._trace_lines.items():
            if show_traces:
                pts = np.array([f[tr_joint] for f in self.effective_frames_3d if tr_joint in f], dtype=float)
                if len(pts) > 1:
                    line_3d.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
                    line_3d.set_visible(True)
                    continue
            line_3d.set_data_3d([], [], [])
            line_3d.set_visible(False)

        n_frames = len(self.effective_frames_3d)
        xs = np.arange(n_frames, dtype=float)
        marker_style = "o" if n_frames == 1 else ""
        for joint_name, line_2d in self._angle_lines.items():
            ys = np.asarray(self.angle_series.get(joint_name, []), dtype=float)
            if len(ys) == n_frames and n_frames > 0:
                line_2d.set_data(xs, ys)
                line_2d.set_marker(marker_style)
                line_2d.set_markersize(5.0 if n_frames == 1 else 0.0)
            else:
                line_2d.set_data([], [])
        self.ax2d.set_xlim(-0.5, 0.5) if n_frames <= 1 else self.ax2d.set_xlim(0, n_frames - 1)

    def _update_3d_skeleton_plot(self, joints_3d: dict[str, np.ndarray]) -> None:
        """Update persistent 3D skeleton, joint marker groups, and CoM artists in place."""
        for edge_idx, (j_a, j_b) in enumerate(SKELETON_EDGES):
            line_3d = self._edge_lines[edge_idx]
            if j_a in joints_3d and j_b in joints_3d:
                pa, pb = joints_3d[j_a], joints_3d[j_b]
                line_3d.set_data_3d([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]])
            else:
                line_3d.set_data_3d([], [], [])

        grouped_pts: dict[str, list[np.ndarray]] = {"right": [], "left": [], "center": [], "extra": []}
        for name, pt in joints_3d.items():
            grp = JOINT_GROUPS.get(name, "extra")
            grouped_pts[grp if grp in grouped_pts else "extra"].append(pt)

        for grp, line_pts in self._group_point_lines.items():
            pts_list = grouped_pts[grp]
            if pts_list:
                arr = np.asarray(pts_list, dtype=float)
                line_pts.set_data_3d(arr[:, 0], arr[:, 1], arr[:, 2])
            else:
                line_pts.set_data_3d([], [], [])

        if joints_3d:
            com = compute_center_of_mass(joints_3d)
            self._com_point_line.set_data_3d([com[0]], [com[1]], [com[2]])
            self._com_drop_line.set_data_3d([com[0], com[0]], [com[1], com[1]], [0.0, com[2]])
        else:
            self._com_point_line.set_data_3d([], [], [])
            self._com_drop_line.set_data_3d([], [], [])

    def _update_joint_angles_plot(self) -> None:
        """Move current-frame cursor line in place without clearing 2D axes."""
        x = float(self.current_frame)
        self._cursor_line.set_xdata([x, x])

    def _update_metrics_and_table(
        self,
        joints_3d: dict[str, np.ndarray],
        reproj_errors: dict[str, float],
    ) -> None:
        """Populate accuracy metrics panel, key joint angles readout, and 15-joint + CoM table."""
        n_canon = sum(1 for j in JOINT_NAMES if j in joints_3d)
        n_extra = sum(1 for j in joints_3d if j not in JOINT_GROUPS)
        self.detected_metric_var.set(f"{n_canon} / 15" if n_extra == 0 else f"{n_canon} / 15 (+{n_extra})")

        err_list = list(reproj_errors.values())
        mean_err = float(np.mean(err_list)) if err_list else 0.0
        self.reproj_metric_var.set(f"{mean_err:.2f} px" if err_list else "N/A")

        if self.gt_frames_3d is not None and self.current_frame < len(self.gt_frames_3d):
            try:
                rmse_mm = compute_reconstruction_rmse_mm(joints_3d, self.gt_frames_3d[self.current_frame])
                self.rmse_metric_var.set(f"{rmse_mm:.2f} mm")
            except ValueError:
                self.rmse_metric_var.set("N/A")
        else:
            self.rmse_metric_var.set("N/A (Custom)")

        angles = compute_all_joint_angles(joints_3d)
        fmt_ang = lambda k: f"{angles[k]:.1f} deg" if k in angles else "--"
        self.knee_angle_var.set(f"{fmt_ang('R_Knee')} / {fmt_ang('L_Knee')}")
        self.hip_angle_var.set(f"{fmt_ang('R_Hip')} / {fmt_ang('L_Hip')}")
        self.elbow_angle_var.set(f"{fmt_ang('R_Elbow')} / {fmt_ang('L_Elbow')}")

        ordered_names = list(JOINT_NAMES) + sorted(k for k in joints_3d if k not in JOINT_GROUPS) + ["CoM"]
        if ordered_names != self._tree_row_names:
            self.tree.delete(*self.tree.get_children())
            self._tree_row_names = list(ordered_names)
            self._tree_row_ids = {
                row_name: self.tree.insert("", tk.END, values=(row_name, "--", "--", "--", "--"))
                for row_name in ordered_names
            }

        for name in ordered_names[:-1]:
            iid = self._tree_row_ids[name]
            if name in joints_3d:
                pt = joints_3d[name]
                err = reproj_errors.get(name, 0.0)
                self.tree.item(iid, values=(name, f"{pt[0]:+.3f}", f"{pt[1]:+.3f}", f"{pt[2]:+.3f}", f"{err:.2f}"))
            else:
                self.tree.item(iid, values=(name, "--", "--", "--", "--"))

        com_iid = self._tree_row_ids["CoM"]
        if joints_3d:
            com = compute_center_of_mass(joints_3d)
            self.com_metric_var.set(f"({com[0]:+.3f}, {com[1]:+.3f}, {com[2]:+.3f}) m")
            self.tree.item(com_iid, values=("CoM", f"{com[0]:+.3f}", f"{com[1]:+.3f}", f"{com[2]:+.3f}", f"{mean_err:.2f}"))
        else:
            self.com_metric_var.set("N/A")
            self.tree.item(com_iid, values=("CoM", "--", "--", "--", "--"))

    def _cleanup_resources(self) -> None:
        """Cancel active Tk timers and release Matplotlib figure resources."""
        if self._closed:
            return
        self._closed = True
        self.stop_playback()
        if self._resize_after_id is not None:
            try:
                self.root.after_cancel(self._resize_after_id)
            except tk.TclError:
                pass
            self._resize_after_id = None
        if self._slider_after_id is not None:
            try:
                self.root.after_cancel(self._slider_after_id)
            except tk.TclError:
                pass
            self._slider_after_id = None
        self.figure.clear()

    def _on_root_destroy(self, event: Any) -> None:
        """Ensure timers and figures are cleaned up even when root.destroy() is called directly."""
        if getattr(event, "widget", None) is self.root:
            self._cleanup_resources()

    def on_close(self) -> None:
        """Handle WM_DELETE_WINDOW cleanly so process exits with code 0."""
        self._cleanup_resources()
        try:
            self.root.quit()
            self.root.destroy()
        except tk.TclError:
            pass


def launch_gui() -> int:
    """Create the Tk root window, instantiate BiomechanicalApp, and enter mainloop."""
    root = tk.Tk()
    BiomechanicalApp(root)
    root.mainloop()
    return 0
