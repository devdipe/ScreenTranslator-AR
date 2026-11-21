from __future__ import annotations

import json
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget

from screen_translator_alt.config import AppConfig
from screen_translator_alt.demo_3d import composite_rgba_perspective
from screen_translator_alt.ocr_engine import OcrEngine, cluster_lines_into_planes
from screen_translator_alt.pipeline import translate_clusters_coherent
from screen_translator_alt.renderer import SignRenderer
from screen_translator_alt.tracker import (
    PerspectiveTracker,
    TrackedSign,
    _quad_overlap_ratio,
)
from screen_translator_alt.translator import GoogleTranslatorService


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=max(8, size))
            except Exception:
                pass
    return ImageFont.load_default()


@dataclass
class WallSign3D:
    """A planar rectangular signboard placed in 3D world space (meters)."""

    sign_id: str
    title: str
    corners_3d: np.ndarray  # (4, 3) float32 TL, TR, BR, BL in world coords (X right, Y down, Z forward)
    tex_bgr: np.ndarray  # (H, W, 3) uint8 rendered sign texture
    gt_lines: List[str]
    in_plane_roll_deg: float = 0.0


@dataclass
class GroundTruthItem:
    item_id: str
    kind: str  # "3d_wall" or "2d_sub" or "2d_choice"
    text: str
    screen_quad: np.ndarray  # (4, 2) float32 TL, TR, BR, BL


SUBTITLE_ARRAY_POOL: List[Dict[str, object]] = [
    {
        "speaker": "Lee",
        "lines": [
            "Looks like you're right. It's a primitive trap, but we fell right in it since we need",
            "supplies so badly... Should we keep going, Commandant?",
        ],
        "choices": [
            "Search more thoroughly for friendly signals.",
            "Immediately leave to avoid being besieged.",
        ],
    },
    {
        "speaker": "Lucia",
        "lines": [
            "But the battle has already been going on for a long time. They haven't recalled yet?",
        ],
        "choices": [],
    },
    {
        "speaker": "Lee",
        "lines": [
            "A Construct's memory is unique just like a human's. However, Constructs can initiate",
            "long-distance recall right before their frame is destroyed.",
        ],
        "choices": [],
    },
    {
        "speaker": "Lee",
        "lines": [
            "If their M.I.N.D. is destroyed before they recall, then their memory will be completely",
            "destroyed.",
        ],
        "choices": [],
    },
    {
        "speaker": "Liv",
        "lines": [
            "Oh, no! Corrupted picked up their signal! A horde of Corrupted are headed right toward",
            "them!",
        ],
        "choices": [
            "Gray Raven, prepare for battle!",
        ],
    },
    {
        "speaker": "Lucia",
        "lines": [
            "Commandant, your orders! The signal ahead is unstable and heavily encrypted.",
        ],
        "choices": [
            "Break through the front line immediately.",
            "Analyze the encryption pattern from cover.",
        ],
    },
]

RAPID_SENTENCES_POOL: List[Tuple[str, List[str]]] = [
    ("Lucia", ["Commandant, multiple Corrupted signatures are approaching from the northern tunnel!"]),
    ("Lee", ["Keep your distance! Their electromagnetic pulse will disrupt our visual sensors."]),
    ("Liv", ["Medical support is ready. Please stay within the defensive perimeter!"]),
    ("Lucia", ["We only have one chance to breach the core before the blast doors lock."]),
    (
        "Lee",
        [
            "If their M.I.N.D. is destroyed before they recall, then their memory will be completely",
            "destroyed.",
        ],
    ),
    (
        "Liv",
        [
            "Oh, no! Corrupted picked up their signal! A horde of Corrupted are headed right toward",
            "them!",
        ],
    ),
    ("Nanami", ["Hey! Don't leave without me, the real fun is just getting started over here!"]),
    ("Alpha", ["You are still too slow. Show me whether you are worthy of leading this squad."]),
    ("Watanabe", ["Take cover behind the wreckage! A sandstorm is rolling in from the wasteland."]),
    ("Bianca", ["Target locked. Make sure no friendly units are standing in the line of fire."]),
    ("Chrome", ["According to Babylonia headquarters, the extraction shuttle will arrive in two minutes."]),
    ("Vera", ["Try not to fall apart before I finish patching you up, Commandant."]),
]


def _make_board_texture(
    w: int,
    h: int,
    bg_rgb: Tuple[int, int, int],
    border_rgb: Tuple[int, int, int],
    line_specs: List[Tuple[str, int, Tuple[int, int, int], int, bool]],
) -> np.ndarray:
    """Create a crisp sign texture with border and specified lines: (text, font_sz, rgb, y_pos, bold)."""
    img = Image.new("RGB", (w, h), color=bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w - 1, h - 1], outline=border_rgb, width=10)
    draw.rectangle([10, 10, w - 11, h - 11], outline=(40, 35, 32), width=2)

    for txt, fsz, col_rgb, y_pos, is_bold in line_specs:
        font = _load_font(fsz, bold=is_bold)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw = bbox[2] - bbox[0]
        tx = max(18, int((w - tw) * 0.5))
        draw.text((tx, y_pos), txt, font=font, fill=col_rgb)

    arr_rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)


def _build_3d_room_signs() -> List[WallSign3D]:
    signs: List[WallSign3D] = []

    # 1. North Wall Upper White Picture Frame (exact VRChat style)
    tex_pf1 = _make_board_texture(
        760,
        340,
        bg_rgb=(172, 152, 146),
        border_rgb=(42, 26, 22),
        line_specs=[
            ("Picture Frame for your photos", 44, (24, 20, 20), 38, False),
            (
                "You can store images on postimg.cc and paste your link into the input field below.",
                18,
                (38, 32, 32),
                118,
                False,
            ),
            ("Detailed guide in my Discord", 20, (36, 30, 30), 146, False),
            ("Size for image is 1920x1080", 42, (24, 20, 20), 220, False),
        ],
    )
    signs.append(
        WallSign3D(
            sign_id="north_upper_pf",
            title="Upper Picture Frame",
            corners_3d=np.array(
                [[-0.35, -1.35, 4.2], [1.95, -1.35, 4.2], [1.95, -0.30, 4.2], [-0.35, -0.30, 4.2]],
                dtype=np.float32,
            ),
            tex_bgr=tex_pf1,
            gt_lines=[
                "Picture Frame for your photos",
                "You can store images on postimg.cc and paste your link into the input field below.",
                "Detailed guide in my Discord",
                "Size for image is 1920x1080",
            ],
        )
    )

    # 2. North Wall Lower White Picture Frame (creates opposite perspective slope when viewed from side)
    signs.append(
        WallSign3D(
            sign_id="north_lower_pf",
            title="Lower Picture Frame",
            corners_3d=np.array(
                [[-0.10, 0.05, 4.2], [2.20, 0.05, 4.2], [2.20, 1.10, 4.2], [-0.10, 1.10, 4.2]],
                dtype=np.float32,
            ),
            tex_bgr=tex_pf1.copy(),
            gt_lines=[
                "Picture Frame for your photos",
                "You can store images on postimg.cc and paste your link into the input field below.",
                "Detailed guide in my Discord",
                "Size for image is 1920x1080",
            ],
        )
    )

    # 3. North Wall Red Rodeo Poster
    tex_rodeo = _make_board_texture(
        420,
        740,
        bg_rgb=(150, 132, 128),
        border_rgb=(68, 56, 52),
        line_specs=[
            ("FILM IDEA:", 44, (158, 24, 24), 40, True),
            ("NOT MY", 50, (24, 22, 24), 118, True),
            ("FIRST", 52, (24, 22, 24), 192, True),
            ("RODEO:", 54, (24, 22, 24), 268, True),
            ("A COWBOY", 38, (158, 24, 24), 375, True),
            ("GOES ON HIS", 38, (158, 24, 24), 435, True),
            ("SECOND", 54, (158, 24, 24), 510, True),
            ("RODEO", 54, (158, 24, 24), 590, True),
        ],
    )
    signs.append(
        WallSign3D(
            sign_id="north_rodeo_poster",
            title="Film Idea Poster",
            corners_3d=np.array(
                [[-1.65, -0.95, 4.2], [-0.65, -0.95, 4.2], [-0.65, 0.85, 4.2], [-1.65, 0.85, 4.2]],
                dtype=np.float32,
            ),
            tex_bgr=tex_rodeo,
            gt_lines=[
                "FILM IDEA:",
                "NOT MY",
                "FIRST",
                "RODEO:",
                "A COWBOY",
                "GOES ON HIS",
                "SECOND",
                "RODEO",
            ],
        )
    )

    # 4. North Far-Left Small Frame
    signs.append(
        WallSign3D(
            sign_id="north_far_left_pf",
            title="Far Left Small Frame",
            corners_3d=np.array(
                [[-3.25, -0.45, 4.2], [-2.00, -0.45, 4.2], [-2.00, 0.35, 4.2], [-3.25, 0.35, 4.2]],
                dtype=np.float32,
            ),
            tex_bgr=tex_pf1.copy(),
            gt_lines=[
                "Picture Frame for your photos",
                "Size for image is 1920x1080",
            ],
        )
    )

    # 5. West Wall (Left perpendicular wall X = -3.6, facing +X)
    tex_west = _make_board_texture(
        720,
        360,
        bg_rgb=(28, 34, 46),
        border_rgb=(75, 130, 185),
        line_specs=[
            ("SYSTEM DIAGNOSTICS TERMINAL", 38, (110, 215, 250), 36, True),
            ("Maintain M.I.N.D. stability above 85% before recall.", 26, (232, 236, 242), 118, False),
            ("Warning: Corrupted signal detected in Sector 7.", 26, (250, 180, 95), 176, False),
            ("Emergency extraction protocol is currently active.", 28, (235, 240, 245), 248, False),
        ],
    )
    signs.append(
        WallSign3D(
            sign_id="west_terminal",
            title="West Wall Terminal",
            corners_3d=np.array(
                [[-3.6, -0.65, 1.4], [-3.6, -0.65, 3.6], [-3.6, 0.45, 3.6], [-3.6, 0.45, 1.4]],
                dtype=np.float32,
            ),
            tex_bgr=tex_west,
            gt_lines=[
                "SYSTEM DIAGNOSTICS TERMINAL",
                "Maintain M.I.N.D. stability above 85% before recall.",
                "Warning: Corrupted signal detected in Sector 7.",
                "Emergency extraction protocol is currently active.",
            ],
        )
    )

    # 6. East Wall (Right perpendicular wall X = +2.8, with an intentional in-plane tilt!)
    tex_east = _make_board_texture(
        680,
        320,
        bg_rgb=(42, 36, 52),
        border_rgb=(170, 120, 220),
        line_specs=[
            ("WELCOME TO THE 3D TEST ARENA", 38, (245, 235, 255), 40, True),
            ("Move freely with WASD and rotate camera with mouse", 24, (215, 210, 228), 125, False),
            ("Test extreme perspective angles and fast subtitles", 26, (160, 235, 190), 205, False),
        ],
    )
    signs.append(
        WallSign3D(
            sign_id="east_tilted_board",
            title="East Wall Tilted Sign",
            corners_3d=np.array(
                [[2.8, -0.80, 3.7], [2.8, -0.50, 1.6], [2.8, 0.50, 1.6], [2.8, 0.20, 3.7]],
                dtype=np.float32,
            ),
            tex_bgr=tex_east,
            gt_lines=[
                "WELCOME TO THE 3D TEST ARENA",
                "Move freely with WASD and rotate camera with mouse",
                "Test extreme perspective angles and fast subtitles",
            ],
        )
    )

    # 7. Angled Letters & Typography Board (North-East 45 deg corner, tests individual letters, numbers & varied font sizes)
    tex_letters = _make_board_texture(
        640,
        420,
        bg_rgb=(242, 240, 235),
        border_rgb=(35, 95, 145),
        line_specs=[
            ("A B C D E F G H I J K", 44, (20, 30, 50), 28, True),
            ("Quick Brown Fox Jumps Over Lazy Dog", 26, (175, 40, 40), 102, True),
            ("Score: 1920x1080 | FPS: 60 | Sector 09", 22, (35, 95, 65), 165, False),
            ("Small warning text under steep perspective angle", 17, (50, 50, 58), 225, False),
            ("EXIT  ->  LOADING BAY  42", 40, (18, 22, 28), 295, True),
        ],
    )
    signs.append(
        WallSign3D(
            sign_id="ne_letters_board",
            title="NE Angled Typography & Letters",
            corners_3d=np.array(
                [[2.05, -0.90, 4.10], [2.80, -0.75, 2.75], [2.80, 0.35, 2.75], [2.05, 0.20, 4.10]],
                dtype=np.float32,
            ),
            tex_bgr=tex_letters,
            gt_lines=[
                "A B C D E F G H I J K",
                "Quick Brown Fox Jumps Over Lazy Dog",
                "Score: 1920x1080 | FPS: 60 | Sector 09",
                "Small warning text under steep perspective angle",
                "EXIT -> LOADING BAY 42",
            ],
        )
    )

    # 8. South Wall (Behind camera Z = -1.8, turn 180 deg to test full-room rotation)
    tex_south = _make_board_texture(
        700,
        340,
        bg_rgb=(36, 44, 38),
        border_rgb=(90, 175, 115),
        line_specs=[
            ("REAR OBSERVATION GALLERY", 40, (165, 245, 185), 40, True),
            ("Camera rotation test: turn around smoothly", 28, (235, 242, 236), 125, False),
            ("Press F1..F3 for camera presets, F4 for auto-orbit", 24, (205, 225, 210), 215, False),
        ],
    )
    signs.append(
        WallSign3D(
            sign_id="south_rear_board",
            title="South Rear Wall Sign",
            corners_3d=np.array(
                [[1.20, -0.65, -2.0], [-1.20, -0.65, -2.0], [-1.20, 0.45, -2.0], [1.20, 0.45, -2.0]],
                dtype=np.float32,
            ),
            tex_bgr=tex_south,
            gt_lines=[
                "REAR OBSERVATION GALLERY",
                "Camera rotation test: turn around smoothly",
                "Press F1..F3 for camera presets, F4 for auto-orbit",
            ],
        )
    )

    return signs


_SCAN_MAP: Dict[int, str] = {
    17: "w",
    30: "a",
    31: "s",
    32: "d",
    16: "q",
    18: "e",
    20: "t",
    49: "n",
    11: "0",
    2: "1",
    3: "2",
    4: "3",
    12: "minus",
    13: "plus",
    26: "minus",
    27: "plus",
    57: "space",
}


class SandboxCanvas(QWidget):
    """Interactive 60 FPS 3D Room + Subtitle Array + Typewriter + Rapid Sentence Testbench."""

    MODE_3D_ONLY = 0
    MODE_SUBTITLE_ARRAY = 1
    MODE_TYPEWRITER = 2
    MODE_RAPID_SWITCH = 3

    def __init__(self, run_integrated_translator: bool = False) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        # Camera state in 3D room (meters & radians)
        # Default to Preset F2 (the steep 3D perspective angle from the user's VRChat screenshot!)
        self.cam_pos = np.array([-2.25, 0.10, 1.40], dtype=np.float64)
        self.cam_yaw = 0.52  # ~30 deg looking right toward the North wall
        self.cam_pitch = 0.11
        self.auto_orbit = False
        self.orbit_t = 0.0

        self.signs_3d = _build_3d_room_signs()
        self.keys_down: set[int] = set()
        self.actions_down: set[str] = set()
        self._dragging = False
        self._last_mouse_pos: Optional[Tuple[int, int]] = None

        # Subtitle / Typewriter / Rapid-Switch state
        self.sub_mode = self.MODE_TYPEWRITER
        self.array_idx = 0
        self.rapid_idx = 0
        self.typewriter_idx = 3  # Start on "If their M.I.N.D. is destroyed..."
        self.typewriter_chars_per_sec = 32.0
        self.typewriter_char_pos = 0.0
        self.typewriter_pause_until = 0.0

        self.rapid_interval_sec = 0.80
        self.last_rapid_switch_ts = time.perf_counter()

        # Ground-truth & Telemetry logging
        self.logs_dir = Path("sandbox_logs")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_path = self.logs_dir / "latest_telemetry.jsonl"
        self.summary_path = self.logs_dir / "latest_summary.json"
        tr_tel = self.logs_dir / "translator_telemetry.jsonl"
        if tr_tel.exists():
            try:
                tr_tel.write_text("", encoding="utf-8")
            except Exception:
                pass
        self._telemetry_file = open(self.telemetry_path, "w", encoding="utf-8")

        self.frame_id = 0
        self.last_tick_ts = time.perf_counter()
        self.fps_ema = 60.0
        self.gt_items: List[GroundTruthItem] = []
        self.current_sub_signature = ""
        self.sub_appeared_ts = time.perf_counter()
        self.sub_first_translated_latency_ms: Optional[float] = None
        self.recorded_latencies_ms: List[float] = []
        self.recorded_ious: List[float] = []
        self.flicker_events = 0
        self._prev_matched_gt_ids: set[str] = set()

        # Optional integrated screen_translator_alt runner for direct telemetry & visual comparison
        self.integrated_alt = run_integrated_translator
        self.cfg = AppConfig(ocr_interval_sec=0.22)
        self.tracker = PerspectiveTracker(self.cfg, (1600, 900))
        self.ocr: Optional[OcrEngine] = None
        self.translator: Optional[GoogleTranslatorService] = None
        self.renderer: Optional[SignRenderer] = None
        self._ocr_busy = False
        self._last_ocr_launch_ts = 0.0
        self._last_full_ocr_ts = 0.0
        self._last_ocr_ms = 0.0
        self._last_scene_thumb: Optional[np.ndarray] = None
        self._had_updates_last_scan = True
        self._need_full_verify = False
        self._latest_bgr: Optional[np.ndarray] = None
        self._display_bgr: Optional[np.ndarray] = None

        # Render caches for smooth 60 FPS even at 1600x900
        self._cached_room_key: Optional[tuple] = None
        self._cached_room_bgr: Optional[np.ndarray] = None
        self._cached_room_gts: List[GroundTruthItem] = []
        self._cached_sub_key: Optional[tuple] = None
        self._cached_sub_rgba: Optional[np.ndarray] = None
        self._cached_sub_gts: List[GroundTruthItem] = []
        self._cached_wave_anchor: Tuple[int, int] = (0, 0)
        self._cached_bar_key: Optional[str] = None
        self._cached_bar_bgr: Optional[np.ndarray] = None

        if self.integrated_alt:
            self._ensure_alt_engine()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)

    def _ensure_alt_engine(self) -> None:
        if self.ocr is None:
            self.ocr = OcrEngine(self.cfg)
            self.translator = GoogleTranslatorService(
                source_lang=self.cfg.source_lang,
                target_lang=self.cfg.target_lang,
                cache_path=self.cfg.cache_file,
            )
            self.renderer = SignRenderer(self.cfg)

    def set_camera_preset(self, preset: int) -> None:
        self.auto_orbit = False
        if preset == 1:
            # Front view facing North wall directly
            self.cam_pos = np.array([0.20, -0.10, 0.80], dtype=np.float64)
            self.cam_yaw = 0.0
            self.cam_pitch = 0.0
        elif preset == 2:
            # Steep 3D perspective angle matching the user's VRChat screenshot (f=4091)
            self.cam_pos = np.array([-2.25, 0.10, 1.40], dtype=np.float64)
            self.cam_yaw = 0.52
            self.cam_pitch = 0.11
        elif preset == 3:
            # Looking at East & North-East angled boards (tilted sign + letters/numbers)
            self.cam_pos = np.array([0.10, -0.05, 1.35], dtype=np.float64)
            self.cam_yaw = 0.92
            self.cam_pitch = -0.02
        elif preset == 4:
            self.auto_orbit = not self.auto_orbit

    def _event_action(self, event: QKeyEvent) -> Optional[str]:
        act = _SCAN_MAP.get(int(event.nativeScanCode()))
        if act:
            return act
        k = event.key()
        key_map = {
            Qt.Key.Key_W: "w",
            Qt.Key.Key_A: "a",
            Qt.Key.Key_S: "s",
            Qt.Key.Key_D: "d",
            Qt.Key.Key_Q: "q",
            Qt.Key.Key_E: "e",
            Qt.Key.Key_T: "t",
            Qt.Key.Key_N: "n",
            Qt.Key.Key_Space: "space",
            Qt.Key.Key_0: "0",
            Qt.Key.Key_1: "1",
            Qt.Key.Key_2: "2",
            Qt.Key.Key_3: "3",
            Qt.Key.Key_Plus: "plus",
            Qt.Key.Key_Equal: "plus",
            Qt.Key.Key_BracketRight: "plus",
            Qt.Key.Key_Minus: "minus",
            Qt.Key.Key_Underscore: "minus",
            Qt.Key.Key_BracketLeft: "minus",
        }
        return key_map.get(k)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        k = event.key()
        self.keys_down.add(k)
        act = self._event_action(event)
        if act:
            self.actions_down.add(act)

        if k == Qt.Key.Key_F1:
            self.set_camera_preset(1)
        elif k == Qt.Key.Key_F2:
            self.set_camera_preset(2)
        elif k == Qt.Key.Key_F3:
            self.set_camera_preset(3)
        elif k == Qt.Key.Key_F4:
            self.auto_orbit = not self.auto_orbit
        elif k == Qt.Key.Key_F5:
            self._save_snapshot()
        elif act == "0":
            self.sub_mode = self.MODE_3D_ONLY
        elif act == "1":
            self.sub_mode = self.MODE_SUBTITLE_ARRAY
        elif act == "2":
            self.sub_mode = self.MODE_TYPEWRITER
            self.typewriter_char_pos = 0.0
            self.typewriter_pause_until = 0.0
        elif act == "3":
            self.sub_mode = self.MODE_RAPID_SWITCH
            self.last_rapid_switch_ts = time.perf_counter()
        elif act in ("n", "space"):
            if self.sub_mode == self.MODE_SUBTITLE_ARRAY:
                self.array_idx = (self.array_idx + 1) % len(SUBTITLE_ARRAY_POOL)
            elif self.sub_mode == self.MODE_TYPEWRITER:
                self.typewriter_idx = (self.typewriter_idx + 1) % len(SUBTITLE_ARRAY_POOL)
                self.typewriter_char_pos = 0.0
                self.typewriter_pause_until = 0.0
            elif self.sub_mode == self.MODE_RAPID_SWITCH:
                self.rapid_idx = (self.rapid_idx + 1) % len(RAPID_SENTENCES_POOL)
                self.last_rapid_switch_ts = time.perf_counter()
        elif act == "plus":
            self._adjust_speed(faster=True)
        elif act == "minus":
            self._adjust_speed(faster=False)
        elif act == "t":
            self.integrated_alt = not self.integrated_alt
            if self.integrated_alt:
                self._ensure_alt_engine()
            else:
                self.tracker.clear()
        elif k == Qt.Key.Key_Escape:
            self.window().close()

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        self.keys_down.discard(event.key())
        act = self._event_action(event)
        if act:
            self.actions_down.discard(act)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._dragging = True
            pos = event.position()
            self._last_mouse_pos = (int(pos.x()), int(pos.y()))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._last_mouse_pos is not None:
            pos = event.position()
            nx, ny = int(pos.x()), int(pos.y())
            dx = nx - self._last_mouse_pos[0]
            dy = ny - self._last_mouse_pos[1]
            self._last_mouse_pos = (nx, ny)
            self.cam_yaw += dx * 0.0032
            self.cam_pitch = float(np.clip(self.cam_pitch - dy * 0.0032, -1.1, 1.1))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
        self._last_mouse_pos = None

    def _adjust_speed(self, faster: bool) -> None:
        if self.sub_mode == self.MODE_TYPEWRITER:
            step = 8.0 if faster else -8.0
            self.typewriter_chars_per_sec = float(
                np.clip(self.typewriter_chars_per_sec + step, 6.0, 140.0)
            )
        elif self.sub_mode == self.MODE_RAPID_SWITCH:
            factor = 0.78 if faster else 1.28
            self.rapid_interval_sec = float(np.clip(self.rapid_interval_sec * factor, 0.20, 5.0))

    def _update_camera(self, dt: float) -> None:
        if self.auto_orbit:
            self.orbit_t += dt
            self.cam_pos[0] = -0.9 + 1.45 * math.sin(self.orbit_t * 0.55)
            self.cam_pos[1] = 0.05 + 0.18 * math.sin(self.orbit_t * 0.9)
            self.cam_pos[2] = 1.35 + 0.65 * math.cos(self.orbit_t * 0.55)
            self.cam_yaw = -0.38 * math.sin(self.orbit_t * 0.55)
            self.cam_pitch = 0.04 * math.cos(self.orbit_t * 0.7)
            return

        speed = 2.4 * dt
        if Qt.Key.Key_Shift in self.keys_down:
            speed *= 2.0

        fwd = np.array([math.sin(self.cam_yaw), 0.0, math.cos(self.cam_yaw)], dtype=np.float64)
        right = np.array([math.cos(self.cam_yaw), 0.0, -math.sin(self.cam_yaw)], dtype=np.float64)

        if "w" in self.actions_down:
            self.cam_pos += fwd * speed
        if "s" in self.actions_down:
            self.cam_pos -= fwd * speed
        if "d" in self.actions_down:
            self.cam_pos += right * speed
        if "a" in self.actions_down:
            self.cam_pos -= right * speed
        if "e" in self.actions_down:
            self.cam_pos[1] -= speed * 0.7
        if "q" in self.actions_down:
            self.cam_pos[1] += speed * 0.7

        rot_speed = 1.4 * dt
        if Qt.Key.Key_Left in self.keys_down:
            self.cam_yaw -= rot_speed
        if Qt.Key.Key_Right in self.keys_down:
            self.cam_yaw += rot_speed
        if Qt.Key.Key_Up in self.keys_down:
            self.cam_pitch = float(np.clip(self.cam_pitch + rot_speed * 0.7, -1.1, 1.1))
        if Qt.Key.Key_Down in self.keys_down:
            self.cam_pitch = float(np.clip(self.cam_pitch - rot_speed * 0.7, -1.1, 1.1))

        self.cam_pos[0] = float(np.clip(self.cam_pos[0], -3.1, 2.3))
        self.cam_pos[1] = float(np.clip(self.cam_pos[1], -1.2, 1.1))
        self.cam_pos[2] = float(np.clip(self.cam_pos[2], -1.5, 3.4))

    def _project_3d_quad(
        self, corners_3d: np.ndarray, w: int, h: int
    ) -> Optional[np.ndarray]:
        """Project 4 3D world corners into 2D screen pixels using camera (pos, yaw, pitch)."""
        cy, sy = math.cos(-self.cam_yaw), math.sin(-self.cam_yaw)
        cp, sp = math.cos(-self.cam_pitch), math.sin(-self.cam_pitch)

        R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        R_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
        R = R_pitch @ R_yaw

        rel = corners_3d.astype(np.float64) - self.cam_pos.reshape(1, 3)
        cam_pts = rel @ R.T

        # Require all 4 vertices in front of near plane (Z >= 0.25m)
        if np.any(cam_pts[:, 2] < 0.25):
            return None

        fx = fy = 0.82 * float(w)
        cx, cy_scr = 0.5 * float(w), 0.5 * float(h)

        u = fx * (cam_pts[:, 0] / cam_pts[:, 2]) + cx
        v = fy * (cam_pts[:, 1] / cam_pts[:, 2]) + cy_scr
        quad = np.stack([u, v], axis=1).astype(np.float32)

        # Check if visible on screen
        if (
            float(quad[:, 0].max()) < 40.0
            or float(quad[:, 0].min()) > w - 40.0
            or float(quad[:, 1].max()) < 50.0
            or float(quad[:, 1].min()) > h - 40.0
        ):
            return None
        # Backface culling (must be clockwise/positive area in screen coords)
        x0, y0 = quad[0]
        x1, y1 = quad[1]
        x2, y2 = quad[2]
        if ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)) <= 150.0:
            return None
        return quad

    def _render_scene_bgr(self, w: int, h: int, dt: float) -> Tuple[np.ndarray, List[GroundTruthItem]]:
        room_key = (
            round(float(self.cam_pos[0]), 4),
            round(float(self.cam_pos[1]), 4),
            round(float(self.cam_pos[2]), 4),
            round(float(self.cam_yaw), 4),
            round(float(self.cam_pitch), 4),
            w,
            h,
        )
        if self._cached_room_key == room_key and self._cached_room_bgr is not None:
            frame = self._cached_room_bgr.copy()
            gt_list = list(self._cached_room_gts)
        else:
            # 1. Warm dark 3D room wall background (OpenCV SIMD fill, ~5x faster than np.full tuple broadcast)
            frame = np.empty((h, w, 3), dtype=np.uint8)
            horizon_y = int(np.clip(h * 0.5 + math.tan(self.cam_pitch) * 0.82 * w, 0, h))
            if horizon_y > 0:
                cv2.rectangle(frame, (0, 0), (w, horizon_y), (26, 24, 30), -1)
            if horizon_y < h:
                cv2.rectangle(frame, (0, horizon_y), (w, h), (22, 20, 25), -1)

            room_gts: List[GroundTruthItem] = []

            # 2. Render 3D wall boards sorted back-to-front using tight ROI warps (zero full-frame copies)
            board_depths = []
            for s in self.signs_3d:
                dist = float(np.linalg.norm(s.corners_3d.mean(axis=0) - self.cam_pos))
                board_depths.append((dist, s))
            board_depths.sort(key=lambda x: x[0], reverse=True)

            for _, s in board_depths:
                quad = self._project_3d_quad(s.corners_3d, w, h)
                if quad is None:
                    continue
                bx0 = max(0, int(math.floor(float(quad[:, 0].min()))) - 1)
                by0 = max(0, int(math.floor(float(quad[:, 1].min()))) - 1)
                bx1 = min(w, int(math.ceil(float(quad[:, 0].max()))) + 1)
                by1 = min(h, int(math.ceil(float(quad[:, 1].max()))) + 1)
                rw, rh = bx1 - bx0, by1 - by0
                if rw < 8 or rh < 8:
                    continue
                th, tw = s.tex_bgr.shape[:2]
                src_q = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], dtype=np.float32)
                dst_roi_q = quad - np.array([[float(bx0), float(by0)]], dtype=np.float32)
                H_roi = cv2.getPerspectiveTransform(src_q, dst_roi_q)
                roi_dst = frame[by0:by1, bx0:bx1]
                cv2.warpPerspective(
                    s.tex_bgr,
                    H_roi,
                    (rw, rh),
                    dst=roi_dst,
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_TRANSPARENT,
                )

                room_gts.append(
                    GroundTruthItem(
                        item_id=s.sign_id,
                        kind="3d_wall",
                        text=" | ".join(l.lower() for l in s.gt_lines),
                        screen_quad=quad,
                    )
                )

            self._cached_room_key = room_key
            self._cached_room_bgr = frame.copy()
            self._cached_room_gts = room_gts
            gt_list = list(room_gts)

        # 3. Render 2D Subtitle / Typewriter / Rapid-Switch overlay if enabled
        now = time.perf_counter()
        if self.sub_mode != self.MODE_3D_ONLY:
            speaker = ""
            sub_lines: List[str] = []
            choices: List[str] = []

            if self.sub_mode == self.MODE_SUBTITLE_ARRAY:
                entry = SUBTITLE_ARRAY_POOL[self.array_idx % len(SUBTITLE_ARRAY_POOL)]
                speaker = str(entry["speaker"])
                sub_lines = list(entry["lines"])  # type: ignore
                choices = list(entry["choices"])  # type: ignore

            elif self.sub_mode == self.MODE_TYPEWRITER:
                entry = SUBTITLE_ARRAY_POOL[self.typewriter_idx % len(SUBTITLE_ARRAY_POOL)]
                speaker = str(entry["speaker"])
                full_lines: List[str] = list(entry["lines"])  # type: ignore
                total_chars = sum(len(ln) for ln in full_lines)
                if self.typewriter_pause_until > 0.0:
                    if now >= self.typewriter_pause_until:
                        self.typewriter_idx = (self.typewriter_idx + 1) % len(SUBTITLE_ARRAY_POOL)
                        self.typewriter_char_pos = 0.0
                        self.typewriter_pause_until = 0.0
                    else:
                        self.typewriter_char_pos = float(total_chars)
                else:
                    self.typewriter_char_pos += self.typewriter_chars_per_sec * dt
                    if self.typewriter_char_pos >= total_chars:
                        self.typewriter_char_pos = float(total_chars)
                        self.typewriter_pause_until = now + 2.0

                rem = int(self.typewriter_char_pos)
                for ln in full_lines:
                    if rem <= 0:
                        break
                    take = min(len(ln), rem)
                    sub_lines.append(ln[:take])
                    rem -= take

            elif self.sub_mode == self.MODE_RAPID_SWITCH:
                if (now - self.last_rapid_switch_ts) >= self.rapid_interval_sec:
                    self.rapid_idx = (self.rapid_idx + 1) % len(RAPID_SENTENCES_POOL)
                    self.last_rapid_switch_ts = now
                speaker, sub_lines = RAPID_SENTENCES_POOL[self.rapid_idx % len(RAPID_SENTENCES_POOL)]

            frame, sub_gts = self._draw_subtitles_and_choices(
                frame, speaker, sub_lines, choices, now
            )
            gt_list.extend(sub_gts)

        # 4. Top Russian Control Bar (in Cyrillic so translator never treats HUD as English game text!)
        self._draw_top_control_bar(frame)
        return frame, gt_list

    def _draw_subtitles_and_choices(
        self,
        frame_bgr: np.ndarray,
        speaker: str,
        sub_lines: List[str],
        choices: List[str],
        now: float,
    ) -> Tuple[np.ndarray, List[GroundTruthItem]]:
        h, w = frame_bgr.shape[:2]
        bar_y0 = int(h * 0.73)
        sub_roi = frame_bgr[bar_y0:h, :]
        # Ultra-fast OpenCV SIMD scrim darken (~1.0ms at 1600x243)
        cv2.convertScaleAbs(sub_roi, dst=sub_roi, alpha=0.14, beta=11)
        div_y = int(h * 0.805)
        cv2.line(frame_bgr, (int(w * 0.16), div_y), (int(w * 0.86), div_y), (68, 66, 74), 1)

        valid_sub = tuple(ln for ln in sub_lines if ln.strip())
        sub_key = (speaker, valid_sub, tuple(choices), w, h)
        if self._cached_sub_key != sub_key or self._cached_sub_rgba is None:
            # Render onto a full transparent overlay ONLY when text/choices actually change (sub-strip + choices)
            # Only PIL-draw the active subtitle region (x_left..x_right, bar_y0:h) + tiny choice boxes!
            strip_h = h - bar_y0
            x_left = int(w * 0.18)
            sub_x0 = max(0, x_left - 4)
            sub_w = min(w - sub_x0, int(w * 0.72))
            pil_strip = Image.new("RGBA", (sub_w, strip_h), (0, 0, 0, 0))
            draw_s = ImageDraw.Draw(pil_strip)

            font_spk = _load_font(max(18, int(h * 0.024)), bold=True)
            font_sub = _load_font(max(17, int(h * 0.022)), bold=False)
            font_choice = _load_font(max(16, int(h * 0.020)), bold=False)

            gts: List[GroundTruthItem] = []
            wave_anchor = (0, 0)
            lx = x_left - sub_x0
            if speaker:
                spk_y = int(h * 0.762) - bar_y0
                draw_s.text((lx, spk_y), speaker, font=font_spk, fill=(242, 242, 246, 255))
                bb = draw_s.textbbox((lx, spk_y), speaker, font=font_spk)
                wave_anchor = (sub_x0 + bb[2] + 18, bar_y0 + int(0.5 * (bb[1] + bb[3])))
                gts.append(
                    GroundTruthItem(
                        item_id="sub_speaker",
                        kind="2d_sub",
                        text=speaker.lower(),
                        screen_quad=np.array(
                            [
                                [sub_x0 + bb[0], bb[1] + bar_y0],
                                [sub_x0 + bb[2], bb[1] + bar_y0],
                                [sub_x0 + bb[2], bb[3] + bar_y0],
                                [sub_x0 + bb[0], bb[3] + bar_y0],
                            ],
                            dtype=np.float32,
                        ),
                    )
                )

            if valid_sub:
                y_cur = int(h * 0.825) - bar_y0
                line_step = int(h * 0.036)
                u_min, v_min = 1e9, 1e9
                u_max, v_max = -1e9, -1e9
                for ln in valid_sub:
                    draw_s.text((lx, y_cur), ln, font=font_sub, fill=(236, 238, 242, 255))
                    bb = draw_s.textbbox((lx, y_cur), ln, font=font_sub)
                    u_min = min(u_min, float(sub_x0 + bb[0]))
                    v_min = min(v_min, float(bb[1] + bar_y0))
                    u_max = max(u_max, float(sub_x0 + bb[2]))
                    v_max = max(v_max, float(bb[3] + bar_y0))
                    y_cur += line_step
                gts.append(
                    GroundTruthItem(
                        item_id="sub_dialogue",
                        kind="2d_sub",
                        text=" | ".join(ln.strip().lower() for ln in valid_sub),
                        screen_quad=np.array(
                            [[u_min, v_min], [u_max, v_min], [u_max, v_max], [u_min, v_max]],
                            dtype=np.float32,
                        ),
                    )
                )

            strip_rgba = np.asarray(pil_strip, dtype=np.uint8)
            bbox_nz = pil_strip.getbbox()
            if bbox_nz is not None:
                tx0, ty0, tx1, ty1 = bbox_nz
                crop_rgba = strip_rgba[ty0:ty1, tx0:tx1]
                crop_bgr = np.ascontiguousarray(crop_rgba[:, :, 2::-1])
                crop_mask = np.ascontiguousarray((crop_rgba[:, :, 3] > 24).astype(np.uint8) * 255)
                strip_crop: Optional[Tuple[int, int, int, int, np.ndarray, np.ndarray]] = (
                    sub_x0 + tx0,
                    ty0,
                    sub_x0 + tx1,
                    ty1,
                    crop_bgr,
                    crop_mask,
                )
            else:
                strip_crop = None

            choice_cards: List[Tuple[int, int, int, int, np.ndarray]] = []
            for c_idx, ch_txt in enumerate(choices):
                bx0 = int(w * 0.62)
                by0 = int(h * (0.40 + c_idx * 0.09))
                bx1 = int(w * 0.96)
                by1 = by0 + int(h * 0.062)
                cw_b, ch_b = bx1 - bx0, by1 - by0
                pil_c = Image.new("RGB", (cw_b, ch_b), (242, 242, 245))
                draw_c = ImageDraw.Draw(pil_c)
                draw_c.rectangle([0, 0, cw_b - 1, ch_b - 1], outline=(200, 200, 208), width=2)
                ty = int(ch_b * 0.24)
                draw_c.text((22, ty), ch_txt, font=font_choice, fill=(28, 30, 34))
                bb = draw_c.textbbox((22, ty), ch_txt, font=font_choice)
                card_bgr = cv2.cvtColor(np.asarray(pil_c, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                choice_cards.append((bx0, by0, bx1, by1, card_bgr))
                gts.append(
                    GroundTruthItem(
                        item_id=f"sub_choice_{c_idx}",
                        kind="2d_choice",
                        text=ch_txt.lower(),
                        screen_quad=np.array(
                            [
                                [bx0 + bb[0], by0 + bb[1]],
                                [bx0 + bb[2], by0 + bb[1]],
                                [bx0 + bb[2], by0 + bb[3]],
                                [bx0 + bb[0], by0 + bb[3]],
                            ],
                            dtype=np.float32,
                        ),
                    )
                )

            self._cached_sub_key = sub_key
            self._cached_sub_rgba = strip_rgba
            self._cached_sub_crop = strip_crop
            self._cached_choice_cards = choice_cards
            self._cached_sub_gts = gts
            self._cached_wave_anchor = wave_anchor

        # Blit tight cached subtitle text crop via SIMD cv2.copyTo (<0.1ms)
        strip_crop = getattr(self, "_cached_sub_crop", None)
        if strip_crop is not None:
            tx0, ty0, tx1, ty1, crop_bgr, crop_mask = strip_crop
            cv2.copyTo(crop_bgr, crop_mask, sub_roi[ty0:ty1, tx0:tx1])

        # Draw animated voice waveform directly with OpenCV lines
        wx0, wy_mid = self._cached_wave_anchor
        if wx0 > 0:
            for bi in range(8):
                amp = int(3 + 6 * abs(math.sin(now * 9.0 + bi * 0.9)))
                cv2.line(
                    frame_bgr,
                    (wx0 + bi * 5, wy_mid - amp),
                    (wx0 + bi * 5, wy_mid + amp),
                    (195, 184, 180),
                    2,
                )

        # Blit cached choice buttons (~0.05ms)
        for bx0, by0, bx1, by1, card_bgr in getattr(self, "_cached_choice_cards", []):
            frame_bgr[by0:by1, bx0:bx1] = card_bgr

        return frame_bgr, list(self._cached_sub_gts)

    def _draw_top_control_bar(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        mode_names = {
            self.MODE_3D_ONLY: "0: Только 3D-комната",
            self.MODE_SUBTITLE_ARRAY: "1: Массив субтитров (Пробел=след.)",
            self.MODE_TYPEWRITER: f"2: Печатная машинка ({self.typewriter_chars_per_sec:.0f} букв/с, -/+ скорость)",
            self.MODE_RAPID_SWITCH: f"3: Быстрая смена ({self.rapid_interval_sec:.2f} сек, -/+ скорость)",
        }
        m_str = mode_names.get(self.sub_mode, "")
        alt_str = f"ВКЛ (распозн. {self._last_ocr_ms:.0f}мс)" if self.integrated_alt else "ВЫКЛ (внешний режим)"
        lat_str = (
            f"Задержка: {np.mean(self.recorded_latencies_ms[-10:]):.0f}мс"
            if self.recorded_latencies_ms
            else "Задержка: --"
        )
        iou_str = (
            f"Точность 3D: {np.mean(self.recorded_ious[-20:])*100:.0f}%"
            if self.recorded_ious
            else "Точность 3D: --"
        )
        fps_disp = int(round(self.fps_ema))
        hud = (
            f"СТЕНД {fps_disp} к/с | Ходьба+Мышь | Ф1..Ф4: Ракурсы | Режим [{m_str}] | "
            f"[Т] Тест: {alt_str} | {lat_str} | {iou_str} | Мерцаний: {self.flicker_events}"
        )
        if self._cached_bar_bgr is None or self._cached_bar_key != hud or self._cached_bar_bgr.shape[1] != w:
            pil_bar = Image.new("RGB", (w, 40), (16, 18, 24))
            draw = ImageDraw.Draw(pil_bar)
            font = _load_font(14, bold=True)
            draw.text((12, 10), hud, font=font, fill=(120, 245, 155))
            self._cached_bar_bgr = cv2.cvtColor(np.asarray(pil_bar, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            self._cached_bar_key = hud
        frame_bgr[:40, :] = self._cached_bar_bgr

    def _run_async_ocr(self, fid: int, raw_bgr: np.ndarray) -> None:
        if self.ocr is None or self.translator is None or self.renderer is None:
            self._ocr_busy = False
            return
        try:
            # Mask top 42px control bar
            work = raw_bgr.copy()
            work[:42, :] = (26, 24, 30)

            small_g = cv2.cvtColor(
                cv2.resize(work, (96, 54), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)
            active = self.tracker.get_snapshot()
            max_tile_diff = 99.0
            roi_y: Optional[Tuple[int, int]] = None
            if self._last_scene_thumb is not None:
                abs_diff = np.abs(small_g - self._last_scene_thumb)
                tile_means = abs_diff.reshape(9, 6, 12, 8).mean(axis=(1, 3))
                max_tile_diff = float(tile_means.max())
                if active and 1.5 <= max_tile_diff < 18.0:
                    row_max = tile_means.max(axis=1)
                    changed_rows = [r for r in range(9) if float(row_max[r]) >= 1.4]
                    if changed_rows:
                        r0, r1 = min(changed_rows), max(changed_rows)
                        if (r1 - r0 + 1) <= 5:
                            fh = work.shape[0]
                            roi_y = (
                                max(0, int((r0 - 1) * (fh / 9.0))),
                                min(fh, int((r1 + 2) * (fh / 9.0))),
                            )

            if (
                not self._had_updates_last_scan
                and not self._need_full_verify
                and active
                and all(s.lost_frames == 0 for s in active)
                and self._last_scene_thumb is not None
                and max_tile_diff < 1.5
            ):
                return

            now_ocr = time.perf_counter()
            only_sub_changed = (
                roi_y is not None and roi_y[0] >= int(work.shape[0] * 0.62)
            )
            if (now_ocr - self._last_full_ocr_ts) >= 1.20 or (
                max_tile_diff < 1.5 and not self._had_updates_last_scan
            ):
                use_fast = False
                self._need_full_verify = False
                roi_y = None
                self._last_full_ocr_ts = now_ocr
            else:
                use_fast = True
                if not only_sub_changed:
                    self._need_full_verify = True

            self._last_scene_thumb = small_g
            t0 = time.perf_counter()
            lines = self.ocr.detect(work, fast_only=use_fast, roi_y=roi_y)
            clusters = cluster_lines_into_planes(lines, work.shape[:2], self.cfg, frame_bgr=work)
            self._last_ocr_ms = (time.perf_counter() - t0) * 1000.0
            prev_cnt = len(active)
            pending = self.tracker.reconcile_ocr_and_plan(
                fid, work, clusters, prune_unmatched=True, roi_y=roi_y
            )
            if pending:
                p_clusters = [c for c, _ in pending]
                tr_list = translate_clusters_coherent(p_clusters, self.translator)
                updates = []
                for (c, rep_id), tr_lines in zip(pending, tr_list):
                    rgba = self.renderer.render_sign_rgba(work, c, tr_lines)
                    updates.append((c, rgba, rep_id))
                self.tracker.apply_ocr_updates(fid, work, updates)
            new_cnt = len(self.tracker.get_snapshot())
            self._had_updates_last_scan = bool(pending) or (new_cnt != prev_cnt)
        except Exception:
            pass
        finally:
            self._ocr_busy = False

    def _record_telemetry(
        self, gt_items: List[GroundTruthItem], tracked_signs: List[TrackedSign]
    ) -> None:
        now = time.perf_counter()
        epoch_now = time.time()
        # Track time-to-appear latency for subtitle changes
        sub_gts = [g for g in gt_items if g.kind == "2d_sub" and g.item_id == "sub_dialogue"]
        if sub_gts:
            sig = sub_gts[0].text
            if sig != self.current_sub_signature:
                self.current_sub_signature = sig
                self.sub_appeared_ts = now
                self.sub_first_translated_latency_ms = None

        matched_gt_ids: set[str] = set()
        frame_ious: List[float] = []
        for g in gt_items:
            best_iou = 0.0
            for s in tracked_signs:
                ov = _quad_overlap_ratio(g.screen_quad, s.screen_quad)
                if ov > best_iou:
                    best_iou = ov
            if best_iou >= 0.25:
                matched_gt_ids.add(g.item_id)
                frame_ious.append(best_iou)
                if (
                    g.item_id == "sub_dialogue"
                    and self.sub_first_translated_latency_ms is None
                ):
                    lat = (now - self.sub_appeared_ts) * 1000.0
                    self.sub_first_translated_latency_ms = lat
                    self.recorded_latencies_ms.append(lat)

        if frame_ious:
            self.recorded_ious.append(float(np.mean(frame_ious)))

        # Detect any stationary flicker (a GT item that was matched last frame, is still on screen, but dropped out)
        if self.integrated_alt and self.sub_mode != self.MODE_RAPID_SWITCH:
            curr_gt_ids = {g.item_id for g in gt_items}
            for prev_id in self._prev_matched_gt_ids:
                if prev_id in curr_gt_ids and prev_id not in matched_gt_ids:
                    self.flicker_events += 1
            self._prev_matched_gt_ids = matched_gt_ids

        if self.frame_id % 10 == 0:
            rec = {
                "frame_id": self.frame_id,
                "ts": round(now, 3),
                "epoch_ts": round(epoch_now, 3),
                "cam_pos": [round(float(x), 3) for x in self.cam_pos],
                "cam_yaw_deg": round(math.degrees(self.cam_yaw), 1),
                "cam_pitch_deg": round(math.degrees(self.cam_pitch), 1),
                "sub_mode": self.sub_mode,
                "typewriter_cps": self.typewriter_chars_per_sec,
                "rapid_interval_sec": round(self.rapid_interval_sec, 2),
                "integrated_alt": self.integrated_alt,
                "ocr_ms": round(self._last_ocr_ms, 1),
                "gt_count": len(gt_items),
                "tracked_count": len(tracked_signs),
                "matched_gt_count": len(matched_gt_ids),
                "mean_iou": round(float(np.mean(frame_ious)) if frame_ious else 0.0, 3),
                "last_appear_latency_ms": (
                    round(self.recorded_latencies_ms[-1], 1)
                    if self.recorded_latencies_ms
                    else None
                ),
                "flicker_events": self.flicker_events,
                "gt_items": [
                    {
                        "id": g.item_id,
                        "kind": g.kind,
                        "text": g.text[:80],
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in g.screen_quad],
                    }
                    for g in gt_items
                ],
                "tracked_items": [
                    {
                        "id": s.sign_id,
                        "sig": s.signature[:80],
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in s.screen_quad],
                    }
                    for s in tracked_signs
                ]
                if self.integrated_alt
                else [],
            }
            if not self._telemetry_file.closed:
                self._telemetry_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._telemetry_file.flush()

        if self.frame_id % 60 == 0:
            self._write_summary()

    def _write_summary(self) -> None:
        summary = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "total_frames": self.frame_id,
            "fps": round(self.fps_ema, 1),
            "integrated_alt": self.integrated_alt,
            "sub_mode": self.sub_mode,
            "avg_ocr_ms": round(self._last_ocr_ms, 1),
            "avg_appear_latency_ms": (
                round(float(np.mean(self.recorded_latencies_ms)), 1)
                if self.recorded_latencies_ms
                else None
            ),
            "avg_targeting_iou": (
                round(float(np.mean(self.recorded_ious)), 3)
                if self.recorded_ious
                else None
            ),
            "flicker_events": self.flicker_events,
        }
        try:
            self.summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def close_logs(self) -> None:
        self._write_summary()
        try:
            if not self._telemetry_file.closed:
                self._telemetry_file.flush()
                self._telemetry_file.close()
        except Exception:
            pass
        if self.translator is not None:
            try:
                self.translator.save_cache(force=True)
            except Exception:
                pass

    def _save_snapshot(self) -> None:
        if self._display_bgr is None:
            return
        ts = datetime.now().strftime("sandbox_%Y%m%d_%H%M%S.jpg")
        path = self.logs_dir / ts
        cv2.imwrite(str(path), self._display_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        cv2.imwrite(str(self.logs_dir / "latest_sandbox.jpg"), self._display_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = max(1e-3, min(0.1, now - self.last_tick_ts))
        self.last_tick_ts = now
        self.fps_ema = 0.9 * self.fps_ema + 0.1 * (1.0 / dt)
        self.frame_id += 1

        self._update_camera(dt)
        w = max(640, self.width())
        h = max(360, self.height())

        raw_bgr, gt_items = self._render_scene_bgr(w, h, dt)
        self._latest_bgr = raw_bgr
        self.gt_items = gt_items

        tracked: List[TrackedSign] = []
        if self.integrated_alt:
            tk_fid, tracked = self.tracker.push_frame_and_update(raw_bgr)
            if (
                not self._ocr_busy
                and (now - self._last_ocr_launch_ts) >= max(0.08, self.cfg.ocr_interval_sec)
            ):
                self._ocr_busy = True
                self._last_ocr_launch_ts = now
                threading.Thread(
                    target=self._run_async_ocr,
                    args=(tk_fid, raw_bgr.copy()),
                    daemon=True,
                ).start()

            if tracked:
                comp = raw_bgr.copy()
                for s in tracked:
                    if s.overlay_rgba is not None:
                        composite_rgba_perspective(comp, s.overlay_rgba, s.H_curr, inplace=True)
                    pts = s.screen_quad.astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(comp, [pts], True, (80, 240, 120), 2, cv2.LINE_AA)
                self._display_bgr = comp
            else:
                self._display_bgr = raw_bgr
        else:
            self._display_bgr = raw_bgr

        self._record_telemetry(gt_items, tracked)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if self._display_bgr is None:
            return
        bgr = self._display_bgr
        h, w, ch = bgr.shape
        qimg = QImage(bgr.data, w, h, ch * w, QImage.Format.Format_BGR888)
        painter = QPainter(self)
        painter.drawImage(0, 0, qimg)
        painter.end()


class SandboxWindow(QMainWindow):
    def __init__(self, integrated_alt: bool = False) -> None:
        super().__init__()
        self.setWindowTitle(
            "3D AR & Subtitle Test Sandbox (WASD + Мышь | 1: Субтитры | 2: По буквам | 3: Быстрая смена | T: Встроенный alt)"
        )
        self.resize(1600, 900)
        self.canvas = SandboxCanvas(run_integrated_translator=integrated_alt)
        self.setCentralWidget(self.canvas)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.canvas.close_logs()
        super().closeEvent(event)


def main() -> int:
    integrated = "--integrated" in sys.argv or "-t" in sys.argv
    app = QApplication(sys.argv)
    win = SandboxWindow(integrated_alt=integrated)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
