from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os


def _default_font_path() -> str:
    candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


@dataclass
class AppConfig:
    source_lang: str = "auto"
    target_lang: str = "ru"

    # Capture & loop pacing
    target_fps: int = 60
    monitor_index: int = 0
    follow_active_monitor: bool = False

    # OCR cadence & scaling
    ocr_interval_sec: float = 0.08
    ocr_max_side: int = 960
    min_ocr_confidence: float = 0.42
    min_text_length: int = 3

    # Tracking (optical flow runs on downscaled gray for speed)
    tracking_scale: float = 0.5
    max_track_points: int = 72
    min_track_points: int = 6
    reseed_threshold: int = 34
    max_active_signs: int = 48
    fb_error_thresh: float = 2.2
    ransac_reproj_thresh: float = 3.5
    max_lost_frames: int = 6
    max_missed_ocr_scans: int = 3
    min_appearance_ncc: float = 0.30
    max_bad_appearance_frames: int = 3
    dormant_ttl_sec: float = 30.0
    reanchor_diff_px: float = 2.5
    corner_smooth_alpha: float = 0.88
    deadband_px: float = 0.40
    static_mode: bool = False

    # Clustering lines on the same planar sign
    cluster_y_gap_factor: float = 1.55
    cluster_x_gap_factor: float = 0.85
    cluster_height_ratio: float = 1.95
    cluster_angle_deg: float = 18.0
    plane_padding_ratio: float = 0.10

    # Rendering & cache
    font_path: str = field(default_factory=_default_font_path)
    cache_file: Path = Path("translation_cache.json")
    patch_alpha: int = 248
