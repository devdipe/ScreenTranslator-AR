from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple


# (code, display label) ordered with popular game/app languages first
SUPPORTED_LANGUAGES: List[Tuple[str, str]] = [
    ("auto", "Автоопределение (Auto)"),
    ("en", "English — Английский"),
    ("ru", "Русский — Russian"),
    ("ja", "日本語 — Японский"),
    ("ko", "한국어 — Корейский"),
    ("zh-CN", "简体中文 — Китайский (упр.)"),
    ("zh-TW", "繁體中文 — Китайский (трад.)"),
    ("uk", "Українська — Украинский"),
    ("de", "Deutsch — Немецкий"),
    ("fr", "Français — Французский"),
    ("es", "Español — Испанский"),
    ("it", "Italiano — Итальянский"),
    ("pt", "Português — Португальский"),
    ("pl", "Polski — Польский"),
    ("tr", "Türkçe — Турецкий"),
    ("vi", "Tiếng Việt — Вьетнамский"),
    ("th", "ไทย — Тайский"),
    ("id", "Bahasa Indonesia — Индонезийский"),
    ("ar", "العربية — Арабский"),
    ("hi", "हिन्दी — Хинди"),
    ("nl", "Nederlands — Нидерландский"),
    ("cs", "Čeština — Чешский"),
    ("sv", "Svenska — Шведский"),
    ("fi", "Suomi — Финский"),
    ("no", "Norsk — Норвежский"),
    ("da", "Dansk — Датский"),
    ("el", "Ελληνικά — Греческий"),
    ("ro", "Română — Румынский"),
    ("hu", "Magyar — Венгерский"),
    ("bg", "Български — Болгарский"),
    ("he", "עברית — Иврит"),
    ("kk", "Қазақша — Казахский"),
    ("be", "Беларуская — Белорусский"),
]

TARGET_LANGUAGES: List[Tuple[str, str]] = [
    (code, label) for code, label in SUPPORTED_LANGUAGES if code != "auto"
]


@lru_cache(maxsize=1)
def get_app_data_dir() -> Path:
    """Return writable directory for cache and user settings (next to exe or repo root)."""
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        try:
            probe = exe_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return exe_dir
        except Exception:
            fallback = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ScreenTranslatorGPT"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
    return Path(__file__).resolve().parent.parent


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


def font_for_lang(lang_code: str, fallback: str = "") -> str:
    """Pick a clean Windows system font capable of rendering the target script."""
    lc = (lang_code or "").lower()
    lang_map = {
        "ja": [r"C:\Windows\Fonts\YuGothM.ttc", r"C:\Windows\Fonts\YuGothR.ttc", r"C:\Windows\Fonts\meiryo.ttc", r"C:\Windows\Fonts\msgothic.ttc"],
        "ko": [r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\gulim.ttc"],
        "zh-cn": [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"],
        "zh-tw": [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\mingliu.ttc"],
        "th": [r"C:\Windows\Fonts\LeelawUI.ttf", r"C:\Windows\Fonts\leelawad.ttf"],
        "hi": [r"C:\Windows\Fonts\Nirmala.ttf"],
        "ar": [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\tahoma.ttf"],
        "he": [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"],
    }
    for path in lang_map.get(lc, []):
        if os.path.exists(path):
            return path
    return fallback or _default_font_path()


@dataclass
class AppConfig:
    source_lang: str = "auto"
    target_lang: str = "ru"

    # Capture & loop pacing
    target_fps: int = 60
    monitor_index: int = 0
    follow_active_monitor: bool = True

    # OCR cadence & scaling
    ocr_interval_sec: float = 0.05
    ocr_max_side: int = 1152
    min_ocr_confidence: float = 0.42
    min_text_length: int = 2

    # Tracking (optical flow runs on downscaled gray for speed)
    tracking_scale: float = 0.64
    max_track_points: int = 72
    min_track_points: int = 6
    reseed_threshold: int = 34
    max_active_signs: int = 96
    fb_error_thresh: float = 2.2
    ransac_reproj_thresh: float = 3.5
    max_lost_frames: int = 6
    max_missed_ocr_scans: int = 3
    min_appearance_ncc: float = 0.30
    max_bad_appearance_frames: int = 3
    dormant_ttl_sec: float = 30.0
    reanchor_diff_px: float = 2.5
    corner_smooth_alpha: float = 0.72
    deadband_px: float = 0.32
    static_mode: bool = False

    # Clustering lines on the same planar sign
    cluster_y_gap_factor: float = 1.55
    cluster_x_gap_factor: float = 0.85
    cluster_height_ratio: float = 1.95
    cluster_angle_deg: float = 18.0
    plane_padding_ratio: float = 0.10

    # Rendering, visual blending & UX
    font_path: str = field(default_factory=_default_font_path)
    cache_file: Path = field(default_factory=lambda: get_app_data_dir() / "translation_cache.json")
    pinned_file: Path = field(default_factory=lambda: get_app_data_dir() / "pinned_translations.json")
    patch_alpha: int = 244
    blend_mode: str = "subtitle"  # "seamless" | "contrast" | "subtitle"
    smooth_transitions: bool = False
    subtitle_turbo: bool = True
    subtitle_mode: str = "auto"  # "auto" | "always" | "off"
    font_scale: float = 1.0
    font_offset_px: int = 0
    show_hud_bar: bool = True
    scan_region_norm: Optional[Tuple[float, float, float, float]] = None
    scan_regions_norm: List[Tuple[float, float, float, float]] = field(default_factory=list)
    exclude_regions_norm: List[Tuple[float, float, float, float]] = field(default_factory=list)


def settings_file_path() -> Path:
    return get_app_data_dir() / "settings.json"


def load_user_settings() -> Dict[str, Any]:
    path = settings_file_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_settings(data: Dict[str, Any]) -> None:
    path = settings_file_path()
    try:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
