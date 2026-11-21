from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime
import json
import logging
import math
from pathlib import Path
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .capture import MonitorInfo, ScreenCapture, get_active_monitor_index, list_monitors
from .config import AppConfig
from .demo_3d import composite_rgba_perspective
from .ocr_engine import OcrEngine, SignCluster, cluster_lines_into_planes
from .renderer import SignRenderer
from .tracker import PerspectiveTracker, TrackedSign
from .translator import GoogleTranslatorService, is_already_target_language, is_translatable_text

log = logging.getLogger(__name__)


def _is_wrapped_sentence_cluster(cluster: SignCluster) -> bool:
    """Return True if a multi-line cluster is a left-aligned or centered wrapped paragraph/sentence."""
    lines = cluster.lines
    if len(lines) < 2:
        return False
    hs = [max(1.0, ln.height) for ln in lines]
    if (max(hs) / min(hs)) > 1.42:
        return False
    avg_h = sum(hs) / len(hs)
    max_w = max(ln.width for ln in lines)
    if max_w < 5.0 * avg_h:
        return False
    x0s = [float(ln.quad[:, 0].min()) for ln in lines]
    cxs = [float(ln.center[0]) for ln in lines]
    left_aligned = (max(x0s) - min(x0s)) <= 1.8 * avg_h
    center_aligned = (max(cxs) - min(cxs)) <= 1.8 * avg_h
    if not (left_aligned or center_aligned):
        return False
    # At least one non-final line should look like genuine prose continuation (not stacked short UI menu headings)
    for i in range(len(lines) - 1):
        t_cur = lines[i].text.strip()
        t_nxt = lines[i + 1].text.strip()
        if not t_cur:
            continue
        if t_nxt and t_nxt[0].islower():
            return True
        if t_cur[-1] not in ".?!:" and len(t_cur.split()) >= 4:
            return True
    return False


def _split_translation_across_lines(full_ru: str, src_lines: List[str]) -> List[str]:
    """Split a coherent paragraph translation proportionally across k lines by source character share."""
    k = len(src_lines)
    if k <= 1:
        return [full_ru]
    words = full_ru.strip().split()
    if len(words) < k:
        out = words + [""] * (k - len(words))
        return out[:k]

    src_lens = [max(6, len(s.strip())) for s in src_lines]
    total_src = float(sum(src_lens))
    shares = [ln / total_src for ln in src_lens]
    total_ru_chars = sum(len(w) for w in words) + max(0, len(words) - 1)

    result: List[str] = []
    w_idx = 0
    n_words = len(words)
    for line_i in range(k):
        if line_i == k - 1:
            result.append(" ".join(words[w_idx:]))
            break
        rem_lines = k - line_i - 1
        max_w_idx = n_words - rem_lines
        target_chars = max(4.0, shares[line_i] * total_ru_chars)
        cur_words = [words[w_idx]]
        cur_chars = len(words[w_idx])
        w_idx += 1
        while w_idx < max_w_idx:
            nxt_len = len(words[w_idx]) + 1
            if cur_chars + nxt_len <= target_chars or (
                abs((cur_chars + nxt_len) - target_chars) < abs(cur_chars - target_chars)
            ):
                cur_words.append(words[w_idx])
                cur_chars += nxt_len
                w_idx += 1
            else:
                break
        result.append(" ".join(cur_words))
    return result


def translate_clusters_coherent(
    clusters: List[SignCluster], translator: GoogleTranslatorService
) -> List[List[str]]:
    """Batch-translate clusters, joining wrapped paragraphs into coherent sentences before splitting."""
    if not clusters:
        return []
    queries: List[str] = []
    plan: List[Tuple[bool, int]] = []
    for c in clusters:
        if _is_wrapped_sentence_cluster(c):
            joined = " ".join(ln.text.strip() for ln in c.lines if ln.text.strip())
            queries.append(joined)
            plan.append((True, 1))
        else:
            for ln in c.lines:
                queries.append(ln.text)
            plan.append((False, len(c.lines)))

    try:
        translated_flat = translator.translate_lines(queries)
    except Exception as exc:
        log.warning("Translation error: %s", exc)
        translated_flat = queries

    out_per_cluster: List[List[str]] = []
    cur = 0
    for c, (is_joined, cnt) in zip(clusters, plan):
        if is_joined:
            full_ru = translated_flat[cur] if cur < len(translated_flat) else ""
            cur += 1
            out_per_cluster.append(
                _split_translation_across_lines(full_ru, [ln.text for ln in c.lines])
            )
        else:
            out_per_cluster.append(translated_flat[cur : cur + cnt])
            cur += cnt
    return out_per_cluster


@dataclass
class PipelineStats:
    fps: float = 0.0
    ocr_ms: float = 0.0
    active_signs: int = 0
    paused: bool = False
    static_mode: bool = False
    subtitle_turbo: bool = False
    backend: str = ""
    screen_label: str = ""
    status_text: str = "Starting..."


def _quad_bbox_norm(quad: np.ndarray, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
    fw = max(1.0, float(frame_w))
    fh = max(1.0, float(frame_h))
    return (
        max(0.0, min(1.0, float(quad[:, 0].min()) / fw)),
        max(0.0, min(1.0, float(quad[:, 1].min()) / fh)),
        max(0.0, min(1.0, float(quad[:, 0].max()) / fw)),
        max(0.0, min(1.0, float(quad[:, 1].max()) / fh)),
    )


def _detect_x_growth_roi(
    small_g: np.ndarray,
    last_thumb: Optional[np.ndarray],
    active: Sequence[TrackedSign],
    frame_w: int,
    frame_h: int,
) -> Optional[Tuple[int, int]]:
    """If new pixels appear immediately to the right of any active text span, return a tight Y band to re-check it."""
    if last_thumb is None or not active or frame_w <= 0 or frame_h <= 0:
        return None
    sh, sw = small_g.shape[:2]
    diff = np.abs(small_g - last_thumb)
    hit_y0, hit_y1 = frame_h, 0
    found = False
    for s in active:
        q = s.screen_quad
        sx0 = float(q[:, 0].min())
        sx1 = float(q[:, 0].max())
        if (sx1 - sx0) < 0.08 * frame_w:
            continue
        sy0 = float(q[:, 1].min())
        sy1 = float(q[:, 1].max())
        gx0 = max(0, min(sw - 1, int(sx1 * sw / float(frame_w)) - 1))
        gx1 = max(gx0 + 1, min(sw, int((sx1 + 0.14 * frame_w) * sw / float(frame_w))))
        gy0 = max(0, min(sh - 1, int(sy0 * sh / float(frame_h))))
        gy1 = max(gy0 + 1, min(sh, int(math.ceil(sy1 * sh / float(frame_h)))))
        patch = diff[gy0:gy1, gx0:gx1]
        if patch.size and float(np.percentile(patch, 90)) >= 2.2:
            found = True
            hit_y0 = min(hit_y0, max(0, int(sy0) - 24))
            hit_y1 = max(hit_y1, min(frame_h, int(sy1) + 24))
    if found and hit_y1 > hit_y0:
        return (hit_y0, hit_y1)
    return None


class SubtitleTurboDetector:
    """Detects recurring horizontal text in a subtitle band (bottom/dialog zone) and focuses fast WinOCR there."""

    def __init__(self, enabled: bool = True, mode: str = "auto") -> None:
        self.mode = mode if mode in ("auto", "always", "off") else "auto"
        self.enabled = bool(enabled) and (self.mode != "off")
        self.events: List[Tuple[float, float, float, float, str]] = []
        self.hot_until: float = -1e9
        self.band_y: Optional[Tuple[int, int]] = None
        self.last_full_scene_t: float = -1e9
        self.last_sub_change_t: float = -1e9
        self.frame_h: int = 1080

    def exit_turbo(self) -> None:
        if self.mode == "always":
            return
        self.hot_until = -1e9
        self.band_y = None
        self.events.clear()

    def set_mode(self, mode: str, frame_h: int = 1080) -> None:
        self.mode = mode if mode in ("auto", "always", "off") else "auto"
        self.enabled = self.mode != "off"
        self.frame_h = max(1, frame_h)
        if not self.enabled:
            self.reset()
        elif self.mode == "always" and self.band_y is None:
            self.band_y = (int(0.56 * self.frame_h), self.frame_h)

    def reset(self) -> None:
        self.events.clear()
        self.hot_until = -1e9
        self.band_y = (int(0.56 * self.frame_h), self.frame_h) if self.mode == "always" else None
        self.last_full_scene_t = -1e9
        self.last_sub_change_t = -1e9

    def is_hot(self, now_t: float) -> bool:
        if not self.enabled or self.mode == "off":
            return False
        if self.mode == "always":
            if self.band_y is None:
                self.band_y = (int(0.56 * self.frame_h), self.frame_h)
            return True
        return (now_t < self.hot_until) and (self.band_y is not None)

    def observe(
        self,
        now_t: float,
        clusters: Sequence[SignCluster],
        frame_h: int,
        frame_w: int,
    ) -> None:
        if not self.enabled or not clusters:
            return
        self.frame_h = max(1, frame_h)
        if self.mode == "always":
            return
        self.events = [e for e in self.events if (now_t - e[0]) <= 3.5]

        total_signs = len(clusters)
        upper_signs = 0
        has_tilted_ui = False
        for c in clusters:
            q = c.screen_quad
            u_vec = q[1] - q[0]
            ang_deg = abs(math.degrees(math.atan2(float(u_vec[1]), float(u_vec[0]))))
            cy_c = float(q[:, 1].mean())
            if cy_c < 0.54 * frame_h:
                upper_signs += 1
            if ang_deg > 3.2:
                has_tilted_ui = True

        # Immediately yield back to Normal Precision Mode if screen clearly contains UI menus / tilted 3D panels
        if upper_signs >= 2 or total_signs >= 5 or has_tilted_ui:
            self.exit_turbo()
            return

        for c in clusters:
            q = c.screen_quad
            u_vec = q[1] - q[0]
            cw = float(np.linalg.norm(u_vec))
            ang_deg = abs(math.degrees(math.atan2(float(u_vec[1]), float(u_vec[0]))))
            if ang_deg > 3.2 or len(c.lines) > 3:
                continue
            y0 = float(q[:, 1].min())
            y1 = float(q[:, 1].max())
            cy = 0.5 * (y0 + y1)
            bh = max(1.0, y1 - y0)
            txt = " ".join(ln.text.strip() for ln in c.lines if ln.text.strip())
            if len(txt) < 8:
                continue
            # Ignore tiny bottom-edge watermarks/copyright strips below 92% H
            if cy > 0.925 * frame_h and bh < 0.032 * frame_h:
                continue
            # Marker: bottom zone OR wide subtitle/dialog phrase in lower half
            in_bottom = (0.56 * frame_h <= cy <= 0.935 * frame_h) and (
                cw >= 0.14 * frame_w or len(txt) >= 14
            )
            if not in_bottom:
                continue

            sig = txt.lower()[:48]
            same_band = [e for e in self.events if abs(e[1] - cy) <= 0.15 * frame_h]
            distinct = {e[4] for e in same_band}
            changed_sub = sig not in distinct
            distinct.add(sig)
            self.events.append((now_t, cy, y0, y1, sig))
            if changed_sub:
                self.last_sub_change_t = now_t

            # Activate immediately if video-like scene (few blocks + wide bottom subtitle) or >=2 updates in band
            wide_bottom_sub = total_signs <= 4 and cw >= 0.20 * frame_w and (0.64 * frame_h <= cy <= 0.925 * frame_h)
            if len(distinct) >= 2 or wide_bottom_sub:
                band_ev = [e for e in self.events if abs(e[1] - cy) <= 0.16 * frame_h]
                min_y = min(e[2] for e in band_ev)
                max_y = max(e[3] for e in band_ev)
                pad_top = max(145, int(round(0.16 * frame_h)))
                pad_bot = max(64, int(round(0.085 * frame_h)))
                ry0 = max(int(0.45 * frame_h), int(min_y) - pad_top)
                ry1 = min(frame_h, int(max_y) + pad_bot)
                if (ry1 - ry0) >= 80:
                    self.band_y = (ry0, ry1)
                    self.hot_until = now_t + 2.6

    def band_diff(
        self, small_g: np.ndarray, last_scene_thumb: Optional[np.ndarray], frame_h: int
    ) -> float:
        if last_scene_thumb is None or self.band_y is None or frame_h <= 0:
            return 99.0
        sh = small_g.shape[0]
        r0 = max(0, min(sh - 1, int(self.band_y[0] * sh / float(frame_h))))
        r1 = max(r0 + 1, min(sh, int(math.ceil(self.band_y[1] * sh / float(frame_h)))))
        diff = np.abs(small_g[r0:r1, :] - last_scene_thumb[r0:r1, :])
        return float(np.percentile(diff, 92)) if diff.size else 0.0

    @staticmethod
    def upper_diff(small_g: np.ndarray, last_scene_thumb: Optional[np.ndarray]) -> float:
        if last_scene_thumb is None:
            return 0.0
        sh = small_g.shape[0]
        r_mid = max(1, int(round(sh * 0.55)))
        diff = np.abs(small_g[:r_mid, :] - last_scene_thumb[:r_mid, :])
        return float(np.percentile(diff, 92)) if diff.size else 0.0

    def plan_scan(
        self,
        now_t: float,
        max_tile_diff: float,
        band_changed: bool,
        roi_y: Optional[Tuple[int, int]],
        upper_diff_val: float = 0.0,
    ) -> Tuple[bool, Optional[Tuple[int, int]]]:
        """Return (should_run_full_precision_screen, target_roi_y) while Subtitle Turbo is active."""
        if not self.is_hot(now_t):
            return False, roi_y
        # In forced 'always' subtitle mode, lock 100% onto bottom subtitle band for maximum speed
        if self.mode == "always":
            return False, self.band_y
        # Fast exit back to Normal Precision Mode if upper/mid UI changed or subtitles paused
        if upper_diff_val >= 9.0 or (upper_diff_val >= 5.0 and (now_t - self.last_sub_change_t) >= 1.35):
            self.exit_turbo()
            self.last_full_scene_t = now_t
            return True, None
        # Periodic or scene-cut full-frame precision check so menus / tilted panels are never missed
        if max_tile_diff >= 24.0 or (not band_changed and (now_t - self.last_full_scene_t) >= 1.50 and max_tile_diff >= 2.0):
            self.last_full_scene_t = now_t
            return True, None
        self.last_full_scene_t = self.last_full_scene_t if self.last_full_scene_t > 0 else now_t
        return False, self.band_y


class HotkeyPoller:
    """Lightweight Windows hotkey poller using GetAsyncKeyState (no hooks/admin needed)."""

    VK_F6 = 0x75
    VK_F7 = 0x76
    VK_F8 = 0x77
    VK_F9 = 0x78
    VK_F11 = 0x7A

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._prev: dict[int, bool] = {}

    def pressed(self, vk: int) -> bool:
        down = bool(self._user32.GetAsyncKeyState(vk) & 0x8000)
        was_down = self._prev.get(vk, False)
        self._prev[vk] = down
        return down and not was_down


def render_composite_frame(
    frame_bgr: np.ndarray,
    signs: List[TrackedSign],
    stats: PipelineStats,
) -> np.ndarray:
    """Composite captured game frame + 3D-warped overlays + debug quad borders + HUD banner."""
    comp = frame_bgr.copy()
    for s in signs:
        if s.overlay_rgba is not None:
            comp = composite_rgba_perspective(comp, s.overlay_rgba, s.H_curr)
        pts = s.screen_quad.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(comp, [pts], True, (80, 230, 120), 1, cv2.LINE_AA)

    banner = (
        f"AR Translate ({stats.backend}) | {stats.fps:.0f} FPS | "
        f"OCR {stats.ocr_ms:.0f}ms | Signs: {len(signs)}"
    )
    cv2.rectangle(comp, (10, 10), (620, 42), (18, 20, 26), -1)
    cv2.putText(
        comp, banner, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 248), 1, cv2.LINE_AA
    )
    return comp


def build_composite_screenshot(
    frame_bgr: np.ndarray,
    signs: List[TrackedSign],
    stats: PipelineStats,
    screenshots_dir: Path,
) -> Tuple[Path, np.ndarray]:
    """Composite captured game frame + 3D-warped overlays + debug quad borders and save to disk."""
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    comp = render_composite_frame(frame_bgr, signs, stats)

    latest_path = screenshots_dir / "latest.jpg"
    ts_name = datetime.now().strftime("shot_%Y%m%d_%H%M%S.jpg")
    ts_path = screenshots_dir / ts_name
    cv2.imwrite(str(latest_path), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    cv2.imwrite(str(ts_path), comp, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
    return latest_path, comp


class LiveTranslatorPipeline:
    """Runs fast 60 FPS optical-flow tracking + async background OCR/Google Translate."""

    def __init__(
        self,
        config: AppConfig,
        on_update: Callable[[List[TrackedSign], PipelineStats], None],
        on_quit: Callable[[], None],
        on_screenshot: Optional[Callable[[np.ndarray], None]] = None,
        on_monitor_change: Optional[Callable[[int, MonitorInfo], None]] = None,
        on_bug_report: Optional[Callable[[Path], None]] = None,
        ignore_hwnd: Optional[int] = None,
    ) -> None:
        self.config = config
        self._on_update = on_update
        self._on_quit = on_quit
        self._on_screenshot = on_screenshot
        self._on_monitor_change = on_monitor_change
        self._on_bug_report = on_bug_report
        self._ignore_hwnd = ignore_hwnd
        self._follow_active_monitor = bool(config.follow_active_monitor)
        self._capture_lock = threading.Lock()

        init_idx = (
            get_active_monitor_index(ignore_hwnd=ignore_hwnd)
            if self._follow_active_monitor
            else config.monitor_index
        )
        self.capture = ScreenCapture(monitor_index=init_idx)
        self.tracker = PerspectiveTracker(config, self.capture.size)
        self.ocr = OcrEngine(config)
        self.translator = GoogleTranslatorService(
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            cache_path=config.cache_file,
            pinned_path=config.pinned_file,
        )
        self.renderer = SignRenderer(config)

        self._stop_event = threading.Event()
        self._force_ocr_event = threading.Event()
        self._paused = False
        self._static_mode = bool(config.static_mode)
        self._latest_lock = threading.Lock()
        self._latest_frame: Optional[Tuple[int, np.ndarray]] = None

        self._stats = PipelineStats(
            backend=self.capture.backend_name,
            static_mode=self._static_mode,
            screen_label=self._format_screen_label(),
            status_text="STATIC (F9 to translate)" if self._static_mode else "Scanning...",
        )
        if self._static_mode:
            self._force_ocr_event.set()
        self._toast_until = 0.0
        self._toast_text = ""
        self._hotkeys = HotkeyPoller()
        self._threads: List[threading.Thread] = []
        self._apply_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ApplyTr")
        self._apply_lock = threading.Lock()
        self._apply_seq = 0
        self._apply_inflight = False
        self._rescan_due = False
        self._last_mon_check_ts = 0.0
        self._history_lock = threading.Lock()
        self._recent_history: List[Tuple[str, str]] = []
        self._sig_to_pairs: dict[str, List[Tuple[str, str]]] = {}
        self._diag_lock = threading.Lock()
        self._last_ocr_diag: Dict[str, Any] = {}
        init_sub_mode = config.subtitle_mode if config.subtitle_turbo else "off"
        self._sub_turbo = SubtitleTurboDetector(
            enabled=(init_sub_mode != "off"), mode=init_sub_mode
        )
        self._sub_turbo.frame_h = max(1, int(self.capture.size[1]))

    def _format_screen_label(self) -> str:
        n_mons = max(1, len(self.capture.monitors))
        cur = self.capture.monitor_index + 1
        prefix = "Auto:" if self._follow_active_monitor else "Scr:"
        return f"{prefix}{cur}/{n_mons}"

    def _switch_monitor(self, new_index: int) -> None:
        with self._capture_lock:
            mon = self.capture.set_monitor(new_index)
        with self._latest_lock:
            self._latest_frame = None
        self.tracker.clear(reset_history=True)
        self._sub_turbo.frame_h = max(1, int(mon.height))
        if self._sub_turbo.mode == "always":
            self._sub_turbo.band_y = (int(0.56 * self._sub_turbo.frame_h), self._sub_turbo.frame_h)
        self._stats.backend = self.capture.backend_name
        self._stats.screen_label = self._format_screen_label()
        if self._on_monitor_change is not None:
            self._on_monitor_change(mon.index, mon)
        self._force_ocr_event.set()

    def _cycle_monitor_mode(self) -> None:
        mons = list_monitors()
        n = max(1, len(mons))
        if self._follow_active_monitor:
            # Auto -> lock onto Monitor 1 (or next monitor if multiple)
            self._follow_active_monitor = False
            next_idx = (self.capture.monitor_index + 1) % n if n > 1 else 0
            self._switch_monitor(next_idx)
            self._toast_text = f"F11: Fixed Screen {next_idx + 1}/{n}"
        elif self.capture.monitor_index + 1 < n:
            next_idx = self.capture.monitor_index + 1
            self._switch_monitor(next_idx)
            self._toast_text = f"F11: Fixed Screen {next_idx + 1}/{n}"
        else:
            self._follow_active_monitor = True
            active_idx = get_active_monitor_index(mons, ignore_hwnd=self._ignore_hwnd)
            if active_idx != self.capture.monitor_index:
                self._switch_monitor(active_idx)
            else:
                self._stats.screen_label = self._format_screen_label()
            self._toast_text = f"F11: Auto-Follow Screen ({self.capture.monitor_index + 1}/{n})"
        self._toast_until = time.perf_counter() + 2.8

    def _record_history(self, clusters: List[SignCluster], tr_per_cluster: List[List[str]]) -> None:
        items: List[Tuple[str, str]] = []
        sig_map: dict[str, List[Tuple[str, str]]] = {}
        for c, tl in zip(clusters, tr_per_cluster):
            src = " ".join(ln.text.strip() for ln in c.lines if ln.text.strip())
            dst = " ".join(s.strip() for s in tl if s.strip())
            if src and dst and src.lower() != dst.lower():
                items.append((src, dst))
            sig = " | ".join(ln.text.strip().lower() for ln in c.lines if ln.text.strip())
            line_pairs: List[Tuple[str, str]] = []
            for ln, d_ln in zip(c.lines, tl):
                s_i = ln.text.strip()
                d_i = d_ln.strip()
                if s_i and d_i and s_i.lower() != d_i.lower():
                    line_pairs.append((s_i, d_i))
            if line_pairs and sig:
                sig_map[sig] = line_pairs
        with self._history_lock:
            self._sig_to_pairs.update(sig_map)
            if len(self._sig_to_pairs) > 250:
                keys_drop = list(self._sig_to_pairs.keys())[:-180]
                for kd in keys_drop:
                    self._sig_to_pairs.pop(kd, None)
            if not items:
                return
            existing = {s for s, _ in self._recent_history}
            for src, dst in items:
                if src not in existing:
                    self._recent_history.append((src, dst))
                    existing.add(src)
            if len(self._recent_history) > 40:
                self._recent_history = self._recent_history[-40:]

    def _sync_mini_store_visible(
        self, snapshot: Sequence[TrackedSign], frame_w: int, frame_h: int
    ) -> None:
        vis = [
            (s.signature, _quad_bbox_norm(s.screen_quad, frame_w, frame_h))
            for s in snapshot
            if s.lost_frames == 0
        ]
        self.translator.sync_visible_segments(vis)

    def _record_segments_from_clusters(
        self,
        frame_bgr: np.ndarray,
        clusters: Sequence[SignCluster],
        tr_per_cluster: Sequence[List[str]],
        overlays: Sequence[Optional[np.ndarray]],
    ) -> None:
        fh, fw = frame_bgr.shape[:2]
        tk_g = self.tracker.to_tracking_gray(frame_bgr)
        for c, tl, rgba in zip(clusters, tr_per_cluster, overlays):
            dst = " ".join(s.strip() for s in tl if s.strip())
            if not dst or not c.signature:
                continue
            bb = _quad_bbox_norm(c.screen_quad, fw, fh)
            ref_th = self.tracker._extract_canon_thumb(tk_g, c.screen_quad)
            self.translator.record_screen_segment(
                orig_src=c.signature,
                dst=dst,
                bbox_norm=bb,
                overlay_rgba=rgba,
                ref_thumb=ref_th,
                screen_quad=c.screen_quad,
                canon_wh=(c.canon_w, c.canon_h),
                line_count=len(c.lines),
            )

    def pin_current_screen(self) -> int:
        """Save all currently active translated lines on screen into permanent Pinned storage."""
        snap = self.tracker.get_snapshot()
        pairs: List[Tuple[str, str]] = []
        with self._history_lock:
            for s in snap:
                hit = self._sig_to_pairs.get(s.signature)
                if hit:
                    pairs.extend(hit)
        if not pairs:
            return 0
        count = self.translator.pin_many(pairs)
        if count > 0:
            self._toast_text = f"Pinned {count} phrases to local storage!"
            self._toast_until = time.perf_counter() + 2.8
        return count

    def get_recent_history(self) -> List[Tuple[str, str]]:
        with self._history_lock:
            return list(reversed(self._recent_history))

    def update_languages(self, source_lang: str, target_lang: str) -> None:
        self.config.source_lang = source_lang
        self.config.target_lang = target_lang
        self.translator.set_languages(source_lang, target_lang)
        self.tracker.clear()
        self._force_ocr_event.set()

    def set_mode(self, static_mode: bool) -> None:
        self._static_mode = bool(static_mode)
        self.config.static_mode = self._static_mode
        self._stats.static_mode = self._static_mode
        self._paused = False
        self._stats.paused = False
        self.tracker.clear()
        self._force_ocr_event.set()

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self._stats.paused = self._paused
        if self._paused:
            self._stats.status_text = "Hidden" if self._static_mode else "Paused"
        else:
            self._stats.status_text = "STATIC (F9)" if self._static_mode else "Scanning..."
            self._force_ocr_event.set()

    def trigger_scan(self) -> None:
        self._paused = False
        self._stats.paused = False
        if not self._static_mode:
            self.tracker.clear()
        self._force_ocr_event.set()

    def set_monitor_spec(self, spec: str) -> None:
        raw = str(spec).strip().lower()
        mons = list_monitors()
        n = max(1, len(mons))
        if raw == "auto":
            self._follow_active_monitor = True
            self.config.follow_active_monitor = True
            idx = get_active_monitor_index(mons, ignore_hwnd=self._ignore_hwnd)
            self._switch_monitor(idx)
        else:
            try:
                idx = max(0, min(n - 1, int(raw)))
            except ValueError:
                idx = 0
            self._follow_active_monitor = False
            self.config.follow_active_monitor = False
            self.config.monitor_index = idx
            self._switch_monitor(idx)

    def apply_visual_settings(
        self,
        blend_mode: Optional[str] = None,
        patch_alpha: Optional[int] = None,
        font_offset_px: Optional[int] = None,
        scan_region_norm: Optional[Tuple[float, float, float, float]] = None,
        clear_region: bool = False,
        subtitle_turbo: Optional[bool] = None,
        subtitle_mode: Optional[str] = None,
    ) -> None:
        need_rescan = False
        if subtitle_mode is not None:
            self.config.subtitle_mode = str(subtitle_mode)
            self.config.subtitle_turbo = subtitle_mode != "off"
            self._sub_turbo.set_mode(self.config.subtitle_mode, int(self.capture.size[1]))
            need_rescan = True
        elif subtitle_turbo is not None:
            self.config.subtitle_turbo = bool(subtitle_turbo)
            self.config.subtitle_mode = "auto" if subtitle_turbo else "off"
            self._sub_turbo.set_mode(self.config.subtitle_mode, int(self.capture.size[1]))
        if blend_mode is not None and blend_mode != self.config.blend_mode:
            self.config.blend_mode = blend_mode
            need_rescan = True
        if patch_alpha is not None and int(patch_alpha) != self.config.patch_alpha:
            self.config.patch_alpha = int(patch_alpha)
            need_rescan = True
        if font_offset_px is not None and int(font_offset_px) != self.config.font_offset_px:
            self.config.font_offset_px = int(font_offset_px)
            need_rescan = True
        if clear_region:
            self.config.scan_region_norm = None
            need_rescan = True
        elif scan_region_norm is not None:
            self.config.scan_region_norm = scan_region_norm
            need_rescan = True
        if need_rescan:
            self.tracker.clear()
            self._force_ocr_event.set()

    def start(self) -> None:
        t_track = threading.Thread(target=self._tracking_loop, name="TrackLoop", daemon=True)
        t_ocr = threading.Thread(target=self._ocr_loop, name="OcrLoop", daemon=True)
        self._threads = [t_track, t_ocr]
        t_track.start()
        t_ocr.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._force_ocr_event.set()
        for t in self._threads:
            t.join(timeout=1.5)
        self._apply_executor.shutdown(wait=False, cancel_futures=True)
        self.capture.close()
        self.translator.save_cache()

    def _handle_hotkeys(self) -> None:
        if self._hotkeys.pressed(HotkeyPoller.VK_F6):
            self._static_mode = not self._static_mode
            self._stats.static_mode = self._static_mode
            self._paused = False
            self._stats.paused = False
            if self._static_mode:
                self._toast_text = "F6: STATIC Mode (F9 = translate screen, F8 = hide/show)"
                self._toast_until = time.perf_counter() + 3.0
                if not self.tracker.get_snapshot():
                    self._force_ocr_event.set()
            else:
                self._toast_text = "F6: 3D-AR Dynamic Mode"
                self._toast_until = time.perf_counter() + 2.5
                self.tracker.clear()
                self._force_ocr_event.set()
        if self._hotkeys.pressed(HotkeyPoller.VK_F7):
            self._take_screenshot()
        if self._hotkeys.pressed(HotkeyPoller.VK_F8):
            self._paused = not self._paused
            self._stats.paused = self._paused
            if self._paused:
                self._stats.status_text = "Hidden (F8 to show)" if self._static_mode else "Paused (F8 to resume)"
            else:
                self._stats.status_text = "STATIC (F9 to translate)" if self._static_mode else "Active"
                if not self._static_mode:
                    self._force_ocr_event.set()
        if self._hotkeys.pressed(HotkeyPoller.VK_F9):
            if not self._static_mode:
                report_path = self._save_f9_bug_report()
                self._paused = False
                self._stats.paused = False
                self.tracker.clear()
                self._force_ocr_event.set()
                if report_path is not None:
                    self._toast_text = f"F9: Report saved ({report_path.name}) | Rescanning..."
                    if self._on_bug_report is not None:
                        try:
                            self._on_bug_report(report_path)
                        except Exception as exc:
                            log.debug("on_bug_report callback failed: %s", exc)
                else:
                    self._toast_text = "F9: Rescanning..."
                self._toast_until = time.perf_counter() + 3.5
                self._stats.status_text = self._toast_text
            else:
                self._paused = False
                self._stats.paused = False
                self._force_ocr_event.set()
                self._stats.status_text = "Translating static screen..."
        if self._hotkeys.pressed(HotkeyPoller.VK_F11):
            self._cycle_monitor_mode()

        if self._follow_active_monitor:
            now_m = time.perf_counter()
            if (now_m - self._last_mon_check_ts) >= 0.35:
                self._last_mon_check_ts = now_m
                mons = list_monitors()
                if len(mons) > 1:
                    active_idx = get_active_monitor_index(mons, ignore_hwnd=self._ignore_hwnd)
                    if active_idx != self.capture.monitor_index:
                        self._switch_monitor(active_idx)
                        self._toast_text = f"Screen {active_idx + 1}/{len(mons)} (Auto)"
                        self._toast_until = now_m + 2.0

    def _take_screenshot(self) -> None:
        with self._latest_lock:
            item = self._latest_frame
        if item is None:
            return
        _, frame_bgr = item
        signs = self.tracker.get_snapshot()
        shots_dir = self.config.cache_file.parent / "screenshots"
        try:
            latest_path, comp_bgr = build_composite_screenshot(
                frame_bgr, signs, self._stats, shots_dir
            )
            if self._on_screenshot is not None:
                self._on_screenshot(comp_bgr)
            self._toast_text = "F7: Saved screenshots/latest.jpg + Copied (Ctrl+V)!"
            self._toast_until = time.perf_counter() + 3.5
            log.info("Saved composite screenshot to %s", latest_path)
        except Exception as exc:
            log.error("Failed to save screenshot: %s", exc)

    def _save_f9_bug_report(self) -> Optional[Path]:
        """Save raw + overlay screenshots and full diagnostic JSON before F9 clears/rescans."""
        with self._latest_lock:
            item = self._latest_frame
        if item is None:
            try:
                with self._capture_lock:
                    fresh, _ = self.capture.grab_ex()
                if fresh is not None:
                    item = (0, fresh)
            except Exception:
                item = None
        if item is None:
            return None

        fid, frame_bgr = item
        frame_raw = frame_bgr.copy()
        signs = self.tracker.get_snapshot()
        stats = self._copy_stats()
        now_dt = datetime.now()
        now_perf = time.perf_counter()
        ts_str = now_dt.strftime("%Y%m%d_%H%M%S_%f")[:-3]

        reports_dir = self.config.cache_file.parent / "bug_reports"
        try:
            reports_dir.mkdir(parents=True, exist_ok=True)
            raw_path = reports_dir / f"bug_{ts_str}_raw.jpg"
            overlay_path = reports_dir / f"bug_{ts_str}_overlay.jpg"
            report_path = reports_dir / f"bug_{ts_str}_report.json"

            comp_bgr = render_composite_frame(frame_raw, signs, stats)
            cv2.imwrite(str(raw_path), frame_raw, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            cv2.imwrite(str(overlay_path), comp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            fh, fw = frame_raw.shape[:2]
            with self._history_lock:
                sig_pairs_copy = dict(self._sig_to_pairs)
                recent_hist = [{"src": s, "dst": d} for s, d in self._recent_history[-20:]]
            with self._diag_lock:
                last_ocr_diag = dict(self._last_ocr_diag)
            with self._apply_lock:
                apply_state = {
                    "apply_inflight": self._apply_inflight,
                    "apply_seq": self._apply_seq,
                    "rescan_due": self._rescan_due,
                }

            turbo_hot = self._sub_turbo.is_hot(now_perf)
            signs_info = []
            for s in signs:
                q = s.screen_quad
                cur_area = float(cv2.contourArea(q.astype(np.float32)))
                signs_info.append(
                    {
                        "sign_id": s.sign_id,
                        "signature": s.signature,
                        "translated_lines": [
                            {"src": src_i, "dst": dst_i}
                            for src_i, dst_i in sig_pairs_copy.get(s.signature, [])
                        ],
                        "line_count": s.line_count,
                        "canon_wh": [s.canon_w, s.canon_h],
                        "screen_quad": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in q],
                        "bbox_norm": [round(v, 4) for v in _quad_bbox_norm(q, fw, fh)],
                        "init_area": round(float(s.init_area), 1),
                        "current_area": round(cur_area, 1),
                        "init_scr_wh": [round(float(s.init_scr_w), 1), round(float(s.init_scr_h), 1)],
                        "lost_frames": s.lost_frames,
                        "bad_appearance_frames": s.bad_appearance_frames,
                        "missed_ocr": s.missed_ocr,
                        "age_sec": round(now_perf - s.created_at, 3),
                        "since_last_seen_sec": round(now_perf - s.last_seen_at, 3),
                        "has_digits": s.has_digits,
                        "digit_rois": [list(r) for r in s.digit_rois],
                        "has_overlay_rgba": s.overlay_rgba is not None,
                    }
                )

            report = {
                "timestamp_iso": now_dt.isoformat(timespec="milliseconds"),
                "epoch_ts": round(time.time(), 3),
                "mode": "turbo" if turbo_hot else "scan_3d_ar",
                "paused_before_f9": self._paused,
                "static_mode": self._static_mode,
                "stats": {
                    "fps": round(stats.fps, 2),
                    "ocr_ms": round(stats.ocr_ms, 2),
                    "active_signs": stats.active_signs,
                    "backend": stats.backend,
                    "screen_label": stats.screen_label,
                    "status_text": stats.status_text,
                },
                "subtitle_turbo": {
                    "enabled": self._sub_turbo.enabled,
                    "mode": self._sub_turbo.mode,
                    "is_hot": turbo_hot,
                    "band_y": list(self._sub_turbo.band_y) if self._sub_turbo.band_y is not None else None,
                    "frame_h": self._sub_turbo.frame_h,
                    "hot_remaining_sec": round(max(0.0, self._sub_turbo.hot_until - now_perf), 3),
                },
                "capture": {
                    "monitor_index": self.capture.monitor_index,
                    "follow_active_monitor": self._follow_active_monitor,
                    "frame_id": fid,
                    "frame_size": [fw, fh],
                },
                "config": {
                    "source_lang": self.config.source_lang,
                    "target_lang": self.config.target_lang,
                    "ocr_interval_sec": self.config.ocr_interval_sec,
                    "ocr_max_side": self.config.ocr_max_side,
                    "min_ocr_confidence": self.config.min_ocr_confidence,
                    "blend_mode": self.config.blend_mode,
                    "patch_alpha": self.config.patch_alpha,
                    "font_offset_px": self.config.font_offset_px,
                    "scan_region_norm": list(self.config.scan_region_norm)
                    if self.config.scan_region_norm is not None
                    else None,
                    "subtitle_mode": self.config.subtitle_mode,
                    "subtitle_turbo": self.config.subtitle_turbo,
                },
                "apply_state": apply_state,
                "last_ocr_diag": last_ocr_diag,
                "active_signs": signs_info,
                "recent_history": recent_hist,
                "screenshots": {
                    "raw": str(raw_path),
                    "overlay": str(overlay_path),
                },
            }
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            log.info("Saved F9 bug report to %s (raw=%s, overlay=%s)", report_path, raw_path.name, overlay_path.name)
            return report_path
        except Exception as exc:
            log.error("Failed to save F9 bug report: %s", exc)
            return None

    def _tracking_loop(self) -> None:
        frame_dt = 1.0 / max(10, self.config.target_fps)
        fps_ema = 0.0
        last_ts = time.perf_counter()
        last_push_state = None
        last_push_ts = 0.0

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            self._handle_hotkeys()

            if self._paused:
                self._on_update([], self._copy_stats())
                time.sleep(0.05)
                last_ts = time.perf_counter()
                continue

            if self._static_mode:
                # Static mode: do NOT run 60 FPS optical flow (0% tracking CPU, overlay never moves)
                if self._force_ocr_event.is_set() or self._latest_frame is None:
                    try:
                        with self._capture_lock:
                            frame, _ = self.capture.grab_ex()
                        if frame is not None:
                            with self._latest_lock:
                                prev_id = 0 if self._latest_frame is None else self._latest_frame[0]
                                self._latest_frame = (prev_id + 1, frame)
                    except Exception:
                        pass
                snapshot = self.tracker.get_snapshot()
                self._stats.fps = 0.0
                self._stats.active_signs = len(snapshot)
                if time.perf_counter() < self._toast_until:
                    self._stats.status_text = self._toast_text
                elif self._force_ocr_event.is_set():
                    self._stats.status_text = "STATIC: Translating..."
                else:
                    self._stats.status_text = f"STATIC: {len(snapshot)} block(s) (F9 update | F8 hide)"
                self._on_update(snapshot, self._copy_stats())
                time.sleep(0.04)
                last_ts = time.perf_counter()
                continue

            try:
                with self._capture_lock:
                    frame, is_new = self.capture.grab_ex()
            except Exception as exc:
                log.error("Screen capture failed: %s", exc)
                self._stats.status_text = f"Capture error: {type(exc).__name__}"
                self._on_update([], self._copy_stats())
                time.sleep(1.0)
                continue

            if frame is not None:
                if is_new or self.tracker.current_frame_id() == 0:
                    fid, snapshot = self.tracker.push_frame_and_update(frame)
                    with self._latest_lock:
                        self._latest_frame = (fid, frame)
                else:
                    snapshot = self.tracker.get_snapshot()

                now = time.perf_counter()
                dt = max(1e-4, now - last_ts)
                last_ts = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

                self._stats.fps = fps_ema
                self._stats.active_signs = len(snapshot)
                turbo_hot = self._sub_turbo.is_hot(now)
                self._stats.subtitle_turbo = turbo_hot
                if time.perf_counter() < self._toast_until:
                    self._stats.status_text = self._toast_text
                elif snapshot:
                    tag = " [SUB-TURBO]" if turbo_hot else ""
                    self._stats.status_text = f"Tracking {len(snapshot)} sign(s){tag}"
                else:
                    self._stats.status_text = "Scanning (SUB-TURBO)..." if turbo_hot else "Scanning..."
                cur_push_state = (
                    turbo_hot,
                    self._stats.status_text,
                    tuple(
                        (s.sign_id, round(float(s.screen_quad[0, 0]), 1), round(float(s.screen_quad[0, 1]), 1), s.lost_frames)
                        for s in snapshot
                    ),
                )
                # Skip redundant 60 Hz Qt GUI repaints when frames and signs are motionless (saves CPU under PC load)
                if (
                    is_new
                    or self.tracker._still_frames < 3
                    or cur_push_state != last_push_state
                    or (now - last_push_ts) >= 0.25
                ):
                    last_push_state = cur_push_state
                    last_push_ts = now
                    self._on_update(snapshot, self._copy_stats())

            elapsed = time.perf_counter() - loop_start
            sleep_for = frame_dt - elapsed
            if sleep_for > 0.001:
                time.sleep(sleep_for)

    def _ocr_loop(self) -> None:
        # Small delay on startup so the overlay window initializes first
        time.sleep(0.20)
        last_scene_thumb: Optional[np.ndarray] = None
        last_ocr_ts = 0.0
        last_full_ocr_ts = 0.0
        had_updates_last_scan = True
        need_full_verify = False

        while not self._stop_event.is_set():
            if self._paused:
                time.sleep(0.1)
                continue

            if self._static_mode:
                # In Static Mode, ONLY run OCR when explicitly triggered by F9 (or startup)
                if not self._force_ocr_event.wait(timeout=0.15):
                    continue
                if self._stop_event.is_set() or not self._static_mode:
                    continue
                self._force_ocr_event.clear()

                # Grab a fresh screen frame right now for the static snapshot
                try:
                    with self._capture_lock:
                        fresh, _ = self.capture.grab_ex()
                except Exception:
                    fresh = None
                if fresh is None:
                    with self._latest_lock:
                        fresh = None if self._latest_frame is None else self._latest_frame[1]
                if fresh is None:
                    continue

                frame = fresh.copy()
                with self._latest_lock:
                    prev_id = 0 if self._latest_frame is None else self._latest_frame[0]
                    self._latest_frame = (prev_id + 1, frame)

                t0 = time.perf_counter()
                try:
                    lines = self.ocr.detect(frame)
                    clusters = cluster_lines_into_planes(
                        lines, frame.shape[:2], self.config, frame_bgr=frame
                    )
                    if clusters:
                        tr_per_cluster = translate_clusters_coherent(clusters, self.translator)
                        self._record_history(clusters, tr_per_cluster)
                        overlays: List[np.ndarray] = []
                        for c, tr_lines in zip(clusters, tr_per_cluster):
                            overlays.append(self.renderer.render_sign_rgba(frame, c, tr_lines))
                        self._record_segments_from_clusters(frame, clusters, tr_per_cluster, overlays)
                        self.tracker.set_static_signs(clusters, overlays)
                        self._sync_mini_store_visible(self.tracker.get_snapshot(), frame.shape[1], frame.shape[0])
                    else:
                        self.tracker.clear()
                        self.translator.sync_visible_segments([])
                except Exception as exc:
                    log.exception("Static OCR step failed: %s", exc)
                self._stats.ocr_ms = (time.perf_counter() - t0) * 1000.0
                continue

            with self._latest_lock:
                item = self._latest_frame

            if item is None:
                time.sleep(0.015)
                continue

            fid, frame_ref = item
            forced = self._force_ocr_event.is_set()
            self._force_ocr_event.clear()

            # Smart local-tile scene-change gate: detects even a single new word/letter in a subtitle region
            small_g = cv2.cvtColor(
                cv2.resize(frame_ref, (96, 54), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)
            active = self.tracker.get_snapshot()
            now_ts = time.perf_counter()
            max_tile_diff = 99.0
            roi_y: Optional[Tuple[int, int]] = None
            if last_scene_thumb is not None:
                abs_diff = np.abs(small_g - last_scene_thumb)
                tile_means = abs_diff.reshape(9, 6, 12, 8).mean(axis=(1, 3))
                max_tile_diff = float(tile_means.max())
                if active and not forced and 1.5 <= max_tile_diff < 18.0:
                    row_max = tile_means.max(axis=1)
                    changed_rows = [r for r in range(9) if float(row_max[r]) >= 1.4]
                    if changed_rows:
                        r0, r1 = min(changed_rows), max(changed_rows)
                        if (r1 - r0 + 1) <= 5:
                            fh = frame_ref.shape[0]
                            y0 = max(0, int((r0 - 1) * (fh / 9.0)))
                            y1 = min(fh, int((r1 + 2) * (fh / 9.0)))
                            roi_y = (y0, y1)

            with self._apply_lock:
                rescan_due = self._rescan_due and not self._apply_inflight

            turbo_hot = self._sub_turbo.is_hot(now_ts)
            vanished_rois = self.tracker.pop_vanished_rois()
            if vanished_rois and roi_y is None:
                vy0 = min(r[0] for r in vanished_rois)
                vy1 = max(r[1] for r in vanished_rois)
                if vy1 > vy0:
                    roi_y = (vy0, vy1)
            if (vanished_rois or max_tile_diff >= 1.5) and not forced:
                stable_cands = self.translator.get_stable_resurrection_candidates()
                if stable_cands:
                    res_cnt = self.tracker.try_resurrect_stable_slots(stable_cands)
                    if res_cnt > 0:
                        active = self.tracker.get_snapshot()

            b_diff = (
                self._sub_turbo.band_diff(small_g, last_scene_thumb, frame_ref.shape[0])
                if turbo_hot
                else 99.0
            )
            u_diff = (
                self._sub_turbo.upper_diff(small_g, last_scene_thumb)
                if turbo_hot
                else 0.0
            )
            x_growth_roi = (
                (
                    self.tracker.detect_x_growth_rois(active)
                    or _detect_x_growth_roi(
                        small_g, last_scene_thumb, active, frame_ref.shape[1], frame_ref.shape[0]
                    )
                )
                if active and not forced
                else None
            )
            digit_change_roi = (
                self.tracker.detect_digit_change_rois(active)
                if active and not forced
                else None
            )
            if x_growth_roi is not None and roi_y is None:
                roi_y = x_growth_roi
            elif digit_change_roi is not None and roi_y is None:
                roi_y = digit_change_roi
            band_changed = (
                (turbo_hot and (b_diff >= 3.0))
                or (x_growth_roi is not None)
                or (digit_change_roi is not None)
                or bool(vanished_rois)
                or (turbo_hot and self._sub_turbo.mode == "auto" and u_diff >= 8.5)
            )

            if (
                not forced
                and not rescan_due
                and not band_changed
                and not had_updates_last_scan
                and (turbo_hot or not need_full_verify)
                and active
                and all(s.lost_frames == 0 for s in active)
                and last_scene_thumb is not None
            ):
                if (turbo_hot and b_diff < 3.0) or (not turbo_hot and max_tile_diff < 1.5):
                    time.sleep(0.01)
                    continue

            last_ocr_ms = float(self._stats.ocr_ms)
            if turbo_hot:
                eff_interval = 0.025
            else:
                eff_interval = (
                    0.12
                    if (active and not had_updates_last_scan and roi_y is None and max_tile_diff < 18.0 and not forced)
                    else self.config.ocr_interval_sec
                )
                if last_ocr_ms > 160.0 and max_tile_diff < 10.0 and not had_updates_last_scan:
                    eff_interval = max(eff_interval, min(0.32, last_ocr_ms * 0.00075))
            if not forced and not rescan_due and not band_changed and (now_ts - last_ocr_ts) < eff_interval:
                time.sleep(0.008 if turbo_hot else 0.012)
                continue

            if rescan_due:
                with self._apply_lock:
                    self._rescan_due = False

            if turbo_hot:
                need_full_precision, roi_y = self._sub_turbo.plan_scan(
                    now_ts, max_tile_diff, band_changed, roi_y, upper_diff_val=u_diff
                )
                if need_full_precision:
                    # Run genuine full-precision scan so UI menus / tilted 3D panels recover immediately
                    use_fast = False
                    need_full_verify = False
                    last_full_ocr_ts = now_ts
                else:
                    use_fast = True
                    need_full_verify = False
            elif (
                last_full_ocr_ts == 0.0
                or (now_ts - last_full_ocr_ts) >= 1.80
                or (
                    max_tile_diff < 5.5
                    and need_full_verify
                    and not had_updates_last_scan
                    and (now_ts - last_full_ocr_ts) >= 0.70
                )
            ):
                use_fast = False
                need_full_verify = False
                roi_y = None
                last_full_ocr_ts = now_ts
            else:
                use_fast = True
                need_full_verify = True
                if roi_y is not None and roi_y[0] >= int(0.58 * frame_ref.shape[0]):
                    fh_r = frame_ref.shape[0]
                    roi_y = (
                        max(int(0.50 * fh_r), roi_y[0] - int(0.14 * fh_r)),
                        min(fh_r, roi_y[1] + int(0.08 * fh_r)),
                    )

            last_scene_thumb = small_g
            last_ocr_ts = now_ts
            frame = frame_ref.copy()

            t0 = time.perf_counter()
            ocr_ok = True
            lines = []
            try:
                lines = self.ocr.detect(frame, fast_only=use_fast, roi_y=roi_y)
                clusters = cluster_lines_into_planes(
                    lines, frame.shape[:2], self.config, frame_bgr=frame
                )
            except Exception as exc:
                log.exception("OCR step failed: %s", exc)
                clusters = []
                ocr_ok = False
            ocr_ms = (time.perf_counter() - t0) * 1000.0
            self._stats.ocr_ms = ocr_ms

            if ocr_ok:
                prev_cnt = len(active)
                pending = self.tracker.reconcile_ocr_and_plan(
                    fid, frame, clusters, prune_unmatched=True, roi_y=roi_y
                )
                with self._diag_lock:
                    self._last_ocr_diag = {
                        "timestamp_iso": datetime.now().isoformat(timespec="milliseconds"),
                        "fid": fid,
                        "use_fast": use_fast,
                        "forced": forced,
                        "roi_y": list(roi_y) if roi_y is not None else None,
                        "max_tile_diff": round(float(max_tile_diff), 3),
                        "band_diff": round(float(b_diff), 3),
                        "upper_diff": round(float(u_diff), 3),
                        "band_changed": bool(band_changed),
                        "turbo_hot": bool(turbo_hot),
                        "ocr_ms": round(float(ocr_ms), 2),
                        "ocr_ok": True,
                        "raw_lines_count": len(lines),
                        "raw_lines_sample": [
                            {"text": ln.text, "conf": round(float(ln.confidence), 3)}
                            for ln in lines[:25]
                        ],
                        "clusters_count": len(clusters),
                        "pending_count": len(pending),
                        "vanished_rois": [list(r) for r in vanished_rois],
                    }
                if clusters:
                    self._sub_turbo.observe(
                        now_ts, [c for c, _ in pending] if pending else clusters, frame.shape[0], frame.shape[1]
                    )
                if pending:
                    with self._apply_lock:
                        self._apply_seq += 1
                        seq = self._apply_seq
                        inflight = self._apply_inflight
                        if not inflight:
                            self._apply_inflight = True
                        else:
                            # Do not discard dirty UI/dialogue changes during an inflight HTTP call;
                            # flag a fresh post-apply rescan instead so no screen is ever missed.
                            self._rescan_due = True
                    if not inflight:
                        def _run_apply(
                            my_seq: int = seq,
                            my_fid: int = fid,
                            my_frame: np.ndarray = frame,
                            my_pending: List[Tuple[SignCluster, Optional[int]]] = pending,
                            my_ocr_ms: float = ocr_ms,
                            my_fast: bool = use_fast,
                            my_roi: Optional[Tuple[int, int]] = roi_y,
                        ) -> None:
                            tr_ms_local = 0.0
                            try:
                                if self._stop_event.is_set():
                                    return
                                t_tr0 = time.perf_counter()
                                fh, fw = my_frame.shape[:2]
                                fast_reused: List[Tuple[SignCluster, np.ndarray, Optional[int]]] = []
                                need_work: List[Tuple[SignCluster, Optional[int]]] = []
                                for c, replace_id in my_pending:
                                    bb = _quad_bbox_norm(c.screen_quad, fw, fh)
                                    seg = self.translator.lookup_screen_segment(c.signature, bb)
                                    # Reuse cached bitmap directly when same spatial slot & size (0ms UI menu shortcut!)
                                    if (
                                        seg is not None
                                        and seg.overlay_rgba is not None
                                        and abs(seg.canon_wh[0] - c.canon_w) <= max(6, int(0.08 * max(1, seg.canon_wh[0])))
                                        and abs(seg.canon_wh[1] - c.canon_h) <= max(4, int(0.10 * max(1, seg.canon_wh[1])))
                                    ):
                                        self._record_history([c], [[seg.dst]])
                                        self.translator.record_screen_segment(
                                            orig_src=c.signature,
                                            dst=seg.dst,
                                            bbox_norm=bb,
                                            overlay_rgba=seg.overlay_rgba,
                                            canon_wh=seg.canon_wh,
                                            screen_quad=c.screen_quad,
                                            line_count=len(c.lines),
                                        )
                                        fast_reused.append((c, seg.overlay_rgba, replace_id))
                                    else:
                                        need_work.append((c, replace_id))

                                updates = list(fast_reused)
                                if need_work:
                                    pending_clusters = [c for c, _ in need_work]
                                    tr_per_cluster = translate_clusters_coherent(pending_clusters, self.translator)
                                    ok_clusters: List[SignCluster] = []
                                    ok_tr_lines: List[List[str]] = []
                                    rendered_overlays: List[np.ndarray] = []
                                    had_untranslated = False
                                    for (c, replace_id), tr_lines in zip(need_work, tr_per_cluster):
                                        src_j = " ".join(ln.text.strip() for ln in c.lines if ln.text.strip())
                                        dst_j = " ".join(s.strip() for s in tr_lines if s.strip())
                                        if (
                                            src_j
                                            and src_j.lower() == dst_j.lower()
                                            and is_translatable_text(src_j)
                                            and not is_already_target_language(src_j, self.config.target_lang)
                                        ):
                                            had_untranslated = True
                                            continue
                                        rgba = self.renderer.render_sign_rgba(my_frame, c, tr_lines)
                                        ok_clusters.append(c)
                                        ok_tr_lines.append(tr_lines)
                                        rendered_overlays.append(rgba)
                                        updates.append((c, rgba, replace_id))
                                    if ok_clusters:
                                        self._record_history(ok_clusters, ok_tr_lines)
                                        self._record_segments_from_clusters(
                                            my_frame, ok_clusters, ok_tr_lines, rendered_overlays
                                        )
                                    if had_untranslated:
                                        with self._apply_lock:
                                            self._rescan_due = True
                                if not self._stop_event.is_set() and updates:
                                    self.tracker.apply_ocr_updates(my_fid, my_frame, updates)
                                self._sync_mini_store_visible(self.tracker.get_snapshot(), fw, fh)
                                tr_ms_local = (time.perf_counter() - t_tr0) * 1000.0
                                self._maybe_log_sandbox_telemetry(
                                    my_fid, my_ocr_ms, tr_ms_local, my_fast, my_roi, len(my_pending), self.tracker.get_snapshot()
                                )
                            except Exception as exc:
                                log.debug("Async apply failed: %s", exc)
                            finally:
                                with self._apply_lock:
                                    self._apply_inflight = False
                                    need_wake = self._rescan_due
                                if need_wake:
                                    self._force_ocr_event.set()

                        self._apply_executor.submit(_run_apply)
                else:
                    self._maybe_log_sandbox_telemetry(
                        fid, ocr_ms, 0.0, use_fast, roi_y, 0, self.tracker.get_snapshot()
                    )
                snap_now = self.tracker.get_snapshot()
                self._sync_mini_store_visible(snap_now, frame.shape[1], frame.shape[0])
                new_cnt = len(snap_now)
                had_updates_last_scan = bool(pending) or (new_cnt != prev_cnt)
            else:
                had_updates_last_scan = True

            wait_sec = 0.015 if (had_updates_last_scan or need_full_verify) else 0.03
            self._force_ocr_event.wait(timeout=wait_sec)

    def _maybe_log_sandbox_telemetry(
        self,
        fid: int,
        ocr_ms: float,
        tr_ms: float,
        use_fast: bool,
        roi_y: Optional[Tuple[int, int]],
        pending_cnt: int,
        snap: List[TrackedSign],
    ) -> None:
        sb_dir = self.config.cache_file.parent / "sandbox_logs"
        sb_gt = sb_dir / "latest_telemetry.jsonl"
        try:
            if not sb_gt.exists():
                return
            if (time.time() - sb_gt.stat().st_mtime) > 15.0:
                return
            rec = {
                "epoch_ts": round(time.time(), 3),
                "fid": fid,
                "ocr_ms": round(ocr_ms, 1),
                "tr_ms": round(tr_ms, 1),
                "use_fast": use_fast,
                "roi_y": list(roi_y) if roi_y is not None else None,
                "pending": pending_cnt,
                "active": len(snap),
                "signs": [
                    {
                        "id": s.sign_id,
                        "sig": s.signature[:70],
                        "quad": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in s.screen_quad],
                    }
                    for s in snap
                ],
            }
            out_path = sb_dir / "translator_telemetry.jsonl"
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _copy_stats(self) -> PipelineStats:
        s = self._stats
        return PipelineStats(
            fps=s.fps,
            ocr_ms=s.ocr_ms,
            active_signs=s.active_signs,
            paused=s.paused,
            static_mode=s.static_mode,
            subtitle_turbo=s.subtitle_turbo,
            backend=s.backend,
            screen_label=s.screen_label,
            status_text=s.status_text,
        )
