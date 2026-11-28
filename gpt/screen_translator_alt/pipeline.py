from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime
import json
import logging
import math
import os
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
from .render_audit import RenderAuditLogger
from .renderer import SignRenderer
from .tracker import PerspectiveTracker, TrackedSign, _quad_overlap_ratio, _text_identity, _text_similarity
from .translator import GoogleTranslatorService, is_already_target_language, is_translatable_text

log = logging.getLogger(__name__)


def _is_wrapped_sentence_cluster(cluster: SignCluster) -> bool:
    """Return True if a multi-line cluster is a left-aligned or centered wrapped paragraph/sentence."""
    lines = cluster.lines
    if len(lines) < 2:
        return False
    for ln in lines:
        tx = ln.text.strip()
        if "：" in tx or ":" in tx:
            return False
        if tx.endswith(")") or tx.endswith("）"):
            return False
    row_centers = [float(ln.center @ np.array([-lines[0].u_vec[1], lines[0].u_vec[0]])) for ln in lines]
    median_height = float(np.median([ln.height for ln in lines]))
    if any(second - first < 0.56 * median_height for first, second in zip(row_centers, row_centers[1:])):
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
        if t_cur[-1] not in ".?!:。！？：" and len(t_cur.split()) >= 4:
            return True
        cjk_cur = sum(
            1 for ch in t_cur
            if ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") or ("\uac00" <= ch <= "\ud7af")
        )
        if cjk_cur >= 5 and t_cur[-1] not in ".?!:。！？：":
            return True
    return False


def _to_g320_hp(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """0.25ms 320x180 grayscale + high-pass stroke energy map."""
    g = cv2.cvtColor(
        cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    ).astype(np.float32)
    hp = np.abs(g - cv2.GaussianBlur(g, (5, 5), 1.1))
    return g, hp


def _unmasked_stationary_stroke_bbox(
    prev_g320: np.ndarray,
    curr_g320: np.ndarray,
    curr_hp320: np.ndarray,
    mask_quads: Sequence[np.ndarray],
    fw: int,
    fh: int,
    last_scan_g320: Optional[np.ndarray] = None,
    last_scan_hp320: Optional[np.ndarray] = None,
) -> Tuple[int, Optional[Tuple[int, int, int, int]], float]:
    """Find tight screen bbox of NEW stationary crisp text strokes, ignoring 3D world motion and already-locked HUD."""
    hp = curr_hp320.copy()
    sx, sy = 320.0 / float(max(1, fw)), 180.0 / float(max(1, fh))
    for q in mask_quads:
        pts = np.asarray(q, dtype=np.float32).reshape(4, 2)
        x0 = max(0, int(pts[:, 0].min() * sx) - 3)
        y0 = max(0, int(pts[:, 1].min() * sy) - 3)
        x1 = min(320, int(math.ceil(pts[:, 0].max() * sx)) + 3)
        y1 = min(180, int(math.ceil(pts[:, 1].max() * sy)) + 3)
        hp[y0:y1, x0:x1] = 0.0

    max_hp = float(np.percentile(hp, 99.5)) if hp.size else 0.0
    stat_cond = (hp >= 23.0) & (np.abs(curr_g320 - prev_g320) <= 6.2)
    if last_scan_g320 is not None and last_scan_hp320 is not None:
        changed_since_scan = (np.abs(curr_g320 - last_scan_g320) >= 12.0) | (np.abs(curr_hp320 - last_scan_hp320) >= 9.5)
        stat_cond = stat_cond & changed_since_scan

    stat_u8 = stat_cond.astype(np.uint8)
    dense = cv2.boxFilter(stat_u8, -1, (7, 3), normalize=False) >= 3
    ys, xs = np.where(dense & (stat_u8 > 0))
    cnt = int(xs.size)
    if cnt < 6:
        return 0, None, max_hp
    inv_sx, inv_sy = float(fw) / 320.0, float(fh) / 180.0
    rx0 = max(0, int(xs.min() * inv_sx) - 56)
    ry0 = max(0, int(ys.min() * inv_sy) - 32)
    rx1 = min(fw, int((xs.max() + 1) * inv_sx) + 56)
    ry1 = min(fh, int((ys.max() + 1) * inv_sy) + 32)
    return cnt, (rx0, ry0, rx1, ry1), max_hp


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
    clusters: List[SignCluster], translator: GoogleTranslatorService, *, cached_only: bool = False
) -> List[Optional[List[str]]]:
    """Batch-translate clusters, joining wrapped paragraphs into coherent sentences before splitting."""
    if not clusters:
        return []
    queries: List[str] = []
    plan: List[Tuple[bool, int]] = []
    for c in clusters:
        c.is_paragraph = _is_wrapped_sentence_cluster(c)
        if c.is_paragraph:
            raw_lns = [ln.text.strip() for ln in c.lines if ln.text.strip()]
            has_jp_zh = any(
                any(("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") for ch in s)
                for s in raw_lns
            )
            joined = "".join(raw_lns) if has_jp_zh else " ".join(raw_lns)
            queries.append(joined)
            plan.append((True, 1))
        else:
            for ln in c.lines:
                queries.append(ln.text)
            plan.append((False, len(c.lines)))

    try:
        translated_flat = (
            translator.translate_cached_lines(queries) if cached_only else translator.translate_lines(queries)
        )
    except Exception as exc:
        log.warning("Translation error: %s", exc)
        translated_flat = [None] * len(queries) if cached_only else queries

    out_per_cluster: List[Optional[List[str]]] = []
    cur = 0
    for c, (is_joined, cnt) in zip(clusters, plan):
        if is_joined:
            full_ru = translated_flat[cur] if cur < len(translated_flat) else ""
            cur += 1
            original = queries[cur - 1]
            out_per_cluster.append(
                None if not full_ru or full_ru.strip().casefold() == original.strip().casefold()
                else _split_translation_across_lines(full_ru, [ln.text for ln in c.lines])
            )
        else:
            part = translated_flat[cur : cur + cnt]
            incomplete = None in part or (
                c.is_subtitle and len(c.lines) > 1
                and any(
                    is_translatable_text(line.text)
                    and not is_already_target_language(line.text, getattr(translator, "target_lang", "ru"))
                    and (not value or line.text.strip().casefold() == value.strip().casefold())
                    for line, value in zip(c.lines, part)
                )
            )
            out_per_cluster.append(None if incomplete else part)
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
        self.ui_exit_streak: int = 0

    def exit_turbo(self) -> None:
        if self.mode == "always":
            return
        self.hot_until = -1e9
        self.band_y = None
        self.events.clear()
        self.ui_exit_streak = 0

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
        is_roi_scan: bool = False,
    ) -> None:
        if not self.enabled or not clusters:
            return
        self.frame_h = max(1, frame_h)
        if self.mode == "always":
            return
        self.events = [e for e in self.events if (now_t - e[0]) <= 3.5]

        captions = [c.screen_quad for c in clusters if c.is_subtitle]
        if captions:
            top = min(float(q[:, 1].min()) for q in captions)
            bottom = max(float(q[:, 1].max()) for q in captions)
            self.band_y = (max(round(0.52 * frame_h), round(top - 0.13 * frame_h)),
                           min(frame_h, round(bottom + 0.085 * frame_h)))
            self.hot_until = now_t + 1.35
            self.ui_exit_streak = 0
            return
        if self.is_hot(now_t) and self.hot_until - now_t > 0.65:
            return

        total_signs = len(clusters)
        if not is_roi_scan:
            upper_signs = 0
            has_tilted_ui = False
            for c in clusters:
                q = c.screen_quad
                u_vec = q[1] - q[0]
                ang_deg = abs(math.degrees(math.atan2(float(u_vec[1]), float(u_vec[0]))))
                cy_c = float(q[:, 1].mean())
                if cy_c < 0.54 * frame_h:
                    upper_signs += 1
                if ang_deg > 3.5:
                    has_tilted_ui = True

            # Hysteresis prevents Normal and Turbo from fighting on single-frame HUD flicker
            if has_tilted_ui or total_signs >= 7:
                self.exit_turbo()
                return
            if upper_signs >= 3 or total_signs >= 6:
                self.ui_exit_streak += 1
                if self.ui_exit_streak >= 2:
                    self.exit_turbo()
                return
            self.ui_exit_streak = 0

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
            cjk_cnt = sum(
                1 for ch in txt
                if ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff") or ("\uac00" <= ch <= "\ud7af")
            )
            eff_len = len(txt) + (cjk_cnt * 2)
            if eff_len < 8:
                continue
            # Ignore tiny bottom-edge watermarks/copyright strips below 92% H
            if cy > 0.925 * frame_h and bh < 0.032 * frame_h:
                continue
            # Marker: bottom zone OR wide/medium CJK subtitle/dialog phrase in lower half
            in_bottom = (0.56 * frame_h <= cy <= 0.935 * frame_h) and (
                cw >= (0.06 if cjk_cnt >= 3 else 0.14) * frame_w or eff_len >= 10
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

            # Activate immediately if video-like scene (few blocks + bottom subtitle) or >=2 updates in band
            wide_bottom_sub = (
                total_signs <= 4
                and (cw >= (0.11 if cjk_cnt > 0 else 0.20) * frame_w or (cjk_cnt >= 3 and cw >= 0.06 * frame_w))
                and (0.62 * frame_h <= cy <= 0.93 * frame_h)
            )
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
                    self.hot_until = now_t + 4.0

    def band_diff(
        self, small_g: np.ndarray, last_scene_thumb: Optional[np.ndarray], frame_h: int
    ) -> float:
        if last_scene_thumb is None or self.band_y is None or frame_h <= 0:
            return 99.0
        sh = small_g.shape[0]
        r0 = max(0, min(sh - 1, int(self.band_y[0] * sh / float(frame_h))))
        r1 = max(r0 + 1, min(sh, int(math.ceil(self.band_y[1] * sh / float(frame_h)))))
        diff = np.abs(small_g[r0:r1, :] - last_scene_thumb[r0:r1, :])
        if not diff.size:
            return 0.0
        # High-percentile + horizontal tile-p90 catch even brief 2-4 char Japanese subtitle flashes (<5% band area)
        p_hi = float(np.percentile(diff, 98.5))
        cols = diff.shape[1]
        step = max(8, cols // 10)
        tile_max = max(
            float(np.percentile(diff[:, cx : cx + step], 90))
            for cx in range(0, cols, step)
        )
        return max(p_hi, tile_max)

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
        # Fast exit back to Normal Precision Mode ONLY if upper/mid UI actually changed (never fight cutscene background motion!)
        if upper_diff_val >= 11.5 and not band_changed:
            self.exit_turbo()
            self.last_full_scene_t = now_t
            return True, None
        if upper_diff_val >= 7.5 and (now_t - self.last_sub_change_t) >= 1.50 and not band_changed:
            self.exit_turbo()
            self.last_full_scene_t = now_t
            return True, None
        # Lock strictly onto band_y while Turbo is hot so full-screen Normal scans never overwrite active Turbo subtitles!
        self.last_full_scene_t = self.last_full_scene_t if self.last_full_scene_t > 0 else now_t
        return False, self.band_y


class HotkeyPoller:
    """Windows hotkey listener combining RegisterHotKey message loop + GetAsyncKeyState."""

    VK_F6 = 0x75
    VK_F7 = 0x76
    VK_F8 = 0x77
    VK_F9 = 0x78
    VK_F10 = 0x79
    VK_F11 = 0x7A

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32
        self._prev: dict[int, bool] = {}
        self._last_fire: dict[int, float] = {}
        self._pending_lock = threading.Lock()
        self._pending_vks: set[int] = set()
        self._stop = False
        self._tid: Optional[int] = None
        self.elevation_blocked = False
        self._last_elev_check = 0.0
        self._is_admin = False
        try:
            self._is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            pass
        self._hk_thread = threading.Thread(target=self._hotkey_msg_loop, name="HotkeyMsg", daemon=True)
        self._hk_thread.start()

    def _hotkey_msg_loop(self) -> None:
        from ctypes import wintypes
        self._tid = int(self._kernel32.GetCurrentThreadId())
        vks = (self.VK_F6, self.VK_F7, self.VK_F8, self.VK_F9, self.VK_F10, self.VK_F11)
        for idx, vk in enumerate(vks, start=1):
            try:
                self._user32.RegisterHotKey(None, idx, 0x4000, vk)  # MOD_NOREPEAT
            except Exception:
                pass
        msg = wintypes.MSG()
        while not self._stop:
            ret = int(self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
            if ret <= 0:
                break
            if msg.message == 0x0312:  # WM_HOTKEY
                vk = int((int(msg.lParam) >> 16) & 0xFFFF)
                with self._pending_lock:
                    self._pending_vks.add(vk)
        for idx in range(1, len(vks) + 1):
            try:
                self._user32.UnregisterHotKey(None, idx)
            except Exception:
                pass

    def stop(self) -> None:
        self._stop = True
        if self._tid:
            try:
                self._user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass

    def check_foreground_elevation(self) -> bool:
        if self._is_admin:
            self.elevation_blocked = False
            return False
        now = time.perf_counter()
        if (now - self._last_elev_check) < 1.5:
            return self.elevation_blocked
        self._last_elev_check = now
        try:
            from ctypes import wintypes
            hwnd = self._user32.GetForegroundWindow()
            if not hwnd:
                self.elevation_blocked = False
                return False
            pid = wintypes.DWORD(0)
            self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value:
                hproc = self._kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
                if not hproc:
                    err = int(self._kernel32.GetLastError())
                    if err == 5:  # ERROR_ACCESS_DENIED -> foreground window is Elevated (Admin)
                        self.elevation_blocked = True
                        return True
                else:
                    self._kernel32.CloseHandle(hproc)
        except Exception:
            pass
        self.elevation_blocked = False
        return False

    def pressed(self, vk: int) -> bool:
        fired_msg = False
        with self._pending_lock:
            if vk in self._pending_vks:
                self._pending_vks.discard(vk)
                fired_msg = True
        state = int(self._user32.GetAsyncKeyState(vk))
        down = bool(state & 0x8000)
        tapped = bool(state & 0x0001)
        was_down = self._prev.get(vk, False)
        self._prev[vk] = down
        if fired_msg or (down and not was_down) or tapped:
            now = time.perf_counter()
            if (now - self._last_fire.get(vk, 0.0)) >= 0.32:
                self._last_fire[vk] = now
                return True
        return False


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


def _ordered_cached_translations(
    pending: Sequence[Tuple[SignCluster, Optional[int]]], variants: List[Optional[List[str]]],
) -> List[Optional[List[str]]]:
    """Publish a ready prefix of each column of options while other columns proceed independently."""
    blocked: List[Tuple[float, float, float, float]] = []
    ready: List[Optional[List[str]]] = []
    for (cluster, _), translation in zip(pending, variants):
        if cluster.is_subtitle or len(cluster.lines) != 1 or abs(cluster.lines[0].angle_rad) > 0.075:
            ready.append(translation)
            continue
        x0, y0 = cluster.screen_quad.min(axis=0)
        x1, y1 = cluster.screen_quad.max(axis=0)
        height, center_y = float(y1 - y0), float((y0 + y1) * 0.5)
        for left, right, center, other_height in reversed(blocked):
            min_height = min(height, other_height)
            gap = center_y - center
            overlap = min(x1, right) - max(x0, left)
            if (
                max(height, other_height) <= 1.65 * min_height
                and 0.70 * min_height <= gap <= 3.0 * min_height
                and (overlap >= 0.62 * min(x1 - x0, right - left) or abs(x0 - left) <= 0.6 * min_height)
            ):
                translation = None
                break
        if translation is None:
            blocked.append((float(x0), float(x1), center_y, height))
        ready.append(translation)
    return ready


@dataclass
class TranslationBatch:
    generation: int
    fid: int
    frame: np.ndarray
    pending: List[Tuple[SignCluster, Optional[int]]]
    ocr_owner: str = "normal"


@dataclass
class SubtitleDraft:
    cluster: SignCluster
    text: str
    fid: int
    changed_at: float
    seen_at: float
    check_at: float
    ready_at: float
    owner: str
    batch: Optional[TranslationBatch]
    growth_interval: float = 0.0


def _same_subtitle_row(first: SignCluster, second: SignCluster, width: int) -> bool:
    a, b = first.lines[0], second.lines[0]
    ax, ay = a.center
    bx, by = b.center
    return (
        abs(ay - by) <= max(10.0, 0.66 * min(a.height, b.height))
        and (abs(ax - bx) <= 0.060 * width or _quad_overlap_ratio(a.quad, b.quad) >= 0.23)
    )


def _subtitle_settle_time(cluster: SignCluster, growth_interval: float) -> float:
    ending = cluster.lines[-1].text.strip()
    if growth_interval:
        return min(0.48, max(0.165, 1.48 * growth_interval))
    if ending.endswith(("…", "...", "、", ",", "，")):
        return 0.19
    if ending.endswith(("。", "！", "？", ".", "!", "?", "」", "』")):
        return 0.026
    # A few kana centered in the dialogue zone are often the start of typing.
    if len(ending) < 7 and any("\u3040" <= char <= "\u9fff" for char in ending):
        return 0.26 if len(ending) < 5 else 0.225
    return 0.036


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
        self._raw_on_update = on_update
        self._render_audit = RenderAuditLogger() if os.environ.get("SCREEN_TRANSLATOR_AUDIT") == "1" else None
        self._on_update = self._emit_update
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
        if config.subtitle_turbo and config.source_lang.lower() in ("ja", "zh-cn", "zh-tw", "ko"):
            try:
                self.ocr._ensure_turbo_ocr()
            except Exception:
                log.debug("Subtitle OCR warmup failed", exc_info=True)
        self.translator = GoogleTranslatorService(
            source_lang=config.source_lang,
            target_lang=config.target_lang,
            cache_path=config.cache_file,
            pinned_path=config.pinned_file,
        )
        self.renderer = SignRenderer(config)
        self._worker_renderers = threading.local()

        self._stop_event = threading.Event()
        self._force_ocr_event = threading.Event()
        self._paused = False
        self._static_mode = bool(config.static_mode)
        self._latest_lock = threading.Lock()
        self._latest_frame: Optional[Tuple[int, np.ndarray]] = None
        self._new_normal_frame = threading.Event()
        self._new_turbo_frame = threading.Event()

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
        self._translation_workers = {"normal": 1, "turbo": 1, "subtitle": 2}
        self._apply_executors = {
            lane: ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"Translate-{lane}")
            for lane, workers in self._translation_workers.items()
        }
        self._apply_lock = threading.Lock()
        self._generation = 0
        self._working_batches: Dict[str, List[TranslationBatch]] = {
            lane: [] for lane in self._translation_workers
        }
        self._queued_batches: Dict[str, List[TranslationBatch]] = {
            lane: [] for lane in self._translation_workers
        }
        self._retry_after: Dict[Tuple[str, str], float] = {}
        self._subtitle_drafts: List[SubtitleDraft] = []
        self._last_mon_check_ts = 0.0
        self._history_lock = threading.Lock()
        self._recent_history: List[Tuple[str, str]] = []
        self._sig_to_pairs: dict[str, List[Tuple[str, str]]] = {}
        self._sig_to_tr: Dict[str, str] = {}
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
        self._invalidate_translation(reset_history=True)
        self._sub_turbo.frame_h = max(1, int(mon.height))
        if self._sub_turbo.mode == "always":
            self._sub_turbo.band_y = (int(0.56 * self._sub_turbo.frame_h), self._sub_turbo.frame_h)
        self._stats.backend = self.capture.backend_name
        self._stats.screen_label = self._format_screen_label()
        if self._on_monitor_change is not None:
            self._on_monitor_change(mon.index, mon)
        self.request_full_scan()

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
        tr_map: Dict[str, str] = {}
        for c, tl in zip(clusters, tr_per_cluster):
            src = " ".join(ln.text.strip() for ln in c.lines if ln.text.strip())
            dst = " ".join(s.strip() for s in tl if s.strip())
            if src and dst and src.lower() != dst.lower():
                items.append((src, dst))
            sig = " | ".join(ln.text.strip().lower() for ln in c.lines if ln.text.strip())
            if dst:
                if sig:
                    tr_map[sig] = dst
                if getattr(c, "signature", ""):
                    tr_map[c.signature] = dst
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
            self._sig_to_tr.update(tr_map)
            if len(self._sig_to_tr) > 300:
                for kd in list(self._sig_to_tr.keys())[:-200]:
                    self._sig_to_tr.pop(kd, None)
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
        tk_g = None
        for c, tl, rgba in zip(clusters, tr_per_cluster, overlays):
            # Dialogue changes at the same coordinates. Cache the translation
            # text, but let current OCR verify the picture before displaying it.
            if c.is_subtitle or c.is_speaker:
                continue
            dst = " ".join(s.strip() for s in tl if s.strip())
            if not dst or not c.signature:
                continue
            bb = _quad_bbox_norm(c.screen_quad, fw, fh)
            if tk_g is None:
                tk_g = self.tracker.to_tracking_gray(frame_bgr)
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
        self._invalidate_translation()
        self.request_full_scan()

    def set_mode(self, static_mode: bool) -> None:
        self._static_mode = bool(static_mode)
        self.config.static_mode = self._static_mode
        self._stats.static_mode = self._static_mode
        self._paused = False
        self._stats.paused = False
        self._invalidate_translation()
        self.request_full_scan()

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self._stats.paused = self._paused
        if self._paused:
            self._invalidate_translation(clear=not self._static_mode)
            if not self._static_mode:
                with self._latest_lock:
                    self._latest_frame = None
            self._stats.status_text = "Hidden" if self._static_mode else "Paused"
        else:
            self._stats.status_text = "STATIC (F9)" if self._static_mode else "Scanning..."
            if not self._static_mode:
                self.request_full_scan()

    def trigger_scan(self) -> None:
        self._paused = False
        self._stats.paused = False
        self._invalidate_translation(clear=not self._static_mode)
        self.request_full_scan()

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

    def get_latest_frame_and_signs(self) -> Tuple[Optional[np.ndarray], List[TrackedSign]]:
        """Return latest raw game frame and active tracked signs for Discord/OBS StreamMirrorWindow."""
        with self._latest_lock:
            frm = None if self._latest_frame is None else self._latest_frame[1]
        return frm, [] if self._paused else self.tracker.get_snapshot()

    def apply_visual_settings(
        self,
        blend_mode: Optional[str] = None,
        patch_alpha: Optional[int] = None,
        font_scale: Optional[float] = None,
        font_offset_px: Optional[int] = None,
        scan_region_norm: Optional[Tuple[float, float, float, float]] = None,
        scan_regions_norm: Optional[List[Tuple[float, float, float, float]]] = None,
        exclude_regions_norm: Optional[List[Tuple[float, float, float, float]]] = None,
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
        if font_scale is not None and abs(float(font_scale) - float(getattr(self.config, "font_scale", 1.18))) > 1e-3:
            self.config.font_scale = float(font_scale)
            need_rescan = True
        if font_offset_px is not None and int(font_offset_px) != self.config.font_offset_px:
            self.config.font_offset_px = int(font_offset_px)
            need_rescan = True
        if clear_region:
            self.config.scan_region_norm = None
            self.config.scan_regions_norm = []
            self.config.exclude_regions_norm = []
            need_rescan = True
        else:
            if scan_regions_norm is not None:
                self.config.scan_regions_norm = list(scan_regions_norm)
                self.config.scan_region_norm = scan_regions_norm[0] if len(scan_regions_norm) == 1 else None
                need_rescan = True
            elif scan_region_norm is not None:
                self.config.scan_region_norm = scan_region_norm
                self.config.scan_regions_norm = [scan_region_norm]
                need_rescan = True
            if exclude_regions_norm is not None:
                self.config.exclude_regions_norm = list(exclude_regions_norm)
                need_rescan = True
        if need_rescan:
            self._invalidate_translation()
            self.request_full_scan()

    def _lookup_audit_tr(self, sig: str) -> str:
        with self._history_lock:
            return self._sig_to_tr.get(sig, "") or self._sig_to_tr.get(sig.lower(), "")

    def request_full_scan(self) -> None:
        self._force_ocr_event.set()
        self._new_normal_frame.set()
        self._new_turbo_frame.set()

    def _invalidate_translation(self, reset_history: bool = False, clear: bool = True) -> None:
        with self._apply_lock:
            self._generation += 1
            for batches in self._queued_batches.values():
                batches.clear()
            self._retry_after.clear()
            self._subtitle_drafts.clear()
            if clear:
                self.tracker.clear(reset_history=reset_history)

    def _valid_batch(self, generation: int) -> bool:
        return (
            generation == self._generation and not self._stop_event.is_set()
            and not self._static_mode and not self._paused
        )

    def _publish_translation(
        self, batch: TranslationBatch, lane: str, translations: List[Optional[List[str]]],
        *, remote: bool = False,
    ) -> None:
        if not self._valid_batch(batch.generation):
            return
        renderer = getattr(self._worker_renderers, "renderer", None)
        if renderer is None:
            renderer = self._worker_renderers.renderer = SignRenderer(self.config)
        updates = []
        rendered_clusters = []
        rendered_translations = []
        rendered_images = []
        for (cluster, replace_id), tr_lines in zip(batch.pending, translations):
            if tr_lines is None and not remote:
                continue
            src = " ".join(ln.text.strip() for ln in cluster.lines if ln.text.strip())
            dst = " ".join(text.strip() for text in (tr_lines or []) if text.strip())
            if not dst or src.casefold() == dst.casefold():
                if remote:
                    with self._apply_lock:
                        if self._valid_batch(batch.generation):
                            if len(self._retry_after) >= 256:
                                self._retry_after.clear()
                            self._retry_after[lane, cluster.signature] = time.perf_counter() + 0.38
                continue
            rgba = renderer.render_sign_rgba(batch.frame, cluster, tr_lines)
            updates.append((cluster, rgba, replace_id))
            rendered_clusters.append(cluster)
            rendered_translations.append(tr_lines)
            rendered_images.append(rgba)

        if not updates:
            return
        with self._apply_lock:
            if not self._valid_batch(batch.generation):
                return
            if lane == "subtitle":
                updates = [update for update in updates if not self._subtitle_superseded(batch, update[0])]
            if not updates:
                return
            self.tracker.apply_ocr_updates(batch.fid, batch.frame, updates, owner=batch.ocr_owner)
        # Persistence work is independent of showing a still-current translation.
        self._record_history(rendered_clusters, rendered_translations)
        if self._valid_batch(batch.generation):
            self._record_segments_from_clusters(
                batch.frame, rendered_clusters, rendered_translations, rendered_images
            )

    def _subtitle_superseded(self, batch: TranslationBatch, cluster: SignCluster) -> bool:
        return any(
            draft.fid >= batch.fid and draft.text != _text_identity(cluster.signature)
            and _same_subtitle_row(draft.cluster, cluster, batch.frame.shape[1])
            for draft in self._subtitle_drafts
        )

    def _stage_subtitle(
        self, batch: TranslationBatch, owner: str, item: Tuple[SignCluster, Optional[int]],
    ) -> Optional[TranslationBatch]:
        cluster, _ = item
        text = _text_identity(cluster.signature)
        now = time.perf_counter()
        job = TranslationBatch(batch.generation, batch.fid, batch.frame, [item], owner)
        with self._apply_lock:
            if not self._valid_batch(batch.generation):
                return None
            drafts = self._subtitle_drafts
            drafts[:] = [draft for draft in drafts if now - draft.seen_at < 1.6]
            draft = next((
                d for d in drafts if _same_subtitle_row(d.cluster, cluster, batch.frame.shape[1])
            ), None)
            if draft is None:
                ready_at = now + _subtitle_settle_time(cluster, 0.0)
                drafts.append(SubtitleDraft(cluster, text, batch.fid, now, now, ready_at, ready_at, owner, job))
                del drafts[:-8]
                return None
            if batch.fid < draft.fid:
                return None
            if text == draft.text and draft.batch is None:
                draft.cluster, draft.fid, draft.seen_at = cluster, batch.fid, now
                return job
            if text != draft.text:
                elapsed = now - draft.changed_at
                old_prefix = draft.text.rstrip(".…、,，")
                grows = len(text) > len(draft.text) and (
                    text.startswith(draft.text)
                    or (len(old_prefix) >= 3 and text.startswith(old_prefix) and len(old_prefix) < len(draft.text))
                )
                # A brief OCR dropout at the end is common while the line grows.
                # A genuinely shorter line can take over after the bounded retry.
                if draft.text.startswith(text) and elapsed < max(0.25, draft.growth_interval * 1.5):
                    return None
                same_reading = (
                    draft.batch is not None and not grows
                    and len(text) >= 9 and abs(len(text) - len(draft.text)) <= 1
                    and len(cluster.lines) == len(draft.cluster.lines)
                    and _text_similarity(draft.text, text) >= 0.92
                    and tuple(c for c in draft.text if c.isdecimal()) == tuple(c for c in text if c.isdecimal())
                )
                if not same_reading:
                    if grows and elapsed < 1.0:
                        interval = draft.growth_interval or elapsed
                        draft.growth_interval = max(0.10, 0.65 * interval + 0.35 * elapsed)
                    else:
                        draft.growth_interval = 0.0
                    draft.changed_at = now
                    draft.ready_at = draft.check_at = now + _subtitle_settle_time(cluster, draft.growth_interval)
                draft.text = text
            draft.cluster, draft.fid, draft.seen_at = cluster, batch.fid, now
            draft.owner = owner
            if now >= draft.ready_at:
                draft.batch = None
                return job
            draft.batch = job
            return None

    def _check_subtitle_drafts(
        self, generation: int, fid: int, frame: np.ndarray, owner: str, now: float,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Release an unchanged capture or request a fresh OCR reading after the quiet period."""
        ready = []
        areas = []
        h, w = frame.shape[:2]
        with self._apply_lock:
            if not self._valid_batch(generation):
                return None
            drafts = self._subtitle_drafts
            drafts[:] = [draft for draft in drafts if now - draft.seen_at < 1.6]
            for draft in drafts:
                if draft.batch is None or draft.owner != owner or now < draft.check_at:
                    continue
                if draft.fid == fid and draft.batch.frame is frame:
                    ready.append(draft.batch)
                    draft.batch = None
                    continue
                draft.check_at = now + 0.16
                _, y0 = draft.cluster.screen_quad.min(axis=0)
                _, y1 = draft.cluster.screen_quad.max(axis=0)
                areas.append((float(y0), float(y1)))
        for batch in ready:
            self._submit_translation_lane(batch, "subtitle")
        if not areas:
            return None
        return (round(0.12*w), max(0, round(min(a for a, _ in areas) - 0.045*h)),
                round(0.88*w), min(h, round(max(b for _, b in areas) + 0.082*h)))

    def _submit_translation(self, batch: TranslationBatch, owner: str) -> None:
        if not self._valid_batch(batch.generation):
            return
        pending_ui = []
        for item in batch.pending:
            if item[0].is_subtitle:
                ready = self._stage_subtitle(batch, owner, item)
                if ready is not None:
                    self._submit_translation_lane(ready, "subtitle")
            else:
                pending_ui.append(item)
        if pending_ui:
            self._submit_translation_lane(
                TranslationBatch(batch.generation, batch.fid, batch.frame, pending_ui, owner), owner
            )

    def _submit_translation_lane(self, batch: TranslationBatch, lane: str) -> None:
        variants = translate_clusters_coherent(
            [cluster for cluster, _ in batch.pending], self.translator, cached_only=True
        )
        ready = _ordered_cached_translations(batch.pending, variants)
        self._publish_translation(batch, lane, ready)
        deferred = [item for item, value in zip(batch.pending, ready) if value is None]
        if not deferred:
            return

        with self._apply_lock:
            if not self._valid_batch(batch.generation):
                return
            now = time.perf_counter()
            active = self._working_batches[lane]
            inflight = [
                old for job in active if job.generation == batch.generation for old, _ in job.pending
            ]
            if not any(
                value is None and self._retry_after.get((lane, cluster.signature), 0.0) <= now
                and not any(
                    old.signature == cluster.signature
                    and _quad_overlap_ratio(old.screen_quad, cluster.screen_quad) >= 0.40
                    for old in inflight
                )
                for (cluster, _), value in zip(batch.pending, variants)
            ):
                return

            job = TranslationBatch(batch.generation, batch.fid, batch.frame, deferred, batch.ocr_owner)
            queued = self._queued_batches[lane]
            # Supersede queued work at the same location without discarding independent regions.
            for old_batch in queued:
                old_batch.pending = [
                    (old, old_id) for old, old_id in old_batch.pending
                    if not any(_quad_overlap_ratio(old.screen_quad, new.screen_quad) >= 0.28 for new, _ in deferred)
                ]
            queued[:] = [old for old in queued if old.pending]
            if len(active) < self._translation_workers[lane]:
                active.append(job)
                self._apply_executors[lane].submit(self._translate_pending_batches, lane, job)
            else:
                queued.append(job)
                limit = 2 if lane == "subtitle" else 6
                del queued[:-limit]

    def _translate_pending_batches(self, lane: str, batch: TranslationBatch) -> None:
        while True:
            try:
                if self._valid_batch(batch.generation):
                    translations = translate_clusters_coherent(
                        [cluster for cluster, _ in batch.pending], self.translator
                    )
                    self._publish_translation(batch, lane, translations, remote=True)
            except Exception:
                log.exception("Translation apply failed (%s)", lane)
            with self._apply_lock:
                active, queued = self._working_batches[lane], self._queued_batches[lane]
                active[:] = [job for job in active if job is not batch]
                if not queued or self._stop_event.is_set():
                    return
                batch = queued.pop()
                active.append(batch)

    def _emit_update(self, signs: List[TrackedSign], stats: PipelineStats) -> None:
        if self._render_audit is not None:
            self._render_audit.record(signs, stats.status_text, tr_lookup=self._lookup_audit_tr)
        self._raw_on_update(signs, stats)

    def start(self) -> None:
        t_track = threading.Thread(target=self._tracking_loop, name="TrackLoop", daemon=True)
        t_ocr = threading.Thread(target=self._ocr_loop, name="OcrLoop", daemon=True)
        t_turbo = threading.Thread(target=self._turbo_ocr_loop, name="TurboOcrLoop", daemon=True)
        self._threads = [t_track, t_ocr, t_turbo]
        self.request_full_scan()
        t_track.start()
        t_ocr.start()
        t_turbo.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.request_full_scan()
        self._hotkeys.stop()
        for t in self._threads:
            t.join(timeout=1.5)
        with self._apply_lock:
            for executor in self._apply_executors.values():
                executor.shutdown(wait=False, cancel_futures=True)
        self.capture.close()
        self.translator.save_cache()
        if self._render_audit is not None:
            self._render_audit.close()

    def _is_foreground_fullscreen(self) -> bool:
        try:
            u32 = ctypes.windll.user32
            hwnd = u32.GetForegroundWindow()
            if not hwnd or (self._ignore_hwnd and int(hwnd) == int(self._ignore_hwnd)):
                return False
            class _RECT(ctypes.Structure):
                _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
            rc = _RECT()
            if not u32.GetWindowRect(hwnd, ctypes.byref(rc)):
                return False
            mw, mh = self.capture.size
            return (rc.right - rc.left) >= (mw - 4) and (rc.bottom - rc.top) >= (mh - 4)
        except Exception:
            return False

    def _handle_f9(self) -> None:
        if self._on_bug_report is not None and not self._static_mode:
            report_path = self._save_f9_bug_report()
            if report_path is not None:
                self._toast_text = f"F9: Debug saved ({report_path.name})"
                try:
                    self._on_bug_report(report_path)
                except Exception as exc:
                    log.debug("on_bug_report callback failed: %s", exc)
            else:
                self._toast_text = "F9: Rescanning..."
            self._toast_until = time.perf_counter() + 3.5
            self._stats.status_text = self._toast_text
        elif self._static_mode:
            self._stats.status_text = "Translating static screen..."
        self.trigger_scan()

    def _handle_hotkeys(self) -> None:
        self._hotkeys.check_foreground_elevation()
        if self._hotkeys.pressed(HotkeyPoller.VK_F6):
            self.set_mode(not self._static_mode)
            self._toast_text = "F6: STATIC Mode" if self._static_mode else "F6: 3D-AR Dynamic Mode"
            self._toast_until = time.perf_counter() + 2.5
        if self._hotkeys.pressed(HotkeyPoller.VK_F7):
            self._take_screenshot()
        if self._hotkeys.pressed(HotkeyPoller.VK_F8):
            self.set_paused(not self._paused)
        if self._hotkeys.pressed(HotkeyPoller.VK_F9):
            self._handle_f9()
        if self._hotkeys.pressed(HotkeyPoller.VK_F10):
            self._on_quit()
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
                    "owners_translating": [lane for lane, jobs in self._working_batches.items() if jobs],
                    "generation": self._generation,
                    "queued_batches": {owner: len(batches) for owner, batches in self._queued_batches.items()},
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
        last_visible_sync = 0.0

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
                    self._new_normal_frame.set()
                    if self._sub_turbo.enabled:
                        self._new_turbo_frame.set()
                else:
                    snapshot = self.tracker.snapshot_for_unchanged_frame()

                now = time.perf_counter()
                if is_new:
                    dt = max(1e-4, now - last_ts)
                    last_ts = now
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)

                if now - last_visible_sync >= 0.30:
                    last_visible_sync = now
                    self._sync_mini_store_visible(snapshot, frame.shape[1], frame.shape[0])
                self._stats.fps = fps_ema
                self._stats.active_signs = len(snapshot)
                turbo_hot = self._sub_turbo.is_hot(now)
                self._stats.subtitle_turbo = turbo_hot
                if time.perf_counter() < self._toast_until:
                    self._stats.status_text = self._toast_text
                elif self._hotkeys.elevation_blocked:
                    self._stats.status_text = "Игра от Админа — для F6-F11 запустите переводчик от Админа"
                elif snapshot:
                    tag = " [SUB-TURBO]" if turbo_hot else ""
                    self._stats.status_text = f"Tracking {len(snapshot)} sign(s){tag}"
                else:
                    self._stats.status_text = "Scanning (SUB-TURBO)..." if turbo_hot else "Scanning..."
                cur_push_state = (
                    turbo_hot,
                    self._stats.status_text,
                    tuple(
                        (
                            s.sign_id,
                            id(s.overlay_rgba),
                            s.screen_quad.tobytes(),
                            s.lost_frames,
                        )
                        for s in snapshot
                    ),
                )
                # Skip redundant 60 Hz Qt GUI repaints when signs are motionless (saves CPU/GPU under heavy game load)
                if (
                    cur_push_state != last_push_state
                    or (now - last_push_ts) >= 0.25
                ):
                    last_push_state = cur_push_state
                    last_push_ts = now
                    self._on_update(snapshot, self._copy_stats())

            elapsed = time.perf_counter() - loop_start
            self._stop_event.wait(max(0.0, frame_dt - elapsed))

    def _ocr_loop(self) -> None:
        generation = -1
        last_fid = -1
        previous_gray = None
        scanned_gray = None
        scanned_hp = None
        last_scan = float("-inf")
        last_full = float("-inf")
        last_hud_scan = float("-inf")

        while not self._stop_event.is_set():
            if self._paused:
                self._new_normal_frame.wait(0.06)
                self._new_normal_frame.clear()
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

                frame = fresh
                scan_generation = self._generation
                with self._latest_lock:
                    prev_id = 0 if self._latest_frame is None else self._latest_frame[0]
                    self._latest_frame = (prev_id + 1, frame)

                t0 = time.perf_counter()
                try:
                    lines = self.ocr.detect(frame, recover_small_text=True)
                    clusters = cluster_lines_into_planes(
                        lines, frame.shape[:2], self.config, frame_bgr=frame
                    )
                    if clusters:
                        tr_per_cluster = [
                            value or [] for value in translate_clusters_coherent(clusters, self.translator)
                        ]
                        overlays = [
                            self.renderer.render_sign_rgba(frame, cluster, tr_lines or [])
                            for cluster, tr_lines in zip(clusters, tr_per_cluster)
                        ]
                    with self._apply_lock:
                        if self._static_mode and scan_generation == self._generation and not self._stop_event.is_set():
                            if clusters:
                                self.tracker.set_static_signs(clusters, overlays)
                            else:
                                self.tracker.clear()
                    if self._static_mode and scan_generation == self._generation and clusters:
                        self._record_history(clusters, tr_per_cluster)
                        self._record_segments_from_clusters(frame, clusters, tr_per_cluster, overlays)
                        self._sync_mini_store_visible(self.tracker.get_snapshot(), frame.shape[1], frame.shape[0])
                except Exception as exc:
                    log.exception("Static OCR step failed: %s", exc)
                self._stats.ocr_ms = (time.perf_counter() - t0) * 1000.0
                continue

            self._new_normal_frame.wait(0.065)
            self._new_normal_frame.clear()
            if self._stop_event.is_set() or self._static_mode or self._paused:
                continue
            with self._latest_lock:
                item = self._latest_frame
            if item is None:
                continue
            fid, frame = item
            current_generation = self._generation
            forced = self._force_ocr_event.is_set() or generation != current_generation
            if forced:
                self._force_ocr_event.clear()
                generation = current_generation
                previous_gray = scanned_gray = scanned_hp = None
                last_full = float("-inf")

            now = time.perf_counter()
            if not forced and now - last_scan < min(0.08, max(0.024, self.config.ocr_interval_sec)):
                continue
            with self._apply_lock:
                retry_lanes = {"normal"} if self._sub_turbo.enabled else {"normal", "subtitle"}
                retries = [
                    key for key, retry in self._retry_after.items() if key[0] in retry_lanes and retry <= now
                ]
                for key in retries:
                    del self._retry_after[key]
            retry_due = bool(retries)
            caption_roi = self._check_subtitle_drafts(generation, fid, frame, "normal", now)
            if not (forced or retry_due or caption_roi) and fid == last_fid:
                continue

            gray, hp = _to_g320_hp(frame)
            active = self.tracker.get_snapshot()
            h, w = frame.shape[:2]
            vanished = self.tracker.pop_vanished_rois()
            locked = [
                sign.screen_quad for sign in active
                if sign.lost_frames == 0 and sign.vanish_streak == 0
            ]
            band = self._sub_turbo.band_y if not forced and self._sub_turbo.is_hot(now) else None
            if band is not None:
                y0, y1 = band
            if scanned_gray is None:
                scene_changed = True
            else:
                delta = cv2.absdiff(gray, scanned_gray)
                if band is not None:
                    delta[round(y0 * 180 / h):round(y1 * 180 / h), 86:234] = 0
                scene_changed = float(delta.reshape(12, 15, 20, 16).mean(axis=(1, 3)).max()) >= 3.0
            if not forced and (scene_changed or vanished):
                stable = self.translator.get_stable_resurrection_candidates()
                if stable and self.tracker.try_resurrect_stable_slots(stable):
                    active = self.tracker.get_snapshot()

            _, roi_rect, _ = _unmasked_stationary_stroke_bbox(
                gray if previous_gray is None else previous_gray, gray, hp, locked,
                w, h, last_scan_g320=scanned_gray, last_scan_hp320=scanned_hp,
            )
            previous_gray = gray
            roi_y = None
            if not forced and roi_rect is None:
                roi_y = (
                    self.tracker.detect_x_growth_rois(active)
                    or self.tracker.detect_digit_change_rois(active)
                    or (vanished[-1] if vanished else None)
                )
            full_interval = 1.05 if roi_rect is not None or roi_y is not None else 0.42
            full = forced or retry_due or (scene_changed and now - last_full >= full_interval)
            if not forced and not retry_due and scene_changed and scanned_gray is not None and roi_rect is None and roi_y is None:
                rect = cv2.boundingRect(cv2.inRange(delta, 15, 255))
                dx, dy, dw, dh = rect
                if dw > 2 and dh > 2 and dw * dh < 0.28 * gray.size:
                    roi_rect = (
                        max(0, int(dx * w / 320) - 48), max(0, int(dy * h / 180) - 26),
                        min(w, math.ceil((dx + dw) * w / 320) + 48),
                        min(h, math.ceil((dy + dh) * h / 180) + 26),
                    )
                    full = now - last_full >= 1.05
            if caption_roi is None and not self._sub_turbo.enabled and not full and now - last_scan >= 0.22:
                subtitles = [sign.screen_quad for sign in active if sign.is_subtitle]
                if subtitles:
                    top = min(float(quad[:, 1].min()) for quad in subtitles)
                    bottom = max(float(quad[:, 1].max()) for quad in subtitles)
                    caption_roi = (round(0.12*w), max(0, round(top - 0.045*h)),
                                   round(0.88*w), min(h, round(bottom + 0.082*h)))
            if caption_roi is not None and not full:
                roi_rect, roi_y = caption_roi, None
            if not full and roi_rect is None and roi_y is None:
                if self._sub_turbo.enabled or not any(sign.is_subtitle for sign in active):
                    last_fid = fid
                continue
            last_fid = fid
            if full or (roi_rect is not None and (roi_rect[2] - roi_rect[0]) * (roi_rect[3] - roi_rect[1]) > 0.54 * w * h):
                roi_rect, roi_y = None, None
                full = True
                last_full = now

            source = self.config.source_lang.lower()
            use_fast = not full or (
                source not in ("auto", "ja", "ko", "zh-cn", "zh-tw") and self.ocr._resolve_winocr_lang() is not None
            )
            try:
                t0 = time.perf_counter()
                recover_small = full and (forced or now - last_hud_scan >= 1.25)
                if recover_small:
                    last_hud_scan = now
                lines = self.ocr.detect(
                    frame, fast_only=use_fast, roi_y=roi_y, roi_rect=roi_rect,
                    skip_quads=locked if use_fast and not vanished and not roi_y and caption_roi is None else None,
                    recover_small_text=recover_small,
                )
                clusters = cluster_lines_into_planes(lines, frame.shape[:2], self.config, frame_bgr=frame)
                ocr_ms = (time.perf_counter() - t0) * 1000
                self._stats.ocr_ms = ocr_ms
                last_scan = now

                if full or scanned_gray is None:
                    scanned_gray, scanned_hp = gray.copy(), hp.copy()
                else:
                    x0, y0, x1, y1 = roi_rect or (0, roi_y[0], w, roi_y[1])
                    area = np.s_[int(y0 * 180 / h):math.ceil(y1 * 180 / h), int(x0 * 320 / w):math.ceil(x1 * 320 / w)]
                    scanned_gray[area], scanned_hp[area] = gray[area], hp[area]

                with self._apply_lock:
                    if not self._valid_batch(generation):
                        continue
                    pending = self.tracker.reconcile_ocr_and_plan(
                        fid, frame, clusters, prune_unmatched=full,
                        roi_y=roi_y, roi_rect=roi_rect, owner="normal",
                    )
                if clusters:
                    self._sub_turbo.observe(now, clusters, h, w, is_roi_scan=not full)
                self._submit_translation(TranslationBatch(generation, fid, frame, pending), "normal")
                self._maybe_log_sandbox_telemetry(fid, ocr_ms, 0.0, use_fast, roi_y, len(pending), self.tracker.get_snapshot())
                with self._diag_lock:
                    self._last_ocr_diag = {
                        "fid": fid, "ocr_ms": round(ocr_ms, 2), "full": full, "roi_rect": roi_rect,
                        "roi_y": roi_y, "clusters_count": len(clusters), "pending_count": len(pending),
                    }
            except Exception:
                log.exception("Live OCR step failed")

    def _turbo_ocr_loop(self) -> None:
        generation = -1
        last_fid = -1
        last_band = None
        last_scan = float("-inf")
        last_precision_fid = -1
        while not self._stop_event.is_set():
            self._new_turbo_frame.wait(0.045)
            self._new_turbo_frame.clear()
            now = time.perf_counter()
            if self._paused or self._static_mode or not self._sub_turbo.enabled:
                last_band = None
                continue
            hot = self._sub_turbo.is_hot(now)
            with self._latest_lock:
                item = self._latest_frame
            if item is None:
                continue

            fid, frame = item
            if generation != self._generation:
                last_band, last_fid, last_precision_fid = None, -1, -1
                generation = self._generation
            if now - last_scan < (0.032 if hot else 0.15):
                continue
            with self._apply_lock:
                retries = [
                    key for key, retry in self._retry_after.items() if key[0] != "normal" and retry <= now
                ]
                for key in retries:
                    del self._retry_after[key]
            precision = (
                fid == last_fid and fid != last_precision_fid and now - last_scan >= 0.60
                and not any(sign.is_subtitle for sign in self.tracker.get_snapshot())
            )
            caption_roi = self._check_subtitle_drafts(generation, fid, frame, "turbo", now)
            if fid == last_fid and not retries and not precision and caption_roi is None:
                continue
            if precision:
                last_precision_fid = fid

            h, w = frame.shape[:2]
            y0, y1 = (self._sub_turbo.band_y if hot else None) or (int(0.64 * h), int(0.94 * h))
            if caption_roi is not None:
                y0, y1 = min(y0, caption_roi[1]), max(y1, caption_roi[3])
            y0, y1 = max(0, min(h - 48, y0)), min(h, max(y0 + 48, y1))
            x0, x1 = round(0.12 * w), round(0.88 * w)
            band = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (320, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if last_band is not None:
                diff = cv2.absdiff(band, last_band)
                # Local tile scores detect a short word or single changing digit that
                # contributes too few pixels to affect a whole-band percentile.
                energy = diff.reshape(12, 8, 20, 16).mean(axis=(1, 3)).max()
                # A small final glyph can fall below the motion threshold.
                # Keep this frame eligible for OCR when the cooldown expires.
                cooldown = 0.16 if hot else 0.65
                if energy < 3.0 and now - last_scan < cooldown and not retries and not precision and caption_roi is None:
                    continue

            last_fid = fid
            last_band, last_scan = band, now
            try:
                t0 = time.perf_counter()
                lines = self.ocr.detect_turbo_band(frame, (y0, y1), precision=precision)
                clusters = cluster_lines_into_planes(lines, frame.shape[:2], self.config, frame_bgr=frame)
                if self._sub_turbo.mode == "auto":
                    clusters = [c for c in clusters if c.is_subtitle]
                self._stats.ocr_ms = (time.perf_counter() - t0) * 1000
                with self._apply_lock:
                    if not self._valid_batch(generation):
                        continue
                    pending = self.tracker.reconcile_ocr_and_plan(
                        fid, frame, clusters, prune_unmatched=True, roi_y=(y0, y1), owner="turbo",
                    )
                if clusters:
                    self._sub_turbo.observe(now, clusters, h, w, is_roi_scan=True)
                self._submit_translation(TranslationBatch(generation, fid, frame, pending), "turbo")
            except Exception:
                log.exception("Subtitle OCR step failed")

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
