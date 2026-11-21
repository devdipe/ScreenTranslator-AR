from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime
import json
import logging
from pathlib import Path
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .capture import MonitorInfo, ScreenCapture, get_active_monitor_index, list_monitors
from .config import AppConfig
from .demo_3d import composite_rgba_perspective
from .ocr_engine import OcrEngine, SignCluster, cluster_lines_into_planes
from .renderer import SignRenderer
from .tracker import PerspectiveTracker, TrackedSign
from .translator import GoogleTranslatorService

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
    # At least one non-final line should continue into the next line without terminal sentence punctuation
    for i in range(len(lines) - 1):
        t_cur = lines[i].text.strip()
        t_nxt = lines[i + 1].text.strip()
        if not t_cur:
            continue
        if t_cur[-1] not in ".?!:":
            return True
        if t_nxt and t_nxt[0].islower():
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
    backend: str = ""
    screen_label: str = ""
    status_text: str = "Starting..."


class HotkeyPoller:
    """Lightweight Windows hotkey poller using GetAsyncKeyState (no hooks/admin needed)."""

    VK_F6 = 0x75
    VK_F7 = 0x76
    VK_F8 = 0x77
    VK_F9 = 0x78
    VK_F10 = 0x79
    VK_F11 = 0x7A

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32
        self._prev: dict[int, bool] = {}

    def pressed(self, vk: int) -> bool:
        down = bool(self._user32.GetAsyncKeyState(vk) & 0x8000)
        was_down = self._prev.get(vk, False)
        self._prev[vk] = down
        return down and not was_down


def build_composite_screenshot(
    frame_bgr: np.ndarray,
    signs: List[TrackedSign],
    stats: PipelineStats,
    screenshots_dir: Path,
) -> Tuple[Path, np.ndarray]:
    """Composite captured game frame + 3D-warped overlays + debug quad borders and save to disk."""
    screenshots_dir.mkdir(parents=True, exist_ok=True)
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
        ignore_hwnd: Optional[int] = None,
    ) -> None:
        self.config = config
        self._on_update = on_update
        self._on_quit = on_quit
        self._on_screenshot = on_screenshot
        self._on_monitor_change = on_monitor_change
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
            self._paused = False
            self._stats.paused = False
            if not self._static_mode:
                self.tracker.clear()
            self._force_ocr_event.set()
            self._stats.status_text = "Translating static screen..." if self._static_mode else "Rescanning..."
        if self._hotkeys.pressed(HotkeyPoller.VK_F10):
            self._stop_event.set()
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

    def _tracking_loop(self) -> None:
        frame_dt = 1.0 / max(10, self.config.target_fps)
        fps_ema = 0.0
        last_ts = time.perf_counter()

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
                if time.perf_counter() < self._toast_until:
                    self._stats.status_text = self._toast_text
                elif snapshot:
                    self._stats.status_text = f"Tracking {len(snapshot)} sign(s)"
                else:
                    self._stats.status_text = "Scanning..."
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
                        overlays: List[np.ndarray] = []
                        for c, tr_lines in zip(clusters, tr_per_cluster):
                            overlays.append(self.renderer.render_sign_rgba(frame, c, tr_lines))
                        self.tracker.set_static_signs(clusters, overlays)
                    else:
                        self.tracker.clear()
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

            if (
                not forced
                and not rescan_due
                and not had_updates_last_scan
                and not need_full_verify
                and active
                and all(s.lost_frames == 0 for s in active)
                and last_scene_thumb is not None
            ):
                if max_tile_diff < 1.5:
                    time.sleep(0.015)
                    continue

            eff_interval = (
                0.18
                if (active and not had_updates_last_scan and max_tile_diff < 18.0 and not forced)
                else self.config.ocr_interval_sec
            )
            if not forced and not rescan_due and (now_ts - last_ocr_ts) < eff_interval:
                time.sleep(0.012)
                continue

            if rescan_due:
                with self._apply_lock:
                    self._rescan_due = False

            # Use fast winocr while scene is changing, but run full hybrid (PP-OCRv4) at least every 1.2s
            # so angled 3D wall signs are never starved while walking or while subtitles are typing.
            if (now_ts - last_full_ocr_ts) >= 1.50 or (
                max_tile_diff < 1.5 and not forced and not had_updates_last_scan
            ):
                use_fast = False
                need_full_verify = False
                roi_y = None
                last_full_ocr_ts = now_ts
            else:
                use_fast = True
                need_full_verify = True

            last_scene_thumb = small_g
            last_ocr_ts = now_ts
            frame = frame_ref.copy()

            t0 = time.perf_counter()
            ocr_ok = True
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
                                pending_clusters = [c for c, _ in my_pending]
                                tr_per_cluster = translate_clusters_coherent(pending_clusters, self.translator)
                                updates = []
                                for (c, replace_id), tr_lines in zip(my_pending, tr_per_cluster):
                                    rgba = self.renderer.render_sign_rgba(my_frame, c, tr_lines)
                                    updates.append((c, rgba, replace_id))
                                if not self._stop_event.is_set():
                                    self.tracker.apply_ocr_updates(my_fid, my_frame, updates)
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
            backend=s.backend,
            screen_label=s.screen_label,
            status_text=s.status_text,
        )
