from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import logging
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .capture import MonitorInfo, list_monitors
from .pipeline import PipelineStats
from .tracker import TrackedSign

log = logging.getLogger(__name__)

_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000

_HWND_TOPMOST = wintypes.HWND(-1)
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020
_SWP_SHOWWINDOW = 0x0040


def _get_user32():
    u32 = ctypes.windll.user32
    u32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    u32.SetWindowPos.restype = wintypes.BOOL
    u32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    u32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    return u32


class ArOverlayWindow(QWidget):
    """Transparent click-through overlay excluded from screen capture."""

    frame_ready = Signal(object, object)
    screenshot_ready = Signal(object)
    monitor_change_requested = Signal(int, object)
    bug_report_ready = Signal(str)

    def __init__(self, monitor_index: int = 0) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._signs: List[TrackedSign] = []
        self._stats = PipelineStats()
        self._qimage_cache: Dict[int, Tuple[int, QImage]] = {}
        self._smooth_transitions: bool = True
        self._show_hud_bar: bool = True
        self._region_norm: Optional[Tuple[float, float, float, float]] = None
        self._fade_in_start: Dict[int, float] = {}
        self._crossfade: Dict[int, Tuple[int, QImage, float]] = {}
        self._fading_out: Dict[int, Tuple[QImage, np.ndarray, float]] = {}

        self.frame_ready.connect(self._on_frame_ready, Qt.ConnectionType.QueuedConnection)
        self.screenshot_ready.connect(self._on_screenshot_ready, Qt.ConnectionType.QueuedConnection)
        self.monitor_change_requested.connect(self._on_monitor_change, Qt.ConnectionType.QueuedConnection)
        self.bug_report_ready.connect(self._on_bug_report_ready, Qt.ConnectionType.QueuedConnection)

        # Keep topmost above all non-exclusive windows (including borderless games) without stealing focus
        self._hud_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(400)
        self._topmost_timer.timeout.connect(self._ensure_topmost)

        mons = list_monitors()
        mon = mons[min(max(0, monitor_index), len(mons) - 1)] if mons else None
        self._apply_monitor_geometry(monitor_index, mon)

    def _find_qscreen(self, monitor_index: int, mon: MonitorInfo | None):
        screens = QApplication.screens()
        if not screens:
            return QApplication.primaryScreen()
        if mon is not None:
            if mon.device_name:
                for sc in screens:
                    if sc.name() == mon.device_name:
                        return sc
            best_sc = None
            best_score = 1e18
            for sc in screens:
                g = sc.geometry()
                dpr = float(sc.devicePixelRatio()) or 1.0
                px = g.x() * dpr
                py = g.y() * dpr
                pw = g.width() * dpr
                ph = g.height() * dpr
                score = abs(px - mon.left) + abs(py - mon.top) + abs(pw - mon.width) + abs(ph - mon.height)
                if score < best_score:
                    best_score = score
                    best_sc = sc
            if best_sc is not None:
                return best_sc
        return screens[min(max(0, monitor_index), len(screens) - 1)]

    def _apply_monitor_geometry(self, monitor_index: int, mon: MonitorInfo | None) -> None:
        screen = self._find_qscreen(monitor_index, mon)
        if screen is not None:
            self.setGeometry(screen.geometry())
            self._dpr = float(screen.devicePixelRatio()) or 1.0
        elif mon is not None:
            self.setGeometry(mon.left, mon.top, mon.width, mon.height)
            self._dpr = 1.0
        else:
            self.setGeometry(0, 0, 1920, 1080)
            self._dpr = 1.0

    def move_to_monitor(self, monitor_index: int, mon: object = None) -> None:
        self.monitor_change_requested.emit(int(monitor_index), mon)

    def _on_monitor_change(self, monitor_index: int, mon: object) -> None:
        self._signs = []
        self._qimage_cache.clear()
        self._fade_in_start.clear()
        self._crossfade.clear()
        self._fading_out.clear()
        mon_info = mon if isinstance(mon, MonitorInfo) else None
        self._apply_monitor_geometry(monitor_index, mon_info)
        if self.isVisible():
            self._configure_win32_window()
        self.update()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._configure_win32_window()
        if not self._topmost_timer.isActive():
            self._topmost_timer.start()

    def _configure_win32_window(self) -> None:
        try:
            hwnd = wintypes.HWND(int(self.winId()))
            user32 = _get_user32()

            ex_style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            user32.SetWindowLongW(
                hwnd,
                _GWL_EXSTYLE,
                ex_style
                | _WS_EX_TOPMOST
                | _WS_EX_LAYERED
                | _WS_EX_TRANSPARENT
                | _WS_EX_TOOLWINDOW
                | _WS_EX_NOACTIVATE,
            )
            user32.SetWindowPos(
                hwnd,
                _HWND_TOPMOST,
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_FRAMECHANGED | _SWP_SHOWWINDOW,
            )

            ok = user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE)
            if ok:
                log.info("Overlay excluded from screen capture (WDA_EXCLUDEFROMCAPTURE active)")
            else:
                log.warning("SetWindowDisplayAffinity returned 0 (Windows < 2004?)")
        except Exception as exc:
            log.warning("Win32 overlay setup failed: %s", exc)

    def _ensure_topmost(self) -> None:
        try:
            hwnd = wintypes.HWND(int(self.winId()))
            user32 = _get_user32()
            user32.SetWindowPos(
                hwnd,
                _HWND_TOPMOST,
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
            )
        except Exception:
            pass

    def push_update(self, signs: List[TrackedSign], stats: PipelineStats) -> None:
        self.frame_ready.emit(signs, stats)

    def push_screenshot_to_clipboard(self, bgr: np.ndarray) -> None:
        self.screenshot_ready.emit(bgr)

    def prompt_bug_comment(self, report_path: Path) -> None:
        self.bug_report_ready.emit(str(report_path))

    def _on_bug_report_ready(self, report_path_str: str) -> None:
        report_path = Path(report_path_str)
        dlg = QDialog(None)
        dlg.setWindowTitle("F9 — Комментарий к багу")
        dlg.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        dlg.setMinimumWidth(460)
        dlg.setStyleSheet(
            "QDialog { background-color: #161922; color: #E5E7EB; border: 1px solid #2D3343; }"
            "QLabel { color: #CBD5E1; font-size: 12px; }"
            "QLineEdit { background-color: #0F1117; color: #F8FAFC; border: 1px solid #3B4254; "
            "border-radius: 6px; padding: 8px 10px; font-size: 13px; }"
            "QLineEdit:focus { border-color: #60A5FA; }"
            "QPushButton { background-color: #2563EB; color: #FFFFFF; border: none; border-radius: 6px; "
            "padding: 7px 14px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background-color: #3B82F6; }"
            "QPushButton#SkipBtn { background-color: #2A303E; color: #CBD5E1; }"
            "QPushButton#SkipBtn:hover { background-color: #374151; }"
        )

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        lbl = QLabel(
            f"Скриншоты (raw + overlay) и отчёт сохранены:\n{report_path.name}"
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        edit = QLineEdit()
        edit.setPlaceholderText("Опиши баг (Enter — сохранить, Esc — пропустить)...")
        layout.addWidget(edit)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_skip = QPushButton("Пропустить (Esc)")
        btn_skip.setObjectName("SkipBtn")
        btn_save = QPushButton("Сохранить (Enter)")
        btn_save.setDefault(True)
        btns.addWidget(btn_skip)
        btns.addWidget(btn_save)
        layout.addLayout(btns)

        btn_skip.clicked.connect(dlg.reject)
        btn_save.clicked.connect(dlg.accept)

        geo = self.geometry()
        dlg.adjustSize()
        dlg.move(
            geo.x() + max(0, (geo.width() - dlg.width()) // 2),
            geo.y() + max(0, (geo.height() - dlg.height()) // 3),
        )
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        edit.setFocus()

        if dlg.exec() == QDialog.DialogCode.Accepted:
            comment = edit.text().strip()
            if comment and report_path.exists():
                try:
                    data = json.loads(report_path.read_text(encoding="utf-8"))
                    data["user_comment"] = comment
                    report_path.write_text(
                        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    log.info("Saved user comment to %s", report_path.name)
                except Exception as exc:
                    log.warning("Failed to write user comment to %s: %s", report_path, exc)

    def _on_screenshot_ready(self, bgr: np.ndarray) -> None:
        try:
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            cb = QGuiApplication.clipboard()
            if cb is not None:
                cb.setImage(qimg)
        except Exception as exc:
            log.warning("Clipboard copy failed: %s", exc)

    def set_visual_options(
        self,
        smooth_transitions: Optional[bool] = None,
        show_hud_bar: Optional[bool] = None,
        region_norm: Optional[Tuple[float, float, float, float]] = None,
        clear_region: bool = False,
    ) -> None:
        if smooth_transitions is not None:
            self._smooth_transitions = bool(smooth_transitions)
            if not self._smooth_transitions:
                self._fade_in_start.clear()
                self._crossfade.clear()
                self._fading_out.clear()
        if show_hud_bar is not None:
            self._show_hud_bar = bool(show_hud_bar)
        if clear_region:
            self._region_norm = None
        elif region_norm is not None:
            self._region_norm = region_norm
        self.update()

    def _on_frame_ready(self, signs: List[TrackedSign], stats: PipelineStats) -> None:
        now = time.perf_counter()
        old_signs = self._signs
        self._signs = signs
        self._stats = stats
        active_ids = {s.sign_id for s in signs}

        # Track removed signs for subtle fade-out unless a full scene cut dropped many signs at once
        vanished = [s for s in old_signs if s.sign_id not in active_ids and s.overlay_rgba is not None]
        if self._smooth_transitions and not stats.paused and 0 < len(vanished) <= 3:
            for vs in vanished:
                if vs.sign_id in self._qimage_cache:
                    self._fading_out[vs.sign_id] = (
                        self._qimage_cache[vs.sign_id][1],
                        vs.screen_quad.copy(),
                        now,
                    )
        elif len(vanished) > 3 or stats.paused:
            self._fading_out.clear()

        for s in signs:
            self._fading_out.pop(s.sign_id, None)
            if s.sign_id not in self._fade_in_start:
                self._fade_in_start[s.sign_id] = now
            arr_id = id(s.overlay_rgba)
            prev_cached = self._qimage_cache.get(s.sign_id)
            if self._smooth_transitions and prev_cached is not None and prev_cached[0] != arr_id:
                self._crossfade[s.sign_id] = (arr_id, prev_cached[1], now)

        # Prune expired states
        for sid in list(self._qimage_cache.keys()):
            if sid not in active_ids:
                del self._qimage_cache[sid]
        for sid in list(self._fade_in_start.keys()):
            if sid not in active_ids:
                del self._fade_in_start[sid]
        for sid in list(self._crossfade.keys()):
            if sid not in active_ids or (now - self._crossfade[sid][2]) >= 0.16:
                del self._crossfade[sid]
        for sid in list(self._fading_out.keys()):
            if (now - self._fading_out[sid][2]) >= 0.13:
                del self._fading_out[sid]

        self.update()

    def _get_qimage(self, sign: TrackedSign) -> QImage:
        key_id = sign.sign_id
        arr_id = id(sign.overlay_rgba)
        cached = self._qimage_cache.get(key_id)
        if cached is not None and cached[0] == arr_id:
            return cached[1]

        rgba = np.ascontiguousarray(sign.overlay_rgba)
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._qimage_cache[key_id] = (arr_id, qimg)
        return qimg

    def _draw_quad_image(
        self, painter: QPainter, qimg: QImage, screen_quad: np.ndarray, dpr: float, opacity: float
    ) -> None:
        if opacity <= 0.01:
            return
        tw = float(max(1, qimg.width()))
        th = float(max(1, qimg.height()))
        src_poly = QPolygonF(
            [QPointF(0.0, 0.0), QPointF(tw, 0.0), QPointF(tw, th), QPointF(0.0, th)]
        )
        sq = screen_quad / dpr
        dst_poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in sq])
        transform = QTransform()
        if QTransform.quadToQuad(src_poly, dst_poly, transform):
            painter.save()
            painter.setOpacity(max(0.0, min(1.0, opacity)))
            painter.setTransform(transform, True)
            painter.drawImage(0, 0, qimg)
            painter.restore()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        dpr = self._dpr if self._dpr > 0 else 1.0
        now = time.perf_counter()

        # Subtle fade-out for gently departing signs
        for sid, (old_img, old_quad, t0) in list(self._fading_out.items()):
            dt = now - t0
            if dt < 0.11:
                k = 1.0 - (dt / 0.11)
                self._draw_quad_image(painter, old_img, old_quad, dpr, k * k)

        for sign in self._signs:
            qimg = self._get_qimage(sign)
            if self._smooth_transitions:
                dt_in = now - self._fade_in_start.get(sign.sign_id, now)
                if dt_in < 0.14:
                    p = dt_in / 0.14
                    alpha_in = 1.0 - (1.0 - p) * (1.0 - p) * (1.0 - p)
                else:
                    alpha_in = 1.0

                cf = self._crossfade.get(sign.sign_id)
                if cf is not None and cf[0] == id(sign.overlay_rgba):
                    dt_cf = now - cf[2]
                    if dt_cf < 0.11:
                        blend_new = dt_cf / 0.11
                        self._draw_quad_image(
                            painter, cf[1], sign.screen_quad, dpr, alpha_in * (1.0 - blend_new)
                        )
                        self._draw_quad_image(
                            painter, qimg, sign.screen_quad, dpr, alpha_in * blend_new
                        )
                        continue
            else:
                alpha_in = 1.0

            self._draw_quad_image(painter, qimg, sign.screen_quad, dpr, alpha_in)

        if self._region_norm is not None:
            rx0, ry0, rx1, ry1 = self._region_norm
            gw, gh = float(self.width()), float(self.height())
            reg_rect = QRectF(rx0 * gw, ry0 * gh, max(8.0, (rx1 - rx0) * gw), max(8.0, (ry1 - ry0) * gh))
            painter.save()
            painter.setPen(QColor(110, 190, 255, 115))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(reg_rect, 6.0, 6.0)
            painter.restore()

        if self._show_hud_bar:
            self._draw_hud(painter)
        painter.end()

    def _draw_hud(self, painter: QPainter) -> None:
        st = self._stats
        mode_tag = "STATIC" if st.static_mode else f"3D-AR {st.fps:.0f}FPS"
        scr_tag = f" | {st.screen_label}" if st.screen_label else ""
        text = (
            f"[{mode_tag}{scr_tag}] {st.status_text} | OCR {st.ocr_ms:.0f}ms | "
            f"[F6] Mode  [F7] Shot  [F8] Pause  [F9] Scan  [F11] Screen"
        )
        painter.setFont(self._hud_font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text) + 20
        th = fm.height() + 10
        rect = QRectF(12.0, 12.0, float(tw), float(th))

        bg_color = QColor(18, 20, 26, 175) if not st.paused else QColor(90, 32, 32, 185)
        painter.setPen(QColor(255, 255, 255, 45))
        painter.setBrush(bg_color)
        painter.drawRoundedRect(rect, 7.0, 7.0)

        painter.setPen(QColor(240, 244, 248, 235))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
