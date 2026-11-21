from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
from typing import Dict, List, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPolygonF, QTransform
from PySide6.QtWidgets import QApplication, QWidget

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

        self.frame_ready.connect(self._on_frame_ready, Qt.ConnectionType.QueuedConnection)
        self.screenshot_ready.connect(self._on_screenshot_ready, Qt.ConnectionType.QueuedConnection)
        self.monitor_change_requested.connect(self._on_monitor_change, Qt.ConnectionType.QueuedConnection)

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

    def _on_frame_ready(self, signs: List[TrackedSign], stats: PipelineStats) -> None:
        self._signs = signs
        self._stats = stats
        # Prune cached QImages for signs no longer active
        active_ids = {s.sign_id for s in signs}
        for sid in list(self._qimage_cache.keys()):
            if sid not in active_ids:
                del self._qimage_cache[sid]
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

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        dpr = self._dpr if self._dpr > 0 else 1.0

        for sign in self._signs:
            qimg = self._get_qimage(sign)
            src_poly = QPolygonF(
                [
                    QPointF(0.0, 0.0),
                    QPointF(float(sign.canon_w), 0.0),
                    QPointF(float(sign.canon_w), float(sign.canon_h)),
                    QPointF(0.0, float(sign.canon_h)),
                ]
            )
            sq = sign.screen_quad / dpr
            dst_poly = QPolygonF([QPointF(float(p[0]), float(p[1])) for p in sq])

            transform = QTransform()
            if QTransform.quadToQuad(src_poly, dst_poly, transform):
                painter.save()
                painter.setTransform(transform, True)
                painter.drawImage(0, 0, qimg)
                painter.restore()

        # Compact status HUD pill in top-left corner
        self._draw_hud(painter)
        painter.end()

    def _draw_hud(self, painter: QPainter) -> None:
        st = self._stats
        mode_tag = "STATIC" if st.static_mode else f"3D-AR {st.fps:.0f}FPS"
        scr_tag = f" | {st.screen_label}" if st.screen_label else ""
        text = (
            f"[{mode_tag}{scr_tag}] {st.status_text} | OCR {st.ocr_ms:.0f}ms | "
            f"[F6] Mode  [F7] Shot  [F8] Pause  [F9] Scan  [F11] Screen  [F10] Quit"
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
