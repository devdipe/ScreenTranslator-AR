from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import logging
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPolygonF, QRegion, QTransform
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

_WDA_NONE = 0x00000000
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

    frame_ready = Signal()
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
        self._frame_lock = threading.Lock()
        self._pending_frame: Optional[Tuple[List[TrackedSign], PipelineStats]] = None
        self._stats = PipelineStats()
        self._qimage_cache: Dict[int, Tuple[int, QImage]] = {}
        self._smooth_transitions: bool = True
        self._show_hud_bar: bool = True
        self._region_norm: Optional[Tuple[float, float, float, float]] = None
        self._scan_regions_norm: List[Tuple[float, float, float, float]] = []
        self._exclude_regions_norm: List[Tuple[float, float, float, float]] = []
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
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._tick_animations)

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
        with self._frame_lock:
            self._pending_frame = None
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
        with self._frame_lock:
            notify = self._pending_frame is None
            self._pending_frame = (signs, stats)
        if notify:
            self.frame_ready.emit()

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
        try:
            u32 = _get_user32()
            u32.SetWindowPos(
                wintypes.HWND(int(dlg.winId())),
                _HWND_TOPMOST,
                0,
                0,
                0,
                0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_SHOWWINDOW,
            )
        except Exception:
            pass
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
        scan_regions_norm: Optional[List[Tuple[float, float, float, float]]] = None,
        exclude_regions_norm: Optional[List[Tuple[float, float, float, float]]] = None,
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
            self._scan_regions_norm = []
            self._exclude_regions_norm = []
        else:
            if scan_regions_norm is not None:
                self._scan_regions_norm = list(scan_regions_norm)
                self._region_norm = scan_regions_norm[0] if len(scan_regions_norm) == 1 else None
            elif region_norm is not None:
                self._region_norm = region_norm
                self._scan_regions_norm = [region_norm]
            if exclude_regions_norm is not None:
                self._exclude_regions_norm = list(exclude_regions_norm)
        self.update()

    def _sign_region(self, sign: TrackedSign) -> QRegion:
        quad = sign.screen_quad
        dpr = self._dpr
        x0, y0 = float(quad[:, 0].min()) / dpr, float(quad[:, 1].min()) / dpr
        x1, y1 = float(quad[:, 0].max()) / dpr, float(quad[:, 1].max()) / dpr
        bounds = QRectF(x0, y0, x1 - x0, y1 - y0).adjusted(-2, -2, 2, 2)
        return QRegion(bounds.toAlignedRect())

    def _on_frame_ready(self) -> None:
        with self._frame_lock:
            pending, self._pending_frame = self._pending_frame, None
        if pending is None:
            return
        signs, stats = pending
        dirty = QRegion()
        old = {sign.sign_id: sign for sign in self._signs}
        for sign in signs:
            previous = old.pop(sign.sign_id, None)
            if previous is None:
                dirty |= self._sign_region(sign)
            elif previous.overlay_rgba is not sign.overlay_rgba or not np.array_equal(previous.screen_quad, sign.screen_quad):
                dirty |= self._sign_region(previous) | self._sign_region(sign)
        for sign_id, gone in old.items():
            dirty |= self._sign_region(gone)
            self._qimage_cache.pop(sign_id, None)
        if self._show_hud_bar and stats != self._stats:
            dirty |= QRegion(8, 8, self.width() - 8, 38)

        self._signs, self._stats = signs, stats
        if not dirty.isEmpty():
            self.update(dirty)

    def _tick_animations(self) -> None:
        now = time.perf_counter()
        has_active = (
            bool(self._fading_out)
            or any((now - t0) < 0.16 for t0 in self._fade_in_start.values())
            or any((now - cf[2]) < 0.13 for cf in self._crossfade.values())
        )
        if not has_active:
            self._anim_timer.stop()
        self.update()

    def _get_qimage(self, sign: TrackedSign) -> QImage:
        key_id = sign.sign_id
        arr_id = id(sign.overlay_rgba)
        cached = self._qimage_cache.get(key_id)
        if cached is not None and cached[0] == arr_id:
            return cached[1]

        rgba = np.ascontiguousarray(sign.overlay_rgba)
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).convertToFormat(
            QImage.Format.Format_ARGB32_Premultiplied
        )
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
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(event.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        dpr = self._dpr if self._dpr > 0 else 1.0
        paint_rect = event.rect()
        for sign in self._signs:
            if not self._sign_region(sign).intersects(paint_rect):
                continue
            qimg = self._get_qimage(sign)
            self._draw_quad_image(painter, qimg, sign.screen_quad, dpr, 1.0)

        inc_list = self._scan_regions_norm or ([self._region_norm] if self._region_norm is not None else [])
        exc_list = self._exclude_regions_norm
        if inc_list or exc_list:
            gw, gh = float(self.width()), float(self.height())
            painter.save()
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for rx0, ry0, rx1, ry1 in inc_list:
                reg_rect = QRectF(rx0 * gw, ry0 * gh, max(8.0, (rx1 - rx0) * gw), max(8.0, (ry1 - ry0) * gh))
                painter.setPen(QColor(56, 224, 154, 125))
                painter.drawRoundedRect(reg_rect, 6.0, 6.0)
            for rx0, ry0, rx1, ry1 in exc_list:
                exc_rect = QRectF(rx0 * gw, ry0 * gh, max(8.0, (rx1 - rx0) * gw), max(8.0, (ry1 - ry0) * gh))
                painter.setPen(QColor(248, 113, 113, 125))
                painter.drawRoundedRect(exc_rect, 6.0, 6.0)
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


class StreamMirrorWindow(QWidget):
    """Capture-friendly companion window for Discord Application Share & OBS Window Capture (0 self-capture flicker)."""

    def __init__(self, fetch_fn) -> None:
        super().__init__()
        self._fetch_fn = fetch_fn
        self._chroma_only: bool = False
        self._qimage_cache: Dict[int, Tuple[int, QImage]] = {}
        self._frame_qimg: Optional[QImage] = None
        self._src_wh: Tuple[int, int] = (1920, 1080)
        self._signs: List[TrackedSign] = []
        self._hint_until: float = time.perf_counter() + 6.0
        self._hint_font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)

        self._update_title()
        self.resize(1280, 720)
        self.setMinimumSize(480, 270)

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # Smooth 30 FPS stream feed
        self._timer.timeout.connect(self._refresh_stream)

    def _update_title(self) -> None:
        mode = "Хромакей (OBS)" if self._chroma_only else "Игра + Перевод"
        self.setWindowTitle(f"ScreenTranslator — Discord / OBS [{mode}]")

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        try:
            hwnd = wintypes.HWND(int(self.winId()))
            _get_user32().SetWindowDisplayAffinity(hwnd, _WDA_NONE)
        except Exception:
            pass
        self._hint_until = time.perf_counter() + 5.0
        if not self._timer.isActive():
            self._timer.start()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._timer.stop()
        self._frame_qimg = None
        self._qimage_cache.clear()
        super().closeEvent(event)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.RightButton:
            self._chroma_only = not self._chroma_only
            self._hint_until = time.perf_counter() + 3.5
            self._update_title()
            self.update()
        super().mousePressEvent(event)

    def _refresh_stream(self) -> None:
        if not self.isVisible():
            return
        frame_bgr, signs = self._fetch_fn()
        self._signs = signs or []
        if frame_bgr is not None and not self._chroma_only:
            fh, fw = frame_bgr.shape[:2]
            self._src_wh = (fw, fh)
            rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
            self._frame_qimg = QImage(rgb.data, fw, fh, fw * 3, QImage.Format.Format_RGB888).copy()
        elif frame_bgr is not None:
            fh, fw = frame_bgr.shape[:2]
            self._src_wh = (fw, fh)
            self._frame_qimg = None

        active_ids = {s.sign_id for s in self._signs}
        for sid in list(self._qimage_cache.keys()):
            if sid not in active_ids:
                del self._qimage_cache[sid]
        self.update()

    def _get_sign_qimg(self, sign: TrackedSign) -> Optional[QImage]:
        if sign.overlay_rgba is None:
            return None
        arr_id = id(sign.overlay_rgba)
        cached = self._qimage_cache.get(sign.sign_id)
        if cached is not None and cached[0] == arr_id:
            return cached[1]
        rgba = np.ascontiguousarray(sign.overlay_rgba)
        h, w, _ = rgba.shape
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._qimage_cache[sign.sign_id] = (arr_id, qimg)
        return qimg

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        ww, wh = float(max(1, self.width())), float(max(1, self.height()))
        sw, sh = float(max(1, self._src_wh[0])), float(max(1, self._src_wh[1]))
        scale = min(ww / sw, wh / sh)
        dw, dh = sw * scale, sh * scale
        ox, oy = 0.5 * (ww - dw), 0.5 * (wh - dh)

        if self._chroma_only:
            painter.fillRect(self.rect(), QColor(0, 255, 0))
        else:
            painter.fillRect(self.rect(), QColor(12, 14, 18))
            if self._frame_qimg is not None:
                painter.drawImage(QRectF(ox, oy, dw, dh), self._frame_qimg)
            else:
                painter.setPen(QColor(180, 190, 205))
                painter.setFont(self._hint_font)
                painter.drawText(
                    self.rect(),
                    Qt.AlignmentFlag.AlignCenter,
                    "Запустите перевод (▶), чтобы транслировать игру с переводом в Discord / OBS",
                )

        for sign in self._signs:
            qimg = self._get_sign_qimg(sign)
            if qimg is None:
                continue
            tw, th = float(max(1, qimg.width())), float(max(1, qimg.height()))
            src_poly = QPolygonF([QPointF(0.0, 0.0), QPointF(tw, 0.0), QPointF(tw, th), QPointF(0.0, th)])
            dst_poly = QPolygonF(
                [QPointF(ox + float(p[0]) * scale, oy + float(p[1]) * scale) for p in sign.screen_quad]
            )
            transform = QTransform()
            if QTransform.quadToQuad(src_poly, dst_poly, transform):
                painter.save()
                painter.setTransform(transform, True)
                painter.drawImage(0, 0, qimg)
                painter.restore()

        if time.perf_counter() < self._hint_until:
            tip = "ПКМ — переключить режим «Игра + Перевод» / «Зелёный хромакей (OBS)»"
            painter.setFont(self._hint_font)
            fm = painter.fontMetrics()
            rw = fm.horizontalAdvance(tip) + 24
            rh = fm.height() + 12
            r = QRectF(14.0, wh - rh - 14.0, float(rw), float(rh))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 18, 24, 210))
            painter.drawRoundedRect(r, 6.0, 6.0)
            painter.setPen(QColor(240, 245, 250))
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, tip)

        painter.end()


class InGameControlBar(QWidget):
    """Compact non-activating floating mode/action bar over the game (WS_EX_NOACTIVATE + WDA_EXCLUDEFROMCAPTURE)."""

    mode_toggled = Signal()
    turbo_cycled = Signal()
    pause_toggled = Signal()
    region_clicked = Signal()
    debug_clicked = Signal()

    def __init__(self, monitor_index: int = 0) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowOpacity(0.92)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)

        self.setStyleSheet(
            "InGameControlBar { background-color: #10141C; border: 1px solid #4A5D80; border-radius: 7px; }"
            "QPushButton { background-color: #222A3A; color: #E2E8F0; border: 1px solid #4B5E82; border-radius: 5px; padding: 3px 8px; font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background-color: #384866; border-color: #38BDF8; }"
        )

        self._btn_mode = QPushButton("⚡ Живой")
        self._btn_turbo = QPushButton("🚀 Турбо: Авто")
        self._btn_pause = QPushButton("⏸ Пауза")
        self._btn_region = QPushButton("⌖ Зоны")
        self._btn_debug = QPushButton("🐞 F9")

        for btn in (self._btn_mode, self._btn_turbo, self._btn_pause, self._btn_region, self._btn_debug):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            lay.addWidget(btn)

        self._btn_mode.clicked.connect(self.mode_toggled.emit)
        self._btn_turbo.clicked.connect(self.turbo_cycled.emit)
        self._btn_pause.clicked.connect(self.pause_toggled.emit)
        self._btn_region.clicked.connect(self.region_clicked.emit)
        self._btn_debug.clicked.connect(self.debug_clicked.emit)

        self.adjustSize()
        self.position_on_monitor(monitor_index)

    def position_on_monitor(self, monitor_index: int) -> None:
        screens = QApplication.screens()
        if not screens:
            return
        sc = screens[min(max(0, monitor_index), len(screens) - 1)]
        g = sc.geometry()
        self.adjustSize()
        x = g.x() + g.width() - self.width() - 16
        y = g.y() + 12
        self.move(x, y)

    def sync_labels(self, static_mode: bool, subtitle_mode: str, paused: bool) -> None:
        self._btn_mode.setText("📌 Статик" if static_mode else "⚡ Живой")
        t_lbl = {"auto": "Авто", "always": "Всегда", "off": "Выкл"}.get(subtitle_mode, "Авто")
        self._btn_turbo.setText(f"🚀 Турбо: {t_lbl}")
        self._btn_pause.setText("▶ Продолжить" if paused else "⏸ Пауза")
        self.adjustSize()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        try:
            hwnd = wintypes.HWND(int(self.winId()))
            user32 = _get_user32()
            user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE)
            ex_style = int(user32.GetWindowLongW(hwnd, _GWL_EXSTYLE))
            new_style = ex_style | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
            user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, new_style)
        except Exception:
            pass
