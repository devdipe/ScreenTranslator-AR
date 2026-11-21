from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPushButton,
    QSlider,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from .capture import list_monitors
from .config import (
    AppConfig,
    SUPPORTED_LANGUAGES,
    TARGET_LANGUAGES,
    get_app_data_dir,
    load_user_settings,
    save_user_settings,
)
from .overlay import ArOverlayWindow
from .pipeline import LiveTranslatorPipeline, PipelineStats
from .translator import GoogleTranslatorService

log = logging.getLogger(__name__)


def build_app_icon() -> QIcon:
    """Render a crisp gradient AR translation icon directly in memory."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    grad = QLinearGradient(0, 0, 64, 64)
    grad.setColorAt(0.0, QColor("#3B82F6"))
    grad.setColorAt(1.0, QColor("#10B981"))
    p.setBrush(QBrush(grad))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 15, 15)

    p.setPen(QPen(QColor(255, 255, 255, 230), 2.5))
    # AR corner brackets
    for x0, y0, dx, dy in [
        (12, 12, 8, 8),
        (52, 12, -8, 8),
        (12, 52, 8, -8),
        (52, 52, -8, -8),
    ]:
        p.drawLine(x0, y0, x0 + dx, y0)
        p.drawLine(x0, y0, x0, y0 + dy)

    p.setPen(QColor("#FFFFFF"))
    p.setFont(QFont("Segoe UI", 22, QFont.Weight.Bold))
    p.drawText(QRect(4, 4, 56, 56), Qt.AlignmentFlag.AlignCenter, "A⇄")
    p.end()
    return QIcon(pm)


class RegionSelectorOverlay(QWidget):
    """Full-screen translucent selector allowing the user to drag a scan rectangle."""

    region_selected = Signal(object)  # Tuple[float, float, float, float] or None

    def __init__(self, target_screen) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        if target_screen is not None:
            self.setGeometry(target_screen.geometry())
        else:
            self.setGeometry(0, 0, 1920, 1080)
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self.region_selected.emit(None)
            self.close()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.region_selected.emit(None)
            self.close()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None and self._current is not None:
            r = QRect(self._origin, self._current).normalized()
            gw = max(1.0, float(self.width()))
            gh = max(1.0, float(self.height()))
            if r.width() >= 48 and r.height() >= 28:
                norm = (
                    max(0.0, min(1.0, r.left() / gw)),
                    max(0.0, min(1.0, r.top() / gh)),
                    max(0.0, min(1.0, r.right() / gw)),
                    max(0.0, min(1.0, r.bottom() / gh)),
                )
                self.region_selected.emit(norm)
            else:
                self.region_selected.emit(None)
            self.close()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(8, 10, 16, 125))
        p.setPen(QColor(235, 242, 255, 230))
        p.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
        p.drawText(
            QRect(0, 24, self.width(), 34),
            Qt.AlignmentFlag.AlignCenter,
            "Выделите область экрана для перевода (Esc — отмена)",
        )
        if self._origin is not None and self._current is not None:
            r = QRect(self._origin, self._current).normalized()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(r, Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.setPen(QPen(QColor("#38BDF8"), 2.5))
            p.drawRect(r)
        p.end()


_DARK_STYLESHEET = """
QMainWindow, QWidget#CentralRoot {
    background-color: #0E1117;
    color: #E6EDF3;
    font-family: "Segoe UI", "Inter", sans-serif;
}
QFrame#Card {
    background-color: #161B24;
    border: 1px solid #262E3D;
    border-radius: 12px;
}
QLabel#TitleLbl {
    font-size: 17px;
    font-weight: 700;
    color: #F8FAFC;
}
QLabel#SectionLbl {
    font-size: 11px;
    font-weight: 700;
    color: #8B97AD;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}
QLabel#HintLbl {
    font-size: 11px;
    color: #8B97AD;
}
QComboBox {
    background-color: #0E1219;
    color: #E6EDF3;
    border: 1px solid #2E3748;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
    min-height: 20px;
}
QComboBox:hover {
    border-color: #4F8CFF;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #161B24;
    color: #E6EDF3;
    border: 1px solid #30394D;
    selection-background-color: #2563EB;
}
QPushButton {
    background-color: #1F2633;
    color: #E6EDF3;
    border: 1px solid #30394D;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283142;
    border-color: #4B5B78;
}
QPushButton#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
    padding: 10px 16px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1D4ED8;
}
QPushButton#StopBtn {
    background-color: #B91C1C;
    border: 1px solid #EF4444;
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
    padding: 10px 16px;
}
QPushButton#StopBtn:hover {
    background-color: #991B1B;
}
QPushButton#ModeBtn {
    background-color: #11151D;
    border: 1px solid #2A3242;
    color: #9AA6BC;
    padding: 7px 12px;
}
QPushButton#ModeBtn:checked {
    background-color: #1E3A5F;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
}
QCheckBox {
    spacing: 8px;
    color: #D7E0EC;
    font-size: 12.5px;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid #3A465C;
    background-color: #0E1219;
}
QCheckBox::indicator:checked {
    background-color: #2563EB;
    border-color: #60A5FA;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #273041;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #3B82F6;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QListWidget#HistoryList {
    background-color: #0F131A;
    border: 1px solid #232A38;
    border-radius: 8px;
    font-size: 12px;
    color: #D7E0EC;
    padding: 4px;
}
QListWidget#HistoryList::item {
    padding: 5px 6px;
    border-bottom: 1px solid #1C222E;
}
QListWidget#HistoryList::item:selected {
    background-color: #1E3A5F;
    border-radius: 4px;
}
"""


class PinnedStoreDialog(QDialog):
    """Mini Screen Memory viewer & Permanent/Auto-Stable Storage manager."""

    def __init__(self, translator: GoogleTranslatorService, on_changed: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self._tr = translator
        self._on_changed = on_changed
        self.setWindowTitle("Мини-хранилище экрана и стабильных переводов")
        self.resize(560, 460)
        self.setStyleSheet(_DARK_STYLESHEET)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        hint = QLabel(
            "🟢 На экране — активные фразы (очищаются вскоре после исчезновения).\n"
            "⚡ Стабильное — повторяющиеся кнопки/меню в одном месте (запоминаются автоматически).\n"
            "📌 Закреплено — ручные правила (клик по любой строке → редактировать, напр. Train → Тренировка)."
        )
        hint.setObjectName("HintLbl")
        lay.addWidget(hint)

        self._list = QListWidget()
        self._list.setObjectName("HistoryList")
        self._list.itemClicked.connect(self._on_item_clicked)
        lay.addWidget(self._list, 1)

        edit_row = QHBoxLayout()
        edit_row.setSpacing(8)
        self._src_edit = QLineEdit()
        self._src_edit.setPlaceholderText("Оригинал (напр. Train)")
        self._src_edit.setStyleSheet(
            "background:#11151D;border:1px solid #2A3242;border-radius:7px;padding:6px 9px;color:#EAF0F7;"
        )
        self._dst_edit = QLineEdit()
        self._dst_edit.setPlaceholderText("Перевод (напр. Тренировка)")
        self._dst_edit.setStyleSheet(
            "background:#11151D;border:1px solid #2A3242;border-radius:7px;padding:6px 9px;color:#EAF0F7;"
        )
        add_btn = QPushButton("Сохранить")
        add_btn.setObjectName("PrimaryBtn")
        add_btn.setStyleSheet("padding:6px 12px;font-size:12px;")
        add_btn.clicked.connect(self._save_pair)
        edit_row.addWidget(self._src_edit, 1)
        edit_row.addWidget(self._dst_edit, 1)
        edit_row.addWidget(add_btn)
        lay.addLayout(edit_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        del_btn = QPushButton("Удалить выбранное")
        del_btn.clicked.connect(self._delete_selected)
        clr_btn = QPushButton("Очистить всё")
        clr_btn.clicked.connect(self._clear_all)
        close_btn = QPushButton("Закрыть")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(del_btn)
        btn_row.addWidget(clr_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        self._reload()

    def _reload(self) -> None:
        self._list.clear()
        entries = self._tr.list_mini_store_entries()
        for ent in reversed(entries):
            kind = str(ent.get("kind", "pinned"))
            src = str(ent.get("src", ""))
            dst = str(ent.get("dst", ""))
            hits = int(ent.get("hits", 0))
            if kind == "pinned":
                badge = f"📌 [{ent.get('src_lang','auto')}→{ent.get('dst_lang','ru')}]"
            elif kind == "stable":
                badge = f"⚡ Стаб. (×{hits})"
            else:
                badge = "🟢 На экране"
            it = QListWidgetItem(f"{badge}  {src}   →   {dst}")
            it.setData(Qt.ItemDataRole.UserRole, ent)
            self._list.addItem(it)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            self._src_edit.setText(str(data.get("src", "")))
            self._dst_edit.setText(str(data.get("dst", "")))

    def _save_pair(self) -> None:
        src = self._src_edit.text().strip()
        dst = self._dst_edit.text().strip()
        if not src or not dst:
            return
        self._tr.pin_many([(src, dst)])
        self._src_edit.clear()
        self._dst_edit.clear()
        self._reload()
        self._on_changed()

    def _delete_selected(self) -> None:
        item = self._list.currentItem()
        if item is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, dict):
            kind = str(data.get("kind", "pinned"))
            if kind == "pinned":
                self._tr.remove_pinned(str(data.get("src", "")), str(data.get("src_lang", "auto")), str(data.get("dst_lang", "ru")))
            else:
                self._tr.remove_mini_store_entry(kind, str(data.get("key", "")))
            self._reload()
            self._on_changed()

    def _clear_all(self) -> None:
        self._tr.clear_pinned()
        self._tr.clear_auto_stable()
        self._reload()
        self._on_changed()


class ScreenTranslatorWindow(QMainWindow):
    """Clean modern desktop control panel for ScreenTranslator AR."""

    def __init__(self, initial_cfg: AppConfig) -> None:
        super().__init__()
        self._cfg = initial_cfg
        self._load_saved_into_cfg()

        self._app_icon = build_app_icon()
        self.setWindowIcon(self._app_icon)
        self.setWindowTitle("ScreenTranslator AR")
        self.setMinimumWidth(490)
        self.resize(520, 690)

        self._overlay: Optional[ArOverlayWindow] = None
        self._pipeline: Optional[LiveTranslatorPipeline] = None
        self._region_selector: Optional[RegionSelectorOverlay] = None
        self._running = False
        self._paused = False
        self._latest_stats = PipelineStats()
        self._last_hist_snapshot: List[Tuple[str, str]] = []

        self._build_ui()
        self._build_tray()
        self._sync_ui_from_cfg()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(350)
        self._ui_timer.timeout.connect(self._poll_status_and_history)
        self._ui_timer.start()

    def _load_saved_into_cfg(self) -> None:
        saved = load_user_settings()
        if not saved:
            return
        if "source_lang" in saved:
            self._cfg.source_lang = str(saved["source_lang"])
        if "target_lang" in saved:
            self._cfg.target_lang = str(saved["target_lang"])
        if "static_mode" in saved:
            self._cfg.static_mode = bool(saved["static_mode"])
        if "monitor_spec" in saved:
            ms = str(saved["monitor_spec"])
            self._cfg.follow_active_monitor = ms == "auto"
            if ms != "auto":
                try:
                    self._cfg.monitor_index = int(ms)
                except ValueError:
                    pass
        if "blend_mode" in saved and saved["blend_mode"] in ("seamless", "contrast", "subtitle"):
            self._cfg.blend_mode = str(saved["blend_mode"])
        if "smooth_transitions" in saved:
            self._cfg.smooth_transitions = bool(saved["smooth_transitions"])
        if "subtitle_mode" in saved and saved["subtitle_mode"] in ("auto", "always", "off"):
            self._cfg.subtitle_mode = str(saved["subtitle_mode"])
            self._cfg.subtitle_turbo = self._cfg.subtitle_mode != "off"
        elif "subtitle_turbo" in saved:
            self._cfg.subtitle_turbo = bool(saved["subtitle_turbo"])
            self._cfg.subtitle_mode = "auto" if self._cfg.subtitle_turbo else "off"
        if "show_hud_bar" in saved:
            self._cfg.show_hud_bar = bool(saved["show_hud_bar"])
        if "patch_alpha" in saved:
            self._cfg.patch_alpha = int(max(130, min(255, int(saved["patch_alpha"]))))
        if "font_offset_px" in saved:
            self._cfg.font_offset_px = int(max(-4, min(8, int(saved["font_offset_px"]))))

    def _persist_settings(self) -> None:
        mon_spec = "auto" if self._cfg.follow_active_monitor else str(self._cfg.monitor_index)
        save_user_settings(
            {
                "source_lang": self._cfg.source_lang,
                "target_lang": self._cfg.target_lang,
                "static_mode": self._cfg.static_mode,
                "monitor_spec": mon_spec,
                "blend_mode": self._cfg.blend_mode,
                "smooth_transitions": self._cfg.smooth_transitions,
                "subtitle_turbo": self._cfg.subtitle_turbo,
                "subtitle_mode": self._cfg.subtitle_mode,
                "show_hud_bar": self._cfg.show_hud_bar,
                "patch_alpha": self._cfg.patch_alpha,
                "font_offset_px": self._cfg.font_offset_px,
            }
        )

    def _build_ui(self) -> None:
        self.setStyleSheet(_DARK_STYLESHEET)
        root = QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(16, 14, 16, 14)
        main.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        icon_lbl = QLabel()
        icon_lbl.setPixmap(self._app_icon.pixmap(34, 34))
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title_lbl = QLabel("ScreenTranslator AR")
        title_lbl.setObjectName("TitleLbl")
        self._status_lbl = QLabel("● Готов к запуску")
        self._status_lbl.setStyleSheet("font-size: 12px; color: #94A3B8; font-weight: 600;")
        title_box.addWidget(title_lbl)
        title_box.addWidget(self._status_lbl)
        hdr.addWidget(icon_lbl)
        hdr.addSpacing(8)
        hdr.addLayout(title_box, 1)

        tray_btn = QPushButton("В трей")
        tray_btn.setToolTip("Свернуть окно в системный трей")
        tray_btn.clicked.connect(self.hide)
        hdr.addWidget(tray_btn)
        main.addLayout(hdr)

        # Card 1: Languages
        lang_card = QFrame()
        lang_card.setObjectName("Card")
        lc = QVBoxLayout(lang_card)
        lc.setContentsMargins(14, 12, 14, 12)
        lc.setSpacing(8)
        sec1 = QLabel("Языки перевода")
        sec1.setObjectName("SectionLbl")
        lc.addWidget(sec1)

        lang_row = QHBoxLayout()
        lang_row.setSpacing(8)
        self._src_combo = QComboBox()
        for code, label in SUPPORTED_LANGUAGES:
            self._src_combo.addItem(label, code)
        self._src_combo.currentIndexChanged.connect(self._on_language_changed)

        swap_btn = QPushButton("⇄")
        swap_btn.setFixedWidth(40)
        swap_btn.setToolTip("Поменять языки местами")
        swap_btn.clicked.connect(self._swap_languages)

        self._dst_combo = QComboBox()
        for code, label in TARGET_LANGUAGES:
            self._dst_combo.addItem(label, code)
        self._dst_combo.currentIndexChanged.connect(self._on_language_changed)

        lang_row.addWidget(self._src_combo, 1)
        lang_row.addWidget(swap_btn)
        lang_row.addWidget(self._dst_combo, 1)
        lc.addLayout(lang_row)
        main.addWidget(lang_card)

        # Card 2: Mode, Monitor & Region
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        cc = QVBoxLayout(ctrl_card)
        cc.setContentsMargins(14, 12, 14, 12)
        cc.setSpacing(10)
        sec2 = QLabel("Режим и область экрана")
        sec2.setObjectName("SectionLbl")
        cc.addWidget(sec2)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        self._btn_dynamic = QPushButton("⚡ 3D-AR (Живой)")
        self._btn_dynamic.setObjectName("ModeBtn")
        self._btn_dynamic.setCheckable(True)
        self._btn_dynamic.clicked.connect(lambda: self._set_static_mode(False))

        self._btn_static = QPushButton("📌 Статический (F9)")
        self._btn_static.setObjectName("ModeBtn")
        self._btn_static.setCheckable(True)
        self._btn_static.clicked.connect(lambda: self._set_static_mode(True))
        mode_row.addWidget(self._btn_dynamic, 1)
        mode_row.addWidget(self._btn_static, 1)
        cc.addLayout(mode_row)

        mon_row = QHBoxLayout()
        mon_row.setSpacing(8)
        mon_lbl = QLabel("Экран:")
        self._mon_combo = QComboBox()
        self._populate_monitors()
        self._mon_combo.currentIndexChanged.connect(self._on_monitor_changed)

        self._btn_region = QPushButton("⌖ Область")
        self._btn_region.setToolTip("Выделить прямоугольную область экрана (быстрее OCR и без лишнего HUD)")
        self._btn_region.clicked.connect(self._start_region_select)

        self._btn_region_clear = QPushButton("✕")
        self._btn_region_clear.setFixedWidth(34)
        self._btn_region_clear.setToolTip("Сбросить выделенную область (переводить весь экран)")
        self._btn_region_clear.clicked.connect(self._clear_region)

        mon_row.addWidget(mon_lbl)
        mon_row.addWidget(self._mon_combo, 1)
        mon_row.addWidget(self._btn_region)
        mon_row.addWidget(self._btn_region_clear)
        cc.addLayout(mon_row)

        self._region_hint = QLabel("Область: весь экран")
        self._region_hint.setObjectName("HintLbl")
        cc.addWidget(self._region_hint)
        main.addWidget(ctrl_card)

        # Card 3: Visual style & blending
        vis_card = QFrame()
        vis_card.setObjectName("Card")
        vc = QVBoxLayout(vis_card)
        vc.setContentsMargins(14, 12, 14, 12)
        vc.setSpacing(9)
        sec3 = QLabel("Внешний вид и плавность")
        sec3.setObjectName("SectionLbl")
        vc.addWidget(sec3)

        style_row = QHBoxLayout()
        style_lbl = QLabel("Встраивание:")
        self._blend_combo = QComboBox()
        self._blend_combo.addItem("✨ Незаметное слияние (градиент + цвет оригинала)", "seamless")
        self._blend_combo.addItem("🔲 Высокий контраст", "contrast")
        self._blend_combo.addItem("💬 Тёмная полупрозрачная подложка", "subtitle")
        self._blend_combo.currentIndexChanged.connect(self._on_visual_changed)
        style_row.addWidget(style_lbl)
        style_row.addWidget(self._blend_combo, 1)
        vc.addLayout(style_row)

        sliders_row = QHBoxLayout()
        sliders_row.setSpacing(14)
        alpha_col = QVBoxLayout()
        self._alpha_lbl = QLabel("Плотность фона: 96%")
        self._alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self._alpha_slider.setRange(150, 255)
        self._alpha_slider.valueChanged.connect(self._on_visual_changed)
        alpha_col.addWidget(self._alpha_lbl)
        alpha_col.addWidget(self._alpha_slider)

        font_col = QVBoxLayout()
        self._font_lbl = QLabel("Поправка шрифта: 0 px")
        self._font_slider = QSlider(Qt.Orientation.Horizontal)
        self._font_slider.setRange(-3, 6)
        self._font_slider.valueChanged.connect(self._on_visual_changed)
        font_col.addWidget(self._font_lbl)
        font_col.addWidget(self._font_slider)

        sliders_row.addLayout(alpha_col, 1)
        sliders_row.addLayout(font_col, 1)
        vc.addLayout(sliders_row)

        sub_row = QHBoxLayout()
        sub_lbl = QLabel("Субтитры:")
        self._sub_mode_combo = QComboBox()
        self._sub_mode_combo.addItem("⚡ Авто-турбо (сам ускоряет полосу снизу)", "auto")
        self._sub_mode_combo.addItem("🚀 Всегда снизу (макс. скорость скана)", "always")
        self._sub_mode_combo.addItem("🖥 Обычный (весь экран / 3D)", "off")
        self._sub_mode_combo.currentIndexChanged.connect(self._on_visual_changed)
        sub_row.addWidget(sub_lbl)
        sub_row.addWidget(self._sub_mode_combo, 1)
        vc.addLayout(sub_row)

        toggles_row = QHBoxLayout()
        self._chk_smooth = QCheckBox("Плавные переходы (fade-in / fade-out)")
        self._chk_smooth.stateChanged.connect(self._on_visual_changed)
        self._chk_hud = QCheckBox("Панель сверху экрана")
        self._chk_hud.stateChanged.connect(self._on_visual_changed)
        toggles_row.addWidget(self._chk_smooth)
        toggles_row.addWidget(self._chk_hud)
        vc.addLayout(toggles_row)
        main.addWidget(vis_card)

        # Card 4: Recent translated text log + Mini permanent storage
        hist_card = QFrame()
        hist_card.setObjectName("Card")
        hc = QVBoxLayout(hist_card)
        hc.setContentsMargins(14, 10, 14, 10)
        hc.setSpacing(6)
        hist_hdr = QHBoxLayout()
        hist_hdr.setSpacing(6)
        sec4 = QLabel("Переводы и память")
        sec4.setObjectName("SectionLbl")
        self._btn_pin_screen = QPushButton("📌 Запомнить")
        self._btn_pin_screen.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        self._btn_pin_screen.setToolTip("Сохранить все текущие переводы экрана в мини-хранилище (для меню/кнопок игр)")
        self._btn_pin_screen.setEnabled(False)
        self._btn_pin_screen.clicked.connect(self._pin_current_screen)

        self._btn_store = QPushButton("📦 Хранилище")
        self._btn_store.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        self._btn_store.setToolTip("Открыть мини-хранилище постоянных переводов")
        self._btn_store.clicked.connect(self._open_pinned_store)

        open_shots_btn = QPushButton("Скриншоты")
        open_shots_btn.setStyleSheet("padding: 3px 9px; font-size: 11px;")
        open_shots_btn.clicked.connect(self._open_screenshots_dir)
        hist_hdr.addWidget(sec4, 1)
        hist_hdr.addWidget(self._btn_pin_screen)
        hist_hdr.addWidget(self._btn_store)
        hist_hdr.addWidget(open_shots_btn)
        hc.addLayout(hist_hdr)

        self._history_list = QListWidget()
        self._history_list.setObjectName("HistoryList")
        self._history_list.setMaximumHeight(115)
        self._history_list.itemClicked.connect(self._copy_history_item)
        hc.addWidget(self._history_list)
        main.addWidget(hist_card)

        # Action bar
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self._btn_start_stop = QPushButton("▶ Запустить перевод")
        self._btn_start_stop.setObjectName("PrimaryBtn")
        self._btn_start_stop.clicked.connect(self._toggle_running)

        self._btn_pause = QPushButton("⏸ Пауза (F8)")
        self._btn_pause.setEnabled(False)
        self._btn_pause.clicked.connect(self._toggle_pause)

        self._btn_scan = QPushButton("↻ Скан (F9)")
        self._btn_scan.setEnabled(False)
        self._btn_scan.clicked.connect(self._trigger_scan)

        act_row.addWidget(self._btn_start_stop, 2)
        act_row.addWidget(self._btn_pause, 1)
        act_row.addWidget(self._btn_scan, 1)
        main.addLayout(act_row)

        hk = QLabel("Горячие клавиши в игре:  F6 Режим  •  F7 Скрин  •  F8 Пауза  •  F9 Скан  •  F11 Экран")
        hk.setObjectName("HintLbl")
        hk.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main.addWidget(hk)

    def _populate_monitors(self) -> None:
        self._mon_combo.blockSignals(True)
        self._mon_combo.clear()
        self._mon_combo.addItem("Авто (активное окно)", "auto")
        for m in list_monitors():
            self._mon_combo.addItem(f"Монитор {m.index + 1} ({m.width}×{m.height})", str(m.index))
        self._mon_combo.blockSignals(False)

    def _sync_ui_from_cfg(self) -> None:
        for cb, val in [
            (self._src_combo, self._cfg.source_lang),
            (self._dst_combo, self._cfg.target_lang),
            (self._blend_combo, self._cfg.blend_mode),
        ]:
            cb.blockSignals(True)
            idx = cb.findData(val)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            cb.blockSignals(False)

        mon_val = "auto" if self._cfg.follow_active_monitor else str(self._cfg.monitor_index)
        self._mon_combo.blockSignals(True)
        midx = self._mon_combo.findData(mon_val)
        if midx >= 0:
            self._mon_combo.setCurrentIndex(midx)
        self._mon_combo.blockSignals(False)

        self._btn_dynamic.setChecked(not self._cfg.static_mode)
        self._btn_static.setChecked(self._cfg.static_mode)
        self._alpha_slider.blockSignals(True)
        self._alpha_slider.setValue(int(self._cfg.patch_alpha))
        self._alpha_slider.blockSignals(False)
        self._alpha_lbl.setText(f"Плотность фона: {round(self._cfg.patch_alpha * 100 / 255)}%")

        self._font_slider.blockSignals(True)
        self._font_slider.setValue(int(self._cfg.font_offset_px))
        self._font_slider.blockSignals(False)
        self._font_lbl.setText(f"Поправка шрифта: {self._cfg.font_offset_px:+d} px")

        self._chk_smooth.blockSignals(True)
        self._chk_smooth.setChecked(bool(self._cfg.smooth_transitions))
        self._chk_smooth.blockSignals(False)

        self._chk_hud.blockSignals(True)
        self._chk_hud.setChecked(bool(self._cfg.show_hud_bar))
        self._chk_hud.blockSignals(False)

        self._sub_mode_combo.blockSignals(True)
        sidx = self._sub_mode_combo.findData(self._cfg.subtitle_mode)
        if sidx >= 0:
            self._sub_mode_combo.setCurrentIndex(sidx)
        self._sub_mode_combo.blockSignals(False)
        self._refresh_store_badge()
        self._update_region_label()

    def _update_region_label(self) -> None:
        reg = self._cfg.scan_region_norm
        if reg is None:
            self._region_hint.setText("Область: весь экран (для ускорения можно выделить нужную зону)")
            self._btn_region_clear.setEnabled(False)
        else:
            self._region_hint.setText(
                f"Выбрана область: {reg[0]*100:.0f}%..{reg[2]*100:.0f}% по X, {reg[1]*100:.0f}%..{reg[3]*100:.0f}% по Y"
            )
            self._btn_region_clear.setEnabled(True)

    def _build_tray(self) -> None:
        self._tray = QSystemTrayIcon(self._app_icon, self)
        self._tray.setToolTip("ScreenTranslator AR")
        menu = QMenu()
        act_show = QAction("Открыть панель настроек", self)
        act_show.triggered.connect(self._show_and_raise)
        self._act_tray_toggle = QAction("Запустить перевод", self)
        self._act_tray_toggle.triggered.connect(self._toggle_running)
        act_pause = QAction("Пауза / Продолжить (F8)", self)
        act_pause.triggered.connect(self._toggle_pause)
        act_quit = QAction("Выход", self)
        act_quit.triggered.connect(self._quit_app)
        menu.addAction(act_show)
        menu.addSeparator()
        menu.addAction(self._act_tray_toggle)
        menu.addAction(act_pause)
        menu.addSeparator()
        menu.addAction(act_quit)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(
            lambda reason: self._show_and_raise()
            if reason == QSystemTrayIcon.ActivationReason.Trigger
            else None
        )
        self._tray.show()

    def _show_and_raise(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _on_language_changed(self) -> None:
        src = str(self._src_combo.currentData() or "auto")
        dst = str(self._dst_combo.currentData() or "ru")
        self._cfg.source_lang = src
        self._cfg.target_lang = dst
        self._persist_settings()
        if self._pipeline is not None:
            self._pipeline.update_languages(src, dst)

    def _swap_languages(self) -> None:
        src = str(self._src_combo.currentData() or "auto")
        dst = str(self._dst_combo.currentData() or "ru")
        if src == "auto":
            src = "en"
        self._cfg.source_lang = dst
        self._cfg.target_lang = src
        self._sync_ui_from_cfg()
        self._persist_settings()
        if self._pipeline is not None:
            self._pipeline.update_languages(dst, src)

    def _set_static_mode(self, static_mode: bool) -> None:
        self._cfg.static_mode = bool(static_mode)
        self._btn_dynamic.setChecked(not static_mode)
        self._btn_static.setChecked(static_mode)
        self._persist_settings()
        if self._pipeline is not None:
            self._pipeline.set_mode(static_mode)

    def _on_monitor_changed(self) -> None:
        spec = str(self._mon_combo.currentData() or "auto")
        self._cfg.follow_active_monitor = spec == "auto"
        if spec != "auto":
            try:
                self._cfg.monitor_index = int(spec)
            except ValueError:
                pass
        self._persist_settings()
        if self._pipeline is not None:
            self._pipeline.set_monitor_spec(spec)

    def _on_visual_changed(self) -> None:
        self._cfg.blend_mode = str(self._blend_combo.currentData() or "seamless")
        self._cfg.patch_alpha = int(self._alpha_slider.value())
        self._cfg.font_offset_px = int(self._font_slider.value())
        self._cfg.smooth_transitions = self._chk_smooth.isChecked()
        self._cfg.show_hud_bar = self._chk_hud.isChecked()
        self._cfg.subtitle_mode = str(self._sub_mode_combo.currentData() or "auto")
        self._cfg.subtitle_turbo = self._cfg.subtitle_mode != "off"
        self._alpha_lbl.setText(f"Плотность фона: {round(self._cfg.patch_alpha * 100 / 255)}%")
        self._font_lbl.setText(f"Поправка шрифта: {self._cfg.font_offset_px:+d} px")
        self._persist_settings()
        if self._overlay is not None:
            self._overlay.set_visual_options(
                smooth_transitions=self._cfg.smooth_transitions,
                show_hud_bar=self._cfg.show_hud_bar,
            )
        if self._pipeline is not None:
            self._pipeline.apply_visual_settings(
                blend_mode=self._cfg.blend_mode,
                patch_alpha=self._cfg.patch_alpha,
                font_offset_px=self._cfg.font_offset_px,
                subtitle_mode=self._cfg.subtitle_mode,
            )

    def _start_region_select(self) -> None:
        screens = QApplication.screens()
        idx = min(max(0, self._cfg.monitor_index), max(0, len(screens) - 1))
        sc = screens[idx] if screens else QApplication.primaryScreen()
        self._region_selector = RegionSelectorOverlay(sc)
        self._region_selector.region_selected.connect(self._on_region_selected)
        self._region_selector.show()

    def _on_region_selected(self, norm_rect: object) -> None:
        if isinstance(norm_rect, tuple) and len(norm_rect) == 4:
            self._cfg.scan_region_norm = norm_rect
        self._update_region_label()
        if self._overlay is not None:
            self._overlay.set_visual_options(
                region_norm=self._cfg.scan_region_norm,
                clear_region=(self._cfg.scan_region_norm is None),
            )
        if self._pipeline is not None:
            self._pipeline.apply_visual_settings(
                scan_region_norm=self._cfg.scan_region_norm,
                clear_region=(self._cfg.scan_region_norm is None),
            )

    def _clear_region(self) -> None:
        self._cfg.scan_region_norm = None
        self._update_region_label()
        if self._overlay is not None:
            self._overlay.set_visual_options(clear_region=True)
        if self._pipeline is not None:
            self._pipeline.apply_visual_settings(clear_region=True)

    def _toggle_running(self) -> None:
        if self._running:
            self.stop_translation()
        else:
            self.start_translation()

    def start_translation(self) -> None:
        if self._running:
            return
        self._status_lbl.setText("● Загрузка OCR-моделей...")
        self._status_lbl.setStyleSheet("font-size: 12px; color: #F59E0B; font-weight: 600;")
        QApplication.processEvents()

        overlay = ArOverlayWindow(monitor_index=self._cfg.monitor_index)
        overlay.set_visual_options(
            smooth_transitions=self._cfg.smooth_transitions,
            show_hud_bar=self._cfg.show_hud_bar,
            region_norm=self._cfg.scan_region_norm,
        )
        pipeline = LiveTranslatorPipeline(
            config=self._cfg,
            on_update=self._on_pipeline_update,
            on_quit=self._on_hotkey_stop,
            on_screenshot=overlay.push_screenshot_to_clipboard,
            on_monitor_change=overlay.move_to_monitor,
            on_bug_report=overlay.prompt_bug_comment,
            ignore_hwnd=int(overlay.winId()),
        )
        overlay.move_to_monitor(pipeline.capture.monitor_index, pipeline.capture.current_monitor)
        overlay.show()
        pipeline.start()

        self._overlay = overlay
        self._pipeline = pipeline
        self._running = True
        self._paused = False
        self._btn_start_stop.setText("■ Остановить перевод")
        self._btn_start_stop.setObjectName("StopBtn")
        self._btn_start_stop.setStyle(self._btn_start_stop.style())
        self._act_tray_toggle.setText("Остановить перевод")
        self._btn_pause.setEnabled(True)
        self._btn_scan.setEnabled(True)
        self._btn_pin_screen.setEnabled(True)

    def _on_pipeline_update(self, signs, stats: PipelineStats) -> None:
        self._latest_stats = stats
        if self._overlay is not None:
            self._overlay.push_update(signs, stats)

    def _on_hotkey_stop(self) -> None:
        # F10 inside game stops overlay cleanly back to GUI / tray
        QTimer.singleShot(0, self.stop_translation)

    def stop_translation(self) -> None:
        if not self._running:
            return
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
        if self._overlay is not None:
            self._overlay.close()
            self._overlay.deleteLater()
            self._overlay = None
        self._running = False
        self._paused = False
        self._btn_start_stop.setText("▶ Запустить перевод")
        self._btn_start_stop.setObjectName("PrimaryBtn")
        self._btn_start_stop.setStyle(self._btn_start_stop.style())
        self._act_tray_toggle.setText("Запустить перевод")
        self._btn_pause.setText("⏸ Пауза (F8)")
        self._btn_pause.setEnabled(False)
        self._btn_scan.setEnabled(False)
        self._btn_pin_screen.setEnabled(False)
        self._status_lbl.setText("● Остановлен")
        self._status_lbl.setStyleSheet("font-size: 12px; color: #94A3B8; font-weight: 600;")

    def _toggle_pause(self) -> None:
        if self._pipeline is None:
            return
        self._paused = not self._paused
        self._pipeline.set_paused(self._paused)
        self._btn_pause.setText("▶ Продолжить (F8)" if self._paused else "⏸ Пауза (F8)")

    def _trigger_scan(self) -> None:
        if self._pipeline is not None:
            self._pipeline.trigger_scan()

    def _poll_status_and_history(self) -> None:
        if self._running and self._pipeline is not None:
            st = self._latest_stats
            if st.paused:
                self._status_lbl.setText("⏸ Пауза (нажмите F8 для возобновления)")
                self._status_lbl.setStyleSheet("font-size: 12px; color: #F59E0B; font-weight: 600;")
            else:
                mode_s = "Статика" if st.static_mode else f"3D-AR {st.fps:.0f} FPS"
                self._status_lbl.setText(
                    f"● Активен • {mode_s} • OCR {st.ocr_ms:.0f}ms • Знаков: {st.active_signs}"
                )
                self._status_lbl.setStyleSheet("font-size: 12px; color: #10B981; font-weight: 600;")

            hist = self._pipeline.get_recent_history()
            if hist != self._last_hist_snapshot:
                self._last_hist_snapshot = hist
                self._history_list.clear()
                for src, dst in hist[:20]:
                    item = QListWidgetItem(f"{dst}   ←   {src}")
                    item.setData(Qt.ItemDataRole.UserRole, dst)
                    item.setToolTip("Кликните, чтобы скопировать перевод")
                    self._history_list.addItem(item)

    def _copy_history_item(self, item: QListWidgetItem) -> None:
        txt = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(txt)
        self._status_lbl.setText("✓ Перевод скопирован в буфер обмена")

    def _refresh_store_badge(self) -> None:
        if self._pipeline is not None:
            n = len(self._pipeline.translator.list_mini_store_entries())
        else:
            tmp = GoogleTranslatorService(
                source_lang=self._cfg.source_lang,
                target_lang=self._cfg.target_lang,
                cache_path=self._cfg.cache_file,
                pinned_path=self._cfg.pinned_file,
                warmup=False,
            )
            n = len(tmp.list_mini_store_entries())
        self._btn_store.setText(f"📦 Хранилище ({n})" if n else "📦 Хранилище")

    def _pin_current_screen(self) -> None:
        if self._pipeline is None:
            return
        added = self._pipeline.pin_current_screen()
        self._refresh_store_badge()
        if added > 0:
            self._status_lbl.setText(f"📌 Сохранено фраз в хранилище: {added}")
            self._status_lbl.setStyleSheet("font-size: 12px; color: #10B981; font-weight: 600;")
        else:
            self._status_lbl.setText("На экране пока нет переведённых фраз для сохранения")

    def _open_pinned_store(self) -> None:
        tr = (
            self._pipeline.translator
            if self._pipeline is not None
            else GoogleTranslatorService(
                source_lang=self._cfg.source_lang,
                target_lang=self._cfg.target_lang,
                cache_path=self._cfg.cache_file,
                pinned_path=self._cfg.pinned_file,
                warmup=False,
            )
        )
        dlg = PinnedStoreDialog(tr, on_changed=self._refresh_store_badge, parent=self)
        dlg.exec()
        self._refresh_store_badge()

    def _open_screenshots_dir(self) -> None:
        shots = get_app_data_dir() / "screenshots"
        shots.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(shots))  # type: ignore[attr-defined]
        except Exception:
            subprocess.Popen(["explorer", str(shots)])

    def closeEvent(self, event) -> None:  # type: ignore[override]
        # Closing window hides to tray if tray is available and translation is running; otherwise exits cleanly
        if self._running and QSystemTrayIcon.isSystemTrayAvailable():
            event.ignore()
            self.hide()
            self._tray.showMessage(
                "ScreenTranslator AR",
                "Работает в фоновом режиме в трее. Двойной клик по значку откроет настройки.",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
        else:
            self._quit_app()
            event.accept()

    def _quit_app(self) -> None:
        self._persist_settings()
        self.stop_translation()
        self._tray.hide()
        QApplication.quit()
