from __future__ import annotations

import argparse
import ctypes
import logging
from pathlib import Path
import sys

import cv2

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from screen_translator_alt.config import AppConfig, get_app_data_dir
from screen_translator_alt.demo_3d import run_interactive_demo
from screen_translator_alt.overlay import ArOverlayWindow
from screen_translator_alt.pipeline import LiveTranslatorPipeline
from screen_translator_alt.ui import ScreenTranslatorWindow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ScreenTranslator AR — real-time 3D-perspective AR screen translator."
    )
    parser.add_argument("--demo", action="store_true", help="Run interactive 3D walk-around sign demo.")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Start overlay directly without the settings GUI window.",
    )
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Open settings GUI and immediately start translation.",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Start in Static on-demand mode (press F9 to translate screen, F8 to hide/show, F6 to switch mode).",
    )
    parser.add_argument("--source", default="auto", help="Source language code (default: auto).")
    parser.add_argument("--target", default="ru", help="Target language code (default: ru).")
    parser.add_argument(
        "--monitor",
        default="auto",
        help="Monitor index (0, 1, ...) or 'auto' to follow the active window monitor (default: auto).",
    )
    parser.add_argument("--fps", type=int, default=60, help="Tracking & overlay FPS (default: 60).")
    parser.add_argument(
        "--ocr-interval", type=float, default=0.04, help="Minimum seconds between background OCR scans."
    )
    parser.add_argument("--check-runtime", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--debug", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def main() -> int:
    cv2.setNumThreads(2)
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    mon_raw = str(args.monitor).strip().lower()
    follow_active = mon_raw == "auto"
    mon_idx = 0 if follow_active else int(mon_raw)
    data_dir = get_app_data_dir()

    cfg = AppConfig(
        source_lang=args.source,
        target_lang=args.target,
        monitor_index=mon_idx,
        follow_active_monitor=follow_active,
        target_fps=args.fps,
        ocr_interval_sec=args.ocr_interval,
        static_mode=args.static,
        cache_file=data_dir / "translation_cache.json",
    )

    if args.demo:
        run_interactive_demo(cfg)
        return 0

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ScreenTranslatorAR.Desktop.1")
    except Exception:
        pass

    app = QApplication(sys.argv)
    app.setApplicationName("ScreenTranslator AR")
    app.setFont(QFont("Segoe UI", 10))

    if args.check_runtime is not None:
        from screen_translator_alt.runtime_check import check_runtime
        return check_runtime(args.check_runtime)

    if not args.no_gui:
        app.setQuitOnLastWindowClosed(False)
        win = ScreenTranslatorWindow(cfg)
        win.show()
        if args.autostart:
            win.start_translation()
        return app.exec()

    overlay = ArOverlayWindow(monitor_index=cfg.monitor_index)
    overlay.set_visual_options(
        smooth_transitions=cfg.smooth_transitions, show_hud_bar=cfg.show_hud_bar,
    )
    pipeline = LiveTranslatorPipeline(
        config=cfg,
        on_update=overlay.push_update,
        on_quit=app.quit,
        on_screenshot=overlay.push_screenshot_to_clipboard,
        on_monitor_change=overlay.move_to_monitor,
        on_bug_report=None if getattr(sys, "frozen", False) else overlay.prompt_bug_comment,
        ignore_hwnd=int(overlay.winId()),
    )
    overlay.move_to_monitor(pipeline.capture.monitor_index, pipeline.capture.current_monitor)

    overlay.show()
    pipeline.start()
    try:
        return app.exec()
    finally:
        pipeline.stop()


if __name__ == "__main__":
    raise SystemExit(main())
