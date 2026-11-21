from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from screen_translator.config import AppConfig
from screen_translator.demo_3d import run_interactive_demo
from screen_translator.overlay import ArOverlayWindow
from screen_translator.pipeline import LiveTranslatorPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic 3D-perspective AR screen translator with Google Translate."
    )
    parser.add_argument("--demo", action="store_true", help="Run interactive 3D walk-around sign demo.")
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
        "--ocr-interval", type=float, default=0.08, help="Seconds between background OCR scans."
    )
    parser.add_argument("--debug", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    mon_raw = str(args.monitor).strip().lower()
    follow_active = mon_raw == "auto"
    mon_idx = 0 if follow_active else int(mon_raw)

    cfg = AppConfig(
        source_lang=args.source,
        target_lang=args.target,
        monitor_index=mon_idx,
        follow_active_monitor=follow_active,
        target_fps=args.fps,
        ocr_interval_sec=args.ocr_interval,
        static_mode=args.static,
        cache_file=Path(__file__).resolve().parent / "translation_cache.json",
    )

    if args.demo:
        run_interactive_demo(cfg)
        return 0

    app = QApplication(sys.argv)
    overlay = ArOverlayWindow(monitor_index=cfg.monitor_index)

    pipeline = LiveTranslatorPipeline(
        config=cfg,
        on_update=overlay.push_update,
        on_quit=app.quit,
        on_screenshot=overlay.push_screenshot_to_clipboard,
        on_monitor_change=overlay.move_to_monitor,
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
