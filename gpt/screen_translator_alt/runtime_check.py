
"""Offline smoke test for the stand-alone Windows distribution."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtWidgets import QApplication

from .config import AppConfig, font_for_lang
from .ocr_engine import OcrEngine, cluster_lines_into_planes
from .overlay import ArOverlayWindow
from .pipeline import PipelineStats
from .renderer import SignRenderer
from .tracker import PerspectiveTracker
from .ui import ScreenTranslatorWindow


def check_runtime(report_path: Path) -> int:
    cfg = AppConfig(source_lang="ja", target_lang="ru")
    report = {"ok": False}
    try:
        main_window = ScreenTranslatorWindow(cfg)
        assert main_window.windowTitle() == "ScreenTranslator GPT"
        frame = Image.new("RGB", (960, 540), (25, 34, 46))
        phrase = "北の門は開いている"
        font = ImageFont.truetype(font_for_lang("ja"), 33)
        ImageDraw.Draw(frame).text((480, 463), phrase, font=font, anchor="mm", fill="white")
        bgr = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
        engine = OcrEngine(cfg)
        lines = engine.detect_turbo_band(bgr, (300, 540))
        assert any(line.text == phrase for line in lines), "The bundled Japanese OCR did not recognize the test subtitle"
        clusters = cluster_lines_into_planes(lines, bgr.shape[:2], cfg, frame_bgr=bgr)
        assert len(clusters) == 1
        rgba = SignRenderer(cfg).render_sign_rgba(bgr, clusters[0], ["Северные ворота открыты"])
        assert rgba[:, :, 3].max() == 255
        tracker = PerspectiveTracker(cfg, (960, 540))
        fid, _ = tracker.push_frame_and_update(bgr)
        tracker.apply_ocr_updates(fid, bgr, [(clusters[0], rgba, None)], owner="turbo")
        overlay = ArOverlayWindow()
        overlay.push_update(tracker.get_snapshot(), PipelineStats(active_signs=1))
        QApplication.processEvents()
        assert len(overlay._signs) == 1
        report = {"ok": True, "window": main_window.windowTitle(), "ocr": phrase, "overlay_blocks": 1}
    except Exception as exc:
        report["error"] = repr(exc)
    report_path.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1

