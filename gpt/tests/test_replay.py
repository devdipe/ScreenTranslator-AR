
"""Deterministic replay for fast subtitles, stale network replies and perspective tracking."""

from pathlib import Path
import os
import statistics
import sys
import tempfile
import threading
import time
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtWidgets import QApplication

from screen_translator_alt import pipeline
from screen_translator_alt.capture import MonitorInfo
from screen_translator_alt.config import AppConfig
from screen_translator_alt.ocr_engine import OcrLine, cluster_lines_into_planes
from screen_translator_alt.overlay import ArOverlayWindow
from screen_translator_alt.renderer import SignRenderer
from screen_translator_alt.tracker import PerspectiveTracker

WIDTH, HEIGHT = 1280, 720
PHRASES = [
    ("Wait here until I return", "Подожди здесь, пока я не вернусь"),
    ("The northern gate is open", "Северные ворота открыты"),
    ("Follow the lights down the hall", "Иди на свет по коридору"),
    ("Bring the map back to camp", "Принеси карту обратно в лагерь"),
    ("The bridge will collapse", "Мост рухнет"),
    ("We should leave this place", "Нам пора уходить"),
    ("Keep moving toward the tower", "Продолжай идти к башне"),
]
JAPANESE = [
    ("ここで待っていてください", "Подожди здесь"),
    ("北の門は開いている", "Северные ворота открыты"),
    ("光に向かって進んでください", "Иди на свет"),
    ("地図を持ってきてください", "Принеси карту"),
    ("橋が崩れる前に急いで", "Поторопись, пока мост не рухнул"),
    ("もう時間がない", "Времени больше нет"),
]
FONT = ImageFont.truetype("arial.ttf", 35)


def scene(phrase="", upper="", font=FONT):
    image = Image.new("RGB", (WIDTH, HEIGHT), (22, 32, 48))
    draw = ImageDraw.Draw(image)
    if phrase:
        draw.text((WIDTH // 2, 620), phrase, font=font, anchor="mm", fill=(250, 250, 248))
    if upper:
        draw.text((84, 140), upper, font=font, fill=(250, 250, 248))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


class ReplayCapture:
    def __init__(self, monitor_index=0):
        self.monitor_index = 0
        self.current_monitor = MonitorInfo(0, 0, 0, WIDTH, HEIGHT, True)
        self.monitors = [self.current_monitor]
        self.backend_name = "replay"
        self.size = (WIDTH, HEIGHT)
        self.frame = scene()
        self.last = None

    def grab_ex(self):
        frame = self.frame
        changed = frame is not self.last
        self.last = frame
        return frame, changed

    def close(self):
        pass


class ReplayHotkeys:
    elevation_blocked = False

    def check_foreground_elevation(self):
        pass

    def pressed(self, _):
        return False

    def stop(self):
        pass


def quad_and_overlay(frame, text, cfg, quad):
    line = OcrLine(np.asarray(quad, np.float32), text, 1.0)
    cluster = cluster_lines_into_planes([line], frame.shape[:2], cfg, frame_bgr=frame)[0]
    rgba = SignRenderer(cfg).render_sign_rgba(frame, cluster, ["Проверь мост"])
    return cluster, rgba


def test_perspective_and_disappearance():
    cfg = AppConfig(source_lang="en", target_lang="ru")
    quad = np.array([[410, 587], [872, 630], [852, 675], [399, 636]], dtype=np.float32)
    planar = scene("Check the bridge for damage")
    initial = np.array([[391, 597], [890, 597], [890, 645], [391, 645]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(initial, quad)
    warped = cv2.warpPerspective(planar, H, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    cluster, rgba = quad_and_overlay(warped, "Check the bridge for damage", cfg, quad)
    tracker = PerspectiveTracker(cfg, (WIDTH, HEIGHT))
    fid, _ = tracker.push_frame_and_update(warped)
    tracker.apply_ocr_updates(fid, warped, [(cluster, rgba, None)])
    initial_quad = tracker.get_snapshot()[0].screen_quad.copy()
    errors = []
    for i in range(1, 18):
        delta = np.float32([[1.0, 0.012 * i, -2.5 * i], [-0.001 * i, 1.0, 0.45 * i], [0, 0, 1]])
        next_frame = cv2.warpPerspective(warped, delta, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
        _, signs = tracker.push_frame_and_update(next_frame)
        assert signs, f"Lost perspective at frame {i}"
        expected = cv2.perspectiveTransform(initial_quad[None], delta)[0]
        errors.append(float(np.linalg.norm(signs[0].screen_quad - expected, axis=1).mean()))
    assert max(errors) < 5, errors
    blank = scene()
    for _ in range(8):
        _, signs = tracker.push_frame_and_update(blank)
    assert not signs
    print(f"Perspective: mean {statistics.mean(errors):.2f} px, max {max(errors):.2f} px")


def replay_subtitles(app, *, language="en", duration=0.25):
    phrases = JAPANESE[:-1] if language == "ja" else PHRASES
    cold = JAPANESE[-1][0] if language == "ja" else "There is no time to wait"
    font = ImageFont.truetype(r"C:\Windows\Fonts\YuGothM.ttc", 35) if language == "ja" else FONT
    with tempfile.TemporaryDirectory() as tmp:
        cfg = AppConfig(
            source_lang=language, target_lang="ru", follow_active_monitor=False,
            subtitle_mode="always", show_hud_bar=False,
            cache_file=Path(tmp) / "cache.json", pinned_file=Path(tmp) / "pinned.json",
        )
        window = ArOverlayWindow()
        window.set_visual_options(show_hud_bar=False)
        window._configure_win32_window = lambda: None
        window.show()
        with patch.object(pipeline, "ScreenCapture", ReplayCapture), patch.object(pipeline, "HotkeyPoller", ReplayHotkeys), patch.object(pipeline.GoogleTranslatorService, "_warmup_connection", lambda self: None):
            live = pipeline.LiveTranslatorPipeline(cfg, window.push_update, lambda: None)
        live.translator.pin_many(phrases)
        if language == "ja":
            live.ocr._ensure_turbo_ocr()
        started_remote = threading.Event()
        returned_remote = threading.Event()

        def remote(queries):
            matches = [cold.casefold() in item.casefold() for item in queries]
            if any(matches):
                started_remote.set()
                time.sleep(0.72)
                returned_remote.set()
            return ["Устаревшая реплика" if match else None for match in matches]

        live.translator._translate_batch_remote = remote
        timings = []
        def step(duration, expected="", upper="", *, measure=True):
            frame = scene(expected, upper, font)
            start = time.perf_counter()
            live.capture.frame = frame
            first = None
            positions = []
            while time.perf_counter() - start < duration:
                app.processEvents()
                overlay = [s for s in window._signs if float(s.screen_quad[:, 1].mean()) > 0.72 * HEIGHT]
                assert all(s.signature.casefold() != cold.casefold() for s in overlay), "Stale network reply appeared"
                hits = [s for s in overlay if s.signature.casefold() == expected.casefold()]
                if expected and hits:
                    if first is None:
                        first = 1000 * (time.perf_counter() - start)
                    positions.append(hits[0].screen_quad.copy())
                if expected and first is not None:
                    assert hits, "A visible subtitle blinked while its source was still on screen"
                if not expected and not overlay and first is None:
                    first = 1000 * (time.perf_counter() - start)
                time.sleep(0.002)
            if expected and expected != cold:
                assert first is not None, (expected, [s.signature for s in window._signs])
                assert all(np.array_equal(positions[0], p) for p in positions), "Stationary subtitle moved"
                if measure:
                    timings.append(first)
            if not expected:
                assert first is not None, "Subtitle remained over blank screen"
            return first

        try:
            upper_text = phrases[1][0] if language == "ja" else phrases[0][0]
            live.capture.frame = scene(upper=upper_text, font=font)
            live.start()
            step(1.8 if language == "ja" else 0.75, upper=upper_text)
            assert any(float(s.screen_quad[:, 1].mean()) < 0.5 * HEIGHT for s in window._signs), "Full-screen OCR missed upper UI"
            step(0.55 if language == "ja" else duration, cold)
            assert started_remote.is_set(), ("Cold test line did not reach the translation queue", live._last_ocr_diag)
            for source, _ in phrases[1:]:
                step(duration, source)
            assert returned_remote.is_set()
            blank_ms = step(0.2)
            repeat_ms = step(0.65, phrases[1][0], measure=False)
            assert live.translator.list_pinned()
            print(f"Fast subtitles ({language}, {duration * 1000:.0f} ms): {len(timings)} hits, median {statistics.median(timings):.1f} ms, "
                  f"max {max(timings):.1f} ms, blank cleared in {blank_ms:.1f} ms, repeat {repeat_ms:.1f} ms, stationary drift 0 px")
        finally:
            live.stop()
            window.close()
            app.processEvents()


def test_fast_english_subtitles():
    app = QApplication.instance() or QApplication([])
    replay_subtitles(app)


def test_fast_japanese_subtitles():
    app = QApplication.instance() or QApplication([])
    replay_subtitles(app, language="ja", duration=0.48)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    test_perspective_and_disappearance()
    test_fast_english_subtitles()
    test_fast_japanese_subtitles()
