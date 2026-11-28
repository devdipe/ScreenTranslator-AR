"""Verify that OBS receives new frames while translator panels are hidden."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from unittest.mock import patch

from test_replay import QApplication, np

from PySide6.QtGui import QImage
from screen_translator_alt.config import AppConfig
from screen_translator_alt.tracker import TrackedSign
from screen_translator_alt.ui import ScreenTranslatorWindow


def read(url, tag=None):
    headers = {"If-None-Match": tag} if tag else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=2) as result:
            return result.status, result.headers, result.read()
    except urllib.error.HTTPError as exc:
        if exc.code not in (304, 404):
            raise
        with exc:
            return exc.code, exc.headers, exc.read()


class ObsSourceTests(unittest.TestCase):
    def test_output_survives_minimize_close_to_tray_and_restart(self):
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp)
            with patch("screen_translator_alt.ui.get_app_data_dir", return_value=settings), \
                    patch("screen_translator_alt.ui.load_user_settings", return_value={}):
                window = ScreenTranslatorWindow(AppConfig(cache_file=settings / "cache.json"))

            rgba = np.zeros((20, 32, 4), dtype=np.uint8)
            rgba[:, :, :] = (235, 22, 12, 192)
            canon = np.float32([[0, 0], [32, 0], [32, 20], [0, 20]])
            sign = TrackedSign(
                sign_id=1, signature="hello", canon_w=32, canon_h=20, canon_quad=canon,
                overlay_rgba=rgba, pts_canon=np.zeros((0, 1, 2)), pts_curr_tk=np.zeros((0, 1, 2)),
                H_curr=np.eye(3), screen_quad=canon + [45, 25], init_area=640,
            )

            class CaptureStub:
                frame = np.full((120, 180, 3), (45, 155, 32), dtype=np.uint8)
                signs = [sign]

                def get_latest_frame_and_signs(self):
                    return self.frame, self.signs

                def get_recent_history(self):
                    return []

            window._pipeline = capture = CaptureStub()
            window._running = True
            idle_frame = np.full((120, 180, 3), (14, 140, 220), dtype=np.uint8)
            with patch("screen_translator_alt.ui.ObsDesktopCapture", return_value=lambda: idle_frame):
                source = window._start_obs_source()
            url = source.url()
            alpha_url = source.url(overlay_only=True)
            try:
                window.show()
                app.processEvents()
                self.assertEqual(read(url)[0], 200)
                status, headers, payload = read(url + "/frame")
                self.assertEqual(status, 200)
                first = QImage.fromData(payload)
                self.assertGreater(first.pixelColor(2, 2).green(), 140)

                window.showMinimized()
                app.processEvents()
                self.assertTrue(window.isMinimized())
                capture.frame = np.full((120, 180, 3), (12, 40, 210), dtype=np.uint8)
                status, newer, payload = read(url + "/frame", headers["ETag"])
                self.assertEqual(status, 200)
                self.assertGreater(QImage.fromData(payload).pixelColor(2, 2).red(), 185)

                with patch("screen_translator_alt.ui.QSystemTrayIcon.isSystemTrayAvailable", return_value=True):
                    window.close()
                self.assertTrue(window.isHidden())
                self.assertEqual(read(url + "/frame", newer["ETag"])[0], 304)

                alpha_status, alpha_headers, payload = read(alpha_url + "/frame")
                self.assertEqual(alpha_status, 200)
                cutout = QImage.fromData(payload)
                self.assertEqual(cutout.pixelColor(2, 2).alpha(), 0)
                self.assertEqual(cutout.pixelColor(55, 34).alpha(), 192)
                capture.signs = [replace(sign, screen_quad=sign.screen_quad + [20, 20])]
                capture.frame = np.zeros((120, 180, 3), dtype=np.uint8)
                alpha_status, new_alpha, payload = read(alpha_url + "/frame", alpha_headers["ETag"])
                self.assertEqual(alpha_status, 200)
                self.assertEqual(QImage.fromData(payload).pixelColor(70, 53).alpha(), 192)
                capture.frame = capture.frame.copy()
                self.assertEqual(read(alpha_url + "/frame", new_alpha["ETag"])[0], 304)
                capture.signs = []
                self.assertEqual(read(alpha_url + "/frame")[0], 204)

                address = urlsplit(url)
                self.assertEqual(read(f"{address.scheme}://{address.netloc}/missing/game/frame")[0], 404)
                window._running = False
                status, _, payload = read(url + "/frame")
                self.assertEqual(status, 200)
                self.assertGreater(QImage.fromData(payload).pixelColor(2, 2).red(), 180)
                self.assertEqual(read(alpha_url + "/frame")[0], 204)
                window._obs_source.close()
                window._obs_source = None
                with patch("screen_translator_alt.ui.ObsDesktopCapture", return_value=lambda: idle_frame):
                    window._resume_obs_source()
                self.assertEqual(window._obs_source.url(), url)
                self.assertEqual(read(url + "/frame")[0], 200)
                window._running = True
                self.assertEqual(read(url + "/frame")[0], 200)
            finally:
                if window._obs_source is not None:
                    window._obs_source.close()
                window.deleteLater()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()

