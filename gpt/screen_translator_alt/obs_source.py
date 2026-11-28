"""Local OBS Browser Source backed by the translator's frames and overlay."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from secrets import token_urlsafe
import threading
import time
from typing import Callable, Sequence

import mss
import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QPolygonF, QTransform

from .capture import list_monitors
from .tracker import TrackedSign

log = logging.getLogger(__name__)

_PAGE = """<!doctype html>
<meta charset="utf-8">
<title>ScreenTranslator OBS</title>
<style>
html, body { margin: 0; width: 100%; height: 100%; overflow: hidden; background: transparent; }
canvas { display: block; width: 100%; height: 100%; object-fit: contain; }
#status { position: absolute; inset: 0; align-content: center; text-align: center;
          background: #12171d; color: #eee; font: 22px system-ui, sans-serif; }
</style>
<canvas></canvas>
<div id="status" hidden>Ожидание кадров от ScreenTranslator</div>
<script>
const canvas = document.querySelector('canvas');
const painter = canvas.getContext('2d');
const statusPanel = document.getElementById('status');
const gameMode = location.pathname.endsWith('/game');
statusPanel.hidden = !gameMode;
let version = '';
let lastFrameAt = -Infinity;
function clearFrame() {
    if (version) painter.clearRect(0, 0, canvas.width, canvas.height);
    version = '';
}
function reportMissingFrame() {
    if (gameMode && performance.now() - lastFrameAt < 1250) return;
    clearFrame();
    statusPanel.hidden = !gameMode;
}
async function nextFrame() {
    const started = performance.now();
    let delay = 1000 / 30;
    try {
        const response = await fetch(location.pathname + '/frame', {
            cache: 'no-store',
            headers: version ? {'If-None-Match': version} : {},
        });
        if (response.status === 204) {
            reportMissingFrame();
            delay = 125;
        } else if (response.status === 304) {
            lastFrameAt = performance.now();
        } else {
            if (!response.ok) throw new Error('Frame unavailable');
            const bitmap = await createImageBitmap(await response.blob());
            if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
                canvas.width = bitmap.width;
                canvas.height = bitmap.height;
            }
            painter.globalCompositeOperation = 'copy';
            painter.drawImage(bitmap, 0, 0);
            bitmap.close();
            version = response.headers.get('ETag') || '';
            lastFrameAt = performance.now();
            statusPanel.hidden = true;
        }
    } catch (_) {
        reportMissingFrame();
        delay = 125;
    }
    setTimeout(nextFrame, Math.max(1, delay - (performance.now() - started)));
}
nextFrame();
</script>
""".encode("utf-8")


@dataclass
class _EncodedFrame:
    source: np.ndarray | None
    overlays: tuple[tuple[int, np.ndarray, bytes], ...]
    size: tuple[int, int]
    tag: str
    payload: bytes

    def matches(self, source, overlays, size) -> bool:
        return (
            self.source is source and self.size == size and len(self.overlays) == len(overlays)
            and all(a_id == b_id and a_rgba is b_rgba and a_quad == b_quad
                    for (a_id, a_rgba, a_quad), (b_id, b_rgba, b_quad) in zip(self.overlays, overlays))
        )


def _draw_frame(frame: np.ndarray, signs: Sequence[TrackedSign], overlay_only: bool) -> bytes:
    h, w = frame.shape[:2]
    canvas = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    try:
        if not overlay_only:
            bgr = np.ascontiguousarray(frame)
            screen = QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888)
            painter.drawImage(0, 0, screen)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        for sign in signs:
            rgba = sign.overlay_rgba
            if rgba is None:
                continue
            pixels = np.ascontiguousarray(rgba)
            sh, sw = pixels.shape[:2]
            src = QPolygonF([QPointF(0, 0), QPointF(sw, 0), QPointF(sw, sh), QPointF(0, sh)])
            dst = QPolygonF([QPointF(float(x), float(y)) for x, y in sign.screen_quad])
            transform = QTransform()
            if QTransform.quadToQuad(src, dst, transform):
                sprite = QImage(pixels.data, sw, sh, pixels.strides[0], QImage.Format.Format_RGBA8888)
                painter.setTransform(transform)
                painter.drawImage(0, 0, sprite)
    finally:
        painter.end()

    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not canvas.save(buffer, "PNG" if overlay_only else "JPG", 83):
        raise RuntimeError("Could not encode the OBS frame")
    return bytes(buffer.data())


class ObsDesktopCapture:
    """Capture the selected desktop on demand while translation is stopped."""

    def __init__(self, monitor_index: Callable[[], int]) -> None:
        self._monitor_index = monitor_index
        self._last_frame: np.ndarray | None = None
        self._retry_at = 0.0

    def __call__(self) -> np.ndarray | None:
        now = time.perf_counter()
        if now < self._retry_at:
            return self._last_frame
        self._retry_at = now + 1.0 / 24
        try:
            monitors = list_monitors()
            monitor = monitors[min(max(0, self._monitor_index()), len(monitors) - 1)]
            with mss.MSS() as capture:
                raw = np.asarray(capture.grab((monitor.left, monitor.top, monitor.right, monitor.bottom)))
                self._last_frame = raw[:, :, :3].copy()
        except (OSError, IndexError, mss.exception.ScreenShotError):
            self._last_frame = None
            self._retry_at = now + 0.5
        return self._last_frame


class ObsSource:
    """Serve requested frames on loopback independently of any QWidget."""

    def __init__(
        self,
        fetch_frame: Callable[[], tuple[np.ndarray | None, Sequence[TrackedSign]]],
        settings_path: Path,
        *,
        idle_capture: Callable[[], np.ndarray | None] | None = None,
    ) -> None:
        self._fetch_frame = fetch_frame
        self._idle_capture = idle_capture
        self._token = token_urlsafe(24)
        port = 0
        try:
            saved = json.loads(settings_path.read_text(encoding="utf-8"))
            token = saved["token"]
            saved_port = saved["port"]
            if (
                isinstance(token, str) and len(token) >= 24 and all(c.isascii() and (c.isalnum() or c in "-_") for c in token)
                and isinstance(saved_port, int) and 1024 <= saved_port < 65536
            ):
                self._token, port = token, saved_port
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass

        self._lock = threading.Lock()
        self._cached: dict[str, _EncodedFrame] = {}
        self._tag_prefix = token_urlsafe(8)
        self._sequence = 0
        self._closed = False
        source = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                self.request.settimeout(3.0)
                super().setup()

            def handle(self) -> None:
                try:
                    super().handle()
                except ConnectionError:
                    # Changing OBS scenes can abort an idle keep-alive request.
                    self.close_connection = True

            def log_message(self, *args) -> None:
                pass

            def _reply(self, status: int, payload: bytes = b"", content_type: str = "", tag: str = "") -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Content-Type-Options", "nosniff")
                if content_type:
                    self.send_header("Content-Type", content_type)
                if tag:
                    self.send_header("ETag", tag)
                self.end_headers()
                if payload:
                    self.wfile.write(payload)

            def do_GET(self) -> None:
                try:
                    prefix = f"/{source._token}/"
                    mode, separator, action = self.path.removeprefix(prefix).partition("/")
                    if not self.path.startswith(prefix) or mode not in ("game", "overlay"):
                        self._reply(404)
                    elif not separator:
                        self._reply(200, _PAGE, "text/html; charset=utf-8")
                    elif action != "frame":
                        self._reply(404)
                    else:
                        encoded = source._frame(mode)
                        if encoded is None:
                            self._reply(204)
                        elif self.headers.get("If-None-Match") == encoded.tag:
                            self._reply(304, tag=encoded.tag)
                        else:
                            kind = "image/png" if mode == "overlay" else "image/jpeg"
                            self._reply(200, encoded.payload, kind, encoded.tag)
                except OSError:
                    self.close_connection = True
                except Exception:
                    log.exception("OBS frame failed")
                    self._reply(503)

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        try:
            if not port:
                settings_path.write_text(
                    json.dumps({"token": self._token, "port": self._server.server_port}) + "\n",
                    encoding="utf-8",
                )
        except OSError:
            self._server.server_close()
            raise

        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.1},
            name="OBS-Browser-Source", daemon=True,
        )
        self._thread.start()

    def url(self, *, overlay_only: bool = False) -> str:
        mode = "overlay" if overlay_only else "game"
        return f"http://127.0.0.1:{self._server.server_port}/{self._token}/{mode}"

    def _frame(self, mode: str) -> _EncodedFrame | None:
        with self._lock:
            if self._closed:
                return None
            frame, signs = self._fetch_frame()
            if frame is None and mode == "game" and self._idle_capture is not None:
                frame = self._idle_capture()
            if frame is None or (mode == "overlay" and not signs):
                self._cached.pop(mode, None)
                return None
            overlay_only = mode == "overlay"
            source = None if overlay_only else frame
            overlays = tuple((s.sign_id, s.overlay_rgba, s.screen_quad.tobytes()) for s in signs if s.overlay_rgba is not None)
            size = frame.shape[:2]
            cached = self._cached.get(mode)
            if cached is not None and cached.matches(source, overlays, size):
                return cached
            self._sequence += 1
            tag = f'"{self._tag_prefix}-{self._sequence}"'
            payload = _draw_frame(frame, signs, overlay_only)
            encoded = _EncodedFrame(source, overlays, size, tag, payload)
            self._cached[mode] = encoded
            return encoded

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cached.clear()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=1)

