from __future__ import annotations

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import logging
import re
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

_MONITOR_DEFAULTTONEAREST = 2
_DTT_PHYSICAL_RECT_RE = re.compile(
    r"Device\[(\d+)\]\s+Output\[(\d+)\]:\s+Res:\((\d+),\s*(\d+)\)\s+Rot:(\d+)\s+Primary:(True|False)"
)


@dataclass
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool
    device_name: str = ""

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.width, self.height)


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


def list_monitors() -> List[MonitorInfo]:
    """Enumerate all connected physical monitors reliably (primary first, then left-to-right)."""
    found: List[MonitorInfo] = []
    try:
        user32 = ctypes.windll.user32
        MONITORENUMPROC = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )

        def _cb(hmon, _hdc, _lprect, _lparam):
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                r = mi.rcMonitor
                found.append(
                    MonitorInfo(
                        index=len(found),
                        left=int(r.left),
                        top=int(r.top),
                        width=int(r.right - r.left),
                        height=int(r.bottom - r.top),
                        is_primary=bool(mi.dwFlags & 1),
                        device_name=str(mi.szDevice),
                    )
                )
            return True

        cb_ref = MONITORENUMPROC(_cb)
        user32.EnumDisplayMonitors(None, None, cb_ref, 0)
    except Exception as exc:
        log.debug("EnumDisplayMonitors failed: %s", exc)

    if not found:
        try:
            import mss  # type: ignore

            with mss.MSS() as sct:
                for m in sct.monitors[1:]:
                    found.append(
                        MonitorInfo(
                            index=len(found),
                            left=int(m["left"]),
                            top=int(m["top"]),
                            width=int(m["width"]),
                            height=int(m["height"]),
                            is_primary=bool(m.get("is_primary", len(found) == 0)),
                            device_name=str(m.get("name", "")),
                        )
                    )
        except Exception as exc:
            log.debug("mss monitor enum fallback failed: %s", exc)

    if not found:
        found.append(MonitorInfo(0, 0, 0, 1920, 1080, True, ""))

    found.sort(key=lambda m: (not m.is_primary, m.left, m.top))
    for i, m in enumerate(found):
        m.index = i
    return found


def get_active_monitor_index(
    monitors: Optional[List[MonitorInfo]] = None,
    ignore_hwnd: Optional[int] = None,
) -> int:
    """Return index of monitor containing the active foreground window (or cursor)."""
    mons = monitors if monitors is not None else list_monitors()
    if len(mons) <= 1:
        return 0
    try:
        user32 = ctypes.windll.user32
        hmon = None
        fg = user32.GetForegroundWindow()
        if fg and (ignore_hwnd is None or int(fg) != int(ignore_hwnd)):
            # Use cursor or window center if foreground window is valid and visible
            rect = wintypes.RECT()
            if user32.GetWindowRect(fg, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w > 40 and h > 40:
                    hmon = user32.MonitorFromWindow(fg, _MONITOR_DEFAULTTONEAREST)
        if not hmon:
            pt = wintypes.POINT()
            if user32.GetCursorPos(ctypes.byref(pt)):
                hmon = user32.MonitorFromPoint(pt, _MONITOR_DEFAULTTONEAREST)
        if hmon:
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                r = mi.rcMonitor
                for m in mons:
                    if m.left == r.left and m.top == r.top and m.width == (r.right - r.left):
                        return m.index
                cx = 0.5 * (r.left + r.right)
                cy = 0.5 * (r.top + r.bottom)
                for m in mons:
                    if m.left <= cx <= m.right and m.top <= cy <= m.bottom:
                        return m.index
    except Exception:
        pass
    return 0


class ScreenCapture:
    """Fast Windows screen capture across ANY monitor using DXGI (dxcam) with exact MSS fallback."""

    def __init__(self, monitor_index: int = 0) -> None:
        self.monitor_index = monitor_index
        self.monitors: List[MonitorInfo] = list_monitors()
        self.current_monitor: MonitorInfo = self.monitors[0]
        self.backend_name = "none"
        self._dxcam = None
        self._mss = None
        self._mss_monitor = None
        self._last_frame: Optional[np.ndarray] = None
        self._size: Tuple[int, int] = (1920, 1080)
        self.set_monitor(monitor_index)

    def set_monitor(self, monitor_index: int) -> MonitorInfo:
        """Switch capture cleanly to any monitor index in self.monitors."""
        self.close()
        self.monitors = list_monitors()
        idx = max(0, min(int(monitor_index), len(self.monitors) - 1))
        self.monitor_index = idx
        self.current_monitor = self.monitors[idx]
        self._last_frame = None
        self._size = (self.current_monitor.width, self.current_monitor.height)
        self._init_backend()
        return self.current_monitor

    def _find_matching_dxcam(self, target: MonitorInfo):
        try:
            import dxcam  # type: ignore

            info_str = ""
            try:
                info_str = str(dxcam.output_info())
            except Exception:
                info_str = ""

            candidates: List[Tuple[int, int, bool, Tuple[int, int]]] = []
            for line in info_str.splitlines():
                m = _DTT_PHYSICAL_RECT_RE.search(line)
                if m:
                    dev_i = int(m.group(1))
                    out_i = int(m.group(2))
                    rw = int(m.group(3))
                    rh = int(m.group(4))
                    prim = m.group(6) == "True"
                    if (rw, rh) == (target.width, target.height):
                        score_match = prim == target.is_primary
                        candidates.append((dev_i, out_i, score_match, (rw, rh)))

            # Prefer matching primary flag first, else scan (dev, out) when resolution is unique
            candidates.sort(key=lambda c: (not c[2], c[0], c[1]))
            if not candidates and target.is_primary:
                candidates = [(0, 0, True, (target.width, target.height)), (1, 0, True, (target.width, target.height))]

            # If multiple monitors share exact resolution and exact primary didn't disambiguate, check mss bounds safely
            same_res_non_primary = sum(1 for c in candidates if not c[2]) > 1 and not target.is_primary
            if same_res_non_primary:
                # mss captures exact Windows virtual desktop coordinates (zero wrong-monitor ambiguity!)
                return None, None

            for dev_i, out_i, _, _ in candidates:
                try:
                    cam = dxcam.create(
                        device_idx=dev_i,
                        output_idx=out_i,
                        output_color="BGR",
                    )
                    if cam.width == target.width and cam.height == target.height:
                        frame = cam.grab()
                        return cam, (dev_i, frame)
                    cam.release()
                except Exception as exc:
                    log.debug("dxcam dev=%d out=%d unavailable: %s", dev_i, out_i, exc)
        except Exception as exc:
            log.debug("dxcam unavailable: %s", exc)
        return None, None

    def _init_backend(self) -> None:
        target = self.current_monitor
        cam, meta = self._find_matching_dxcam(target)
        if cam is not None and meta is not None:
            dev_i, frame = meta
            self._dxcam = cam
            self.backend_name = f"dxcam(dev={dev_i},scr={target.index + 1})"
            self._size = (cam.width, cam.height)
            if frame is not None:
                self._last_frame = frame
            log.info("Initialized %s (%dx%d @ %d,%d)", self.backend_name, *self._size, target.left, target.top)
            return

        self._init_mss_only()

    def _init_mss_only(self) -> None:
        import mss  # type: ignore

        target = self.current_monitor
        sct = mss.MSS()
        self._mss = sct
        self._mss_monitor = {
            "left": int(target.left),
            "top": int(target.top),
            "width": int(target.width),
            "height": int(target.height),
        }
        self._size = (target.width, target.height)
        self.backend_name = f"mss(scr={target.index + 1})"
        log.info("Initialized %s (%dx%d @ %d,%d)", self.backend_name, *self._size, target.left, target.top)

    @property
    def size(self) -> Tuple[int, int]:
        return self._size

    def grab(self) -> Optional[np.ndarray]:
        frame, _ = self.grab_ex()
        return frame

    def grab_ex(self) -> Tuple[Optional[np.ndarray], bool]:
        """Return (BGR frame, is_new_frame)."""
        if self._dxcam is not None:
            try:
                frame = self._dxcam.grab()
                if frame is not None:
                    self._last_frame = frame
                    return frame, True
                return self._last_frame, False
            except Exception as exc:
                log.warning("dxcam grab failed (%s), switching to mss", exc)
                self._dxcam = None
                self._init_mss_only()

        if self._mss is not None and self._mss_monitor is not None:
            raw = np.asarray(self._mss.grab(self._mss_monitor))
            self._last_frame = raw[:, :, :3].copy()
            return self._last_frame, True
        return None, False

    def close(self) -> None:
        if self._dxcam is not None:
            try:
                self._dxcam.release()
            except Exception:
                pass
            self._dxcam = None
        if self._mss is not None:
            try:
                self._mss.close()
            except Exception:
                pass
            self._mss = None
