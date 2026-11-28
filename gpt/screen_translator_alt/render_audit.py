from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import get_app_data_dir

log = logging.getLogger(__name__)


def _quad_metrics(quad: np.ndarray, overlay_rgba: Optional[np.ndarray]) -> Dict[str, float]:
    pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    xs = pts[:, 0]
    ys = pts[:, 1]
    x = float(np.min(xs))
    y = float(np.min(ys))
    w = float(max(1.0, np.max(xs) - x))
    h = float(max(1.0, np.max(ys) - y))
    top_dx = float(pts[1, 0] - pts[0, 0])
    top_dy = float(pts[1, 1] - pts[0, 1])
    skew_deg = float(math.degrees(math.atan2(top_dy, max(1.0, abs(top_dx)))))
    patch_h = float(overlay_rgba.shape[0]) if overlay_rgba is not None else 0.0
    patch_w = float(overlay_rgba.shape[1]) if overlay_rgba is not None else 0.0
    return {
        "x": round(x, 1),
        "y": round(y, 1),
        "w": round(w, 1),
        "h": round(h, 1),
        "skew_deg": round(skew_deg, 2),
        "patch_w": round(patch_w, 0),
        "patch_h": round(patch_h, 0),
    }


def _norm_key(text: str) -> str:
    return "".join(ch for ch in (text or "").strip().lower() if ch.isalnum())


@dataclass
class _SignPrev:
    rgba_id: int
    x: float
    y: float
    w: float
    h: float
    text: str
    translated: str
    owner: str
    last_t: float


class RenderAuditLogger:
    """Logs text overlay redraws, flicker/blink events, jitter, and geometry skew to JSONL."""

    def __init__(self, log_dir: Optional[Path] = None) -> None:
        base_dir = log_dir if log_dir is not None else (get_app_data_dir() / "logs")
        base_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = base_dir / f"render_audit_{ts}.jsonl"
        self.summary_path = base_dir / f"render_audit_{ts}_summary.json"
        self._fp = self.path.open("w", encoding="utf-8")
        self._t0 = time.perf_counter()
        self._frame_idx = 0
        self._prev: Dict[int, _SignPrev] = {}
        self._recent_vanished: Dict[str, Tuple[float, float, float, str]] = {}
        self._closed = False

        # Live counters for fast summary
        self._blink_events: List[Dict[str, Any]] = []
        self._rerender_events = 0
        self._jitter_events = 0
        self._tilted_events = 0
        self._overlap_events = 0
        self._max_dx = 0.0
        self._max_dy = 0.0
        self._max_dw = 0.0
        self._max_dh = 0.0
        self._max_skew_deg = 0.0
        self._blink_phrases: Counter[str] = Counter()
        self._rerender_phrases: Counter[str] = Counter()

    def record(
        self,
        signs: Sequence[Any],
        status_text: str = "",
        tr_lookup: Optional[Callable[[str], str]] = None,
    ) -> None:
        if self._closed:
            return
        now = time.perf_counter()
        t_rel = round(now - self._t0, 4)

        cur_map: Dict[int, Tuple[Any, Dict[str, float]]] = {}
        for s in signs:
            m = _quad_metrics(s.screen_quad, getattr(s, "overlay_rgba", None))
            cur_map[int(s.sign_id)] = (s, m)

        added: List[Dict[str, Any]] = []
        removed: List[Dict[str, Any]] = []
        rerendered: List[Dict[str, Any]] = []
        moved: List[Dict[str, Any]] = []

        # Detect removed signs
        for sid, prev in list(self._prev.items()):
            if sid not in cur_map:
                removed.append({"id": sid, "owner": prev.owner, "text": prev.text[:60]})
                key = _norm_key(prev.text)
                if key:
                    self._recent_vanished[key] = (now, prev.x, prev.y, prev.text[:60])

        # Prune vanished older than 2.5s
        for k in [k for k, v in self._recent_vanished.items() if (now - v[0]) > 2.5]:
            del self._recent_vanished[k]

        # Detect added, rerendered, moved
        for sid, (s, m) in cur_map.items():
            rgba_id = id(getattr(s, "overlay_rgba", None))
            txt = str(getattr(s, "text", "") or getattr(s, "signature", "") or "")
            tr = str(getattr(s, "translated_text", "") or "")
            if not tr and tr_lookup is not None and txt:
                tr = str(tr_lookup(txt) or "")
            owner = str(getattr(s, "owner", "normal") or "normal")
            prev = self._prev.get(sid)

            if prev is None:
                item: Dict[str, Any] = {"id": sid, "owner": owner, "text": txt[:60], "tr": tr[:60]}
                key = _norm_key(txt)
                van = self._recent_vanished.pop(key, None) if key else None
                if van is not None:
                    gap_ms = round((now - van[0]) * 1000.0, 1)
                    dist_px = round(math.hypot(m["x"] - van[1], m["y"] - van[2]), 1)
                    if dist_px <= 140.0:
                        item["blink_reappear_ms"] = gap_ms
                        item["blink_dist_px"] = dist_px
                        self._blink_events.append(
                            {
                                "t": t_rel,
                                "gap_ms": gap_ms,
                                "dist_px": dist_px,
                                "owner": owner,
                                "text": txt[:60],
                            }
                        )
                        self._blink_phrases[txt[:50]] += 1
                added.append(item)
            else:
                if prev.rgba_id != rgba_id or prev.translated != tr:
                    self._rerender_events += 1
                    self._rerender_phrases[(txt or tr)[:50]] += 1
                    rerendered.append(
                        {
                            "id": sid,
                            "owner": owner,
                            "text": txt[:60],
                            "tr": tr[:60],
                            "dw": round(m["w"] - prev.w, 1),
                            "dh": round(m["h"] - prev.h, 1),
                        }
                    )
                dx = m["x"] - prev.x
                dy = m["y"] - prev.y
                dw = m["w"] - prev.w
                dh = m["h"] - prev.h
                if max(abs(dx), abs(dy), abs(dw), abs(dh)) >= 1.5:
                    self._jitter_events += 1
                    self._max_dx = max(self._max_dx, abs(dx))
                    self._max_dy = max(self._max_dy, abs(dy))
                    self._max_dw = max(self._max_dw, abs(dw))
                    self._max_dh = max(self._max_dh, abs(dh))
                    moved.append(
                        {
                            "id": sid,
                            "dx": round(dx, 1),
                            "dy": round(dy, 1),
                            "dw": round(dw, 1),
                            "dh": round(dh, 1),
                        }
                    )

        # Geometry checks: skew & vertical overlaps
        overlaps: List[Tuple[int, int]] = []
        sign_rows: List[Dict[str, Any]] = []
        boxes: List[Tuple[int, float, float, float, float]] = []
        for sid, (s, m) in cur_map.items():
            if abs(m["skew_deg"]) >= 1.5:
                self._tilted_events += 1
            self._max_skew_deg = max(self._max_skew_deg, abs(m["skew_deg"]))
            boxes.append((sid, m["x"], m["y"], m["x"] + m["w"], m["y"] + m["h"]))
            s_txt = str(getattr(s, "text", "") or getattr(s, "signature", "") or "")
            s_tr = str(getattr(s, "translated_text", "") or "")
            if not s_tr and tr_lookup is not None and s_txt:
                s_tr = str(tr_lookup(s_txt) or "")
            sign_rows.append(
                {
                    "id": sid,
                    "owner": str(getattr(s, "owner", "normal") or "normal"),
                    "text": s_txt[:60],
                    "tr": s_tr[:60],
                    **m,
                }
            )

        for i in range(len(boxes)):
            id1, x10, y10, x11, y11 = boxes[i]
            for j in range(i + 1, len(boxes)):
                id2, x20, y20, x21, y21 = boxes[j]
                ix = max(0.0, min(x11, x21) - max(x10, x20))
                iy = max(0.0, min(y11, y21) - max(y10, y20))
                if ix > 8.0 and iy > 3.0:
                    overlaps.append((id1, id2))
        if overlaps:
            self._overlap_events += 1

        # Update prev map
        new_prev: Dict[int, _SignPrev] = {}
        for sid, (s, m) in cur_map.items():
            s_txt = str(getattr(s, "text", "") or getattr(s, "signature", "") or "")
            s_tr = str(getattr(s, "translated_text", "") or "")
            if not s_tr and tr_lookup is not None and s_txt:
                s_tr = str(tr_lookup(s_txt) or "")
            new_prev[sid] = _SignPrev(
                rgba_id=id(getattr(s, "overlay_rgba", None)),
                x=m["x"],
                y=m["y"],
                w=m["w"],
                h=m["h"],
                text=s_txt,
                translated=s_tr,
                owner=str(getattr(s, "owner", "normal") or "normal"),
                last_t=now,
            )
        self._prev = new_prev

        if not (added or removed or rerendered or moved or overlaps):
            return

        self._frame_idx += 1
        rec = {
            "idx": self._frame_idx,
            "t": t_rel,
            "n": len(cur_map),
            "added": added,
            "removed": removed,
            "rerendered": rerendered,
            "moved": moved,
            "overlaps": overlaps,
            "signs": sign_rows,
        }
        try:
            self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if self._frame_idx % 10 == 0:
                self._fp.flush()
        except Exception:
            pass

    def build_summary(self) -> Dict[str, Any]:
        dur = max(0.01, time.perf_counter() - self._t0)
        return {
            "log_file": str(self.path),
            "duration_s": round(dur, 2),
            "logged_change_frames": self._frame_idx,
            "blink_count": len(self._blink_events),
            "blinks_per_min": round(len(self._blink_events) * 60.0 / dur, 2),
            "rerender_count": self._rerender_events,
            "jitter_move_count": self._jitter_events,
            "tilted_sign_samples": self._tilted_events,
            "overlap_frames": self._overlap_events,
            "max_dx_px": round(self._max_dx, 1),
            "max_dy_px": round(self._max_dy, 1),
            "max_dw_px": round(self._max_dw, 1),
            "max_dh_px": round(self._max_dh, 1),
            "max_skew_deg": round(self._max_skew_deg, 2),
            "top_blinking_texts": self._blink_phrases.most_common(10),
            "top_rerendered_texts": self._rerender_phrases.most_common(10),
            "recent_blinks": self._blink_events[-20:],
        }

    def close(self) -> Dict[str, Any]:
        if self._closed:
            return {}
        self._closed = True
        summary = self.build_summary()
        try:
            self._fp.flush()
            self._fp.close()
        except Exception:
            pass
        try:
            self.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        log.info(
            "RenderAudit saved: %s (blinks=%d, rerenders=%d, jitter=%d, overlaps=%d, max_skew=%.2f deg)",
            self.path.name,
            summary["blink_count"],
            summary["rerender_count"],
            summary["jitter_move_count"],
            summary["overlap_frames"],
            summary["max_skew_deg"],
        )
        return summary


def analyze_latest_audit(log_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    base_dir = log_dir if log_dir is not None else (get_app_data_dir() / "logs")
    if not base_dir.exists():
        return None
    summaries = sorted(base_dir.glob("render_audit_*_summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if summaries:
        return json.loads(summaries[0].read_text(encoding="utf-8"))
    return None


if __name__ == "__main__":
    data = analyze_latest_audit()
    if data is None:
        print("Логи перерисовок ещё не найдены в папке logs/.")
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2))
