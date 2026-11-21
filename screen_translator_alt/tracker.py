from __future__ import annotations

from difflib import SequenceMatcher
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig
from .ocr_engine import SignCluster

log = logging.getLogger(__name__)

_LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=4,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
)
_LK_PARAMS_MULTI = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.04),
)
_THUMB_W = 64
_THUMB_H = 32
_THUMB_CORNERS = np.array(
    [[0.0, 0.0], [_THUMB_W, 0.0], [_THUMB_W, _THUMB_H], [0.0, _THUMB_H]],
    dtype=np.float32,
)


@dataclass
class TrackedSign:
    """One planar sign actively tracked in 3D screen perspective."""

    sign_id: int
    signature: str
    canon_w: int
    canon_h: int
    canon_quad: np.ndarray  # (4, 2) float32
    overlay_rgba: Optional[np.ndarray]  # (H, W, 4) uint8
    pts_canon: np.ndarray  # (N, 1, 2) float32 in canonical coords
    pts_curr_tk: np.ndarray  # (N, 1, 2) float32 in tracking_gray coords
    H_curr: np.ndarray  # (3, 3) float64 canon -> full screen pixels
    screen_quad: np.ndarray  # (4, 2) float32 full screen pixels
    init_area: float
    init_pt_count: int = 32
    ref_thumb: Optional[np.ndarray] = None  # normalized (_THUMB_H, _THUMB_W) float32
    orb_canon_pts: Optional[np.ndarray] = None  # (M, 2) float32 in canon coords
    orb_desc: Optional[np.ndarray] = None  # (M, 32) uint8 ORB descriptors
    created_at: float = field(default_factory=time.perf_counter)
    last_seen_at: float = field(default_factory=time.perf_counter)
    lost_frames: int = 0
    bad_appearance_frames: int = 0
    missed_ocr: int = 0
    line_count: int = 1
    init_scr_w: float = 0.0
    init_scr_h: float = 0.0
    last_font_scr_px: int = 0
    x_seg_active_cols: int = 0
    x_seg_thresh: float = 0.0
    x_seg_vanish_frames: int = 0
    x_ext_base: Tuple[int, int] = (0, 0)
    has_digits: bool = False
    digit_rois: List[Tuple[float, float, float, float]] = field(default_factory=list)


_TRACKER_DIGIT_RE = re.compile(r"\d+(?:[.,:/\-]\d+)*")


def _shares_text(small_sig: str, big_sig: str) -> bool:
    if not small_sig or not big_sig:
        return False
    if small_sig in big_sig:
        return True
    s_words = set(small_sig.split())
    b_words = set(big_sig.split())
    if not s_words or not b_words:
        return False
    return (len(s_words & b_words) / float(len(s_words))) >= 0.45


def _text_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _quad_center(quad: np.ndarray) -> np.ndarray:
    return quad.reshape(4, 2).mean(axis=0)


def _quad_diag(quad: np.ndarray) -> float:
    q = quad.reshape(4, 2)
    return float(max(np.linalg.norm(q[2] - q[0]), np.linalg.norm(q[3] - q[1]), 1.0))


def _quad_area(quad: np.ndarray) -> float:
    q = quad.reshape(4, 2)
    return float(cv2.contourArea(q.astype(np.float32)))


def _is_convex_quad(quad: np.ndarray) -> bool:
    q = quad.reshape(4, 2)
    signs = []
    for i in range(4):
        p0 = q[i]
        p1 = q[(i + 1) % 4]
        p2 = q[(i + 2) % 4]
        cross = float((p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]))
        if abs(cross) < 1e-3:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


def _is_valid_screen_quad(
    quad: np.ndarray, init_area: float, screen_w: int, screen_h: int
) -> bool:
    q = quad.reshape(4, 2)
    x0, y0 = float(q[0, 0]), float(q[0, 1])
    x1, y1 = float(q[1, 0]), float(q[1, 1])
    x2, y2 = float(q[2, 0]), float(q[2, 1])
    x3, y3 = float(q[3, 0]), float(q[3, 1])
    if not (
        math.isfinite(x0 + y0 + x1 + y1 + x2 + y2 + x3 + y3)
    ):
        return False

    ex0, ey0 = x1 - x0, y1 - y0
    ex1, ey1 = x2 - x1, y2 - y1
    ex2, ey2 = x3 - x2, y3 - y2
    ex3, ey3 = x0 - x3, y0 - y3

    # Convexity check via cross products of consecutive edges
    c0 = ex0 * ey1 - ey0 * ex1
    c1 = ex1 * ey2 - ey1 * ex2
    c2 = ex2 * ey3 - ey2 * ex3
    c3 = ex3 * ey0 - ey3 * ex0
    if not ((c0 > 1e-3 and c1 > 1e-3 and c2 > 1e-3 and c3 > 1e-3) or (c0 < -1e-3 and c1 < -1e-3 and c2 < -1e-3 and c3 < -1e-3)):
        return False

    # Shoelace area
    area = 0.5 * abs(x0 * y1 - x1 * y0 + x1 * y2 - x2 * y1 + x2 * y3 - x3 * y2 + x3 * y0 - x0 * y3)
    screen_area = float(screen_w * screen_h)
    if area < 180.0 or area > screen_area * 3.5:
        return False
    if init_area > 0.0:
        ratio = area / init_area
        if ratio < 0.08 or ratio > 16.0:
            return False

    l0 = math.hypot(ex0, ey0)
    l1 = math.hypot(ex1, ey1)
    l2 = math.hypot(ex2, ey2)
    l3 = math.hypot(ex3, ey3)
    if min(l0, l1, l2, l3) < 10.0:
        return False

    top_bot = l0 / l2
    left_right = l3 / l1
    if not (0.32 <= top_bot <= 3.12 and 0.32 <= left_right <= 3.12):
        return False

    # Interior angles must stay between ~32 deg and ~148 deg (|cos| <= 0.85)
    if (
        abs((-ex3 * ex0 - ey3 * ey0) / (l3 * l0)) > 0.85
        or abs((-ex0 * ex1 - ey0 * ey1) / (l0 * l1)) > 0.85
        or abs((-ex1 * ex2 - ey1 * ey2) / (l1 * l2)) > 0.85
        or abs((-ex2 * ex3 - ey2 * ey3) / (l2 * l3)) > 0.85
    ):
        return False

    if max(x0, x1, x2, x3) < -40.0 or min(x0, x1, x2, x3) > screen_w + 40.0:
        return False
    if max(y0, y1, y2, y3) < -40.0 or min(y0, y1, y2, y3) > screen_h + 40.0:
        return False
    return True


def _quad_overlap_ratio(q1: np.ndarray, q2: np.ndarray) -> float:
    p1 = q1.reshape(4, 2).astype(np.float32)
    p2 = q2.reshape(4, 2).astype(np.float32)
    if (
        float(p1[:, 0].max()) <= float(p2[:, 0].min())
        or float(p2[:, 0].max()) <= float(p1[:, 0].min())
        or float(p1[:, 1].max()) <= float(p2[:, 1].min())
        or float(p2[:, 1].max()) <= float(p1[:, 1].min())
    ):
        return 0.0
    a1 = float(cv2.contourArea(p1))
    a2 = float(cv2.contourArea(p2))
    if a1 <= 1.0 or a2 <= 1.0:
        return 0.0
    try:
        inter_area, _ = cv2.intersectConvexConvex(p1, p2)
    except Exception:
        return 0.0
    inter = float(inter_area)
    if inter <= 0.0:
        return 0.0
    min_a = min(a1, a2)
    max_a = max(a1, a2)
    union_a = max(a1 + a2 - inter, 1.0)
    iou = inter / union_a
    if (min_a / max_a) < 0.22:
        return iou
    return 0.5 * iou + 0.5 * (inter / min_a)


def _quad_containment_ratio(q_inner: np.ndarray, q_outer: np.ndarray) -> float:
    """Fraction of q_inner's area that lies inside q_outer."""
    p1 = q_inner.reshape(4, 2).astype(np.float32)
    p2 = q_outer.reshape(4, 2).astype(np.float32)
    if (
        float(p1[:, 0].max()) <= float(p2[:, 0].min())
        or float(p2[:, 0].max()) <= float(p1[:, 0].min())
        or float(p1[:, 1].max()) <= float(p2[:, 1].min())
        or float(p2[:, 1].max()) <= float(p1[:, 1].min())
    ):
        return 0.0
    a1 = float(cv2.contourArea(p1))
    a2 = float(cv2.contourArea(p2))
    if a1 <= 1.0 or a2 <= 1.0:
        return 0.0
    try:
        inter_area, _ = cv2.intersectConvexConvex(p1, p2)
    except Exception:
        return 0.0
    return float(inter_area) / a1


class PerspectiveTracker:
    """Tracks multiple planar signs at 60 FPS using forward-backward LK flow + RANSAC homography."""

    def __init__(self, config: AppConfig, screen_size: Tuple[int, int]) -> None:
        self.config = config
        self.screen_w, self.screen_h = screen_size
        self._lock = threading.Lock()
        self._signs: List[TrackedSign] = []
        self._dormant_signs: Deque[TrackedSign] = deque(maxlen=10)
        self._next_id = 1
        self._prev_tk_gray: Optional[np.ndarray] = None
        # Dense ~3s frame history at 60 FPS for drift-free OCR catch-up replay
        self._history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=200)
        self._frame_counter = 0
        self._orb = cv2.ORB_create(
            nfeatures=320, scaleFactor=1.2, nlevels=5, edgeThreshold=10, fastThreshold=10
        )
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._cached_orb_fid: int = -1
        self._cached_orb_frame: Tuple[Optional[np.ndarray], Optional[np.ndarray]] = (None, None)
        self._last_main_orb_fid: int = -100
        self._frame_orb_budget: int = 1
        self._still_frames: int = 0
        self._vanished_rois: List[Tuple[int, int]] = []

    def _eff_tracking_scale(self, w: Optional[int] = None, h: Optional[int] = None) -> float:
        fw = max(1, int(w or self.screen_w))
        fh = max(1, int(h or self.screen_h))
        return min(self.config.tracking_scale, 960.0 / float(max(fw, fh)))

    def to_tracking_gray(self, frame_bgr: np.ndarray) -> np.ndarray:
        fh, fw = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        s = self._eff_tracking_scale(fw, fh)
        if abs(s - 1.0) > 1e-3:
            tw = max(160, int(round(fw * s)))
            th = max(90, int(round(fh * s)))
            gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_LINEAR)
        return gray

    def push_frame_and_update(self, frame_bgr: np.ndarray) -> Tuple[int, List[TrackedSign]]:
        """Record current frame, advance all tracked signs via optical flow, return snapshot."""
        self.screen_h, self.screen_w = frame_bgr.shape[:2]
        tk_gray = self.to_tracking_gray(frame_bgr)

        with self._lock:
            self._frame_counter += 1
            fid = self._frame_counter
            self._history.append((fid, tk_gray))
            self._frame_orb_budget = 1

            frame_changed = True
            diff_mean = 99.0
            if (
                self._prev_tk_gray is not None
                and self._prev_tk_gray.shape == tk_gray.shape
            ):
                diff_sub = cv2.absdiff(tk_gray[::6, ::6], self._prev_tk_gray[::6, ::6])
                frame_changed = int(diff_sub.max()) >= 3
                diff_mean = float(diff_sub.mean()) if frame_changed else 0.0
            self._still_frames = 0 if frame_changed else (self._still_frames + 1)

            # Allow instant ORB jerk-recovery only on sharp scene jumps or widely spaced frames
            can_lk_orb = frame_changed and (
                diff_mean >= 8.0 or (fid - self._last_main_orb_fid) >= 32
            )
            need_lk = (
                frame_changed
                or self._still_frames < 4
                or (fid % 6) == 0
                or any(
                    s.lost_frames > 0 or s.bad_appearance_frames > 0 or s.x_seg_vanish_frames > 0
                    for s in self._signs
                )
            )
            if self._prev_tk_gray is not None and self._signs and need_lk:
                self._step_signs_batch_lk(
                    self._signs,
                    self._prev_tk_gray,
                    tk_gray,
                    allow_reseed=True,
                    allow_orb=can_lk_orb,
                )
                if can_lk_orb and any(s.lost_frames > 0 for s in self._signs):
                    self._last_main_orb_fid = fid
                survivors: List[TrackedSign] = []
                for sign in self._signs:
                    if sign.lost_frames <= self.config.max_lost_frames:
                        survivors.append(sign)
                    else:
                        q_v = sign.screen_quad
                        self._vanished_rois.append(
                            (max(0, int(q_v[:, 1].min()) - 20), min(self.screen_h, int(q_v[:, 1].max()) + 20))
                        )
                        if len(self._vanished_rois) > 12:
                            self._vanished_rois = self._vanished_rois[-12:]
                        self._stash_dormant(sign)
                self._signs = survivors

            # Dormant revival: instant on empty screen + scene turn-back, else rare so 60 FPS stays smooth
            if self._dormant_signs and frame_changed and (
                (not self._signs and diff_mean >= 2.0) or (fid - self._last_main_orb_fid) >= 48
            ):
                self._last_main_orb_fid = fid
                self._revive_dormant_signs(tk_gray, max_checks=3 if not self._signs else 1)

            self._prev_tk_gray = tk_gray
            snapshot = [
                TrackedSign(
                    sign_id=s.sign_id,
                    signature=s.signature,
                    canon_w=s.canon_w,
                    canon_h=s.canon_h,
                    canon_quad=s.canon_quad.copy(),
                    overlay_rgba=s.overlay_rgba,
                    pts_canon=s.pts_canon,
                    pts_curr_tk=s.pts_curr_tk,
                    H_curr=s.H_curr.copy(),
                    screen_quad=s.screen_quad.copy(),
                    init_area=s.init_area,
                    init_pt_count=s.init_pt_count,
                    ref_thumb=s.ref_thumb,
                    orb_canon_pts=s.orb_canon_pts,
                    orb_desc=s.orb_desc,
                    created_at=s.created_at,
                    last_seen_at=s.last_seen_at,
                    lost_frames=s.lost_frames,
                    bad_appearance_frames=s.bad_appearance_frames,
                    missed_ocr=s.missed_ocr,
                    line_count=s.line_count,
                    init_scr_w=s.init_scr_w,
                    init_scr_h=s.init_scr_h,
                    last_font_scr_px=s.last_font_scr_px,
                    x_seg_active_cols=s.x_seg_active_cols,
                    x_seg_thresh=s.x_seg_thresh,
                    x_seg_vanish_frames=s.x_seg_vanish_frames,
                    x_ext_base=s.x_ext_base,
                    has_digits=s.has_digits,
                    digit_rois=s.digit_rois,
                )
                for s in self._signs
            ]
            return fid, snapshot

    def detect_digit_change_rois(self, signs: Sequence[TrackedSign]) -> Optional[Tuple[int, int]]:
        """Detect even a single ticking digit pixel flip inside signs containing numbers (<0.05ms)."""
        digit_signs = [s for s in signs if s.has_digits and s.digit_rois and s.lost_frames == 0]
        if not digit_signs:
            return None
        with self._lock:
            if len(self._history) < 2:
                return None
            curr_gray = self._history[-1][1]
            prev_gray = self._history[-2][1]
        if curr_gray.shape != prev_gray.shape:
            return None
        th, tw = curr_gray.shape[:2]
        s_scale = self._eff_tracking_scale()
        if s_scale <= 0.0:
            return None
        hit_y0, hit_y1 = self.screen_h, 0
        found = False
        for sign in digit_signs:
            q = sign.screen_quad
            qx0 = float(q[:, 0].min())
            qx1 = float(q[:, 0].max())
            qy0 = float(q[:, 1].min())
            qy1 = float(q[:, 1].max())
            qw = max(1.0, qx1 - qx0)
            qh = max(1.0, qy1 - qy0)
            for u0, v0, u1, v1 in sign.digit_rois:
                dx0 = max(0, int(round((qx0 + u0 * qw) * s_scale)) - 3)
                dy0 = max(0, int(round((qy0 + v0 * qh) * s_scale)) - 2)
                dx1 = min(tw, int(round((qx0 + u1 * qw) * s_scale)) + 3)
                dy1 = min(th, int(round((qy0 + v1 * qh) * s_scale)) + 2)
                if dx1 - dx0 < 4 or dy1 - dy0 < 4:
                    continue
                patch_diff = cv2.absdiff(curr_gray[dy0:dy1, dx0:dx1], prev_gray[dy0:dy1, dx0:dx1])
                if patch_diff.size and (
                    int((patch_diff >= 14).sum()) >= 4 or float(np.percentile(patch_diff, 95)) >= 8.0
                ):
                    found = True
                    hit_y0 = min(hit_y0, max(0, int(qy0) - 22))
                    hit_y1 = max(hit_y1, min(self.screen_h, int(qy1) + 22))
                    break
        if found and hit_y1 > hit_y0:
            return (hit_y0, hit_y1)
        return None

    def pop_vanished_rois(self) -> List[Tuple[int, int]]:
        with self._lock:
            out = list(self._vanished_rois)
            self._vanished_rois.clear()
            return out

    def try_resurrect_stable_slots(self, candidates: Sequence[object]) -> int:
        """Instantly restore off-screen stable UI slots whose high-pass stroke template matches >=0.80."""
        if not candidates:
            return 0
        with self._lock:
            if not self._history:
                return 0
            curr_gray = self._history[-1][1]
            resurrected = 0
            for cand in candidates:
                if resurrected >= 6 or len(self._signs) >= self.config.max_active_signs:
                    break
                sq = getattr(cand, "screen_quad", None)
                ref_th = getattr(cand, "ref_thumb", None)
                rgba = getattr(cand, "overlay_rgba", None)
                orig_src = str(getattr(cand, "orig_src", "") or "")
                canon_wh = getattr(cand, "canon_wh", (0, 0))
                if sq is None or ref_th is None or rgba is None or not orig_src:
                    continue
                if any(_quad_overlap_ratio(ex.screen_quad, sq) > 0.22 for ex in self._signs):
                    continue
                curr_th = self._extract_canon_thumb(curr_gray, sq)
                if curr_th is None:
                    continue
                ncc = float(np.sum(ref_th * curr_th))
                if ncc < 0.80:
                    continue
                pts_tk = self._detect_features_in_quad(curr_gray, sq, min(self.config.max_track_points, 24))
                if pts_tk is None or len(pts_tk) < self.config.min_track_points:
                    continue
                cw = int(canon_wh[0]) if canon_wh[0] > 0 else int(rgba.shape[1])
                ch = int(canon_wh[1]) if canon_wh[1] > 0 else int(rgba.shape[0])
                canon_quad = np.array([[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, ch]], dtype=np.float32)
                try:
                    H_init = cv2.getPerspectiveTransform(canon_quad, sq.astype(np.float32))
                    H_inv = np.linalg.inv(H_init)
                except Exception:
                    continue
                inv_s = 1.0 / self._eff_tracking_scale()
                pts_scr = (pts_tk.reshape(-1, 2) * inv_s).astype(np.float32)
                pts_canon = cv2.perspectiveTransform(pts_scr.reshape(1, -1, 2), H_inv).reshape(-1, 1, 2).astype(np.float32)
                hp_init = self._canon_hp_patch(curr_gray, sq)
                x_thr, x_cols = self._x_seg_metrics_from_hp(hp_init) if hp_init is not None else (0.0, 0)
                ext_base = self._measure_ext_cols(curr_gray, sq)
                sid = self._next_id
                self._next_id += 1
                self._signs.append(
                    TrackedSign(
                        sign_id=sid,
                        signature=orig_src,
                        canon_w=cw,
                        canon_h=ch,
                        canon_quad=canon_quad,
                        overlay_rgba=rgba,
                        pts_canon=pts_canon,
                        pts_curr_tk=pts_tk,
                        H_curr=H_init,
                        screen_quad=sq.astype(np.float32).copy(),
                        init_area=_quad_area(sq),
                        init_pt_count=len(pts_tk),
                        ref_thumb=ref_th,
                        line_count=int(getattr(cand, "line_count", 1) or 1),
                        init_scr_w=float(np.linalg.norm(sq[1] - sq[0])),
                        init_scr_h=float(np.linalg.norm(sq[3] - sq[0])),
                        x_seg_active_cols=x_cols,
                        x_seg_thresh=x_thr,
                        x_ext_base=ext_base,
                    )
                )
                resurrected += 1
            return resurrected

    def detect_x_growth_rois(self, signs: Sequence[TrackedSign]) -> Optional[Tuple[int, int]]:
        """Detect horizontal X-interval expansion (rightward OR centered leftward+rightward) on sharp tk_gray."""
        if not signs:
            return None
        with self._lock:
            if len(self._history) < 2:
                return None
            curr_gray = self._history[-1][1]
            prev_gray = self._history[-2][1]
        if curr_gray.shape != prev_gray.shape:
            return None
        th, tw = curr_gray.shape[:2]
        s = self._eff_tracking_scale()
        if s <= 0.0:
            return None
        hit_y0, hit_y1 = self.screen_h, 0
        found = False
        for sign in signs:
            q = sign.screen_quad
            sw_px = float(q[:, 0].max() - q[:, 0].min())
            if sw_px < 0.05 * self.screen_w:
                continue
            sx0 = int(round(float(q[:, 0].min()) * s))
            sx1 = int(round(float(q[:, 0].max()) * s))
            sy0 = max(0, int(math.floor(float(q[:, 1].min()) * s)) + 1)
            sy1 = min(th, int(math.ceil(float(q[:, 1].max()) * s)) - 1)
            if sy1 - sy0 < 4:
                continue
            ext_w = max(14, int(round(0.14 * tw)))
            base_l, base_r = sign.x_ext_base

            # Check BOTH left and right horizontal extensions beyond [sx0, sx1] (handles centered subtitles too!)
            grew = False
            for is_right, rx0, rx1, base_cols in (
                (True, min(tw - 1, sx1 + 2), min(tw, sx1 + ext_w), base_r),
                (False, max(0, sx0 - ext_w), max(1, sx0 - 2), base_l),
            ):
                if rx1 - rx0 < 6:
                    continue
                roi_c = curr_gray[sy0:sy1, rx0:rx1].astype(np.float32)
                roi_p = prev_gray[sy0:sy1, rx0:rx1].astype(np.float32)
                # Horizontal stroke energy along columns + temporal change against static border
                gx = np.abs(np.diff(roi_c, axis=1))
                col_hp = np.percentile(gx, 85, axis=0) if gx.size else np.zeros((0,), dtype=np.float32)
                active_cols = int((col_hp >= 5.5).sum())
                gx_prev = np.abs(np.diff(roi_p, axis=1))
                new_col_diff = np.percentile(np.abs(gx - gx_prev), 85, axis=0) if gx.size else np.zeros((0,), dtype=np.float32)
                changed_stroke_cols = int(((col_hp >= 5.5) & (new_col_diff >= 3.2)).sum())
                if active_cols >= max(4, base_cols + 4) and (changed_stroke_cols >= 3 or active_cols >= base_cols + 7):
                    grew = True
                    break
            if grew:
                found = True
                hit_y0 = min(hit_y0, max(0, int(q[:, 1].min()) - 24))
                hit_y1 = max(hit_y1, min(self.screen_h, int(q[:, 1].max()) + 24))
        if found and hit_y1 > hit_y0:
            return (hit_y0, hit_y1)
        return None

    def current_frame_id(self) -> int:
        with self._lock:
            return self._frame_counter

    def clear(self, reset_history: bool = False) -> None:
        with self._lock:
            self._signs.clear()
            self._dormant_signs.clear()
            if reset_history:
                self._history.clear()
                self._prev_tk_gray = None
                self._cached_orb_fid = -1
                self._cached_orb_frame = (None, None)

    def _stash_dormant(self, sign: TrackedSign) -> None:
        if sign.overlay_rgba is None or sign.orb_desc is None:
            return
        # Remove older entry with same signature if present
        self._dormant_signs = deque(
            [d for d in self._dormant_signs if d.signature != sign.signature],
            maxlen=10,
        )
        sign.last_seen_at = time.perf_counter()
        self._dormant_signs.append(sign)

    def _revive_dormant_signs(self, curr_gray: np.ndarray, max_checks: int = 2) -> None:
        now = time.perf_counter()
        remaining: Deque[TrackedSign] = deque(maxlen=10)
        checks_done = 0
        for dsign in self._dormant_signs:
            if (now - dsign.last_seen_at) > self.config.dormant_ttl_sec:
                continue
            # Skip if a live sign with same signature is already active
            if any(_text_similarity(ex.signature, dsign.signature) >= 0.80 for ex in self._signs):
                remaining.append(dsign)
                continue
            if checks_done < max_checks:
                checks_done += 1
                if self._try_orb_relocalize(dsign, curr_gray):
                    if not any(
                        _quad_overlap_ratio(ex.screen_quad, dsign.screen_quad) > 0.35
                        for ex in self._signs
                    ):
                        self._signs.append(dsign)
                        continue
            remaining.append(dsign)
        self._dormant_signs = remaining

    def _extract_orb_in_quad(
        self, tk_gray: np.ndarray, screen_quad: np.ndarray, H_init: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        th, tw = tk_gray.shape[:2]
        s = self._eff_tracking_scale()
        tk_quad = (screen_quad.reshape(4, 2) * s).astype(np.int32)
        x0 = max(0, int(tk_quad[:, 0].min()) - 8)
        y0 = max(0, int(tk_quad[:, 1].min()) - 8)
        x1 = min(tw, int(tk_quad[:, 0].max()) + 8)
        y1 = min(th, int(tk_quad[:, 1].max()) + 8)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None, None

        roi = tk_gray[y0:y1, x0:x1]
        local_quad = tk_quad - np.array([[x0, y0]], dtype=np.int32)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(mask, local_quad, 255)
        self._mask_out_hud_corners(mask, x0, y0, tw, th)
        try:
            kps, desc = self._orb.detectAndCompute(roi, mask)
            if not kps or desc is None or len(kps) < 18:
                return None, None
            pts_tk = np.array([[kp.pt[0] + x0, kp.pt[1] + y0] for kp in kps], dtype=np.float32)
            inv_s = 1.0 / s
            pts_screen = pts_tk * inv_s
            H_inv = np.linalg.inv(H_init)
            pts_canon = cv2.perspectiveTransform(
                pts_screen.reshape(1, -1, 2), H_inv
            ).reshape(-1, 2)
            return pts_canon.astype(np.float32), desc
        except Exception:
            return None, None

    def _get_frame_orb(
        self, curr_gray: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        key = id(curr_gray)
        if self._cached_orb_fid == key and self._cached_orb_frame[1] is not None:
            return self._cached_orb_frame
        try:
            kps, desc = self._orb.detectAndCompute(curr_gray, None)
            if not kps or desc is None or len(kps) < 8:
                res = (None, None)
            else:
                pts_tk = np.array([kp.pt for kp in kps], dtype=np.float32)
                res = (pts_tk, desc)
        except Exception:
            res = (None, None)
        self._cached_orb_fid = key
        self._cached_orb_frame = res
        return res

    def _try_orb_relocalize(self, sign: TrackedSign, curr_gray: np.ndarray) -> bool:
        if sign.orb_desc is None or sign.orb_canon_pts is None or len(sign.orb_desc) < 8:
            return False
        frame_pts_tk, frame_desc = self._get_frame_orb(curr_gray)
        if frame_pts_tk is None or frame_desc is None or len(frame_desc) < 8:
            return False

        try:
            matches = self._bf.knnMatch(sign.orb_desc, frame_desc, k=2)
        except Exception:
            return False

        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.76 * m[1].distance]
        if len(good) < 10:
            return False

        src_canon = np.array([sign.orb_canon_pts[m.queryIdx] for m in good], dtype=np.float32)
        dst_tk = np.array([frame_pts_tk[m.trainIdx] for m in good], dtype=np.float32)
        inv_s = 1.0 / self._eff_tracking_scale()
        dst_screen = (dst_tk * inv_s).astype(np.float32)

        H_orb, inlier_mask = cv2.findHomography(
            src_canon, dst_screen, method=cv2.RANSAC, ransacReprojThreshold=4.0
        )
        if H_orb is None or inlier_mask is None or int(inlier_mask.sum()) < 9:
            return False

        new_quad = cv2.perspectiveTransform(
            sign.canon_quad.reshape(1, 4, 2), H_orb
        ).reshape(4, 2)
        if not _is_valid_screen_quad(new_quad, sign.init_area, self.screen_w, self.screen_h):
            return False

        if sign.ref_thumb is not None:
            curr_thumb = self._extract_canon_thumb(curr_gray, new_quad)
            if (
                curr_thumb is None
                or float(np.sum(sign.ref_thumb * curr_thumb)) < max(0.55, self.config.min_appearance_ncc)
            ):
                return False

        pts_tk = self._detect_features_in_quad(
            curr_gray, new_quad, self.config.max_track_points
        )
        if pts_tk is None or len(pts_tk) < self.config.min_track_points:
            return False

        H_clean = cv2.getPerspectiveTransform(sign.canon_quad, new_quad.astype(np.float32))
        try:
            H_inv = np.linalg.inv(H_clean)
        except np.linalg.LinAlgError:
            return False

        pts_scr = (pts_tk.reshape(-1, 2) * inv_s).astype(np.float32)
        pts_canon = cv2.perspectiveTransform(pts_scr.reshape(1, -1, 2), H_inv).reshape(-1, 1, 2)

        sign.screen_quad = new_quad.astype(np.float32)
        sign.H_curr = H_clean
        sign.pts_curr_tk = pts_tk
        sign.pts_canon = pts_canon.astype(np.float32)
        sign.lost_frames = 0
        sign.bad_appearance_frames = 0
        sign.missed_ocr = 0
        sign.last_seen_at = time.perf_counter()
        return True

    def get_snapshot(self) -> List[TrackedSign]:
        with self._lock:
            return list(self._signs)

    def _canon_hp_patch(
        self, tk_gray: np.ndarray, screen_quad: np.ndarray
    ) -> Optional[np.ndarray]:
        th, tw = tk_gray.shape[:2]
        tk_quad = (screen_quad.reshape(4, 2) * self._eff_tracking_scale()).astype(np.float32)
        x0 = max(0, int(tk_quad[:, 0].min()) - 4)
        y0 = max(0, int(tk_quad[:, 1].min()) - 4)
        x1 = min(tw, int(tk_quad[:, 0].max()) + 4)
        y1 = min(th, int(tk_quad[:, 1].max()) + 4)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        roi = tk_gray[y0:y1, x0:x1]
        local_quad = tk_quad - np.array([[x0, y0]], dtype=np.float32)
        try:
            M = cv2.getPerspectiveTransform(local_quad, _THUMB_CORNERS)
            patch = cv2.warpPerspective(
                roi,
                M,
                (_THUMB_W, _THUMB_H),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
        except Exception:
            return None
        low_freq = cv2.GaussianBlur(patch, (7, 7), 1.6)
        hp = patch - low_freq
        hp -= float(hp.mean())
        return hp

    @staticmethod
    def _x_seg_metrics_from_hp(hp: np.ndarray, ref_thresh: float = 0.0) -> Tuple[float, int]:
        inner = hp[3:-3, 3:-3]
        col_rms = np.sqrt(np.mean(inner * inner, axis=0))
        if ref_thresh > 0.0:
            thr = max(3.2, 0.72 * ref_thresh)
        else:
            thr = max(3.6, 0.25 * float(col_rms.max()))
        active_cols = int((col_rms >= thr).sum())
        return thr, active_cols

    def _measure_ext_cols(
        self, tk_gray: np.ndarray, screen_quad: np.ndarray
    ) -> Tuple[int, int]:
        th, tw = tk_gray.shape[:2]
        s = self._eff_tracking_scale()
        q = screen_quad.reshape(4, 2)
        sx0 = int(round(float(q[:, 0].min()) * s))
        sx1 = int(round(float(q[:, 0].max()) * s))
        sy0 = max(0, int(math.floor(float(q[:, 1].min()) * s)) + 1)
        sy1 = min(th, int(math.ceil(float(q[:, 1].max()) * s)) - 1)
        if sy1 - sy0 < 4:
            return (0, 0)
        ext_w = max(14, int(round(0.14 * tw)))
        counts: List[int] = []
        for rx0, rx1 in (
            (max(0, sx0 - ext_w), max(1, sx0 - 2)),
            (min(tw - 1, sx1 + 2), min(tw, sx1 + ext_w)),
        ):
            if rx1 - rx0 < 6:
                counts.append(0)
                continue
            roi = tk_gray[sy0:sy1, rx0:rx1].astype(np.float32)
            gx = np.abs(np.diff(roi, axis=1))
            col_hp = np.percentile(gx, 85, axis=0) if gx.size else np.zeros((0,), dtype=np.float32)
            counts.append(int((col_hp >= 5.5).sum()))
        return (counts[0], counts[1])

    def _extract_canon_thumb(
        self, tk_gray: np.ndarray, screen_quad: np.ndarray, hp_in: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        hp = hp_in if hp_in is not None else self._canon_hp_patch(tk_gray, screen_quad)
        if hp is None:
            return None
        norm = float(np.linalg.norm(hp))
        if norm < 13.0:
            return None
        # Require high-frequency text stroke energy in both upper and lower halves of interior
        inner = hp[3:-3, 5:-5]
        inner_norm = float(np.linalg.norm(inner))
        if inner_norm < 11.0 or inner_norm < 0.40 * norm:
            return None
        mid_r = inner.shape[0] // 2
        if float(np.linalg.norm(inner[:mid_r, :])) < 3.6 or float(np.linalg.norm(inner[mid_r:, :])) < 3.6:
            return None
        return hp / norm

    def _canon_ncc_visible(
        self, sign: TrackedSign, tk_gray: np.ndarray, screen_quad: np.ndarray
    ) -> Optional[float]:
        """Compute normalized appearance correlation, supporting signs clipped at screen borders."""
        if sign.ref_thumb is None:
            return None
        th, tw = tk_gray.shape[:2]
        tk_quad = (screen_quad.reshape(4, 2) * self._eff_tracking_scale()).astype(np.float32)
        q_x0, q_y0 = float(tk_quad[:, 0].min()), float(tk_quad[:, 1].min())
        q_x1, q_y1 = float(tk_quad[:, 0].max()), float(tk_quad[:, 1].max())
        if q_x0 >= 0.0 and q_y0 >= 0.0 and q_x1 <= float(tw) and q_y1 <= float(th):
            curr_thumb = self._extract_canon_thumb(tk_gray, screen_quad)
            if curr_thumb is None:
                return None
            return float(np.sum(sign.ref_thumb * curr_thumb))

        # Partially off-screen: evaluate NCC exclusively over on-screen canonical pixels
        cx0 = max(0, int(math.floor(q_x0)))
        cy0 = max(0, int(math.floor(q_y0)))
        cx1 = min(tw, int(math.ceil(q_x1)))
        cy1 = min(th, int(math.ceil(q_y1)))
        if (cx1 - cx0) < 8 or (cy1 - cy0) < 8:
            return None

        roi = tk_gray[cy0:cy1, cx0:cx1]
        local_quad = tk_quad - np.array([[float(cx0), float(cy0)]], dtype=np.float32)
        try:
            M = cv2.getPerspectiveTransform(local_quad, _THUMB_CORNERS)
            patch = cv2.warpPerspective(
                roi, M, (_THUMB_W, _THUMB_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).astype(np.float32)
            vis_src = np.full(roi.shape[:2], 255, dtype=np.uint8)
            vis_u8 = cv2.warpPerspective(
                vis_src, M, (_THUMB_W, _THUMB_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
        except Exception:
            return None

        vis = vis_u8 > 128
        if int(vis.sum()) < int(_THUMB_W * _THUMB_H * 0.30):
            return None
        low_freq = cv2.GaussianBlur(patch, (7, 7), 1.6)
        hp = patch - low_freq
        hp_v = hp[vis] - float(hp[vis].mean())
        ref_v = sign.ref_thumb[vis] - float(sign.ref_thumb[vis].mean())
        n_hp = float(np.linalg.norm(hp_v))
        n_ref = float(np.linalg.norm(ref_v))
        if n_hp < 8.0 or n_ref < 0.25:
            return None
        return float(np.dot(hp_v, ref_v) / (n_hp * n_ref))

    def _detect_features_in_quad(
        self, tk_gray: np.ndarray, screen_quad: np.ndarray, max_points: int
    ) -> Optional[np.ndarray]:
        th, tw = tk_gray.shape[:2]
        s = self._eff_tracking_scale()
        tk_quad = (screen_quad.reshape(4, 2) * s).astype(np.int32)
        x0 = max(0, int(tk_quad[:, 0].min()) - 6)
        y0 = max(0, int(tk_quad[:, 1].min()) - 6)
        x1 = min(tw, int(tk_quad[:, 0].max()) + 6)
        y1 = min(th, int(tk_quad[:, 1].max()) + 6)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None

        roi = tk_gray[y0:y1, x0:x1]
        local_quad = tk_quad - np.array([[x0, y0]], dtype=np.int32)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(mask, local_quad, 255)
        self._mask_out_hud_corners(mask, x0, y0, tw, th)

        pts = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=max_points,
            qualityLevel=0.006,
            minDistance=3,
            mask=mask,
            blockSize=3,
        )
        pts_list: List[np.ndarray] = []
        if pts is not None and len(pts) > 0:
            shifted = pts.reshape(-1, 2).astype(np.float32) + np.array([[x0, y0]], dtype=np.float32)
            pts_list.append(shifted)

        cur_cnt = sum(len(p) for p in pts_list)
        if cur_cnt < max(20, max_points // 2):
            # Pick high-gradient text-stroke pixels inside the ROI so translucent menus lock onto glyphs
            gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
            mag = (gx * gx + gy * gy) * (mask.astype(np.float32) / 255.0)
            # Stride by 3px to avoid adjacent duplicate pixels
            sub = mag[::3, ::3]
            flat_idx = np.argsort(sub.ravel())[::-1][: max(16, max_points - cur_cnt)]
            sw = sub.shape[1]
            edge_pts = []
            for idx_val in flat_idx:
                if float(sub.ravel()[idx_val]) <= 10.0:
                    break
                ry = int(idx_val // sw) * 3 + y0
                rx = int(idx_val % sw) * 3 + x0
                edge_pts.append([float(rx), float(ry)])
            if edge_pts:
                pts_list.append(np.array(edge_pts, dtype=np.float32))

        if not pts_list:
            return None
        combined = np.concatenate(pts_list, axis=0)[:max_points]
        if len(combined) < 4:
            return None
        return combined.reshape(-1, 1, 2).astype(np.float32)

    def _recenter_by_template(
        self, sign: TrackedSign, curr_gray: np.ndarray, base_quad: np.ndarray
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Snap a slowly drifting/translucent menu sign back onto its exact high-pass stroke peak."""
        if sign.ref_thumb is None:
            return None
        th, tw = curr_gray.shape[:2]
        s = self._eff_tracking_scale()
        tk_quad = (base_quad.reshape(4, 2) * s).astype(np.float32)
        pad_u, pad_v = 8, 5
        sw_p = _THUMB_W + 2 * pad_u
        sh_p = _THUMB_H + 2 * pad_v
        x0 = max(0, int(tk_quad[:, 0].min()) - 24)
        y0 = max(0, int(tk_quad[:, 1].min()) - 18)
        x1 = min(tw, int(tk_quad[:, 0].max()) + 24)
        y1 = min(th, int(tk_quad[:, 1].max()) + 18)
        if x1 - x0 < 12 or y1 - y0 < 10:
            return None
        roi = curr_gray[y0:y1, x0:x1]
        local_quad = tk_quad - np.array([[float(x0), float(y0)]], dtype=np.float32)
        dst_center = _THUMB_CORNERS + np.array([[float(pad_u), float(pad_v)]], dtype=np.float32)
        try:
            M = cv2.getPerspectiveTransform(local_quad, dst_center)
            search_patch = cv2.warpPerspective(
                roi, M, (sw_p, sh_p), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            ).astype(np.float32)
            low_f = cv2.GaussianBlur(search_patch, (7, 7), 1.6)
            hp_search = search_patch - low_f
            res = cv2.matchTemplate(hp_search, sign.ref_thumb, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
        except Exception:
            return None
        if float(max_val) < 0.54:
            return None
        du_thumb = float(max_loc[0] - pad_u)
        dv_thumb = float(max_loc[1] - pad_v)
        if abs(du_thumb) < 0.25 and abs(dv_thumb) < 0.25:
            return None
        dx_scr = (base_quad[1, 0] - base_quad[0, 0]) * (du_thumb / float(_THUMB_W)) + (base_quad[3, 0] - base_quad[0, 0]) * (dv_thumb / float(_THUMB_H))
        dy_scr = (base_quad[1, 1] - base_quad[0, 1]) * (du_thumb / float(_THUMB_W)) + (base_quad[3, 1] - base_quad[0, 1]) * (dv_thumb / float(_THUMB_H))
        shifted = (base_quad + np.array([[dx_scr, dy_scr]], dtype=np.float32)).astype(np.float32)
        if not _is_valid_screen_quad(shifted, sign.init_area, self.screen_w, self.screen_h):
            return None
        return shifted, float(max_val)

    def _fail_step(
        self,
        sign: TrackedSign,
        curr_gray: np.ndarray,
        quad: Optional[np.ndarray] = None,
        allow_orb: bool = True,
    ) -> bool:
        if quad is None and sign.ref_thumb is not None:
            stay_ncc = self._canon_ncc_visible(sign, curr_gray, sign.screen_quad)
            if stay_ncc is not None and stay_ncc >= 0.70:
                sign.lost_frames = 0
                sign.bad_appearance_frames = 0
                sign.last_seen_at = time.perf_counter()
                if len(sign.pts_curr_tk) < self.config.reseed_threshold:
                    self._reseed_points(sign, curr_gray)
                return True
            rec = self._recenter_by_template(sign, curr_gray, sign.screen_quad)
            if rec is not None:
                shifted_q, peak_v = rec
                x_ok = True
                if sign.x_seg_active_cols >= 6:
                    hp_s = self._canon_hp_patch(curr_gray, shifted_q)
                    _, xc = self._x_seg_metrics_from_hp(hp_s, sign.x_seg_thresh) if hp_s is not None else (0.0, 0)
                    x_ok = (xc / float(sign.x_seg_active_cols)) >= 0.45
                if peak_v >= 0.56 and x_ok:
                    sign.screen_quad = shifted_q
                    sign.H_curr = cv2.getPerspectiveTransform(sign.canon_quad, shifted_q)
                    sign.lost_frames = 0
                    sign.bad_appearance_frames = 0
                    sign.x_seg_vanish_frames = 0
                    sign.last_seen_at = time.perf_counter()
                    self._reseed_points(sign, curr_gray)
                    return True
        if (
            allow_orb
            and self._frame_orb_budget > 0
            and quad is None
            and sign.lost_frames == 0
            and sign.orb_desc is not None
            and len(sign.orb_desc) >= 8
        ):
            self._frame_orb_budget -= 1
            if self._try_orb_relocalize(sign, curr_gray):
                return True
        sign.lost_frames += 1
        if sign.ref_thumb is not None:
            q = sign.screen_quad if quad is None else quad
            ncc_val = self._canon_ncc_visible(sign, curr_gray, q)
            if ncc_val is None or ncc_val < self.config.min_appearance_ncc:
                sign.bad_appearance_frames += 1
                if sign.bad_appearance_frames >= self.config.max_bad_appearance_frames:
                    sign.lost_frames = self.config.max_lost_frames + 1
        return False

    def _step_signs_batch_lk(
        self,
        signs: List[TrackedSign],
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        allow_reseed: bool = True,
        allow_orb: bool = True,
    ) -> List[bool]:
        """Run optical flow for all signs in a single batched pyramid call (10x faster for multi-sign scenes)."""
        if not signs:
            return []

        valid_indices: List[int] = []
        slices: List[Tuple[int, int]] = []
        chunks: List[np.ndarray] = []
        cursor = 0
        results = [False] * len(signs)

        for i, s in enumerate(signs):
            cnt = len(s.pts_curr_tk)
            if cnt < self.config.min_track_points:
                results[i] = self._fail_step(s, curr_gray, allow_orb=allow_orb)
            else:
                valid_indices.append(i)
                slices.append((cursor, cursor + cnt))
                chunks.append(s.pts_curr_tk)
                cursor += cnt

        if not chunks:
            return results

        all_p0 = np.concatenate(chunks, axis=0)
        lk_params = _LK_PARAMS_MULTI if len(signs) >= 12 else _LK_PARAMS
        all_p1, all_st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, all_p0, None, **lk_params
        )
        if all_p1 is None or all_st_fwd is None:
            for i in valid_indices:
                results[i] = self._fail_step(signs[i], curr_gray, allow_orb=allow_orb)
            return results

        all_p0_back, all_st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, all_p1, None, **lk_params
        )
        if all_p0_back is None or all_st_bwd is None:
            for i in valid_indices:
                results[i] = self._fail_step(signs[i], curr_gray, allow_orb=allow_orb)
            return results

        th, tw = curr_gray.shape[:2]
        fb_diff = (all_p0 - all_p0_back).reshape(-1, 2)
        fb_sq = fb_diff[:, 0] * fb_diff[:, 0] + fb_diff[:, 1] * fb_diff[:, 1]
        p1_all_flat = all_p1.reshape(-1, 2)
        all_valid = (
            (all_st_fwd.reshape(-1) == 1)
            & (all_st_bwd.reshape(-1) == 1)
            & (fb_sq < (self.config.fb_error_thresh * self.config.fb_error_thresh))
            & (p1_all_flat[:, 0] >= 0.0)
            & (p1_all_flat[:, 0] < float(tw))
            & (p1_all_flat[:, 1] >= 0.0)
            & (p1_all_flat[:, 1] < float(th))
        )

        for idx, (start, end) in zip(valid_indices, slices):
            results[idx] = self._update_sign_from_lk_slice(
                signs[idx],
                curr_gray,
                all_p0[start:end],
                all_p1[start:end],
                all_valid[start:end],
                allow_reseed=allow_reseed,
                allow_orb=allow_orb,
            )
        return results

    def _step_sign_lk(
        self,
        sign: TrackedSign,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        allow_reseed: bool = True,
        allow_orb: bool = True,
    ) -> bool:
        return self._step_signs_batch_lk(
            [sign], prev_gray, curr_gray, allow_reseed=allow_reseed, allow_orb=allow_orb
        )[0]

    @staticmethod
    def _mask_out_hud_corners(mask: np.ndarray, x0: int, y0: int, tw: int, th: int) -> None:
        """Zero out static HUD corner regions only for large background planes (never compact UI buttons)."""
        mh, mw = mask.shape[:2]
        if mw < int(tw * 0.32) and mh < int(th * 0.25):
            return
        tl_w = int(tw * 0.11) - x0
        tl_h = int(th * 0.11) - y0
        if tl_w > 0 and tl_h > 0:
            mask[0 : min(mh, tl_h), 0 : min(mw, tl_w)] = 0
        tr_x = max(0, int(tw * 0.82) - x0)
        tr_h = int(th * 0.25) - y0
        if tr_x < mw and tr_h > 0:
            mask[0 : min(mh, tr_h), tr_x:mw] = 0

    def _update_sign_from_lk_slice(
        self,
        sign: TrackedSign,
        curr_gray: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        valid: np.ndarray,
        allow_reseed: bool = True,
        allow_orb: bool = True,
    ) -> bool:
        if int(valid.sum()) < self.config.min_track_points:
            return self._fail_step(sign, curr_gray, allow_orb=allow_orb)

        pts_canon_good = sign.pts_canon[valid]
        pts_tk_good = p1[valid]

        # Convert tracking coords -> full screen coords for transform estimation
        inv_s = 1.0 / self._eff_tracking_scale()
        pts_screen_good = (pts_tk_good.reshape(-1, 2) * inv_s).astype(np.float32)
        src_canon = pts_canon_good.reshape(-1, 2)

        H_new: Optional[np.ndarray] = None
        inliers: Optional[np.ndarray] = None
        new_quad: Optional[np.ndarray] = None

        # Only use 8-DOF perspective homography on multi-line 2D boards with sufficient point spread;
        # for buttons/labels use 4-DOF similarity so they can NEVER shear into needle triangles
        init_ang_deg = (
            abs(
                math.degrees(
                    math.atan2(
                        float(sign.screen_quad[1][1] - sign.screen_quad[0][1]),
                        max(1.0, float(sign.screen_quad[1][0] - sign.screen_quad[0][0])),
                    )
                )
            )
            if sign.screen_quad is not None
            else 0.0
        )
        scr_w = (
            sign.init_scr_w
            if sign.init_scr_w > 0.0
            else float(np.linalg.norm(sign.screen_quad[1] - sign.screen_quad[0]))
        )
        scr_h = (
            sign.init_scr_h
            if sign.init_scr_h > 0.0
            else float(np.linalg.norm(sign.screen_quad[3] - sign.screen_quad[0]))
        )
        use_perspective = (
            len(src_canon) >= 16
            and (
                (scr_h >= 66.0 and scr_w >= 115.0)
                or (init_ang_deg >= 3.0 and scr_h >= 36.0 and scr_w >= 65.0)
            )
        )
        p0_good = p0[valid].reshape(-1, 2)
        p1_good = pts_tk_good.reshape(-1, 2)
        df = p1_good - p0_good
        try:
            pts_pred_scr = cv2.perspectiveTransform(
                pts_canon_good.reshape(1, -1, 2), sign.H_curr
            ).reshape(-1, 2)
            drift_scr = pts_screen_good - pts_pred_scr
        except Exception:
            pts_pred_scr = pts_screen_good
            drift_scr = df * inv_s
        drift_mag = np.hypot(drift_scr[:, 0], drift_scr[:, 1])

        stationary_mask = (np.abs(df[:, 0]) < 0.06) & (np.abs(df[:, 1]) < 0.06) & (drift_mag < 0.35)
        if int(stationary_mask.sum()) >= max(4, int(len(df) * 0.45)) or (
            init_ang_deg < 1.8 and len(drift_mag) >= 6 and float(np.percentile(drift_mag, 25)) < 0.45
        ):
            # Genuinely motionless sign or flat 2D UI/dialogue box over moving 3D background
            inliers = stationary_mask if int(stationary_mask.sum()) >= 4 else (drift_mag < 0.65)
            new_quad = sign.screen_quad.copy()
        elif not use_perspective:
            # Cumulative rigid-translation from H_curr(pts_canon) eliminates sub-pixel accumulation drift
            dm = np.median(drift_scr, axis=0)
            dev = np.abs(drift_scr[:, 0] - dm[0]) + np.abs(drift_scr[:, 1] - dm[1])
            inliers = dev < 1.35
            if int(inliers.sum()) >= max(self.config.min_track_points, int(len(drift_scr) * 0.72)):
                shift_scr = np.median(drift_scr[inliers], axis=0).astype(np.float32)
                cand_q = (sign.screen_quad + shift_scr).astype(np.float32)
                if (
                    float(cand_q[:, 0].max()) > -20.0
                    and float(cand_q[:, 0].min()) < self.screen_w + 20.0
                    and float(cand_q[:, 1].max()) > -20.0
                    and float(cand_q[:, 1].min()) < self.screen_h + 20.0
                ):
                    new_quad = cand_q

        med_motion = float(np.median(np.hypot(df[:, 0], df[:, 1])))
        ransac_thr = (
            max(self.config.ransac_reproj_thresh, 4.8)
            if med_motion >= 8.0
            else self.config.ransac_reproj_thresh
        )

        if new_quad is None and use_perspective:
            H_cand, mask_h = cv2.findHomography(
                src_canon,
                pts_screen_good,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_thr,
                maxIters=110,
            )
            if H_cand is not None and mask_h is not None:
                inl_h = mask_h.ravel().astype(bool)
                if int(inl_h.sum()) >= self.config.min_track_points:
                    cand_quad = cv2.perspectiveTransform(
                        sign.canon_quad.reshape(1, 4, 2), H_cand
                    ).reshape(4, 2)
                    if _is_valid_screen_quad(
                        cand_quad, sign.init_area, self.screen_w, self.screen_h
                    ):
                        H_new = H_cand
                        inliers = inl_h
                        new_quad = cand_quad

        if new_quad is None and use_perspective and len(src_canon) >= 8:
            # 6-DOF affine: handles 3D yaw foreshortening (sx != sy) cleanly without projective blowup
            M_aff, mask_a = cv2.estimateAffine2D(
                src_canon,
                pts_screen_good,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_thr,
                maxIters=50,
            )
            if M_aff is not None and mask_a is not None:
                inl_a = mask_a.ravel().astype(bool)
                if int(inl_a.sum()) >= self.config.min_track_points:
                    H_aff = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float64)
                    cand_quad = cv2.perspectiveTransform(
                        sign.canon_quad.reshape(1, 4, 2), H_aff
                    ).reshape(4, 2)
                    if _is_valid_screen_quad(
                        cand_quad, sign.init_area, self.screen_w, self.screen_h
                    ):
                        H_new = H_aff
                        inliers = inl_a
                        new_quad = cand_quad

        if new_quad is None:
            # 4-DOF similarity transform (translation + rotation + uniform scale): zero shear possible
            M_sim, mask_s = cv2.estimateAffinePartial2D(
                src_canon,
                pts_screen_good,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_thr,
                maxIters=35,
            )
            if M_sim is None or mask_s is None:
                return self._fail_step(sign, curr_gray, allow_orb=allow_orb)
            inliers = mask_s.ravel().astype(bool)
            if int(inliers.sum()) < self.config.min_track_points:
                return self._fail_step(sign, curr_gray, allow_orb=allow_orb)
            H_new = np.vstack([M_sim, [0.0, 0.0, 1.0]]).astype(np.float64)
            new_quad = cv2.perspectiveTransform(
                sign.canon_quad.reshape(1, 4, 2), H_new
            ).reshape(4, 2)
            if not _is_valid_screen_quad(new_quad, sign.init_area, self.screen_w, self.screen_h):
                return self._fail_step(sign, curr_gray, allow_orb=allow_orb)

        # Verify canonical surface appearance (NCC) & X-interval stroke presence so vanished/occluded signs drop fast
        if sign.ref_thumb is not None:
            is_lower_sub = float(new_quad[:, 1].min()) >= 0.48 * float(self.screen_h)
            need_thumb_check = (
                sign.bad_appearance_frames > 0
                or sign.x_seg_vanish_frames > 0
                or is_lower_sub
                or len(self._signs) < 8
                or int(inliers.sum()) < int(len(p0) * 0.85)
                or ((self._frame_counter + sign.sign_id) & 1) == 0
            )
            if need_thumb_check:
                ncc_val = self._canon_ncc_visible(sign, curr_gray, new_quad)
                if ncc_val is not None and ncc_val < 0.62:
                    rec_q = self._recenter_by_template(sign, curr_gray, new_quad)
                    if rec_q is not None and rec_q[1] > ncc_val + 0.12:
                        new_quad = rec_q[0]
                        H_new = cv2.getPerspectiveTransform(sign.canon_quad, new_quad)
                        ncc_val = rec_q[1]
                        sign.bad_appearance_frames = 0
                        sign.x_seg_vanish_frames = 0
                        # Sync pts_canon cleanly to new_quad so drift doesn't fight recentering
                        try:
                            H_inv_r = np.linalg.inv(H_new)
                            pts_canon_good = cv2.perspectiveTransform(
                                pts_screen_good.reshape(1, -1, 2), H_inv_r
                            ).reshape(-1, 1, 2).astype(np.float32)
                        except np.linalg.LinAlgError:
                            pass
                # Unified X-interval vanish detector: check if ink stroke columns collapsed along X
                if sign.x_seg_active_cols >= 6:
                    hp_now = self._canon_hp_patch(curr_gray, new_quad)
                    if hp_now is not None:
                        _, curr_x_cols = self._x_seg_metrics_from_hp(hp_now, sign.x_seg_thresh)
                        col_ratio = curr_x_cols / float(sign.x_seg_active_cols)
                        if col_ratio < 0.22 and (ncc_val is None or ncc_val < 0.45):
                            sign.x_seg_vanish_frames += 1
                            if sign.x_seg_vanish_frames >= 2:
                                sign.bad_appearance_frames = self.config.max_bad_appearance_frames
                                sign.lost_frames = self.config.max_lost_frames + 1
                                return False
                        else:
                            sign.x_seg_vanish_frames = 0
                shift_now = float(np.max(np.hypot((new_quad - sign.screen_quad)[:, 0], (new_quad - sign.screen_quad)[:, 1])))
                eff_min_ncc = (
                    max(self.config.min_appearance_ncc, 0.42)
                    if (not use_perspective and shift_now > 4.0)
                    else self.config.min_appearance_ncc
                )
                if ncc_val is None or ncc_val < eff_min_ncc:
                    # Check whether the sign actually remained motionless while LK points pulled onto background
                    stay_ncc = self._canon_ncc_visible(sign, curr_gray, sign.screen_quad)
                    if stay_ncc is not None and stay_ncc >= 0.72:
                        new_quad = sign.screen_quad.copy()
                        H_new = None
                        sign.bad_appearance_frames = 0
                    elif use_perspective and len(src_canon) >= 8:
                        # Retry constrained 6-DOF affine in case 1-corner homography skewed under rapid rotation
                        M_aff2, mask_a2 = cv2.estimateAffine2D(
                            src_canon,
                            pts_screen_good,
                            method=cv2.RANSAC,
                            ransacReprojThreshold=ransac_thr,
                            maxIters=40,
                        )
                        aff_ok = False
                        if M_aff2 is not None and mask_a2 is not None and int(mask_a2.sum()) >= self.config.min_track_points:
                            H_aff2 = np.vstack([M_aff2, [0.0, 0.0, 1.0]]).astype(np.float64)
                            cand2 = cv2.perspectiveTransform(
                                sign.canon_quad.reshape(1, 4, 2), H_aff2
                            ).reshape(4, 2)
                            if _is_valid_screen_quad(cand2, sign.init_area, self.screen_w, self.screen_h):
                                ncc2 = self._canon_ncc_visible(sign, curr_gray, cand2)
                                if ncc2 is not None and ncc2 >= self.config.min_appearance_ncc:
                                    H_new = H_aff2
                                    inliers = mask_a2.ravel().astype(bool)
                                    new_quad = cand2
                                    sign.bad_appearance_frames = 0
                                    aff_ok = True
                        if not aff_ok:
                            return self._fail_step(sign, curr_gray, new_quad, allow_orb=allow_orb)
                    else:
                        return self._fail_step(sign, curr_gray, new_quad, allow_orb=allow_orb)
                else:
                    sign.bad_appearance_frames = 0

        # Adaptive deadband + zero-lag above 2px motion
        dq = new_quad - sign.screen_quad
        max_delta = float(np.max(np.hypot(dq[:, 0], dq[:, 1])))
        if max_delta < self.config.deadband_px:
            smoothed_quad = sign.screen_quad
            H_final = sign.H_curr
        else:
            if max_delta < 2.0:
                a = self.config.corner_smooth_alpha
                smoothed_quad = (a * new_quad + (1.0 - a) * sign.screen_quad).astype(np.float32)
            else:
                smoothed_quad = new_quad.astype(np.float32)
            if H_new is None:
                H_final = sign.H_curr.copy()
                H_final[0, 2] += float(smoothed_quad[0, 0] - sign.screen_quad[0, 0])
                H_final[1, 2] += float(smoothed_quad[0, 1] - sign.screen_quad[0, 1])
            else:
                H_final = cv2.getPerspectiveTransform(sign.canon_quad, smoothed_quad)

        sign.pts_canon = pts_canon_good[inliers]
        sign.pts_curr_tk = pts_tk_good[inliers]
        sign.screen_quad = smoothed_quad
        sign.H_curr = H_final
        sign.lost_frames = 0
        sign.last_seen_at = time.perf_counter()

        reseed_trig = min(
            self.config.reseed_threshold,
            max(self.config.min_track_points, int(sign.init_pt_count * 0.62)),
        )
        vis_x0 = max(0.0, float(smoothed_quad[:, 0].min()))
        vis_x1 = min(float(self.screen_w), float(smoothed_quad[:, 0].max()))
        vis_y0 = max(0.0, float(smoothed_quad[:, 1].min()))
        vis_y1 = min(float(self.screen_h), float(smoothed_quad[:, 1].max()))
        has_visible_area = (vis_x1 - vis_x0) >= 36.0 and (vis_y1 - vis_y0) >= 16.0
        if allow_reseed and has_visible_area and len(sign.pts_curr_tk) < reseed_trig:
            self._reseed_points(sign, curr_gray)
            sign.init_pt_count = len(sign.pts_curr_tk)

        return True

    def _reseed_points(self, sign: TrackedSign, curr_gray: np.ndarray) -> None:
        scr_w = (
            sign.init_scr_w
            if sign.init_scr_w > 0.0
            else float(np.linalg.norm(sign.screen_quad[1] - sign.screen_quad[0]))
        )
        scr_h = (
            sign.init_scr_h
            if sign.init_scr_h > 0.0
            else float(np.linalg.norm(sign.screen_quad[3] - sign.screen_quad[0]))
        )
        max_pts = (
            min(self.config.max_track_points, 16)
            if (scr_h < 90.0 or scr_w < 135.0)
            else self.config.max_track_points
        )
        candidates = self._detect_features_in_quad(
            curr_gray, sign.screen_quad, max_pts
        )
        if candidates is None:
            return

        existing = sign.pts_curr_tk.reshape(-1, 2)
        cand_flat = candidates.reshape(-1, 2)
        keep_mask = np.ones(len(cand_flat), dtype=bool)
        for i, pt in enumerate(cand_flat):
            if len(existing) > 0:
                dists = np.linalg.norm(existing - pt, axis=1)
                if float(dists.min()) < 5.0:
                    keep_mask[i] = False

        fresh_tk = candidates[keep_mask]
        if len(fresh_tk) == 0:
            return

        inv_s = 1.0 / self._eff_tracking_scale()
        fresh_screen = (fresh_tk.reshape(-1, 2) * inv_s).astype(np.float32)
        try:
            H_inv = np.linalg.inv(sign.H_curr)
        except np.linalg.LinAlgError:
            return

        fresh_canon = cv2.perspectiveTransform(
            fresh_screen.reshape(1, -1, 2), H_inv
        ).reshape(-1, 2)

        # Keep points strictly within canonical plane (+small margin)
        pad_x = sign.canon_w * 0.15
        pad_y = sign.canon_h * 0.15
        in_bounds = (
            (fresh_canon[:, 0] >= -pad_x)
            & (fresh_canon[:, 0] <= sign.canon_w + pad_x)
            & (fresh_canon[:, 1] >= -pad_y)
            & (fresh_canon[:, 1] <= sign.canon_h + pad_y)
        )
        if not np.any(in_bounds):
            return

        fresh_canon = fresh_canon[in_bounds].reshape(-1, 1, 2).astype(np.float32)
        fresh_tk = fresh_tk[in_bounds].reshape(-1, 1, 2).astype(np.float32)

        slots = max(0, self.config.max_track_points - len(sign.pts_curr_tk))
        if slots > 0:
            sign.pts_canon = np.concatenate([sign.pts_canon, fresh_canon[:slots]], axis=0)
            sign.pts_curr_tk = np.concatenate([sign.pts_curr_tk, fresh_tk[:slots]], axis=0)

    def _build_replay_sequence(self, ocr_frame_id: int) -> List[np.ndarray]:
        frames = [g for fid, g in self._history if fid > ocr_frame_id]
        n = len(frames)
        if n <= 10:
            return frames
        step = max(1, n // 10)
        sampled = frames[::step]
        if sampled[-1] is not frames[-1]:
            sampled.append(frames[-1])
        return sampled

    def _replay_signs_batch(
        self,
        signs: List[TrackedSign],
        ocr_tk_gray: np.ndarray,
        replay_frames: List[np.ndarray],
    ) -> List[bool]:
        """Replay optical flow for all candidate signs together in 1 pyramid build per step."""
        if not signs:
            return []
        if not replay_frames:
            return [True] * len(signs)

        init_quads = [s.screen_quad.copy() for s in signs]
        active = list(signs)
        prev_g = ocr_tk_gray
        last_idx = len(replay_frames) - 1
        for step_i, nxt_g in enumerate(replay_frames):
            is_last = step_i == last_idx
            need_reseed = is_last or any(len(s.pts_curr_tk) < 10 for s in active)
            self._step_signs_batch_lk(
                active,
                prev_g,
                nxt_g,
                allow_reseed=need_reseed,
                allow_orb=False,
            )
            prev_g = nxt_g

        final_g = replay_frames[-1]
        ok_list: List[bool] = []
        for idx, s in enumerate(signs):
            if s.lost_frames <= 3:
                ok_list.append(True)
            elif self._try_orb_relocalize(s, final_g):
                ok_list.append(True)
            elif s.ref_thumb is not None:
                # Fallback for small stationary UI buttons that starved of LK points during transition
                q0 = init_quads[idx]
                curr_thumb = self._extract_canon_thumb(final_g, q0)
                if curr_thumb is not None and float(np.sum(s.ref_thumb * curr_thumb)) >= 0.42:
                    s.screen_quad = q0.copy()
                    s.H_curr = cv2.getPerspectiveTransform(s.canon_quad, s.screen_quad)
                    s.lost_frames = 0
                    s.bad_appearance_frames = 0
                    self._reseed_points(s, final_g)
                    ok_list.append(len(s.pts_curr_tk) >= self.config.min_track_points)
                else:
                    ok_list.append(False)
            else:
                ok_list.append(False)
        return ok_list

    def _init_candidate(
        self,
        ocr_tk_gray: np.ndarray,
        cluster: SignCluster,
        overlay_rgba: Optional[np.ndarray],
        compute_orb: bool = True,
    ) -> Optional[TrackedSign]:
        scr_w = float(np.linalg.norm(cluster.screen_quad[1] - cluster.screen_quad[0]))
        scr_h = float(np.linalg.norm(cluster.screen_quad[3] - cluster.screen_quad[0]))
        max_pts = (
            min(self.config.max_track_points, 16)
            if (scr_h < 90.0 or scr_w < 135.0)
            else self.config.max_track_points
        )
        pts_tk = self._detect_features_in_quad(
            ocr_tk_gray, cluster.screen_quad, max_pts
        )
        if pts_tk is None or len(pts_tk) < self.config.min_track_points:
            return None
        inv_s = 1.0 / self._eff_tracking_scale()
        pts_screen = (pts_tk.reshape(-1, 2) * inv_s).astype(np.float32)
        H_inv = np.linalg.inv(cluster.H_init)
        pts_canon = cv2.perspectiveTransform(
            pts_screen.reshape(1, -1, 2), H_inv
        ).reshape(-1, 1, 2).astype(np.float32)

        if compute_orb:
            orb_pts, orb_desc = self._extract_orb_in_quad(
                ocr_tk_gray, cluster.screen_quad, cluster.H_init
            )
            hp_init = self._canon_hp_patch(ocr_tk_gray, cluster.screen_quad)
            ref_thumb = self._extract_canon_thumb(ocr_tk_gray, cluster.screen_quad, hp_in=hp_init)
            x_thr, x_cols = self._x_seg_metrics_from_hp(hp_init) if hp_init is not None else (0.0, 0)
            ext_base = self._measure_ext_cols(ocr_tk_gray, cluster.screen_quad)
        else:
            orb_pts, orb_desc = None, None
            ref_thumb = None
            x_thr, x_cols = 0.0, 0
            ext_base = (0, 0)

        digit_rois: List[Tuple[float, float, float, float]] = []
        if compute_orb and _TRACKER_DIGIT_RE.search(cluster.signature):
            cw = max(1.0, float(cluster.canon_w))
            ch = max(1.0, float(cluster.canon_h))
            for ln, cq in zip(cluster.lines, cluster.line_canon_quads):
                txt = ln.text.strip()
                tlen = len(txt)
                if tlen == 0:
                    continue
                lu0 = float(cq[:, 0].min())
                lu1 = float(cq[:, 0].max())
                lv0 = max(0.0, min(1.0, float(cq[:, 1].min()) / ch))
                lv1 = max(0.0, min(1.0, float(cq[:, 1].max()) / ch))
                for m in _TRACKER_DIGIT_RE.finditer(txt):
                    f0 = max(0.0, (m.start() - 0.5) / float(tlen))
                    f1 = min(1.0, (m.end() + 0.5) / float(tlen))
                    du0 = max(0.0, min(1.0, (lu0 + f0 * (lu1 - lu0)) / cw))
                    du1 = max(0.0, min(1.0, (lu0 + f1 * (lu1 - lu0)) / cw))
                    digit_rois.append((du0, lv0, du1, lv1))
                    if len(digit_rois) >= 4:
                        break
                if len(digit_rois) >= 4:
                    break

        return TrackedSign(
            sign_id=0,
            signature=cluster.signature,
            canon_w=cluster.canon_w,
            canon_h=cluster.canon_h,
            canon_quad=cluster.canon_quad.copy(),
            overlay_rgba=overlay_rgba,
            pts_canon=pts_canon,
            pts_curr_tk=pts_tk,
            H_curr=cluster.H_init.copy(),
            screen_quad=cluster.screen_quad.copy(),
            init_area=_quad_area(cluster.screen_quad),
            init_pt_count=len(pts_tk),
            ref_thumb=ref_thumb,
            orb_canon_pts=orb_pts,
            orb_desc=orb_desc,
            line_count=len(cluster.lines),
            init_scr_w=scr_w,
            init_scr_h=scr_h,
            last_font_scr_px=int(getattr(cluster, "rendered_font_scr_px", 0) or 0),
            x_seg_active_cols=x_cols,
            x_seg_thresh=x_thr,
            x_ext_base=ext_base,
            has_digits=bool(digit_rois),
            digit_rois=digit_rois,
        )

    def _replay_sign(
        self, sign: TrackedSign, ocr_tk_gray: np.ndarray, replay_frames: List[np.ndarray]
    ) -> bool:
        if not replay_frames:
            return True
        prev_g = ocr_tk_gray
        for nxt_g in replay_frames:
            if not self._step_sign_lk(sign, prev_g, nxt_g, allow_reseed=True):
                if sign.lost_frames > 4:
                    # Fallback to direct ORB relocalization on the latest frame if LK lost lock during a sharp turn
                    return self._try_orb_relocalize(sign, replay_frames[-1])
            prev_g = nxt_g
        return True

    def _find_matching_sign_idx(
        self, probe: TrackedSign, exclude_indices: set[int]
    ) -> Optional[int]:
        probe_c = _quad_center(probe.screen_quad)
        probe_d = _quad_diag(probe.screen_quad)

        best_idx: Optional[int] = None
        best_score = 0.0
        for idx, existing in enumerate(self._signs):
            if idx in exclude_indices:
                continue
            iou = _quad_overlap_ratio(existing.screen_quad, probe.screen_quad)
            contain = _quad_containment_ratio(existing.screen_quad, probe.screen_quad)
            sim = _text_similarity(existing.signature, probe.signature)
            dist = float(np.linalg.norm(_quad_center(existing.screen_quad) - probe_c))
            max_d = max(probe_d, _quad_diag(existing.screen_quad))

            tl_dx = abs(float(existing.screen_quad[0, 0] - probe.screen_quad[0, 0]))
            tl_dy = abs(float(existing.screen_quad[0, 1] - probe.screen_quad[0, 1]))
            prefix_len = min(8, len(existing.signature), len(probe.signature))
            is_typewriter_match = (
                tl_dx <= 44.0
                and tl_dy <= 34.0
                and (
                    contain >= 0.45
                    or (
                        prefix_len >= 2
                        and probe.signature[:prefix_len] == existing.signature[:prefix_len]
                    )
                )
            )

            if (
                iou > 0.25
                or contain >= 0.52
                or is_typewriter_match
                or (sim >= 0.75 and dist < max_d * 0.90)
            ):
                score = max(iou, contain * 0.85) * 1.5 + sim + (0.6 if is_typewriter_match else 0.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        return best_idx

    def reconcile_ocr_and_plan(
        self,
        ocr_frame_id: int,
        ocr_frame_bgr: np.ndarray,
        clusters: List[SignCluster],
        prune_unmatched: bool = True,
        roi_y: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[SignCluster, Optional[int]]]:
        """Re-anchor existing drifted signs, prune vanished signs, return clusters needing translation."""
        ocr_tk_gray = self.to_tracking_gray(ocr_frame_bgr)
        probes: List[Tuple[SignCluster, TrackedSign]] = []
        for cluster in clusters:
            probe = self._init_candidate(ocr_tk_gray, cluster, overlay_rgba=None, compute_orb=False)
            if probe is not None:
                probes.append((cluster, probe))

        with self._lock:
            replay_frames = self._build_replay_sequence(ocr_frame_id)

        # Replay all probes together in 1 batched pass outside self._lock
        probe_list = [p for _, p in probes]
        ok_flags = self._replay_signs_batch(probe_list, ocr_tk_gray, replay_frames)
        replayed_probes: List[Tuple[SignCluster, TrackedSign]] = [
            (cluster, probe) for (cluster, probe), ok in zip(probes, ok_flags) if ok
        ]

        pending: List[Tuple[SignCluster, Optional[int]]] = []
        pending_now_quads: List[np.ndarray] = []
        with self._lock:
            latest_tk_gray = self._history[-1][1] if self._history else ocr_tk_gray
            matched_indices: set[int] = set()
            replace_ids: set[int] = set()

            for cluster, probe in replayed_probes:
                match_idx = self._find_matching_sign_idx(probe, matched_indices)
                if match_idx is None:
                    # Skip smaller fragmented OCR sub-box if an active healthy larger sign already covers it
                    overlapped_active = any(
                        ex.lost_frames == 0
                        and _quad_containment_ratio(probe.screen_quad, ex.screen_quad) >= 0.45
                        and len(probe.signature) < int(len(ex.signature) * 0.78)
                        for ex in self._signs
                    )
                    if overlapped_active:
                        continue
                    pending.append((cluster, None))
                    pending_now_quads.append(probe.screen_quad)
                    continue

                matched_indices.add(match_idx)
                existing = self._signs[match_idx]
                existing.missed_ocr = 0
                sim = _text_similarity(existing.signature, probe.signature)
                iou = _quad_overlap_ratio(existing.screen_quad, probe.screen_quad)

                ex_sig = existing.signature
                pr_sig = probe.signature
                ex_x0 = float(existing.screen_quad[:, 0].min())
                ex_x1 = float(existing.screen_quad[:, 0].max())
                pr_x0 = float(probe.screen_quad[:, 0].min())
                pr_x1 = float(probe.screen_quad[:, 0].max())
                ex_w = max(1.0, ex_x1 - ex_x0)
                pr_w = max(1.0, pr_x1 - pr_x0)
                x_extent_grew = (
                    len(pr_sig) >= max(4, len(ex_sig) - 1)
                    and (
                        (pr_w >= ex_w * 1.10 and (pr_w - ex_w) >= 22.0)
                        or ((pr_x1 - ex_x1) >= 22.0 and sim < 0.97)
                    )
                )
                is_strict_typewriter_growth = (
                    len(ex_sig) >= 4
                    and len(pr_sig) >= len(ex_sig) + 3
                    and pr_sig[: min(10, len(ex_sig))] == ex_sig[: min(10, len(ex_sig))]
                )
                alpha_ex = sum(1 for ch in ex_sig if ch.isalpha())
                alpha_pr = sum(1 for ch in pr_sig if ch.isalpha())
                # If the newly detected cluster grew significantly (X-extent expansion, typewriter text, or more lines), re-translate it
                expanded_sign = (
                    x_extent_grew
                    or (len(cluster.lines) > existing.line_count and len(pr_sig) >= len(ex_sig) + 2)
                    or len(pr_sig) >= len(ex_sig) + 5
                    or (alpha_pr >= alpha_ex + 4 and sim < 0.96)
                    or is_strict_typewriter_growth
                    or (
                        len(cluster.lines) <= 2
                        and pr_sig[-1:] in ".!?"
                        and ex_sig[-1:] not in ".!?"
                        and len(pr_sig) >= int(len(ex_sig) * 0.85)
                        and sim < 0.94
                    )
                    or (
                        len(cluster.lines) >= 2
                        and probe.init_area > existing.init_area * 1.45
                        and len(pr_sig) >= int(len(ex_sig) * 0.85)
                        and sim < 0.92
                    )
                )
                ex_ncc_val = self._canon_ncc_visible(existing, latest_tk_gray, existing.screen_quad)
                ex_ncc = 0.0 if ex_ncc_val is None else ex_ncc_val
                digits_ex = _TRACKER_DIGIT_RE.findall(ex_sig)
                digits_pr = _TRACKER_DIGIT_RE.findall(pr_sig)
                # Numeric values inside a sentence must never be swallowed as a minor typo
                digits_changed = bool((digits_ex or digits_pr) and (digits_ex != digits_pr) and ex_ncc < 0.96)
                # Do not overwrite an active healthy longer block with a truncated/garbled single-frame OCR glitch
                is_degraded_glitch = (
                    not digits_changed
                    and existing.lost_frames == 0
                    and ex_ncc >= 0.50
                    and len(ex_sig) >= 10
                    and len(pr_sig) < int(len(ex_sig) * 0.75)
                )
                is_locked_minor_typo = (
                    not digits_changed
                    and existing.lost_frames == 0
                    and (
                        (ex_ncc >= 0.62 and iou >= 0.35 and sim >= 0.55)
                        or (ex_ncc >= 0.42 and iou >= 0.42 and sim >= 0.68)
                    )
                    and len(pr_sig) <= len(ex_sig) + 2
                    and not expanded_sign
                )
                if (not digits_changed and (sim >= 0.80 or is_degraded_glitch or is_locked_minor_typo)) and not expanded_sign:
                    # Same sign: check visual lock on CURRENT frame's gray (latest_tk_gray), never stale ocr_tk_gray
                    if existing.lost_frames == 0 and ex_ncc >= 0.62:
                        need_reanchor = False
                        target_quad = existing.screen_quad
                    else:
                        iou = _quad_overlap_ratio(existing.screen_quad, probe.screen_quad)
                        c_existing = _quad_center(existing.screen_quad)
                        c_probe = _quad_center(probe.screen_quad)
                        center_shift = float(np.linalg.norm(c_probe - c_existing))
                        diag = max(_quad_diag(existing.screen_quad), _quad_diag(probe.screen_quad))

                        # Check how many OCR line centers fall inside existing's tracked quad
                        line_centers_ocr = np.array([l.center for l in cluster.lines], dtype=np.float32)
                        try:
                            H_map = probe.H_curr @ np.linalg.inv(cluster.H_init)
                            line_centers_now = cv2.perspectiveTransform(
                                line_centers_ocr.reshape(1, -1, 2), H_map
                            ).reshape(-1, 2)
                            ex_poly = existing.screen_quad.reshape(4, 2).astype(np.float32)
                            inside_cnt = sum(
                                1
                                for pt in line_centers_now
                                if cv2.pointPolygonTest(ex_poly, (float(pt[0]), float(pt[1])), False) >= 0
                            )
                            inside_frac = inside_cnt / max(1, len(line_centers_now))
                        except np.linalg.LinAlgError:
                            inside_frac = 1.0

                        if iou <= 0.45 or inside_frac < 0.55:
                            target_quad = probe.screen_quad.copy()
                            need_reanchor = True
                        elif sim >= 0.93 and center_shift >= max(16.0, diag * 0.05):
                            delta = (c_probe - c_existing).astype(np.float32)
                            target_quad = (existing.screen_quad + delta).astype(np.float32)
                            need_reanchor = True
                        else:
                            target_quad = existing.screen_quad
                            need_reanchor = False

                    if need_reanchor:
                        H_corr = cv2.getPerspectiveTransform(existing.canon_quad, target_quad)
                        inv_s = 1.0 / self._eff_tracking_scale()
                        pts_screen_now = (probe.pts_curr_tk.reshape(-1, 2) * inv_s).astype(np.float32)
                        try:
                            H_corr_inv = np.linalg.inv(H_corr)
                            pts_canon_reanchored = cv2.perspectiveTransform(
                                pts_screen_now.reshape(1, -1, 2), H_corr_inv
                            ).reshape(-1, 1, 2).astype(np.float32)
                            existing.pts_canon = pts_canon_reanchored
                            existing.pts_curr_tk = probe.pts_curr_tk
                            existing.screen_quad = target_quad
                            existing.H_curr = H_corr
                            existing.init_area = _quad_area(target_quad)
                            existing.init_pt_count = len(probe.pts_curr_tk)
                            new_th = self._extract_canon_thumb(latest_tk_gray, target_quad)
                            if new_th is not None:
                                existing.ref_thumb = new_th
                            existing.bad_appearance_frames = 0
                            existing.lost_frames = 0
                        except np.linalg.LinAlgError:
                            pass
                else:
                    # Text changed or sign expanded from partial view -> re-translate & replace texture
                    cluster.rendered_font_scr_px = existing.last_font_scr_px
                    replace_ids.add(existing.sign_id)
                    pending.append((cluster, existing.sign_id))
                    pending_now_quads.append(probe.screen_quad)

            if prune_unmatched:
                # Prune signs that vanished from screen; evaluate visibility against LATEST frame (latest_tk_gray),
                # and never prune signs outside partial roi_y scans!
                survivors: List[TrackedSign] = []
                for idx, existing in enumerate(self._signs):
                    if idx in matched_indices or existing.sign_id in replace_ids:
                        survivors.append(existing)
                    else:
                        if roi_y is not None:
                            cy_now = float(_quad_center(existing.screen_quad)[1])
                            if cy_now < float(roi_y[0]) - 8.0 or cy_now > float(roi_y[1]) + 8.0:
                                survivors.append(existing)
                                continue

                        ncc_val = self._canon_ncc_visible(existing, latest_tk_gray, existing.screen_quad)
                        ncc = 0.0 if ncc_val is None else ncc_val
                        overlapped_by_pending = any(
                            _quad_overlap_ratio(existing.screen_quad, pq) > 0.22
                            for pq in pending_now_quads
                        )
                        if existing.lost_frames == 0 and ncc >= 0.58:
                            # Still clearly visible on screen; keep alive (apply_ocr_updates absorbs overlapped ones atomically)
                            existing.missed_ocr = 0
                            survivors.append(existing)
                        elif ncc >= (0.45 if overlapped_by_pending else 0.35):
                            existing.missed_ocr += 1
                            if existing.missed_ocr < self.config.max_missed_ocr_scans:
                                survivors.append(existing)
                self._signs = survivors

        return pending

    def apply_ocr_updates(
        self,
        ocr_frame_id: int,
        ocr_frame_bgr: np.ndarray,
        updates: List[Tuple[SignCluster, np.ndarray, Optional[int]]],
    ) -> None:
        """Apply newly translated overlays (inserting new signs or replacing changed ones)."""
        if not updates:
            return
        ocr_tk_gray = self.to_tracking_gray(ocr_frame_bgr)
        prepared: List[Tuple[TrackedSign, Optional[int]]] = []
        for cluster, rgba, replace_id in updates:
            sign = self._init_candidate(ocr_tk_gray, cluster, overlay_rgba=rgba)
            if sign is not None:
                prepared.append((sign, replace_id))

        if not prepared:
            return

        with self._lock:
            replay_frames = self._build_replay_sequence(ocr_frame_id)

        # Replay all new signs together in 1 batched pass outside self._lock
        sign_list = [s for s, _ in prepared]
        ok_flags = self._replay_signs_batch(sign_list, ocr_tk_gray, replay_frames)
        replayed_results: List[Tuple[TrackedSign, Optional[int], bool]] = [
            (sign, replace_id, ok) for (sign, replace_id), ok in zip(prepared, ok_flags)
        ]

        with self._lock:
            for sign, replace_id, ok in replayed_results:
                if not ok:
                    if replace_id is not None:
                        self._signs = [ex for ex in self._signs if ex.sign_id != replace_id]
                    continue

                inserted = False
                if replace_id is not None:
                    for idx, ex in enumerate(self._signs):
                        if ex.sign_id == replace_id:
                            sign.sign_id = replace_id
                            self._signs[idx] = sign
                            inserted = True
                            break

                if not inserted:
                    # Avoid duplicate insert if an overlapping sign already exists
                    dup_idx: Optional[int] = None
                    for idx, ex in enumerate(self._signs):
                        if _quad_overlap_ratio(ex.screen_quad, sign.screen_quad) > 0.35:
                            dup_idx = idx
                            break

                    if dup_idx is not None:
                        sign.sign_id = self._signs[dup_idx].sign_id
                        self._signs[dup_idx] = sign
                    else:
                        sign.sign_id = self._next_id
                        self._next_id += 1
                        self._signs.append(sign)

                # Absorb overlapping stale signs or smaller 1-line fragments belonging to this same board
                self._signs = [
                    ex
                    for ex in self._signs
                    if ex.sign_id == sign.sign_id
                    or not (
                        _quad_overlap_ratio(ex.screen_quad, sign.screen_quad) >= 0.30
                        or (
                            sign.init_area >= ex.init_area * 0.85
                            and _quad_containment_ratio(ex.screen_quad, sign.screen_quad) >= 0.48
                            and _shares_text(ex.signature, sign.signature)
                        )
                    )
                ]

            if len(self._signs) > self.config.max_active_signs:
                self._signs.sort(key=lambda s: (s.missed_ocr == 0, s.init_area), reverse=True)
                self._signs = self._signs[: self.config.max_active_signs]

    def set_static_signs(
        self,
        clusters: List[SignCluster],
        overlays: List[np.ndarray],
    ) -> List[TrackedSign]:
        """Pin static translated signs directly in place (zero tracking/movement for Static Mode)."""
        empty_pts = np.zeros((0, 1, 2), dtype=np.float32)
        static_list: List[TrackedSign] = []
        with self._lock:
            self._dormant_signs.clear()
            for cluster, rgba in zip(clusters, overlays):
                sid = self._next_id
                self._next_id += 1
                static_list.append(
                    TrackedSign(
                        sign_id=sid,
                        signature=cluster.signature,
                        canon_w=cluster.canon_w,
                        canon_h=cluster.canon_h,
                        canon_quad=cluster.canon_quad.copy(),
                        overlay_rgba=rgba,
                        pts_canon=empty_pts,
                        pts_curr_tk=empty_pts,
                        H_curr=cluster.H_init.copy(),
                        screen_quad=cluster.screen_quad.copy(),
                        init_area=_quad_area(cluster.screen_quad),
                    )
                )
            self._signs = static_list
            return list(self._signs)

    def register_ocr_signs(
        self,
        ocr_frame_id: int,
        ocr_frame_bgr: np.ndarray,
        clusters: List[SignCluster],
        overlays: List[np.ndarray],
    ) -> None:
        """Convenience wrapper to register/update OCR clusters with pre-rendered overlays."""
        self.apply_ocr_updates(
            ocr_frame_id,
            ocr_frame_bgr,
            [(c, rgba, None) for c, rgba in zip(clusters, overlays)],
        )
