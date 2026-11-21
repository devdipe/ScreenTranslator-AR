from __future__ import annotations

from collections import OrderedDict
import logging
import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig
from .ocr_engine import OcrEngine, cluster_lines_into_planes
from .renderer import SignRenderer
from .tracker import PerspectiveTracker
from .translator import GoogleTranslatorService

log = logging.getLogger(__name__)


def _build_game_sign_texture() -> Tuple[np.ndarray, np.ndarray]:
    """Create a textured 3D world wall with a wooden/parchment rules signboard."""
    rng = np.random.default_rng(42)
    world_w, world_h = 900, 620

    # Stone wall background with brick seams and subtle grain so tracking has realistic 3D context
    wall = np.full((world_h, world_w, 3), (68, 72, 78), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(world_h, world_w, 3), dtype=np.int16)
    wall = np.clip(wall.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    for row, y in enumerate(range(0, world_h, 52)):
        cv2.line(wall, (0, y), (world_w, y), (45, 48, 52), 2)
        offset = 55 if row % 2 else 0
        for x in range(offset, world_w, 110):
            cv2.line(wall, (x, y), (x, min(world_h, y + 52)), (45, 48, 52), 2)

    # Wooden signboard frame
    sx0, sy0, sx1, sy1 = 170, 120, 730, 500
    cv2.rectangle(wall, (sx0 - 12, sy0 - 12), (sx1 + 12, sy1 + 12), (42, 62, 92), -1)
    cv2.rectangle(wall, (sx0 - 12, sy0 - 12), (sx1 + 12, sy1 + 12), (24, 34, 52), 4)

    # Aged dark-wood interior
    board = wall[sy0:sy1, sx0:sx1]
    board[:, :] = (46, 60, 78)
    wood_grain = rng.integers(-8, 9, size=board.shape, dtype=np.int16)
    board[:, :] = np.clip(board.astype(np.int16) + wood_grain, 0, 255).astype(np.uint8)
    for y in range(0, sy1 - sy0, 22):
        cv2.line(board, (0, y), (sx1 - sx0, y), (38, 50, 66), 1)

    # Corner bolts
    for bx, by in [(sx0 + 18, sy0 + 18), (sx1 - 18, sy0 + 18), (sx0 + 18, sy1 - 18), (sx1 - 18, sy1 - 18)]:
        cv2.circle(wall, (bx, by), 7, (140, 148, 156), -1)
        cv2.circle(wall, (bx, by), 7, (30, 32, 36), 2)

    # Crisp English rules text painted onto the sign
    lines = [
        ("TOWN RULES", (sx0 + 150, sy0 + 72), 1.35, (235, 225, 195), 3),
        ("1. No magic inside town", (sx0 + 52, sy0 + 145), 0.92, (240, 240, 236), 2),
        ("2. Keep weapons sheathed", (sx0 + 52, sy0 + 208), 0.92, (240, 240, 236), 2),
        ("3. Respect the guards", (sx0 + 52, sy0 + 271), 0.92, (240, 240, 236), 2),
        ("4. Curfew starts at dusk", (sx0 + 52, sy0 + 334), 0.92, (240, 240, 236), 2),
    ]
    for txt, org, scale, color, thick in lines:
        cv2.putText(wall, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 24, 28), thick + 2, cv2.LINE_AA)
        cv2.putText(wall, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    board_corners = np.array(
        [[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]], dtype=np.float32
    )
    return wall, board_corners


def project_3d_camera(
    wall_bgr: np.ndarray,
    board_corners_2d: np.ndarray,
    viewport_size: Tuple[int, int],
    yaw_deg: float,
    pitch_deg: float,
    distance: float,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render the 2D wall plane in 3D space through a pinhole perspective camera."""
    vw, vh = viewport_size
    wh, ww = wall_bgr.shape[:2]

    # Define 3D points of the wall corners on Z=0 plane centered at (0,0,0)
    cx, cy = ww * 0.5, wh * 0.5
    pts_3d = np.array(
        [[-cx, -cy, 0.0], [cx, -cy, 0.0], [cx, cy, 0.0], [-cx, cy, 0.0]],
        dtype=np.float64,
    )

    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    ry = np.array(
        [
            [math.cos(yaw), 0.0, math.sin(yaw)],
            [0.0, 1.0, 0.0],
            [-math.sin(yaw), 0.0, math.cos(yaw)],
        ]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ]
    )
    R = rx @ ry
    f = float(vw) * 0.95
    K = np.array([[f, 0.0, vw * 0.5], [0.0, f, vh * 0.5], [0.0, 0.0, 1.0]])
    t = np.array([[pan_x], [pan_y], [distance]], dtype=np.float64)

    proj = []
    for p in pts_3d:
        cam_p = R @ p.reshape(3, 1) + t
        img_p = K @ cam_p
        proj.append([float(img_p[0, 0] / img_p[2, 0]), float(img_p[1, 0] / img_p[2, 0])])
    dst_corners = np.array(proj, dtype=np.float32)

    src_corners = np.array([[0, 0], [ww, 0], [ww, wh], [0, wh]], dtype=np.float32)
    H_world = cv2.getPerspectiveTransform(src_corners, dst_corners)
    rendered = cv2.warpPerspective(
        wall_bgr, H_world, (vw, vh), flags=cv2.INTER_LINEAR, borderValue=(26, 28, 34)
    )
    projected_board = cv2.perspectiveTransform(
        board_corners_2d.reshape(1, 4, 2), H_world
    ).reshape(4, 2)
    return rendered, projected_board


_OVERLAY_PATCH_CACHE: OrderedDict[Tuple[int, int, Tuple[int, int, int]], Optional[List[Tuple[np.ndarray, np.ndarray]]]] = OrderedDict()


def _extract_opaque_bgr_patches(
    overlay_rgba: np.ndarray,
) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """Extract tight opaque rectangular BGR strips from a rendered sign RGBA overlay.

    Returns None when the overlay uses semi-transparent pixels (< 210 alpha) or
    non-rectangular shapes, so the caller can fall back to exact per-pixel alpha blending.
    """
    oh, ow = overlay_rgba.shape[:2]
    key = (id(overlay_rgba), int(overlay_rgba.ctypes.data), (oh, ow, int(overlay_rgba.strides[0])))
    cached = _OVERLAY_PATCH_CACHE.get(key)
    if key in _OVERLAY_PATCH_CACHE:
        _OVERLAY_PATCH_CACHE.move_to_end(key)
        return cached

    alpha = overlay_rgba[:, :, 3]
    mask = (alpha >= 140).astype(np.uint8)
    nz_count = int(cv2.countNonZero(mask))
    if nz_count == 0:
        _cache_overlay_patches(key, [])
        return []

    # Check if foreground is near-opaque (patch_alpha >= 210 in SignRenderer)
    nz_vals = alpha[mask > 0]
    if int(np.median(nz_vals)) < 210:
        _cache_overlay_patches(key, None)
        return None

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    rects: List[Tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        rx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ry = int(stats[lbl, cv2.CC_STAT_TOP])
        rw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        rh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if rw < 2 or rh < 2:
            continue
        if area >= 0.90 * rw * rh:
            rects.append((rx, ry, rx + rw, ry + rh))
            continue

        # Split non-rectangular merged blocks (e.g. L-shaped paragraph lines) into clean horizontal bands
        sub_mask = mask[ry : ry + rh, rx : rx + rw]
        band_y0 = 0
        band_x0, band_x1 = -1, -1
        for r in range(rh):
            cols = np.flatnonzero(sub_mask[r])
            if cols.size == 0:
                if band_x0 >= 0:
                    rects.append((rx + band_x0, ry + band_y0, rx + band_x1, ry + r))
                    band_x0 = -1
                band_y0 = r + 1
                continue
            cx0, cx1 = int(cols[0]), int(cols[-1]) + 1
            if band_x0 < 0:
                band_y0, band_x0, band_x1 = r, cx0, cx1
            elif abs(cx0 - band_x0) > 6 or abs(cx1 - band_x1) > 6:
                rects.append((rx + band_x0, ry + band_y0, rx + band_x1, ry + r))
                band_y0, band_x0, band_x1 = r, cx0, cx1
        if band_x0 >= 0:
            rects.append((rx + band_x0, ry + band_y0, rx + band_x1, ry + rh))

    # Shrink any slightly concave/padded strip by 1px and ensure filled rect density
    patches: List[Tuple[np.ndarray, np.ndarray]] = []
    for x0, y0, x1, y1 in rects:
        if (x1 - x0) < 2 or (y1 - y0) < 2:
            continue
        sub_a = alpha[y0:y1, x0:x1]
        if float(np.mean(sub_a >= 120)) < 0.85:
            _cache_overlay_patches(key, None)
            return None
        crop_bgr = np.ascontiguousarray(overlay_rgba[y0:y1, x0:x1, 2::-1])
        S = np.array(
            [[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        patches.append((crop_bgr, S))

    _cache_overlay_patches(key, patches)
    return patches


def _cache_overlay_patches(
    key: Tuple[int, int, Tuple[int, int, int]],
    val: Optional[List[Tuple[np.ndarray, np.ndarray]]],
) -> None:
    _OVERLAY_PATCH_CACHE[key] = val
    while len(_OVERLAY_PATCH_CACHE) > 128:
        _OVERLAY_PATCH_CACHE.popitem(last=False)


def composite_rgba_perspective(
    base_bgr: np.ndarray,
    overlay_rgba: np.ndarray,
    H: np.ndarray,
    inplace: bool = False,
) -> np.ndarray:
    """Alpha-blend canonical RGBA overlay onto base_bgr using ROI-clipped 3x3 homography H."""
    out = base_bgr if inplace else base_bgr.copy()
    if overlay_rgba is None or overlay_rgba.size == 0:
        return out
    vh, vw = out.shape[:2]

    patches = _extract_opaque_bgr_patches(overlay_rgba)
    if patches is not None:
        for crop_bgr, S in patches:
            ch, cw = crop_bgr.shape[:2]
            H_sub = H @ S
            src_c = np.array(
                [[[0.0, 0.0], [float(cw), 0.0], [float(cw), float(ch)], [0.0, float(ch)]]],
                dtype=np.float32,
            )
            try:
                dst_pts = cv2.perspectiveTransform(src_c, H_sub).reshape(4, 2)
            except Exception:
                continue
            if not np.all(np.isfinite(dst_pts)):
                continue
            bx0 = max(0, int(math.floor(float(dst_pts[:, 0].min()))) - 1)
            by0 = max(0, int(math.floor(float(dst_pts[:, 1].min()))) - 1)
            bx1 = min(vw, int(math.ceil(float(dst_pts[:, 0].max()))) + 1)
            by1 = min(vh, int(math.ceil(float(dst_pts[:, 1].max()))) + 1)
            bw, bh = bx1 - bx0, by1 - by0
            if bw <= 1 or bh <= 1:
                continue
            Tb = np.array(
                [[1.0, 0.0, -float(bx0)], [0.0, 1.0, -float(by0)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            cv2.warpPerspective(
                crop_bgr,
                Tb @ H_sub,
                (bw, bh),
                dst=out[by0:by1, bx0:bx1],
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_TRANSPARENT,
            )
        return out

    oh, ow = overlay_rgba.shape[:2]
    src_corners = np.array(
        [[[0.0, 0.0], [float(ow), 0.0], [float(ow), float(oh)], [0.0, float(oh)]]],
        dtype=np.float32,
    )
    try:
        dst_pts = cv2.perspectiveTransform(src_corners, H).reshape(4, 2)
    except Exception:
        return out
    if not np.all(np.isfinite(dst_pts)):
        return out

    x0 = max(0, int(math.floor(float(dst_pts[:, 0].min()))) - 1)
    y0 = max(0, int(math.floor(float(dst_pts[:, 1].min()))) - 1)
    x1 = min(vw, int(math.ceil(float(dst_pts[:, 0].max()))) + 1)
    y1 = min(vh, int(math.ceil(float(dst_pts[:, 1].max()))) + 1)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 0 or rh <= 0:
        return out

    T = np.array(
        [[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    H_roi = T @ H
    warped = cv2.warpPerspective(
        overlay_rgba,
        H_roi,
        (rw, rh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    a = warped[:, :, 3:4].astype(np.uint16)
    inv_a = 255 - a
    src_bgr = warped[:, :, 2::-1].astype(np.uint16)
    roi_dst = out[y0:y1, x0:x1]
    t = roi_dst.astype(np.uint16) * inv_a + src_bgr * a + 128
    roi_dst[:] = ((t + (t >> 8)) >> 8).astype(np.uint8)
    return out


def run_interactive_demo(config: AppConfig) -> None:
    """Interactive 3D walk-around demo showing AR text locked to a 3D signboard."""
    wall_bgr, board_corners = _build_game_sign_texture()
    vw, vh = 1280, 720

    ocr = OcrEngine(config)
    translator = GoogleTranslatorService(
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        cache_path=config.cache_file,
    )
    renderer = SignRenderer(config)
    tracker = PerspectiveTracker(config, (vw, vh))

    yaw, pitch, dist = 0.0, 0.0, 980.0
    auto_orbit = True
    t_start = time.perf_counter()
    last_ocr_t = -10.0
    win_name = "ScreenTranslator 3D Demo (W/S/A/D/Q/E move | SPACE auto | R reset | ESC quit)"

    while True:
        now = time.perf_counter()
        if auto_orbit:
            t = now - t_start
            yaw = 34.0 * math.sin(t * 0.75)
            pitch = 14.0 * math.sin(t * 0.5)
            dist = 960.0 - 220.0 * math.sin(t * 0.45)

        frame_bgr, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), yaw, pitch, dist)
        fid, signs = tracker.push_frame_and_update(frame_bgr)

        if not signs and (now - last_ocr_t) > 0.6:
            last_ocr_t = now
            lines = ocr.detect(frame_bgr)
            clusters = cluster_lines_into_planes(lines, frame_bgr.shape[:2], config)
            if clusters:
                all_src = [ln.text for c in clusters for ln in c.lines]
                all_dst = translator.translate_lines(all_src)
                overlays: List[np.ndarray] = []
                cur = 0
                for c in clusters:
                    cnt = len(c.lines)
                    overlays.append(renderer.render_sign_rgba(frame_bgr, c, all_dst[cur : cur + cnt]))
                    cur += cnt
                tracker.register_ocr_signs(fid, frame_bgr, clusters, overlays)
                signs = tracker.get_snapshot()

        display = frame_bgr.copy()
        for s in signs:
            display = composite_rgba_perspective(display, s.overlay_rgba, s.H_curr)
            # Draw subtle tracked corner outline for demo clarity
            pts = s.screen_quad.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(display, [pts], True, (80, 220, 120), 1, cv2.LINE_AA)

        hud = (
            f"Yaw:{yaw:+.1f} Pitch:{pitch:+.1f} Dist:{dist:.0f} | "
            f"Signs:{len(signs)} | Auto:{'ON' if auto_orbit else 'OFF'} | SPACE:Auto WASD/QE:Move ESC:Quit"
        )
        cv2.rectangle(display, (10, 10), (760, 40), (18, 20, 26), -1)
        cv2.putText(display, hud, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)

        cv2.imshow(win_name, display)
        key = cv2.waitKey(16) & 0xFF
        if key == 27:
            break
        elif key == ord(" "):
            auto_orbit = not auto_orbit
        elif key == ord("r"):
            yaw, pitch, dist = 0.0, 0.0, 980.0
            tracker.clear()
        elif key == ord("a"):
            auto_orbit = False
            yaw -= 3.0
        elif key == ord("d"):
            auto_orbit = False
            yaw += 3.0
        elif key == ord("w"):
            auto_orbit = False
            dist = max(540.0, dist - 30.0)
        elif key == ord("s"):
            auto_orbit = False
            dist = min(1550.0, dist + 30.0)
        elif key == ord("q"):
            auto_orbit = False
            pitch = max(-35.0, pitch - 2.5)
        elif key == ord("e"):
            auto_orbit = False
            pitch = min(35.0, pitch + 2.5)

    cv2.destroyAllWindows()
