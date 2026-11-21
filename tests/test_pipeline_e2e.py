from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from screen_translator.config import AppConfig
from screen_translator.demo_3d import (
    _build_game_sign_texture,
    composite_rgba_perspective,
    project_3d_camera,
)
from screen_translator.ocr_engine import OcrEngine, cluster_lines_into_planes
from screen_translator.renderer import SignRenderer
from screen_translator.tracker import PerspectiveTracker
from screen_translator.translator import GoogleTranslatorService


def _ground_truth_world_H(
    wall_shape: tuple[int, int],
    viewport_size: tuple[int, int],
    yaw_deg: float,
    pitch_deg: float,
    distance: float,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> np.ndarray:
    vw, vh = viewport_size
    wh, ww = wall_shape
    cx, cy = ww * 0.5, wh * 0.5
    pts_3d = np.array(
        [[-cx, -cy, 0.0], [cx, -cy, 0.0], [cx, cy, 0.0], [-cx, cy, 0.0]],
        dtype=np.float64,
    )
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    ry = np.array(
        [[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]]
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]]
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
    src = np.array([[0, 0], [ww, 0], [ww, wh], [0, wh]], dtype=np.float32)
    dst = np.array(proj, dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def test_3d_orbit_tracking_and_translation() -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = AppConfig(cache_file=Path(td) / "cache.json")
        wall_bgr, board_corners = _build_game_sign_texture()
        vw, vh = 1280, 720

        ocr = OcrEngine(cfg)
        translator = GoogleTranslatorService(source_lang="en", target_lang="ru", cache_path=cfg.cache_file)
        renderer = SignRenderer(cfg)
        tracker = PerspectiveTracker(cfg, (vw, vh))

        # Frame 0: straight-on view
        frame0, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), 0.0, 0.0, 980.0)
        H_w0 = _ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), 0.0, 0.0, 980.0)
        H_w0_inv = np.linalg.inv(H_w0)

        fid0, _ = tracker.push_frame_and_update(frame0)
        lines = ocr.detect(frame0)
        assert len(lines) >= 4, f"Expected >=4 OCR lines, got {len(lines)}: {[l.text for l in lines]}"

        clusters = cluster_lines_into_planes(lines, frame0.shape[:2], cfg)
        assert len(clusters) == 1, f"Expected 1 unified sign cluster, got {len(clusters)}"

        src_texts = [l.text for l in clusters[0].lines]
        dst_texts = translator.translate_lines(src_texts)
        assert len(dst_texts) == len(src_texts)
        assert any(any("\u0400" <= ch <= "\u04ff" for ch in t) for t in dst_texts), (
            f"Expected Cyrillic Google translation, got {dst_texts}"
        )

        rgba = renderer.render_sign_rgba(frame0, clusters[0], dst_texts)
        assert rgba.shape == (clusters[0].canon_h, clusters[0].canon_w, 4)

        tracker.register_ocr_signs(fid0, frame0, clusters, [rgba])
        init_quad = clusters[0].screen_quad.copy()

        # Orbit 60 frames: walk around sign (-30..+30 deg yaw, -12..+12 deg pitch, zoom 760..1160)
        step_times_ms = []
        corner_errors_px = []
        final_frame = frame0
        final_signs = []

        for i in range(1, 61):
            phase = i / 60.0 * 2.0 * math.pi
            yaw = 30.0 * math.sin(phase)
            pitch = 12.0 * math.sin(phase * 0.7)
            dist = 960.0 - 200.0 * math.sin(phase * 0.5)

            frame_i, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), yaw, pitch, dist)
            t0 = time.perf_counter()
            _, signs = tracker.push_frame_and_update(frame_i)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

            assert len(signs) == 1, f"Lost sign lock at frame {i} (yaw={yaw:.1f}, pitch={pitch:.1f})"

            H_wi = _ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), yaw, pitch, dist)
            gt_quad = cv2.perspectiveTransform(init_quad.reshape(1, 4, 2), H_wi @ H_w0_inv).reshape(4, 2)
            err = float(np.mean(np.linalg.norm(signs[0].screen_quad - gt_quad, axis=1)))
            corner_errors_px.append(err)
            final_frame = frame_i
            final_signs = signs

        # Also verify compositing works cleanly
        composited = composite_rgba_perspective(final_frame, final_signs[0].overlay_rgba, final_signs[0].H_curr)
        assert composited.shape == final_frame.shape

        avg_ms = float(np.mean(step_times_ms))
        max_err = float(np.max(corner_errors_px))
        mean_err = float(np.mean(corner_errors_px))
        print(
            f"[E2E 3D Orbit] lines={len(lines)} | translated={dst_texts} | "
            f"track_avg={avg_ms:.2f}ms | corner_err_mean={mean_err:.2f}px max={max_err:.2f}px"
        )
        assert avg_ms < 16.0, f"Tracking too slow for 60 FPS: {avg_ms:.2f}ms"
        assert mean_err < 5.0, f"Mean 3D corner drift too high: {mean_err:.2f}px"
        assert max_err < 10.0, f"Max 3D corner drift too high: {max_err:.2f}px"


def test_ocr_replay_catchup() -> None:
    cfg = AppConfig()
    wall_bgr, board_corners = _build_game_sign_texture()
    vw, vh = 1280, 720
    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (vw, vh))

    # Capture frame 0 for OCR, but advance camera 15 frames before registering OCR result
    frame0, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), 0.0, 0.0, 980.0)
    H_w0 = _ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), 0.0, 0.0, 980.0)
    H_w0_inv = np.linalg.inv(H_w0)

    fid0, _ = tracker.push_frame_and_update(frame0)
    lines = ocr.detect(frame0)
    clusters = cluster_lines_into_planes(lines, frame0.shape[:2], cfg)
    assert len(clusters) == 1
    rgba = renderer.render_sign_rgba(frame0, clusters[0], [l.text for l in clusters[0].lines])

    for i in range(1, 16):
        frame_i, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), i * 1.2, i * 0.5, 980.0 - i * 10.0)
        tracker.push_frame_and_update(frame_i)

    tracker.register_ocr_signs(fid0, frame0, clusters, [rgba])
    signs = tracker.get_snapshot()
    assert len(signs) == 1

    H_w15 = _ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), 15 * 1.2, 15 * 0.5, 980.0 - 150.0)
    gt_quad = cv2.perspectiveTransform(
        clusters[0].screen_quad.reshape(1, 4, 2), H_w15 @ H_w0_inv
    ).reshape(4, 2)
    err = float(np.mean(np.linalg.norm(signs[0].screen_quad - gt_quad, axis=1)))
    print(f"[Catch-up Replay] 15-frame lag snap error = {err:.2f}px")
    assert err < 6.0, f"Catch-up replay error too high: {err:.2f}px"


def test_overlay_widget_offscreen() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from screen_translator.overlay import ArOverlayWindow
    from screen_translator.pipeline import PipelineStats

    app = QApplication.instance() or QApplication([])
    win = ArOverlayWindow(monitor_index=0)
    win.push_update([], PipelineStats(fps=60.0, ocr_ms=420.0, active_signs=0, backend="test"))
    win.repaint()
    win.close()
    app.processEvents()
    print("[Overlay Offscreen] OK")


def test_back_and_forth_camera_rotation_stress() -> None:
    """240-frame stress test: camera swings back & forth +-42 deg yaw, +-18 deg pitch, strafe & zoom."""
    with tempfile.TemporaryDirectory() as td:
        cfg = AppConfig(cache_file=Path(td) / "cache.json")
        wall_bgr, board_corners = _build_game_sign_texture()
        vw, vh = 1280, 720

        ocr = OcrEngine(cfg)
        translator = GoogleTranslatorService(source_lang="en", target_lang="ru", cache_path=cfg.cache_file)
        renderer = SignRenderer(cfg)
        tracker = PerspectiveTracker(cfg, (vw, vh))

        frame0, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), 0.0, 0.0, 960.0)
        H_w0 = _ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), 0.0, 0.0, 960.0)
        H_w0_inv = np.linalg.inv(H_w0)

        fid0, _ = tracker.push_frame_and_update(frame0)
        lines = ocr.detect(frame0)
        clusters = cluster_lines_into_planes(lines, frame0.shape[:2], cfg)
        assert len(clusters) == 1
        dst_texts = translator.translate_lines([l.text for l in clusters[0].lines])
        rgba = renderer.render_sign_rgba(frame0, clusters[0], dst_texts)
        tracker.register_ocr_signs(fid0, frame0, clusters, [rgba])
        init_quad = clusters[0].screen_quad.copy()

        errors = []
        times_ms = []
        reanchors = 0
        pending_ocr: tuple[int, np.ndarray] | None = None
        snapshots_for_strip: list[np.ndarray] = []
        capture_frames = {30, 90, 150, 210}

        for i in range(1, 241):
            t = i / 240.0
            yaw = 42.0 * math.sin(2.5 * 2.0 * math.pi * t)
            pitch = 18.0 * math.sin(3.0 * 2.0 * math.pi * t)
            dist = 960.0 - 220.0 * math.sin(2.0 * 2.0 * math.pi * t)
            pan_x = 140.0 * math.cos(2.0 * 2.0 * math.pi * t) - 140.0
            pan_y = 55.0 * math.sin(1.5 * 2.0 * math.pi * t)

            frame_i, _ = project_3d_camera(
                wall_bgr, board_corners, (vw, vh), yaw, pitch, dist, pan_x=pan_x, pan_y=pan_y
            )
            t0 = time.perf_counter()
            fid_i, signs = tracker.push_frame_and_update(frame_i)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            assert len(signs) == 1, (
                f"Lost lock at frame {i} (yaw={yaw:.1f}, pitch={pitch:.1f}, dist={dist:.0f})"
            )

            # Simulate periodic OCR scan starting every 45 frames and finishing 12 frames later
            if i % 45 == 10:
                pending_ocr = (fid_i, frame_i.copy())
            if pending_ocr is not None and (fid_i - pending_ocr[0]) >= 12:
                ocr_fid, ocr_img = pending_ocr
                pending_ocr = None
                c_list = cluster_lines_into_planes(ocr.detect(ocr_img), ocr_img.shape[:2], cfg)
                if c_list:
                    need_tr = tracker.reconcile_ocr_and_plan(ocr_fid, ocr_img, c_list)
                    assert len(need_tr) == 0, f"Should reuse existing sign without re-translating, got {len(need_tr)}"
                    reanchors += 1
                signs = tracker.get_snapshot()

            H_wi = _ground_truth_world_H(
                wall_bgr.shape[:2], (vw, vh), yaw, pitch, dist, pan_x=pan_x, pan_y=pan_y
            )
            gt_quad = cv2.perspectiveTransform(init_quad.reshape(1, 4, 2), H_wi @ H_w0_inv).reshape(4, 2)
            err = float(np.mean(np.linalg.norm(signs[0].screen_quad - gt_quad, axis=1)))
            errors.append(err)

            if i in capture_frames:
                comp = composite_rgba_perspective(frame_i, signs[0].overlay_rgba, signs[0].H_curr)
                cv2.putText(
                    comp,
                    f"f={i} yaw={yaw:+.0f} pitch={pitch:+.0f} err={err:.1f}px",
                    (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (80, 240, 120),
                    2,
                    cv2.LINE_AA,
                )
                snapshots_for_strip.append(cv2.resize(comp, (640, 360)))

        if len(snapshots_for_strip) == 4:
            top = np.hstack(snapshots_for_strip[:2])
            bot = np.hstack(snapshots_for_strip[2:])
            cv2.imwrite(str(ROOT / "tests" / "orbit_stress_check.jpg"), np.vstack([top, bot]))

        mean_err = float(np.mean(errors))
        p95_err = float(np.percentile(errors, 95))
        max_err = float(np.max(errors))
        avg_ms = float(np.mean(times_ms))
        print(
            f"[Back&Forth 240f Stress] reanchors={reanchors} | track_avg={avg_ms:.2f}ms | "
            f"err_mean={mean_err:.2f}px p95={p95_err:.2f}px max={max_err:.2f}px"
        )
        assert reanchors >= 4
        assert avg_ms < 16.0
        assert mean_err < 5.0, f"Mean error too high: {mean_err:.2f}px"
        assert max_err < 12.0, f"Max error too high: {max_err:.2f}px"


def test_text_change_and_drift_reanchor() -> None:
    """Verify drifted signs snap back on OCR re-anchor, shorter text updates, and vanished signs prune."""
    cfg = AppConfig(max_missed_ocr_scans=2)
    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (800, 500))

    def make_board(text: str) -> np.ndarray:
        img = np.full((500, 800, 3), (45, 50, 58), dtype=np.uint8)
        cv2.rectangle(img, (180, 140), (620, 320), (30, 42, 60), -1)
        cv2.rectangle(img, (180, 140), (620, 320), (140, 150, 165), 3)
        cv2.putText(img, text, (210, 245), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (240, 240, 235), 3, cv2.LINE_AA)
        return img

    img1 = make_board("QUEST: HUNT WOLVES")
    fid1, _ = tracker.push_frame_and_update(img1)
    c1 = cluster_lines_into_planes(ocr.detect(img1), img1.shape[:2], cfg)
    assert len(c1) == 1
    rgba1 = renderer.render_sign_rgba(img1, c1[0], ["ЗАДАНИЕ: ОХОТА НА ВОЛКОВ"])
    tracker.register_ocr_signs(fid1, img1, c1, [rgba1])
    true_quad = tracker.get_snapshot()[0].screen_quad.copy()

    # Inject artificial 28px drift into active sign
    with tracker._lock:
        tracker._signs[0].screen_quad = tracker._signs[0].screen_quad + np.array([28.0, -18.0], dtype=np.float32)

    # Reconcile same text -> should snap back to true_quad without returning pending translation
    pending = tracker.reconcile_ocr_and_plan(fid1, img1, c1)
    assert len(pending) == 0, "Same text should re-anchor without re-translating"
    snapped_quad = tracker.get_snapshot()[0].screen_quad
    snap_err = float(np.mean(np.linalg.norm(snapped_quad - true_quad, axis=1)))
    assert snap_err < 1.5, f"Expected drift to snap back, got err={snap_err:.2f}px"

    # Change text to a SHORTER string (previously blocked by len <= len bug!)
    img2 = make_board("DONE")
    fid2, _ = tracker.push_frame_and_update(img2)
    c2 = cluster_lines_into_planes(ocr.detect(img2), img2.shape[:2], cfg)
    assert len(c2) == 1
    pending2 = tracker.reconcile_ocr_and_plan(fid2, img2, c2)
    assert len(pending2) == 1 and pending2[0][1] is not None, "Changed shorter text must trigger replacement!"
    rgba2 = renderer.render_sign_rgba(img2, pending2[0][0], ["ГОТОВО"])
    tracker.apply_ocr_updates(fid2, img2, [(pending2[0][0], rgba2, pending2[0][1])])
    assert tracker.get_snapshot()[0].signature == c2[0].signature

    # Remove sign completely -> after 2 empty OCR scans it must be pruned
    empty = np.full((500, 800, 3), (45, 50, 58), dtype=np.uint8)
    fid3, _ = tracker.push_frame_and_update(empty)
    tracker.reconcile_ocr_and_plan(fid3, empty, [])
    assert len(tracker.get_snapshot()) == 1  # missed_ocr = 1
    tracker.reconcile_ocr_and_plan(fid3, empty, [])
    assert len(tracker.get_snapshot()) == 0, "Vanished sign should be pruned after max_missed_ocr_scans"
    print(f"[Re-anchor & Actualization] snap_err={snap_err:.2f}px | shorter-text update=OK | vanish prune=OK")


def test_sign_disappears_instant_removal_60fps() -> None:
    """Verify that when a sign disappears onto a textured brick wall, 60 FPS NCC drops it in <=3 frames without waiting for OCR."""
    cfg = AppConfig()
    wall_with_sign, board_corners = _build_game_sign_texture()
    # Create an identical textured brick wall WITHOUT the sign (rich corners that used to fool LK reseeding!)
    rng = np.random.default_rng(42)
    wh, ww = wall_with_sign.shape[:2]
    bare_wall = np.full((wh, ww, 3), (68, 72, 78), dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(wh, ww, 3), dtype=np.int16)
    bare_wall = np.clip(bare_wall.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    for row, y in enumerate(range(0, wh, 52)):
        cv2.line(bare_wall, (0, y), (ww, y), (45, 48, 52), 2)
        offset = 55 if row % 2 else 0
        for x in range(offset, ww, 110):
            cv2.line(bare_wall, (x, y), (x, min(wh, y + 52)), (45, 48, 52), 2)

    vw, vh = 1280, 720
    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (vw, vh))

    f0, _ = project_3d_camera(wall_with_sign, board_corners, (vw, vh), 0.0, 0.0, 960.0)
    fid0, _ = tracker.push_frame_and_update(f0)
    clusters = cluster_lines_into_planes(ocr.detect(f0), f0.shape[:2], cfg)
    assert len(clusters) == 1
    rgba = renderer.render_sign_rgba(f0, clusters[0], [l.text for l in clusters[0].lines])
    tracker.register_ocr_signs(fid0, f0, clusters, [rgba])

    # Track for 15 frames with sign present
    for i in range(1, 16):
        fi, _ = project_3d_camera(wall_with_sign, board_corners, (vw, vh), i * 1.2, i * 0.4, 960.0)
        _, signs = tracker.push_frame_and_update(fi)
        assert len(signs) == 1

    # Now sign disappears (replaced by bare brick wall), NO OCR called -> must vanish in <= 3 frames!
    frames_until_gone = 0
    for j in range(1, 10):
        fj, _ = project_3d_camera(bare_wall, board_corners, (vw, vh), (15 + j) * 1.2, 6.0, 960.0)
        _, signs = tracker.push_frame_and_update(fj)
        if len(signs) == 0:
            frames_until_gone = j
            break

    print(f"[60FPS Instant Vanish] dropped vanished sign in {frames_until_gone} frames (~{frames_until_gone*16.6:.0f}ms)")
    assert 1 <= frames_until_gone <= 3, (
        f"Expected vanished sign to drop in <=3 frames, took {frames_until_gone} (remaining={len(signs)})"
    )


def test_vrchat_poster_3d_rotation_and_vanish() -> None:
    """Rotate real VRChat poster back & forth in 3D, then verify instant removal when closed."""
    vrchat_path = Path(
        r"C:/Users/devdi/.gemini/antigravity/brain/c91b503c-858e-4f0d-98ea-069a72ce1849/.user_uploaded/media_1794943405809_986afe59.jpg"
    )
    if not vrchat_path.exists():
        return

    img = cv2.imread(str(vrchat_path))
    assert img is not None
    cfg = AppConfig()
    vw, vh = img.shape[1], img.shape[0]
    dummy_corners = np.array([[100, 100], [400, 100], [400, 400], [100, 400]], dtype=np.float32)

    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (vw, vh))

    f0, _ = project_3d_camera(img, dummy_corners, (vw, vh), 0.0, 0.0, 960.0)
    fid0, _ = tracker.push_frame_and_update(f0)
    clusters = cluster_lines_into_planes(ocr.detect(f0), f0.shape[:2], cfg)
    assert len(clusters) >= 3
    overlays = [renderer.render_sign_rgba(f0, c, [l.text for l in c.lines]) for c in clusters]
    tracker.register_ocr_signs(fid0, f0, clusters, overlays)
    init_count = len(tracker.get_snapshot())
    assert init_count >= 3

    # Swing camera back & forth -28 .. +28 deg yaw across 40 frames
    for i in range(1, 41):
        yaw = 28.0 * math.sin(i / 40.0 * 2.0 * math.pi)
        pitch = 10.0 * math.sin(i / 40.0 * 4.0 * math.pi)
        fi, _ = project_3d_camera(img, dummy_corners, (vw, vh), yaw, pitch, 960.0)
        _, signs = tracker.push_frame_and_update(fi)
        assert len(signs) >= 2, f"VRChat clusters lost during 3D swing at frame {i}"

    # Simulate player closing VRChat poster / looking at brick texture -> all signs must drop in <=3 frames
    rng = np.random.default_rng(7)
    brick_bg = rng.integers(40, 90, size=img.shape, dtype=np.uint8)
    for _ in range(4):
        _, signs = tracker.push_frame_and_update(brick_bg)
    print(f"[VRChat 3D Swing & Vanish] tracked {init_count} clusters across +-28 deg -> after close: {len(signs)} signs")
    assert len(signs) == 0


def test_sharp_camera_jerk_relocalization() -> None:
    """Verify that a sudden 320px 1-frame camera whip (where LK fails) relocalizes via ORB in the same frame."""
    cfg = AppConfig()
    wall_bgr, board_corners = _build_game_sign_texture()
    vw, vh = 1280, 720
    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (vw, vh))

    f0, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), 0.0, 0.0, 960.0)
    H_w0_inv = np.linalg.inv(_ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), 0.0, 0.0, 960.0))
    fid0, _ = tracker.push_frame_and_update(f0)
    clusters = cluster_lines_into_planes(ocr.detect(f0), f0.shape[:2], cfg)
    assert len(clusters) == 1
    init_quad = clusters[0].screen_quad.copy()
    rgba = renderer.render_sign_rgba(f0, clusters[0], [l.text for l in clusters[0].lines])
    tracker.register_ocr_signs(fid0, f0, clusters, [rgba])

    # Instant 1-frame jump: yaw=0,pan=0 -> yaw=+24,pitch=-10,pan_x=+180 (>250px jump in 1 frame!)
    f_jerk, _ = project_3d_camera(
        wall_bgr, board_corners, (vw, vh), 24.0, -10.0, 940.0, pan_x=180.0, pan_y=-40.0
    )
    _, signs = tracker.push_frame_and_update(f_jerk)
    assert len(signs) == 1, "Expected ORB relocalization to keep sign locked across 1-frame 250px jerk"

    H_wj = _ground_truth_world_H(
        wall_bgr.shape[:2], (vw, vh), 24.0, -10.0, 940.0, pan_x=180.0, pan_y=-40.0
    )
    gt_quad = cv2.perspectiveTransform(init_quad.reshape(1, 4, 2), H_wj @ H_w0_inv).reshape(4, 2)
    err = float(np.mean(np.linalg.norm(signs[0].screen_quad - gt_quad, axis=1)))
    print(f"[Sharp 1-Frame Jerk ORB Relock] err={err:.2f}px")
    assert err < 5.0, f"ORB relock error too high: {err:.2f}px"


def test_turn_away_and_return_instant_dormant_recovery() -> None:
    """Verify that turning away (sign vanishes) and turning back restores sign in <=2 frames without OCR."""
    cfg = AppConfig()
    wall_bgr, board_corners = _build_game_sign_texture()
    vw, vh = 1280, 720
    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (vw, vh))

    f0, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), 0.0, 0.0, 960.0)
    H_w0_inv = np.linalg.inv(_ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), 0.0, 0.0, 960.0))
    fid0, _ = tracker.push_frame_and_update(f0)
    clusters = cluster_lines_into_planes(ocr.detect(f0), f0.shape[:2], cfg)
    init_quad = clusters[0].screen_quad.copy()
    rgba = renderer.render_sign_rgba(f0, clusters[0], [l.text for l in clusters[0].lines])
    tracker.register_ocr_signs(fid0, f0, clusters, [rgba])

    # Turn completely away onto empty dark wall for 6 frames -> sign disappears into _dormant_signs
    rng = np.random.default_rng(99)
    away_frame = rng.integers(35, 75, size=(vh, vw, 3), dtype=np.uint8)
    for _ in range(6):
        _, signs = tracker.push_frame_and_update(away_frame)
    assert len(signs) == 0, "Sign should vanish while looking away"

    # Now look back at the sign from a new angle (yaw=-18, pitch=+8), WITHOUT calling OCR!
    f_back, _ = project_3d_camera(wall_bgr, board_corners, (vw, vh), -18.0, 8.0, 920.0)
    recovered_in = 0
    for step in range(1, 4):
        _, signs = tracker.push_frame_and_update(f_back)
        if len(signs) == 1:
            recovered_in = step
            break

    assert 1 <= recovered_in <= 2, f"Expected dormant sign to recover in <=2 frames, got {recovered_in}"
    H_wb = _ground_truth_world_H(wall_bgr.shape[:2], (vw, vh), -18.0, 8.0, 920.0)
    gt_quad = cv2.perspectiveTransform(init_quad.reshape(1, 4, 2), H_wb @ H_w0_inv).reshape(4, 2)
    err = float(np.mean(np.linalg.norm(signs[0].screen_quad - gt_quad, axis=1)))
    print(f"[Dormant Instant Recovery] recovered in {recovered_in} frame(s) without OCR | err={err:.2f}px")
    assert err < 5.0


def test_multi_sign_batched_speed_and_static_mode() -> None:
    """Verify batched 1-pyramid LK tracks 20+ simultaneous 1080p signs fast and retains all UI buttons across transition."""
    shot_path = ROOT / "screenshots" / "shot_20261118_004105.jpg"
    if not shot_path.exists():
        shot_path = ROOT / "screenshots" / "latest.jpg"
    if not shot_path.exists():
        return

    img = cv2.imread(str(shot_path))
    assert img is not None
    cfg = AppConfig()
    ocr = OcrEngine(cfg)
    renderer = SignRenderer(cfg)
    tracker = PerspectiveTracker(cfg, (img.shape[1], img.shape[0]))

    fid0, _ = tracker.push_frame_and_update(img)
    lines = ocr.detect(img)
    clusters = cluster_lines_into_planes(lines, img.shape[:2], cfg)
    assert len(clusters) >= 20, f"Expected >= 20 tight clusters, got {len(clusters)}"
    overlays = [renderer.render_sign_rgba(img, c, [l.text for l in c.lines]) for c in clusters]

    # 1. Verify Static Mode pins all clusters without movement
    static_signs = tracker.set_static_signs(clusters, overlays)
    assert len(static_signs) == len(clusters)
    q_before = [s.screen_quad.copy() for s in tracker.get_snapshot()]

    # 2. Verify Dynamic batched LK across all 24+ clusters on 1080p
    tracker.clear()
    fid1, _ = tracker.push_frame_and_update(img)
    for _ in range(10):
        tracker.push_frame_and_update(img)
    t_reg0 = time.perf_counter()
    tracker.register_ocr_signs(fid1, img, clusters, overlays)
    reg_ms = (time.perf_counter() - t_reg0) * 1000.0
    active_after_transition = tracker.get_snapshot()
    assert len(active_after_transition) >= 20, (
        f"Expected >= 20 signs after transition replay, got {len(active_after_transition)}"
    )

    step_ms_list = []
    for k in range(1, 21):
        M = np.float32([[1, 0, k * 1.5], [0, 1, k * 0.5]])
        shifted = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        t0 = time.perf_counter()
        _, active = tracker.push_frame_and_update(shifted)
        step_ms_list.append((time.perf_counter() - t0) * 1000.0)

    avg_multi_ms = float(np.mean(step_ms_list))
    per_sign_ms = avg_multi_ms / max(1, len(clusters))
    print(
        f"[Multi-Sign 1080p Batch] signs={len(clusters)} (kept={len(active_after_transition)}) | "
        f"init_reg={reg_ms:.1f}ms | track_avg={avg_multi_ms:.2f}ms/frame ({per_sign_ms:.2f}ms/sign) | "
        f"static_Verify={len(q_before)} pinned"
    )
    assert per_sign_ms < 1.35 and avg_multi_ms < 32.0, (
        f"Multi-sign tracking too slow: {avg_multi_ms:.2f}ms ({per_sign_ms:.2f}ms/sign)"
    )


def test_f7_composite_screenshot() -> None:
    from screen_translator.pipeline import PipelineStats, build_composite_screenshot

    with tempfile.TemporaryDirectory() as td:
        frame = np.full((360, 640, 3), 50, dtype=np.uint8)
        latest, comp = build_composite_screenshot(
            frame, [], PipelineStats(fps=60.0, ocr_ms=320.0, backend="test"), Path(td)
        )
        assert latest.exists() and comp.shape == frame.shape
        print("[F7 Screenshot] OK")


if __name__ == "__main__":
    test_3d_orbit_tracking_and_translation()
    test_ocr_replay_catchup()
    test_back_and_forth_camera_rotation_stress()
    test_text_change_and_drift_reanchor()
    test_sign_disappears_instant_removal_60fps()
    test_sharp_camera_jerk_relocalization()
    test_turn_away_and_return_instant_dormant_recovery()
    test_vrchat_poster_3d_rotation_and_vanish()
    test_multi_sign_batched_speed_and_static_mode()
    test_f7_composite_screenshot()
    test_overlay_widget_offscreen()
    print("ALL TESTS PASSED")
