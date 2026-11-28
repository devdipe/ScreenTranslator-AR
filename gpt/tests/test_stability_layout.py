
"""Regression tests for text stability and reading order."""

import threading
import unittest
from unittest.mock import patch

from test_replay import WIDTH, HEIGHT, scene, quad_and_overlay, np, cv2
from screen_translator_alt.config import AppConfig
from screen_translator_alt.ocr_engine import OcrLine, cluster_lines_into_planes
from screen_translator_alt.pipeline import (
    LiveTranslatorPipeline, TranslationBatch, _ordered_cached_translations, translate_clusters_coherent,
)
from screen_translator_alt.renderer import SignRenderer
from screen_translator_alt.tracker import PerspectiveTracker


def box(x, y, w, h):
    return np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])


class OverlayStabilityTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        self.cfg = AppConfig(source_lang="en", target_lang="ru", blend_mode="subtitle")

    def test_single_frame_dropout_and_alternating_ocr_keep_same_bitmap(self):
        text = "Check the bridge for damage"
        frame = scene(text)
        tracker = PerspectiveTracker(self.cfg, (WIDTH, HEIGHT))
        cluster, rgba = quad_and_overlay(frame, text, self.cfg, box(380, 598, 520, 45))
        fid, _ = tracker.push_frame_and_update(frame)
        tracker.apply_ocr_updates(fid, frame, [(cluster, rgba, None)])
        before = tracker.get_snapshot()[0]
        with patch("screen_translator_alt.tracker.time.perf_counter") as clock:
            clock.return_value = 100.0
            _, snapshots = tracker.push_frame_and_update(scene())
            self.assertEqual(len(snapshots), 1)
            for i in range(8):
                clock.return_value = 100.016 + i * 0.016
                bright = cv2.convertScaleAbs(frame, alpha=0.66 + 0.045*i, beta=18 + 2*i)
                fid, _ = tracker.push_frame_and_update(bright)
                varied, _ = quad_and_overlay(bright, text, self.cfg, box(374, 596+i%2, 530+3*i, 46+i%3))
                owner = "turbo" if i % 2 else "normal"
                pending = tracker.reconcile_ocr_and_plan(fid, bright, [varied], owner=owner)
                self.assertEqual(pending, [])
                sign, = tracker.get_snapshot()
                self.assertEqual(sign.sign_id, before.sign_id)
                self.assertIs(sign.overlay_rgba, rgba)
                self.assertTrue(np.array_equal(sign.screen_quad, before.screen_quad))
                self.assertEqual(sign.last_font_scr_px, before.last_font_scr_px)
            clock.return_value += 0.016
            tracker.push_frame_and_update(scene())
            self.assertTrue(tracker.snapshot_for_unchanged_frame())
            clock.return_value += 0.052
            self.assertEqual(tracker.snapshot_for_unchanged_frame(), [])

    def test_partial_read_cannot_displace_visible_tail_across_workers(self):
        complete = "Check the bridge for damage"
        partial = "Check the bridge for da"
        frame = scene(complete)
        tracker = PerspectiveTracker(self.cfg, (WIDTH, HEIGHT))
        long, rgba = quad_and_overlay(frame, complete, self.cfg, box(380, 598, 520, 45))
        short, rgba_short = quad_and_overlay(frame, partial, self.cfg, box(385, 602, 448, 36))
        initial_id, _ = tracker.push_frame_and_update(frame)
        tracker.apply_ocr_updates(initial_id, frame, [(long, rgba, None)], owner="normal")
        current, = tracker.get_snapshot()
        self.assertIsNotNone(current.caption_tail_thumb)

        fid, _ = tracker.push_frame_and_update(frame)
        self.assertEqual(tracker.reconcile_ocr_and_plan(fid, frame, [short], owner="turbo"), [])
        tracker.apply_ocr_updates(fid, frame, [(short, rgba_short, None)], owner="turbo")
        locked, = tracker.get_snapshot()
        self.assertIs(locked.overlay_rgba, rgba)
        self.assertTrue(np.array_equal(locked.screen_quad, current.screen_quad))

        # A genuinely removed suffix should allow the translated caption to shrink.
        edited = frame.copy()
        tail = cv2.perspectiveTransform(current.caption_tail_quad[None], current.H_curr)[0]
        l, t = np.floor(tail.min(axis=0)).astype(int) - 2
        r, b = np.ceil(tail.max(axis=0)).astype(int) + 2
        edited[t:b, l:r] = frame[0, 0]
        fid, _ = tracker.push_frame_and_update(edited)
        pending = tracker.reconcile_ocr_and_plan(fid, edited, [short], owner="turbo")
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0][1], current.sign_id)
        tracker.apply_ocr_updates(fid, edited, [(short, rgba_short, pending[0][1])], owner="turbo")
        updated, = tracker.get_snapshot()
        self.assertEqual(updated.signature, partial.casefold())

    def test_fuller_reading_can_upgrade_turbo_caption(self):
        complete = "Check the bridge for damage"
        partial = "Check the bridge for da"
        frame = scene(complete)
        tracker = PerspectiveTracker(self.cfg, (WIDTH, HEIGHT))
        long, rgba = quad_and_overlay(frame, complete, self.cfg, box(380, 598, 520, 45))
        short, rgba_short = quad_and_overlay(frame, partial, self.cfg, box(385, 602, 448, 36))
        fid, _ = tracker.push_frame_and_update(frame)
        tracker.apply_ocr_updates(fid, frame, [(short, rgba_short, None)], owner="turbo")
        first, = tracker.get_snapshot()
        self.assertIsNotNone(first.caption_tail_thumb)

        fid, _ = tracker.push_frame_and_update(frame)
        pending = tracker.reconcile_ocr_and_plan(fid, frame, [long], owner="normal")
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0][1], first.sign_id)
        tracker.apply_ocr_updates(fid, frame, [(long, rgba, first.sign_id)], owner="normal")
        self.assertEqual(tracker.get_snapshot()[0].signature, complete.casefold())

        fid, _ = tracker.push_frame_and_update(frame)
        self.assertEqual(tracker.reconcile_ocr_and_plan(fid, frame, [short], owner="turbo"), [])

    def test_adjacent_text_does_not_compress_existing_texture(self):
        frame = scene("Check the bridge for damage")
        tracker = PerspectiveTracker(self.cfg, (WIDTH, HEIGHT))
        fid, _ = tracker.push_frame_and_update(frame)
        first, rgba = quad_and_overlay(frame, "Check the bridge", self.cfg, box(390, 590, 480, 40))
        second, rgba_second = quad_and_overlay(frame, "Northern outpost", self.cfg, box(520, 622, 250, 35))
        tracker.apply_ocr_updates(fid, frame, [(first, rgba, None)])
        quad = tracker.get_snapshot()[0].screen_quad
        tracker.apply_ocr_updates(fid, frame, [(second, rgba_second, None)])
        signs = tracker.get_snapshot()
        self.assertEqual(len(signs), 2)
        self.assertTrue(np.array_equal(signs[0].screen_quad, quad))
        self.assertIs(signs[0].overlay_rgba, rgba)

    def test_small_label_geometry_and_beginning_of_overflow(self):
        frame = scene()
        ln = OcrLine(box(550, 607, 36, 18), "Map", 1.0)
        cluster, = cluster_lines_into_planes([ln], frame.shape[:2], self.cfg)
        before = cluster.screen_quad.copy()
        rendered = SignRenderer(self.cfg).render_sign_rgba(
            frame, cluster, ["Начало очень длинной фразы, поместить которую целиком здесь невозможно"]
        )
        self.assertTrue(np.array_equal(cluster.screen_quad, before))
        phys = np.linalg.norm(before[1] - before[0]) / np.linalg.norm(before[3] - before[0])
        self.assertAlmostEqual(cluster.canon_w / cluster.canon_h / phys, 1, delta=0.025)
        self.assertEqual(rendered.shape, (cluster.canon_h, cluster.canon_w, 4))
        self.assertTrue(cluster.rendered_text_lines[0].startswith("Нач"))
        self.assertTrue(cluster.rendered_text_lines[-1].endswith("…"))

    def test_cached_options_wait_for_the_reading_order_in_their_own_column(self):
        lines = [
            OcrLine(box(874, 201 + i * 42, 175 + 9 * i, 22), f"Dialogue option {i + 1}", 1.0)
            for i in range(4)
        ]
        lines.append(OcrLine(box(150, 247, 180, 22), "Map information", 1.0))
        clusters = cluster_lines_into_planes(lines, (HEIGHT, WIDTH), self.cfg)
        pending = [(cluster, None) for cluster in clusters]
        self.assertEqual(len(pending), 5)
        translations = [
            None if c.lines[0].text == "Dialogue option 1" else ["Готово"]
            for c in clusters
        ]
        ready = _ordered_cached_translations(pending, translations)
        self.assertEqual([c.lines[0].text for c, value in zip(clusters, ready) if value],
                         ["Map information"])

    def test_grouped_subtitles_keep_speaker_separate_and_reject_mixed_translation(self):
        self.cfg.source_lang = "ja"
        lines = [
            OcrLine(box(598, 551, 84, 33), "カニア", 1.0),
            OcrLine(box(480, 601, 320, 25), "準備はできていますか。", 1.0),
            OcrLine(box(457, 635, 366, 24), "今日も狩りに出るのかい？", 1.0),
        ]
        name, subtitle = cluster_lines_into_planes(lines, (HEIGHT, WIDTH), self.cfg)
        self.assertFalse(name.is_subtitle)
        self.assertTrue(subtitle.is_subtitle)
        self.assertEqual(len(subtitle.lines), 2)

        class Translator:
            target_lang = "ru"

            def translate_lines(self, queries):
                return ["Ты готова?", queries[1]]

        self.assertEqual(translate_clusters_coherent([subtitle], Translator()), [None])

    def test_inexact_fragment_cannot_overlay_complete_visible_caption(self):
        text = "Check the bridge for damage"
        frame = scene(text)
        tracker = PerspectiveTracker(self.cfg, (WIDTH, HEIGHT))
        full, rgba = quad_and_overlay(frame, text, self.cfg, box(380, 598, 520, 45))
        fragment, small = quad_and_overlay(frame, "Exit", self.cfg, box(523, 603, 110, 34))
        self.assertTrue(full.is_subtitle)
        self.assertFalse(fragment.is_subtitle)
        fid, _ = tracker.push_frame_and_update(frame)
        tracker.apply_ocr_updates(fid, frame, [(full, rgba, None)], owner="turbo")

        fid, _ = tracker.push_frame_and_update(frame)
        self.assertEqual(tracker.reconcile_ocr_and_plan(fid, frame, [fragment], owner="normal"), [])
        tracker.apply_ocr_updates(fid, frame, [(fragment, small, None)], owner="normal")
        sign, = tracker.get_snapshot()
        self.assertIs(sign.overlay_rgba, rgba)

    def test_dialogue_uses_both_rows_despite_tiny_previous_font(self):
        cfg = AppConfig(source_lang="ja", target_lang="ru", blend_mode="subtitle")
        lines = [
            OcrLine(box(411, 592, 458, 28), "それは、とても長い物語だった。", 1.0),
            OcrLine(box(379, 628, 522, 28), "また話す機会があるとは思わなかった。", 1.0),
        ]
        subtitle, = cluster_lines_into_planes(lines, (HEIGHT, WIDTH), cfg)
        self.assertTrue(subtitle.is_subtitle)
        subtitle.is_paragraph = True
        subtitle.rendered_font_scr_px = 8
        words = [
            "Это была очень длинная история, которую я помнила много лет.",
            "Мне казалось, что мы больше никогда к ней не вернёмся.",
        ]
        SignRenderer(cfg).render_sign_rgba(scene(), subtitle, words)
        self.assertGreaterEqual(subtitle.rendered_font_scr_px, 11)
        self.assertEqual(len(subtitle.rendered_text_lines), 2)
        self.assertEqual(" ".join(subtitle.rendered_text_lines), " ".join(words))

    def test_typewriter_releases_latest_complete_line_and_ignores_its_early_reply(self):
        live = LiveTranslatorPipeline.__new__(LiveTranslatorPipeline)
        live._apply_lock = threading.Lock()
        live._stop_event = threading.Event()
        live._generation = 0
        live._static_mode = live._paused = False
        live._subtitle_drafts = []
        frame = scene()
        updated = frame.copy()
        self.cfg.source_lang = "ja"

        def candidate(text, width):
            return cluster_lines_into_planes(
                [OcrLine(box(640 - width * 0.5, 600, width, 24), text, 1.0)],
                frame.shape[:2], self.cfg,
            )[0]

        prefix = candidate("橋の向こう", 115)
        full = candidate("橋の向こうで、待っていてください。", 355)
        self.assertTrue(prefix.is_subtitle)
        draft = TranslationBatch(0, 1, frame, [(prefix, None)], "normal")
        final = TranslationBatch(0, 2, updated, [(full, None)], "turbo")
        with patch("screen_translator_alt.pipeline.time.perf_counter") as clock, \
                patch.object(live, "_submit_translation_lane") as submitted:
            clock.return_value = 10.0
            self.assertIsNone(live._stage_subtitle(draft, "normal", draft.pending[0]))
            clock.return_value = 10.14
            self.assertIsNone(live._stage_subtitle(final, "turbo", final.pending[0]))
            self.assertTrue(live._subtitle_superseded(draft, prefix))
            live._check_subtitle_drafts(0, 2, updated, "turbo", 10.20)
            submitted.assert_not_called()
            live._check_subtitle_drafts(0, 2, updated, "turbo", 10.45)
            self.assertEqual(submitted.call_count, 1)
            self.assertIs(submitted.call_args.args[0].pending[0][0], full)
            live._check_subtitle_drafts(0, 2, updated, "turbo", 10.60)
            self.assertEqual(submitted.call_count, 1)

    def test_final_punctuation_is_a_real_caption_revision(self):
        prefix = "Check the bridge for damage"
        complete = prefix + "!"
        tracker = PerspectiveTracker(self.cfg, (WIDTH, HEIGHT))
        old_frame, new_frame = scene(prefix), scene(complete)
        old, image = quad_and_overlay(old_frame, prefix, self.cfg, box(380, 598, 520, 45))
        final, _ = quad_and_overlay(new_frame, complete, self.cfg, box(379, 598, 523, 45))
        fid, _ = tracker.push_frame_and_update(old_frame)
        tracker.apply_ocr_updates(fid, old_frame, [(old, image, None)], owner="turbo")
        sign, = tracker.get_snapshot()
        fid, _ = tracker.push_frame_and_update(new_frame)
        self.assertEqual(tracker.reconcile_ocr_and_plan(fid, new_frame, [final], owner="turbo"),
                         [(final, sign.sign_id)])

    def test_reading_order_and_coherent_paragraph(self):
        frame = scene()
        lines = [
            OcrLine(box(151, 113, 335, 35), "through the gate near the bridge", 0.99),
            OcrLine(box(683, 50, 180, 34), "North entrance", 0.99),
            OcrLine(box(149, 54, 430, 35), "Follow the path near the river", 0.99),
        ]
        clusters = cluster_lines_into_planes(lines, frame.shape[:2], self.cfg)
        self.assertEqual(len(clusters), 2)
        self.assertEqual(clusters[0].lines[0].text, "Follow the path near the river")
        self.assertEqual(clusters[0].lines[1].text, "through the gate near the bridge")

        class OfflineTranslator:
            def translate_cached_lines(self, queries):
                self.queries = queries
                return ["Сначала иди вдоль реки, затем пройди через ворота у моста", "Северный вход"]

        translator = OfflineTranslator()
        translated = translate_clusters_coherent(clusters, translator, cached_only=True)
        self.assertEqual(translator.queries[0], "Follow the path near the river through the gate near the bridge")
        self.assertTrue(clusters[0].is_paragraph)
        SignRenderer(self.cfg).render_sign_rgba(frame, clusters[0], translated[0])
        result = clusters[0].rendered_text_lines
        self.assertTrue(result[0].startswith("Сначала"))
        self.assertTrue(result[-1].endswith("моста"))
        self.assertEqual(" ".join(result), "Сначала иди вдоль реки, затем пройди через ворота у моста")


if __name__ == "__main__":
    unittest.main()

