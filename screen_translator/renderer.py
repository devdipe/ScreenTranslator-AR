from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import AppConfig
from .ocr_engine import SignCluster

log = logging.getLogger(__name__)


class SignRenderer:
    """Renders translated text onto a canonical transparent RGBA plane matching sign colors."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._font_path = config.font_path

    @lru_cache(maxsize=64)
    def _get_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        size = max(6, int(size))
        if self._font_path:
            try:
                return ImageFont.truetype(self._font_path, size=size)
            except Exception:
                pass
        return ImageFont.load_default()

    def _sample_background_rgb(
        self, rectified_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> Tuple[int, int, int]:
        h, w = rectified_bgr.shape[:2]
        gap = max(2, min(4, int(0.08 * max(1, y1 - y0))))
        pad = max(6, min(16, int(0.28 * max(1, y1 - y0))))
        ox0 = max(0, x0 - pad)
        oy0 = max(0, y0 - pad)
        ox1 = min(w, x1 + pad)
        oy1 = min(h, y1 + pad)

        patch = rectified_bgr[oy0:oy1, ox0:ox1]
        if patch.size == 0:
            return (28, 28, 32)

        mask = np.ones(patch.shape[:2], dtype=bool)
        ix0 = max(0, (x0 - gap) - ox0)
        iy0 = max(0, (y0 - gap) - oy0)
        ix1 = min(patch.shape[1], (x1 + gap) - ox0)
        iy1 = min(patch.shape[0], (y1 + gap) - oy0)
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0:iy1, ix0:ix1] = False

        ring = patch[mask]
        if len(ring) < 8:
            # Fallback to immediate border ring if box touches image boundary
            mask2 = np.ones(patch.shape[:2], dtype=bool)
            bx0 = max(0, x0 - ox0)
            by0 = max(0, y0 - oy0)
            bx1 = min(patch.shape[1], x1 - ox0)
            by1 = min(patch.shape[0], y1 - oy0)
            if bx1 > bx0 and by1 > by0:
                mask2[by0:by1, bx0:bx1] = False
            ring = patch[mask2]
        if len(ring) < 8:
            ring = patch.reshape(-1, 3)

        med_bgr = np.median(ring, axis=0)
        return int(med_bgr[2]), int(med_bgr[1]), int(med_bgr[0])

    def _fit_wrapped_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        box_w: int,
        box_h: int,
    ) -> Tuple[List[str], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]:
        text = text.strip()
        if not text:
            font = self._get_font(9)
            return [""], font, 9

        max_font = max(7, min(96, int(box_h * 0.85)))
        min_font = 6

        # First pass: try single line down to ~55% of box_h so single lines stay on their own row
        single_floor = max(min_font, int(max_font * 0.55))
        for sz in range(max_font, single_floor - 1, -1):
            font = self._get_font(sz)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            if tw <= box_w and th <= box_h * 1.05:
                return [text], font, sz

        # Only attempt multi-line wrapping if the OCR box itself is tall & block-shaped (not a single row)
        if box_h >= 44 and (box_w / max(1, box_h)) < 4.5:
            words = text.split()
            for sz in range(max(min_font, int(max_font * 0.58)), min_font - 1, -1):
                font = self._get_font(sz)
                lines = self._wrap_words(draw, words, font, box_w)
                line_h = self._measure_line_height(draw, font)
                total_h = len(lines) * line_h + max(0, len(lines) - 1) * 2
                max_line_w = max(
                    (draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0])
                    for ln in lines
                )
                if total_h <= box_h * 0.92 and max_line_w <= box_w * 1.02:
                    return lines, font, sz

        # Shrink single line down to min_font so it never overlaps adjacent rows
        for sz in range(single_floor - 1, min_font - 1, -1):
            font = self._get_font(sz)
            bbox = draw.textbbox((0, 0), text, font=font)
            if (bbox[2] - bbox[0]) <= box_w * 1.05:
                return [text], font, sz

        font = self._get_font(min_font)
        return [text], font, min_font

    @staticmethod
    def _measure_line_height(
        draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    ) -> int:
        bbox = draw.textbbox((0, 0), "ДgУр", font=font)
        return max(7, bbox[3] - bbox[1])

    @staticmethod
    def _wrap_words(
        draw: ImageDraw.ImageDraw,
        words: List[str],
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        max_w: int,
    ) -> List[str]:
        if not words:
            return [""]
        lines: List[str] = []
        current = words[0]
        for w in words[1:]:
            candidate = f"{current} {w}"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_w:
                current = candidate
            else:
                lines.append(current)
                current = w
        lines.append(current)
        return lines

    def render_sign_rgba(
        self,
        frame_bgr: np.ndarray,
        cluster: SignCluster,
        translated_lines: List[str],
    ) -> np.ndarray:
        """Render a canonical RGBA overlay image of shape (canon_h, canon_w, 4)."""
        cw, ch = cluster.canon_w, cluster.canon_h
        H_inv = np.linalg.inv(cluster.H_init)
        rectified_bgr = cv2.warpPerspective(
            frame_bgr, H_inv, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

        # Build feathered background cover patches per text line
        bg_layer = np.zeros((ch, cw, 4), dtype=np.uint8)
        raw_boxes: List[List[int]] = []
        valid_texts: List[str] = []

        for lquad, tr_text in zip(cluster.line_canon_quads, translated_lines):
            x0 = max(0, int(np.floor(lquad[:, 0].min())) - 5)
            y0 = max(0, int(np.floor(lquad[:, 1].min())) - 2)
            x1 = min(cw, int(np.ceil(lquad[:, 0].max())) + 5)
            y1 = min(ch, int(np.ceil(lquad[:, 1].max())) + 2)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            raw_boxes.append([x0, y0, x1, y1])
            valid_texts.append(tr_text)

        # De-overlap vertically stacked line boxes inside the same cluster so text rows never collide
        n_b = len(raw_boxes)
        is_left_aligned_para = False
        if n_b >= 2:
            max_bw = max(b[2] - b[0] for b in raw_boxes)
            avg_bh = sum(b[3] - b[1] for b in raw_boxes) / float(n_b)
            x0_spread = max(b[0] for b in raw_boxes) - min(b[0] for b in raw_boxes)
            if max_bw >= 4.5 * avg_bh and x0_spread <= max(28, int(avg_bh * 1.4)):
                is_left_aligned_para = True
                max_x1 = max(b[2] for b in raw_boxes)
                dummy_img = Image.new("RGBA", (16, 16))
                dummy_draw = ImageDraw.Draw(dummy_img)
                for i in range(n_b):
                    bx0, by0, bx1, by1 = raw_boxes[i]
                    bh = max(8, by1 - by0)
                    target_font = self._get_font(max(8, int(bh * 0.74)))
                    tb = dummy_draw.textbbox((0, 0), valid_texts[i].strip(), font=target_font)
                    need_w = (tb[2] - tb[0]) + 16
                    if bx0 + need_w > bx1:
                        raw_boxes[i][2] = min(max_x1, max(bx1, bx0 + need_w))

        for i in range(n_b):
            for j in range(i + 1, n_b):
                b1, b2 = raw_boxes[i], raw_boxes[j]
                x_ov = min(b1[2], b2[2]) - max(b1[0], b2[0])
                min_w = min(b1[2] - b1[0], b2[2] - b2[0])
                if x_ov < 0.35 * min_w:
                    continue
                cy1 = 0.5 * (b1[1] + b1[3])
                cy2 = 0.5 * (b2[1] + b2[3])
                if cy1 <= cy2 and b1[3] > b2[1] - 2:
                    mid_y = int(round(0.5 * (b1[3] + b2[1])))
                    b1[3] = max(b1[1] + 8, mid_y - 1)
                    b2[1] = min(b2[3] - 8, mid_y + 1)
                elif cy2 < cy1 and b2[3] > b1[1] - 2:
                    mid_y = int(round(0.5 * (b2[3] + b1[1])))
                    b2[3] = max(b2[1] + 8, mid_y - 1)
                    b1[1] = min(b1[3] - 8, mid_y + 1)

        patch_specs: List[Tuple[int, int, int, int, Tuple[int, int, int]]] = []
        for x0, y0, x1, y1 in raw_boxes:
            bg_rgb = self._sample_background_rgb(rectified_bgr, x0, y0, x1, y1)
            patch_specs.append((x0, y0, x1, y1, bg_rgb))

            # Fill patch RGB and soft alpha mask
            bg_layer[y0:y1, x0:x1, 0] = bg_rgb[0]
            bg_layer[y0:y1, x0:x1, 1] = bg_rgb[1]
            bg_layer[y0:y1, x0:x1, 2] = bg_rgb[2]
            bg_layer[y0:y1, x0:x1, 3] = self.config.patch_alpha

        # Feather only the outer border slightly so core text cover stays opaque
        if patch_specs:
            alpha_ch = bg_layer[:, :, 3]
            blurred = cv2.GaussianBlur(alpha_ch, (5, 5), 1.0)
            bg_layer[:, :, 3] = np.maximum(alpha_ch, blurred)

        pil_img = Image.fromarray(bg_layer, mode="RGBA")
        draw = ImageDraw.Draw(pil_img)

        for (x0, y0, x1, y1, bg_rgb), tr_text in zip(patch_specs, valid_texts):
            avail_w = max(12, x1 - x0)
            cx = 0.5 * (x0 + x1)
            box_h = max(8, y1 - y0)

            wrapped, font, font_sz = self._fit_wrapped_text(draw, tr_text, avail_w, box_h)
            line_h = self._measure_line_height(draw, font)
            total_h = len(wrapped) * line_h + max(0, len(wrapped) - 1)
            cy = 0.5 * (y0 + y1)
            cur_y = int(round(cy - total_h * 0.5))

            lum = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
            if lum < 132:
                fg_rgba = (246, 246, 248, 255)
                stroke_rgba = (12, 12, 16, 210)
            else:
                fg_rgba = (20, 22, 26, 255)
                stroke_rgba = (245, 245, 245, 175)

            stroke_w = 1 if font_sz >= 13 else 0
            for ln in wrapped:
                bbox = draw.textbbox((0, 0), ln, font=font)
                tw = bbox[2] - bbox[0]
                if is_left_aligned_para:
                    tx = max(2, min(cw - tw - 2, x0 + 4))
                else:
                    tx = max(2, min(cw - tw - 2, int(round(cx - tw * 0.5))))
                ty = max(1, min(ch - line_h - 1, cur_y - bbox[1]))
                draw.text(
                    (tx, ty),
                    ln,
                    font=font,
                    fill=fg_rgba,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_rgba,
                )
                cur_y += line_h + 1

        return np.asarray(pil_img, dtype=np.uint8)
