from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import AppConfig, font_for_lang
from .ocr_engine import SignCluster

log = logging.getLogger(__name__)


def _clamp_rgb_tuple(arr: np.ndarray) -> Tuple[int, int, int]:
    return (
        int(np.clip(round(float(arr[0])), 0, 255)),
        int(np.clip(round(float(arr[1])), 0, 255)),
        int(np.clip(round(float(arr[2])), 0, 255)),
    )


class SignRenderer:
    """Renders translated text onto a canonical transparent RGBA plane matching sign colors and gradients."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._font_path = config.font_path
        self._dummy_img = Image.new("RGBA", (16, 16))
        self._dummy_draw = ImageDraw.Draw(self._dummy_img)

    @lru_cache(maxsize=128)
    def _get_font_for_path(
        self, font_path: str, size: int
    ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        size = max(6, int(size))
        if font_path:
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                pass
        return ImageFont.load_default()

    @lru_cache(maxsize=32)
    def _resolve_font_path(self, target_lang: str) -> str:
        fpath = font_for_lang(target_lang, self._font_path)
        tl = target_lang.lower()
        if tl not in ("ja", "ko", "zh-cn", "zh-tw", "th", "hi", "ar", "he"):
            for bold_cand in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
                if os.path.exists(bold_cand):
                    fpath = bold_cand
                    break
        return fpath

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        return self._get_font_for_path(self._resolve_font_path(self.config.target_lang or "ru"), size)

    def _sample_background_rgb(
        self, rectified_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> Tuple[int, int, int]:
        h, w = rectified_bgr.shape[:2]
        gap = 1
        pad = max(3, min(9, int(0.16 * max(1, y1 - y0))))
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
        if len(ring) > 320:
            step = max(2, len(ring) // 160)
            ring = ring[::step]

        med_bgr = np.median(ring, axis=0)
        return int(med_bgr[2]), int(med_bgr[1]), int(med_bgr[0])

    def _reconstruct_patch_bg(
        self, rectified_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int
    ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        """Build a smooth gradient clean-plate matching the border strips around [x0:x1, y0:y1]."""
        pw = max(1, x1 - x0)
        ph = max(1, y1 - y0)
        med_rgb = self._sample_background_rgb(rectified_bgr, x0, y0, x1, y1)
        base_rgb = np.array(med_rgb, dtype=np.float32)

        if self.config.blend_mode == "subtitle":
            sub_rgb = np.array([16.0, 18.0, 24.0], dtype=np.float32)
            grad = np.broadcast_to(sub_rgb.reshape(1, 1, 3), (ph, pw, 3)).astype(np.uint8)
            return grad, (16, 18, 24)

        h, w = rectified_bgr.shape[:2]
        pad = max(4, min(14, int(0.22 * ph)))

        def _strip_rgb(sy0: int, sy1: int, sx0: int, sx1: int) -> np.ndarray:
            sy0c = max(0, min(h - 1, sy0))
            sy1c = max(sy0c + 1, min(h, sy1))
            sx0c = max(0, min(w - 1, sx0))
            sx1c = max(sx0c + 1, min(w, sx1))
            region = rectified_bgr[sy0c:sy1c, sx0c:sx1c]
            if region.size == 0:
                return base_rgb
            flat = region.reshape(-1, 3)
            if len(flat) > 240:
                flat = flat[:: max(2, len(flat) // 120)]
            med_bgr = np.median(flat, axis=0)
            rgb = np.array([med_bgr[2], med_bgr[1], med_bgr[0]], dtype=np.float32)
            # Reject outlier bright borders/icons far from overall ring median
            if float(np.linalg.norm(rgb - base_rgb)) > 68.0:
                return base_rgb
            return rgb

        c_top = _strip_rgb(y0 - pad, y0, x0, x1) if y0 >= 2 else base_rgb
        c_bot = _strip_rgb(y1, y1 + pad, x0, x1) if y1 <= h - 2 else base_rgb
        c_left = _strip_rgb(y0, y1, x0 - pad, x0) if x0 >= 2 else base_rgb
        c_right = _strip_rgb(y0, y1, x1, x1 + pad) if x1 <= w - 2 else base_rgb

        # Bilinear blend between vertical and horizontal border gradients
        ys = np.linspace(0.0, 1.0, ph, dtype=np.float32).reshape(ph, 1, 1)
        xs = np.linspace(0.0, 1.0, pw, dtype=np.float32).reshape(1, pw, 1)
        grad_v = (1.0 - ys) * c_top.reshape(1, 1, 3) + ys * c_bot.reshape(1, 1, 3)
        grad_h = (1.0 - xs) * c_left.reshape(1, 1, 3) + xs * c_right.reshape(1, 1, 3)
        grad_rgb = np.clip(0.62 * grad_v + 0.38 * grad_h, 0, 255).astype(np.uint8)
        return grad_rgb, _clamp_rgb_tuple(base_rgb)

    def _sample_foreground_rgb(
        self,
        rectified_bgr: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        bg_rgb: Tuple[int, int, int],
        grad_rgb: np.ndarray | None = None,
    ) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int], float]:
        """Extract exact core glyph ink color against local gradient with gentle contrast safety."""
        lum_bg = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        if self.config.blend_mode == "subtitle":
            return (248, 250, 252), (10, 12, 16, 185), 220.0

        default_fg = (248, 250, 252) if lum_bg < 145 else (20, 22, 26)
        stroke = (10, 12, 16, 130) if lum_bg < 145 else (246, 247, 250, 120)
        if self.config.blend_mode == "contrast":
            return default_fg, (10, 12, 16, 175) if lum_bg < 145 else (246, 247, 250, 160), 220.0

        patch_bgr = rectified_bgr[y0:y1, x0:x1]
        ph, pw = patch_bgr.shape[:2]
        if ph < 4 or pw < 6:
            return default_fg, stroke, abs(240.0 - lum_bg)

        # Crop slightly inside padding box so adjacent icons/borders don't skew glyph color
        mx = 2 if pw >= 18 else (1 if pw >= 10 else 0)
        my = 1 if ph >= 8 else 0
        patch_rgb = patch_bgr[my : ph - my, mx : pw - mx, ::-1].astype(np.float32)
        if grad_rgb is not None and grad_rgb.shape[:2] == (ph, pw):
            local_bg = grad_rgb[my : ph - my, mx : pw - mx].astype(np.float32)
        else:
            local_bg = np.array(bg_rgb, dtype=np.float32).reshape(1, 1, 3)

        # Sample bright saturated ink (e.g., yellow/cyan anime subtitles) BEFORE p90 filtering,
        # since thick black outlines on white scenes can dominate raw L1 difference.
        patch_chroma = patch_rgb.max(axis=2) - patch_rgb.min(axis=2)
        bg_chroma = local_bg.max(axis=2) - local_bg.min(axis=2)
        patch_lum = 0.299 * patch_rgb[:, :, 0] + 0.587 * patch_rgb[:, :, 1] + 0.114 * patch_rgb[:, :, 2]
        sat_mask = (patch_chroma >= bg_chroma + 50.0) & (patch_chroma >= 65.0) & (patch_lum >= 115.0)
        n_sat = int(np.count_nonzero(sat_mask))
        if n_sat >= max(8, int(0.025 * patch_rgb.shape[0] * patch_rgb.shape[1])):
            ink = np.median(patch_rgb[sat_mask], axis=0)
            fg_rgb = _clamp_rgb_tuple(ink)
            lum_fg = 0.299 * fg_rgb[0] + 0.587 * fg_rgb[1] + 0.114 * fg_rgb[2]
            return fg_rgb, (10, 12, 16, 195), abs(lum_fg - lum_bg)

        diff = np.abs(patch_rgb - local_bg).sum(axis=2)
        p90 = float(np.percentile(diff, 90))
        if p90 < 36.0:
            return default_fg, stroke, abs(240.0 - lum_bg)

        mask = diff >= max(36.0, p90)
        sel_px = patch_rgb[mask]
        sel_bg = np.broadcast_to(local_bg, patch_rgb.shape)[mask]
        sel_diff = diff[mask]
        if len(sel_px) < 4:
            return default_fg, stroke, abs(240.0 - lum_bg)

        lum_px = 0.299 * sel_px[:, 0] + 0.587 * sel_px[:, 1] + 0.114 * sel_px[:, 2]
        lum_loc = 0.299 * sel_bg[:, 0] + 0.587 * sel_bg[:, 1] + 0.114 * sel_bg[:, 2]
        dlum = lum_px - lum_loc

        # Separate bright-text vs dark-text vs chromatic-text pixels;
        # guard against thick black outlines on white/yellow anime subtitles overpowering core fill.
        pos_mask = dlum >= 16.0
        neg_mask = dlum <= -16.0
        chroma = sel_px.max(axis=1) - sel_px.min(axis=1)
        bright_core = (dlum >= 16.0) | ((chroma >= 55.0) & (lum_px >= 120.0))
        pos_score = float(sel_diff[pos_mask].sum()) if np.any(pos_mask) else 0.0
        neg_score = float(sel_diff[neg_mask].sum()) if np.any(neg_mask) else 0.0
        bright_frac = float(np.count_nonzero(bright_core)) / max(1.0, float(len(sel_px)))

        if bright_frac >= 0.18 and float(sel_px[bright_core][:, 0].size) >= 4 and (lum_loc.mean() >= 85.0 or pos_score > 0.0):
            cand_px, cand_d = sel_px[bright_core], sel_diff[bright_core]
        elif pos_score > neg_score * 1.15:
            cand_px, cand_d = sel_px[pos_mask], sel_diff[pos_mask]
        elif neg_score > pos_score * 1.15:
            cand_px, cand_d = sel_px[neg_mask], sel_diff[neg_mask]
        else:
            cand_px, cand_d = sel_px, sel_diff

        # Take the upper-half core strokes inside the winning polarity to strip antialiased edge tint
        if len(cand_px) >= 6:
            core_cut = float(np.median(cand_d))
            cand_px = cand_px[cand_d >= core_cut]
        ink = np.median(cand_px, axis=0)
        lum_fg = 0.299 * float(ink[0]) + 0.587 * float(ink[1]) + 0.114 * float(ink[2])

        fg_chroma_raw = float(ink.max() - ink.min())
        min_contrast = 125.0 if fg_chroma_raw < 42.0 else 95.0
        contrast = abs(lum_fg - lum_bg)
        wrong_polarity = (lum_bg < 95.0 and lum_fg < lum_bg) or (lum_bg > 165.0 and lum_fg > lum_bg)
        if contrast < min_contrast or wrong_polarity:
            target_arr = np.array(default_fg, dtype=np.float32)
            if wrong_polarity or contrast < 45.0:
                blend_t = 0.88
            else:
                blend_t = min(0.92, max(0.55, (min_contrast - contrast) / max(30.0, abs(float(target_arr.mean()) - lum_fg) + 20.0)))
            ink = (1.0 - blend_t) * ink + blend_t * target_arr
            lum_fg = 0.299 * float(ink[0]) + 0.587 * float(ink[1]) + 0.114 * float(ink[2])
            contrast = abs(lum_fg - lum_bg)

        fg_rgb = _clamp_rgb_tuple(ink)
        stroke_col = (10, 12, 16, 120) if lum_fg > lum_bg else (245, 246, 250, 110)
        return fg_rgb, stroke_col, contrast

    def _fit_wrapped_text(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        box_w: int,
        box_h: int,
        tex_scale: float = 1.0,
        max_font_override: int = 0,
    ) -> Tuple[List[str], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]:
        text = text.strip()
        scr_bh = float(box_h) / max(1.0, tex_scale)
        fscale = max(0.75, min(2.0, float(getattr(self.config, "font_scale", 1.0) or 1.0)))
        base_min = 10.0 if scr_bh >= 16.0 else 8.0
        min_font = max(8, int(round(base_min * min(1.30, max(0.90, fscale)) * tex_scale)))
        if not text:
            font = self._get_font(max(10, min_font))
            return [""], font, max(10, min_font)

        # Quantize target screen font height to 2px steps so slight OCR box jitter never jumps text size
        offset = int(getattr(self.config, "font_offset_px", 0) or 0)
        scr_q = max(10, int(round((scr_bh * 0.72 * fscale + offset) / 2.0) * 2))
        natural_max = max(min_font, min(148, int(round(scr_q * tex_scale))))
        if max_font_override > 0:
            max_font = max(min_font, min(natural_max, int(max_font_override)))
            if 0.65 * natural_max <= max_font_override <= 1.25 * natural_max:
                max_font = max(min_font, min(140, int(max_font_override)))
        else:
            max_font = natural_max

        single_floor = max(min_font, int(max_font * 0.62))
        abs_min = max(7, int(round(9.0 * tex_scale)))
        def fit_single(min_size: int, max_size: int, width: float, height: float):
            best = None
            while min_size <= max_size:
                size = (min_size + max_size) // 2
                font = self._get_font(size)
                x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
                if x1 - x0 <= width and y1 - y0 <= height:
                    best = ([text], font, size)
                    min_size = size + 1
                else:
                    max_size = size - 1
            return best

        preferred = fit_single(single_floor, max_font, box_w, box_h * 1.05)
        if preferred is not None:
            return preferred

        if box_h >= int(round(24.0 * tex_scale)) and (box_w / max(1, box_h)) < 8.5:
            words = text.split()
            if len(words) >= 2:
                for sz in range(max(abs_min, int(max_font * 0.68)), abs_min - 1, -1):
                    font = self._get_font(sz)
                    lines = self._wrap_words(draw, words, font, box_w)
                    line_h = self._measure_line_height(draw, font)
                    total_h = len(lines) * line_h + max(0, len(lines) - 1) * max(1, int(round(1.5 * tex_scale)))
                    max_line_w = max(
                        (bounds[2] - bounds[0]) for bounds in (draw.textbbox((0, 0), ln, font=font) for ln in lines)
                    )
                    if total_h <= box_h * 1.04 and max_line_w <= box_w * 1.01:
                        return lines, font, sz

        compact = fit_single(abs_min, single_floor - 1, box_w * 1.01, box_h * 1.05)
        if compact is not None:
            return compact

        font = self._get_font(abs_min)
        return [self._fit_prefix(draw, text, font, box_w)], font, abs_min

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

    @staticmethod
    def _fit_prefix(draw, text, font, max_width: int) -> str:
        """Keep the reading start when even the smallest readable font cannot fit."""
        def width(value: str) -> int:
            left, _, right, _ = draw.textbbox((0, 0), value, font=font)
            return right - left

        if width(text) <= max_width:
            return text
        if width("…") > max_width:
            return ""
        lo, hi = 0, len(text)
        while lo < hi:
            count = (lo + hi + 1) // 2
            if width(text[:count].rstrip() + "…") <= max_width:
                lo = count
            else:
                hi = count - 1
        prefix = text[:lo].rstrip()
        if lo < len(text) and prefix and not text[lo].isspace():
            complete, space, _ = prefix.rpartition(" ")
            if space and len(complete) >= max(3, int(0.6 * len(prefix))):
                prefix = complete
        return prefix.rstrip(" ,;:") + "…"

    def _fit_paragraph(self, draw, texts, specs, scale: float, inset: int, hint: int, *, subtitle: bool = False):
        text = " ".join(value.strip() for value in texts if value.strip())
        words = text.split()
        separator = " "
        if len(words) == 1 and self.config.target_lang.lower() in ("ja", "zh-cn", "zh-tw"):
            words, separator = list(text), ""
        widths = [max(1, spec[2] - spec[0] - 2 * inset) for spec in specs]
        min_height = min(spec[3] - spec[1] for spec in specs)
        minimum = max(11.0 * scale, 0.47 * min_height) if subtitle else 8.0 * scale
        font_min = max(6, min(120, int(round(minimum))))
        font_max = min(148, max(font_min, int(round(min_height * 0.66 * self.config.font_scale))))
        if hint and (not subtitle or hint >= 0.78 * font_max):
            font_max = max(font_min, min(hint, font_max))

        def fill_rows(font, fit_tail: bool):
            index = 0
            rows = []
            for row, width in enumerate(widths):
                start = index
                reserve = len(widths) - row - 1 if subtitle and len(words) >= 2 * len(widths) else 0
                limit = len(words) - reserve
                while index < limit:
                    candidate = separator.join(words[start:index + 1])
                    x0, _, x1, _ = draw.textbbox((0, 0), candidate, font=font)
                    if x1 - x0 > width:
                        break
                    index += 1
                line = separator.join(words[start:index])
                if not line and index < len(words) and not fit_tail:
                    return None
                if fit_tail and index < len(words) and (row == len(widths) - 1 or not line):
                    line = self._fit_prefix(draw, separator.join(words[start:]), font, width)
                    index = len(words)
                rows.append(line)
            return rows if index == len(words) else None

        for size in range(font_max, font_min - 1, -1):
            font = self._get_font(size)
            if subtitle and len(texts) == len(widths) and all(texts) and all(
                draw.textlength(value, font=font) <= width for value, width in zip(texts, widths)
            ):
                return [([value], font, size) for value in texts]
            rows = fill_rows(font, False)
            if rows is not None:
                return [([row], font, size) for row in rows]
        font = self._get_font(font_min)
        return [([row], font, font_min) for row in fill_rows(font, True)]

    def render_sign_rgba(
        self,
        frame_bgr: np.ndarray,
        cluster: SignCluster,
        translated_lines: List[str],
    ) -> np.ndarray:
        """Render a canonical RGBA overlay image of shape (canon_h, canon_w, 4)."""
        cw, ch = cluster.canon_w, cluster.canon_h
        scr_w = max(1.0, float(np.linalg.norm(cluster.screen_quad[1] - cluster.screen_quad[0])))
        tex_scale = max(1.0, float(cw) / scr_w)
        hint_scr_px = int(getattr(cluster, "rendered_font_scr_px", 0) or 0)
        hint_canon_px = int(round(hint_scr_px * tex_scale)) if hint_scr_px > 0 else 0

        H_inv = np.linalg.inv(cluster.H_init)
        rectified_bgr = cv2.warpPerspective(
            frame_bgr, H_inv, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

        bg_layer = np.zeros((ch, cw, 4), dtype=np.uint8)
        raw_boxes: List[List[int]] = []
        valid_texts: List[str] = []

        pad_bx = max(5, int(round(5.0 * tex_scale)))
        pad_by = max(4, int(round(4.0 * tex_scale)))
        for lquad, tr_text in zip(cluster.line_canon_quads, translated_lines):
            x0 = max(0, int(np.floor(lquad[:, 0].min())) - pad_bx)
            y0 = max(0, int(np.floor(lquad[:, 1].min())) - pad_by)
            x1 = min(cw, int(np.ceil(lquad[:, 0].max())) + pad_bx)
            y1 = min(ch, int(np.ceil(lquad[:, 1].max())) + pad_by)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            raw_boxes.append([x0, y0, x1, y1])
            valid_texts.append(tr_text)

        n_b = len(raw_boxes)
        is_paragraph = cluster.is_paragraph and n_b >= 2
        rtl = self.config.target_lang.lower() in ("ar", "he")
        if n_b >= 2 and (is_paragraph or cluster.is_subtitle):
            start = min(box[0] for box in raw_boxes)
            end = max(box[2] for box in raw_boxes)
            for box in raw_boxes:
                box[0], box[2] = start, end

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

        base_alpha = int(self.config.patch_alpha)

        patch_specs: List[Tuple[int, int, int, int, Tuple[int, int, int], np.ndarray]] = []
        for x0, y0, x1, y1 in raw_boxes:
            grad_rgb, med_bg = self._reconstruct_patch_bg(rectified_bgr, x0, y0, x1, y1)
            patch_specs.append((x0, y0, x1, y1, med_bg, grad_rgb))
            bg_layer[y0:y1, x0:x1, :3] = grad_rgb

            if self.config.blend_mode == "seamless" or self.config.blend_mode == "subtitle":
                # Smoothstep feathering on outer margin; keep core glyph area solid so original stroke doesn't peek out
                pw, ph = x1 - x0, y1 - y0
                local_a = np.full((ph, pw), float(base_alpha), dtype=np.float32)
                fx = max(3, min(pw // 6, int(round(7.0 * tex_scale))))
                fy = max(2, min(ph // 7, int(round(3.0 * tex_scale))))
                if fx > 1:
                    tx = np.linspace(0.15, 1.0, fx, dtype=np.float32)
                    ramp_x = tx * tx * (3.0 - 2.0 * tx)
                    local_a[:, :fx] *= ramp_x[None, :]
                    local_a[:, -fx:] *= ramp_x[::-1][None, :]
                if fy > 1:
                    ty = np.linspace(0.20, 1.0, fy, dtype=np.float32)
                    ramp_y = ty * ty * (3.0 - 2.0 * ty)
                    local_a[:fy, :] *= ramp_y[:, None]
                    local_a[-fy:, :] *= ramp_y[::-1][:, None]
                bg_layer[y0:y1, x0:x1, 3] = np.maximum(
                    bg_layer[y0:y1, x0:x1, 3],
                    np.clip(np.round(local_a), 0, 255).astype(np.uint8),
                )
            else:
                bg_layer[y0:y1, x0:x1, 3] = base_alpha

        if patch_specs:
            alpha_ch = bg_layer[:, :, 3]
            if self.config.blend_mode == "seamless":
                k_blur = 7 if tex_scale >= 1.5 else 5
                bg_layer[:, :, 3] = cv2.GaussianBlur(alpha_ch, (k_blur, k_blur), 1.4)
            else:
                blurred = cv2.GaussianBlur(alpha_ch, (5, 5), 1.0)
                bg_layer[:, :, 3] = np.maximum(alpha_ch, blurred)

        pil_img = Image.fromarray(bg_layer, mode="RGBA")
        draw = ImageDraw.Draw(pil_img)

        inset = max(3, int(round(2.8 * tex_scale)))
        pad_inner = 2 * inset
        planned: List[Tuple[List[str], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]] = []
        for (x0, y0, x1, y1, _, _), tr_text in (() if is_paragraph else zip(patch_specs, valid_texts)):
            avail_w = max(12, (x1 - x0) - pad_inner)
            box_h = max(8, y1 - y0)
            planned.append(
                self._fit_wrapped_text(
                    draw, tr_text, avail_w, box_h, tex_scale=tex_scale, max_font_override=hint_canon_px
                )
            )

        if is_paragraph:
            planned = self._fit_paragraph(
                draw, valid_texts, patch_specs, tex_scale, inset, hint_canon_px, subtitle=cluster.is_subtitle
            )
        elif len(patch_specs) >= 2:
            bhs = [max(8, p[3] - p[1]) for p in patch_specs]
            if max(bhs) / max(1.0, float(min(bhs))) <= 1.48:
                szs = [item[2] for item in planned]
                min_sz_group = min(szs)
                if max(szs) > min_sz_group:
                    refitted: List[Tuple[List[str], ImageFont.FreeTypeFont | ImageFont.ImageFont, int]] = []
                    for (x0, y0, x1, y1, _, _), tr_text in zip(patch_specs, valid_texts):
                        avail_w = max(12, (x1 - x0) - pad_inner)
                        box_h = max(8, y1 - y0)
                        refitted.append(
                            self._fit_wrapped_text(
                                draw, tr_text, avail_w, box_h, tex_scale=tex_scale, max_font_override=min_sz_group
                            )
                        )
                    planned = refitted

        used_sizes: List[int] = []
        painted = []
        line_gap = max(1, int(round(1.5 * tex_scale)))
        for ((x0, y0, x1, y1, bg_rgb, grad_rgb), _), (wrapped, font, font_sz) in zip(
            zip(patch_specs, valid_texts), planned
        ):
            used_sizes.append(font_sz)
            cx = 0.5 * (x0 + x1)
            line_h = self._measure_line_height(draw, font)
            total_h = len(wrapped) * line_h + max(0, len(wrapped) - 1) * line_gap
            cy = 0.5 * (y0 + y1)
            cur_y = int(round(cy - total_h * 0.5))

            fg_rgb, stroke_rgba, contrast = self._sample_foreground_rgb(
                rectified_bgr, x0, y0, x1, y1, bg_rgb, grad_rgb=grad_rgb
            )
            fg_rgba = (fg_rgb[0], fg_rgb[1], fg_rgb[2], 255)
            lum_fg_val = 0.299 * fg_rgb[0] + 0.587 * fg_rgb[1] + 0.114 * fg_rgb[2]
            lum_bg_val = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
            fg_chroma = max(fg_rgb) - min(fg_rgb)
            if self.config.blend_mode == "seamless":
                # Dark ink on bright panels never gets a white halo outline (prevents fuzzy double-contour artifacts)
                if fg_chroma >= 65 and lum_fg_val >= 115.0 and abs(lum_fg_val - lum_bg_val) < 115.0:
                    stroke_w = 1
                elif lum_fg_val <= lum_bg_val:
                    stroke_w = 0
                else:
                    stroke_w = 1 if (contrast < 68.0 or (font_sz >= 34 and contrast < 120.0)) else 0
            else:
                stroke_w = 2 if font_sz >= 18 else 1

            align_start = is_paragraph or len(wrapped) > 1 or any(ln.endswith("…") for ln in wrapped)
            inset_x = min(inset, max(1, (x1 - x0 - 1) // 2))
            for ln in wrapped:
                if not ln:
                    continue
                ln = self._fit_prefix(draw, ln, font, max(1, x1 - x0 - 2 * inset_x))
                if not ln:
                    continue
                bbox = draw.textbbox((0, 0), ln, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if align_start:
                    left = x1 - inset_x - tw if rtl else x0 + inset_x
                else:
                    left = int(round(cx - tw * 0.5))
                tx = left - bbox[0]
                top = max(y0, min(cur_y, y1 - th))
                ty = top - bbox[1]
                painted.append(ln)
                draw.text(
                    (tx, ty),
                    ln,
                    font=font,
                    fill=fg_rgba,
                    stroke_width=stroke_w,
                    stroke_fill=stroke_rgba,
                )
                cur_y += line_h + line_gap

        if used_sizes:
            med_canon_sz = float(np.median(used_sizes))
            cluster.rendered_font_scr_px = max(7, int(round(med_canon_sz / max(1.0, tex_scale))))

        cluster.rendered_text_lines = tuple(painted)
        return np.asarray(pil_img, dtype=np.uint8)
