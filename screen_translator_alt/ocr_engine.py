from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import AppConfig
from .translator import (
    is_already_target_language,
    is_cyrillic_translit_gibberish,
    is_numeric_value_token,
    is_translatable_text,
)

log = logging.getLogger(__name__)

_LEADING_SYMBOL_SPACE_RE = re.compile(r"^[()⊕•*+><|#\-~]+\s*([A-Za-z0-9].*)$")
_LEADING_SINGLE_CHAR_ICON_RE = re.compile(
    r"^[ACOSiIl1()]\s+(Home|Respawn|Select|Safety|Ask Me|Hide UI|Add Bookmark|Bookmark|Review|Auto|Skip|Back)$",
    re.IGNORECASE,
)
_LEADING_ICON_GLUED_RE = re.compile(r"^[ACOS0-9()](Home|Respawn|Select|Safety)$")
_TRAILING_VOICE_ICON_RE = re.compile(r"\s*[•\u2026\u4e00-\u9fff].*$")
_TRAILING_EQUALIZER_RE = re.compile(
    r"(?:[,;\s]+[Iil1|]\.{3,}|[,;\s]*\.{5,}|[,;\s]+[|Iil1•]{3,}[.|!,\-\s]*)$"
)
_VOICE_WAVE_SUFFIX_RE = re.compile(
    r"^([A-Z][a-z]{1,12})\s+(?=\S*[\[\]|•\u0131\u044f\u4e00-\u9fff\u2026])[A-Za-z\u0400-\u04ff\[\]Il1|!.:,;'\-`~•\u0131\u4e00-\u9fff\u2026\s]{1,16}$"
)
_GARBLED_MID_PUNCT_RE = re.compile(r'[A-Za-z]"[A-Za-z]|[a-z]\.[A-Z]')
_GARBLED_CONSONANTS_RE = re.compile(
    r"\b(?!str|scr|spr|spl|thr|chr|shr|sch|thw|phl|phr)[bcdfghjklmnpqrstvwxz]{3,}[a-z]+"
)
_WORD_FIXES = {
    "soclal": "Social",
    "respaw": "Respawn",
    "hide iji": "Hide UI",
    "hide ul": "Hide UI",
    "ide iji": "Hide UI",
    "ad bookmark": "Add Bookmark",
    "add bookmarn": "Add Bookmark",
    "i add bookmarn": "Add Bookmark",
    "a gowboy": "A COWBOY",
    "4gowboy": "A COWBOY",
    "eson his": "GOES ON HIS",
}


def _clean_ocr_text(raw: str) -> str:
    txt = raw.strip()
    if not txt:
        return ""
    low_raw = txt.lower()
    if txt.startswith("AR Translate") or "ocr " in low_raw or "0cr " in low_raw:
        return ""
    m_sym = _LEADING_SYMBOL_SPACE_RE.match(txt)
    if m_sym:
        txt = m_sym.group(1).strip()
    m_icon = _LEADING_SINGLE_CHAR_ICON_RE.match(txt)
    if m_icon:
        txt = m_icon.group(1).strip()
    m2 = _LEADING_ICON_GLUED_RE.match(txt)
    if m2:
        txt = m2.group(1).strip()
    if txt and ("A" <= txt[0] <= "Z" or "a" <= txt[0] <= "z"):
        txt = _TRAILING_VOICE_ICON_RE.sub("", txt).strip()
        txt = _TRAILING_EQUALIZER_RE.sub("", txt).strip()
    m_vw = _VOICE_WAVE_SUFFIX_RE.match(txt)
    if m_vw:
        txt = m_vw.group(1).strip()
    txt = txt.lstrip("({[•*#|—").strip()
    if txt.startswith("Ch, no!"):
        txt = "Oh, no!" + txt[7:]
    low = txt.lower()
    if low in _WORD_FIXES:
        txt = _WORD_FIXES[low]
    return txt


def _is_clean_winocr_text(txt: str, src_lang: str = "en") -> bool:
    """Validate winocr output and reject lens-flare or extreme-tilt garbled strings."""
    if not txt or "••" in txt or txt.count("•") >= 1 or txt.count('"') % 2 == 1 or txt.count("-") >= 3:
        return False
    lang = (src_lang or "en").lower().split("-")[0]
    if lang in ("en", "auto"):
        # Reject Latin-1 supplement / extended diacritic noise and Cyrillic->ASCII leet/mixed-case translit
        for ch in txt:
            code = ord(ch)
            if 0x0080 <= code <= 0x024F:
                return False
        if _GARBLED_MID_PUNCT_RE.search(txt) or _GARBLED_CONSONANTS_RE.search(txt.lower()):
            return False
        if is_cyrillic_translit_gibberish(txt):
            return False
    no_space = "".join(ch for ch in txt if not ch.isspace())
    if not no_space:
        return False
    if lang in ("en", "auto"):
        ascii_letters = sum(1 for ch in no_space if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        if ascii_letters < 2 or (ascii_letters / len(no_space)) < 0.55:
            return False
        for tok in txt.split():
            if len(tok) >= 12 and len(re.findall(r"[a-z][A-Z]", tok)) >= 2:
                return False
    else:
        uni_letters = sum(1 for ch in no_space if ch.isalpha())
        if uni_letters < 1 or (uni_letters / len(no_space)) < 0.40:
            return False
    return True


@dataclass
class OcrLine:
    """Single detected text line with 4-point polygon in screen pixels."""

    quad: np.ndarray  # (4, 2) float32 ordered TL, TR, BR, BL
    text: str
    confidence: float

    @property
    def center(self) -> np.ndarray:
        return self.quad.mean(axis=0)

    @property
    def u_vec(self) -> np.ndarray:
        top = self.quad[1] - self.quad[0]
        bot = self.quad[2] - self.quad[3]
        vec = 0.5 * (top + bot)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-6)

    @property
    def width(self) -> float:
        w1 = float(np.linalg.norm(self.quad[1] - self.quad[0]))
        w2 = float(np.linalg.norm(self.quad[2] - self.quad[3]))
        return 0.5 * (w1 + w2)

    @property
    def height(self) -> float:
        h1 = float(np.linalg.norm(self.quad[3] - self.quad[0]))
        h2 = float(np.linalg.norm(self.quad[2] - self.quad[1]))
        return 0.5 * (h1 + h2)

    @property
    def angle_rad(self) -> float:
        u = self.u_vec
        return math.atan2(float(u[1]), float(u[0]))


@dataclass
class SignCluster:
    """Group of co-planar OCR lines belonging to one sign/board."""

    lines: List[OcrLine]
    screen_quad: np.ndarray  # (4, 2) float32 TL, TR, BR, BL in screen pixels
    canon_w: int
    canon_h: int
    canon_quad: np.ndarray  # (4, 2) float32 [[0,0],[W,0],[W,H],[0,H]]
    H_init: np.ndarray  # (3, 3) float64 mapping canon -> screen
    line_canon_quads: List[np.ndarray]  # each (4, 2) float32 in canon coords
    rendered_font_scr_px: int = 0

    @property
    def signature(self) -> str:
        return " | ".join(line.text.strip().lower() for line in self.lines)


def _order_quad_by_axes(pts: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    rel = pts - center
    u = rel @ u_axis
    v = rel @ v_axis
    tl = pts[int(np.argmin(u + v))]
    br = pts[int(np.argmax(u + v))]
    tr = pts[int(np.argmax(u - v))]
    bl = pts[int(np.argmin(u - v))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _normalize_quad(raw_box: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(raw_box, dtype=np.float32).reshape(4, 2)
    # RapidOCR boxes start near TL and go clockwise, refine using primary edge as u_axis
    edge_top = pts[1] - pts[0]
    edge_side = pts[3] - pts[0]
    if np.linalg.norm(edge_top) < 1e-3:
        u_axis = np.array([1.0, 0.0], dtype=np.float32)
    else:
        u_axis = edge_top / np.linalg.norm(edge_top)
    v_axis = np.array([-u_axis[1], u_axis[0]], dtype=np.float32)
    if float(edge_side @ v_axis) < 0:
        v_axis = -v_axis
    return _order_quad_by_axes(pts, u_axis, v_axis)


def _split_wide_crop(crop_rgb: np.ndarray, max_ar: float = 15.0) -> List[np.ndarray]:
    """Split ultra-wide text line crops at word-space valleys so SVTRv2 never hits O(W^2) lag."""
    h, w = crop_rgb.shape[:2]
    if h < 8 or (w / float(h)) <= max_ar:
        return [crop_rgb]
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb
    col_diff = np.abs(gray.astype(np.float32) - np.median(gray)).mean(axis=0)
    col_energy = cv2.GaussianBlur(col_diff.reshape(1, -1), (1, 9), 2.0).ravel()

    target_chunk_w = int(h * (max_ar * 0.85))
    chunks: List[np.ndarray] = []
    x0 = 0
    while (w - x0) > int(h * max_ar):
        ideal = x0 + target_chunk_w
        lo = max(x0 + int(h * 4), ideal - int(h * 4))
        hi = min(w - int(h * 3), ideal + int(h * 2))
        if hi <= lo:
            split_x = min(w - 1, ideal)
        else:
            split_x = lo + int(np.argmin(col_energy[lo:hi]))
        chunks.append(crop_rgb[:, x0 : min(w, split_x + 2)])
        x0 = max(x0 + 1, split_x - 2)
    if w - x0 >= 8:
        chunks.append(crop_rgb[:, x0:w])
    return chunks


class OcrEngine:
    """Fast hybrid Windows OCR (winocr ~70ms) + RapidOCR PP-OCRv4/v6 fallback with visual crop cache."""

    _CROP_SIG_W = 48
    _CROP_SIG_H = 12

    def __init__(self, config: AppConfig) -> None:
        from rapidocr import ModelType, OCRVersion, RapidOCR  # type: ignore
        from rapidocr.utils.process_img import (  # type: ignore
            get_rotate_crop_image,
            map_boxes_to_original,
        )

        self.config = config
        self._map_boxes_to_original = map_boxes_to_original
        self._get_rotate_crop_image = get_rotate_crop_image
        self._winocr = None
        self._winocr_langs: List[str] = []
        try:
            import winocr  # type: ignore

            self._winocr = winocr
            try:
                from winrt.windows.media.ocr import OcrEngine as WinRtOcr  # type: ignore

                self._winocr_langs = [
                    str(l.language_tag) for l in WinRtOcr.available_recognizer_languages
                ]
            except Exception:
                self._winocr_langs = ["en-US"]
        except Exception:
            self._winocr = None

        self._ocr = RapidOCR(
            params={
                "Global.use_cls": False,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Det.model_type": ModelType.MOBILE,
                "Det.limit_side_len": 1280,
                "Det.limit_type": "max",
                "Det.thresh": 0.19,
                "Det.box_thresh": 0.23,
                "Det.unclip_ratio": 1.60,
                "Rec.rec_batch_num": 6,
                "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )
        self._rec_engines: dict[str, object] = {"default": self._ocr}
        self._active_rec_profile: str = "default"
        # Visual crop cache: list of (sig_vec_flat, aspect_ratio, text, score)
        self._crop_cache_sigs: Optional[np.ndarray] = None  # (K, 576) float32
        self._crop_cache_meta: List[Tuple[float, str, float]] = []
        self._max_crop_cache = 320
        try:
            dummy = np.zeros((128, 256, 3), dtype=np.uint8)
            ori = self._ocr.load_img(dummy)
            pimg, op = self._ocr.preprocess_img(ori)
            self._ocr.detect_and_crop(pimg, op)
            self._ocr.recognize_txt([np.zeros((32, 96, 3), dtype=np.uint8)])
        except Exception:
            pass

    @classmethod
    def _compute_crop_signature(cls, crop_img: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        h, w = crop_img.shape[:2]
        if h < 8 or w < 16:
            return None
        gray = cv2.cvtColor(crop_img, cv2.COLOR_RGB2GRAY) if crop_img.ndim == 3 else crop_img
        thumb = cv2.resize(
            gray, (cls._CROP_SIG_W, cls._CROP_SIG_H), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        thumb -= float(thumb.mean())
        norm = float(np.linalg.norm(thumb))
        if norm < 1e-3:
            return None
        return (thumb.reshape(-1) / norm), (float(w) / float(h))

    def _get_rec_engine(self) -> object:
        """Return script-appropriate RapidOCR recognizer lazily for languages not covered by PP-OCRv6_rec_small."""
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR  # type: ignore

        src_l = (self.config.source_lang or "auto").lower()
        profile_map = {
            "ko": ("korean", LangRec.KOREAN),
            "th": ("th", LangRec.TH),
            "el": ("el", LangRec.EL),
            "ar": ("arabic", LangRec.ARABIC),
            "hi": ("devanagari", LangRec.DEVANAGARI),
            "uk": ("eslav", LangRec.ESLAV),
            "be": ("eslav", LangRec.ESLAV),
            "ru": ("cyrillic", LangRec.CYRILLIC),
            "bg": ("cyrillic", LangRec.CYRILLIC),
            "kk": ("cyrillic", LangRec.CYRILLIC),
        }
        profile, lang_rec = profile_map.get(src_l, ("default", None))
        if profile != self._active_rec_profile:
            self._crop_cache_sigs = None
            self._crop_cache_meta.clear()
            self._active_rec_profile = profile
        if profile in self._rec_engines:
            return self._rec_engines[profile]
        if lang_rec is not None:
            try:
                eng = RapidOCR(
                    params={
                        "Global.use_cls": False,
                        "Rec.ocr_version": OCRVersion.PPOCRV5,
                        "Rec.model_type": ModelType.MOBILE,
                        "Rec.lang_type": lang_rec,
                        "Rec.rec_batch_num": 6,
                        "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                    }
                )
                self._rec_engines[profile] = eng
                return eng
            except Exception as exc:
                log.debug("Failed to initialize PP-OCRv5 recognizer for %s: %s", profile, exc)
        return self._ocr

    def _lookup_crop_cache(self, sig_vec: np.ndarray, aspect: float) -> Optional[Tuple[str, float]]:
        if self._crop_cache_sigs is None or len(self._crop_cache_meta) == 0:
            return None
        scores = self._crop_cache_sigs @ sig_vec
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) < 0.88:
            return None
        cached_aspect, txt, conf = self._crop_cache_meta[best_idx]
        if abs(cached_aspect - aspect) / max(cached_aspect, aspect, 1.0) > 0.22:
            return None
        return txt, conf

    def _store_crop_cache(self, sig_vec: np.ndarray, aspect: float, txt: str, conf: float) -> None:
        vec_row = sig_vec.reshape(1, -1).astype(np.float32)
        if self._crop_cache_sigs is None:
            self._crop_cache_sigs = vec_row
            self._crop_cache_meta = [(aspect, txt, conf)]
            return
        if len(self._crop_cache_meta) >= self._max_crop_cache:
            # Drop oldest quarter to keep cache fast and bounded
            keep = self._max_crop_cache - 80
            self._crop_cache_sigs = self._crop_cache_sigs[-keep:]
            self._crop_cache_meta = self._crop_cache_meta[-keep:]
        self._crop_cache_sigs = np.vstack([self._crop_cache_sigs, vec_row])
        self._crop_cache_meta.append((aspect, txt, conf))

    def _resolve_winocr_lang(self) -> Optional[str]:
        if self._winocr is None:
            return None
        src = (self.config.source_lang or "auto").strip()
        low = src.lower()
        # For 'auto', use English fast path if installed; RapidOCR handles CJK/other scripts cleanly
        if low == "auto":
            cand = "en"
        elif low == "zh-cn":
            cand = "zh-hans"
        elif low == "zh-tw":
            cand = "zh-hant"
        else:
            cand = low
        for tag in self._winocr_langs:
            if tag.lower() == cand or tag.lower().startswith(cand.split("-")[0]):
                return tag
        if low in ("uk", "bg", "be", "kk"):
            for tag in self._winocr_langs:
                if tag.lower().startswith("ru"):
                    return tag
        if low == "auto" and self._winocr_langs:
            return self._winocr_langs[0]
        return None

    def _winocr_detect(
        self,
        frame_bgr: np.ndarray,
        fast_scale: bool = False,
        roi_y: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[OcrLine], List[np.ndarray], bool]:
        """Run fast native Windows OCR (~28-75ms) and flag 3D perspective tilt if present."""
        win_lang = self._resolve_winocr_lang()
        if self._winocr is None or win_lang is None:
            return [], [], False
        h, w = frame_bgr.shape[:2]
        y_off = 0
        src_bgr = frame_bgr
        if roi_y is not None:
            ry0 = max(0, min(h - 32, int(roi_y[0])))
            ry1 = max(ry0 + 32, min(h, int(roi_y[1])))
            if (ry1 - ry0) < int(h * 0.82):
                src_bgr = frame_bgr[ry0:ry1, :]
                y_off = ry0

        sh, sw = src_bgr.shape[:2]
        max_side = max(sh, sw)
        if fast_scale:
            target_side = 1152 if roi_y is not None else 960
        else:
            target_side = 1920
        scale = 1.0
        if max_side > target_side:
            scale = target_side / float(max_side)
            inp = cv2.resize(
                src_bgr,
                (int(round(sw * scale)), int(round(sh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            inp = src_bgr
        inv_scale = 1.0 / scale

        try:
            res = self._winocr.recognize_cv2_sync(inp, win_lang)
        except Exception:
            return [], [], False

        raw_lines = (res.get("lines") if isinstance(res, dict) else getattr(res, "lines", None)) or []
        raw_ta = res.get("text_angle") if isinstance(res, dict) else getattr(res, "text_angle", None)
        ta_deg = float(raw_ta) if raw_ta is not None else 0.0
        has_ta = abs(ta_deg) >= 0.15
        ih_inp, iw_inp = inp.shape[:2]
        ta_cx, ta_cy = iw_inp * 0.5, ih_inp * 0.5
        ta_rad = math.radians(ta_deg)
        ta_cos, ta_sin = math.cos(ta_rad), math.sin(ta_rad)

        def _unrot_pt(px_r: float, py_r: float) -> Tuple[float, float]:
            if not has_ta:
                return px_r * inv_scale, py_r * inv_scale + float(y_off)
            dx = px_r - ta_cx
            dy = py_r - ta_cy
            ux = ta_cx + dx * ta_cos - dy * ta_sin
            uy = ta_cy + dx * ta_sin + dy * ta_cos
            return ux * inv_scale, uy * inv_scale + float(y_off)

        clean_lines: List[OcrLine] = []
        garbled_quads: List[np.ndarray] = []
        has_3d_tilt = False
        has_angle_tilt = False

        def _get_rect(w_item):
            r = w_item["bounding_rect"] if isinstance(w_item, dict) else w_item.bounding_rect
            if isinstance(r, dict):
                return float(r["x"]), float(r["y"]), float(r["width"]), float(r["height"])
            return float(r.x), float(r.y), float(r.width), float(r.height)

        def _get_w_text(w_item) -> str:
            return str(w_item["text"] if isinstance(w_item, dict) else w_item.text).strip()

        for ln in raw_lines:
            words = list((ln.get("words") if isinstance(ln, dict) else getattr(ln, "words", None)) or [])
            if not words:
                continue

            # Split word sequence if there is a wide horizontal gap on the same row;
            # allow wider gaps right after mid-sentence ellipses or commas so dialogue doesn't shatter.
            groups: List[list] = [[words[0]]]
            for w_obj in words[1:]:
                px, py, pw, ph = _get_rect(groups[-1][-1])
                cx_w, cy_w, cw_w, ch_w = _get_rect(w_obj)
                avg_wh = max(6.0, 0.5 * (ph + ch_w))
                gap_x = cx_w - (px + pw)
                prev_w_txt = _get_w_text(groups[-1][-1])
                cur_w_txt = _get_w_text(w_obj)
                max_gap = 4.2 * avg_wh if prev_w_txt.endswith(("...", "..", ",")) else 2.65 * avg_wh
                # Split across UI lock/icon tokens (e.g. "Dorm [lock] Guild"), never breaking normal short words like no/to/in
                icon_bridge = (
                    (
                        len(cur_w_txt) <= 2
                        and gap_x > 1.05 * avg_wh
                        and (not cur_w_txt.isalpha() or cur_w_txt in ("El", "II", "Il", "lI", "ll"))
                    )
                    or (
                        len(groups[-1]) == 1
                        and len(prev_w_txt) <= 2
                        and gap_x > 1.05 * avg_wh
                        and (not prev_w_txt.isalpha() or prev_w_txt in ("El", "II", "Il", "lI", "ll"))
                    )
                )
                # Separate trailing numeric HUD value from short text prefix so counters update live at 60 FPS
                split_num_bridge = (
                    1 <= len(groups[-1]) <= 2
                    and is_numeric_value_token(cur_w_txt)
                    and not is_numeric_value_token(prev_w_txt)
                    and gap_x >= 0.12 * avg_wh
                    and not (len(cur_w_txt) == 4 and cur_w_txt.isdigit() and 1900 <= int(cur_w_txt) <= 2099)
                )
                if gap_x > max_gap or icon_bridge or split_num_bridge:
                    groups.append([w_obj])
                else:
                    groups[-1].append(w_obj)

            for w_group in groups:
                raw_txt = " ".join(_get_w_text(w_obj) for w_obj in w_group).strip()
                if not raw_txt:
                    continue

                corners_list: List[List[float]] = []
                centers_list: List[List[float]] = []
                word_hs: List[float] = []
                for w_obj in w_group:
                    rx, ry, rw, rh = _get_rect(w_obj)
                    p_tl = _unrot_pt(rx, ry)
                    p_tr = _unrot_pt(rx + rw, ry)
                    p_br = _unrot_pt(rx + rw, ry + rh)
                    p_bl = _unrot_pt(rx, ry + rh)
                    corners_list.extend([list(p_tl), list(p_tr), list(p_br), list(p_bl)])
                    centers_list.append([0.5 * (p_tl[0] + p_br[0]), 0.5 * (p_tl[1] + p_br[1])])
                    word_hs.append(rh * inv_scale)

                med_wh = float(np.median(word_hs)) if word_hs else 20.0
                pts_all = np.array(corners_list, dtype=np.float32)
                u_axis = (
                    np.array([ta_cos, ta_sin], dtype=np.float32)
                    if has_ta
                    else np.array([1.0, 0.0], dtype=np.float32)
                )
                line_tilted = False
                if len(centers_list) >= 2:
                    c_first = np.array(centers_list[0], dtype=np.float32)
                    c_last = np.array(centers_list[-1], dtype=np.float32)
                    d_vec = c_last - c_first
                    d_norm = float(np.linalg.norm(d_vec))
                    dy_centers = abs(float(d_vec[1]))
                    if not has_ta and d_norm >= 45.0 and d_vec[0] > 15.0:
                        ang_deg = abs(math.degrees(math.atan2(float(d_vec[1]), float(d_vec[0]))))
                        if ang_deg >= 4.2 or dy_centers > max(12.0, 0.48 * med_wh):
                            line_tilted = True
                            has_3d_tilt = True
                            if ang_deg >= 4.5:
                                has_angle_tilt = True
                        if 2.6 <= ang_deg <= 25.0 and len(centers_list) >= 2 and d_norm >= 90.0:
                            u_axis = (d_vec / d_norm).astype(np.float32)

                v_axis = np.array([-u_axis[1], u_axis[0]], dtype=np.float32)
                uv = pts_all @ np.stack([u_axis, v_axis], axis=1)
                u0, v0 = uv.min(axis=0)
                u1, v1 = uv.max(axis=0)
                quad = np.array(
                    [
                        u0 * u_axis + v0 * v_axis,
                        u1 * u_axis + v0 * v_axis,
                        u1 * u_axis + v1 * v_axis,
                        u0 * u_axis + v1 * v_axis,
                    ],
                    dtype=np.float32,
                )
                quad[:, 0] = np.clip(quad[:, 0], 0.0, float(w))
                quad[:, 1] = np.clip(quad[:, 1], 0.0, float(h))

                bw = float(np.linalg.norm(quad[1] - quad[0]))
                bh = float(np.linalg.norm(quad[3] - quad[0]))
                if bw < 12.0 or bh < 7.0:
                    continue
                center = quad.mean(axis=0)
                cx, cy = float(center[0]), float(center[1])
                if (
                    (cx < 0.32 * w and cy < 0.04 * h)
                    or (cx < 0.08 * w and cy < 0.09 * h and bw < 90.0)
                    or (cx > 0.88 * w and cy > 0.88 * h and bw < 95.0)
                    or (bh <= 15.5 and (cy > 0.94 * h or cy < 0.04 * h))
                ):
                    continue

                if bh > 56.0:
                    has_3d_tilt = True
                    line_tilted = True

                t_str = _clean_ocr_text(raw_txt)
                if cy < 0.09 * h and t_str.lower() in ("i hid", "hid", "ide u", "hide u"):
                    t_str = "Hide UI"
                if (
                    not line_tilted
                    and _is_clean_winocr_text(t_str, self.config.source_lang)
                    and is_translatable_text(t_str, self.config.min_text_length)
                ):
                    clean_lines.append(OcrLine(quad=quad, text=t_str, confidence=0.96))
                elif len(raw_txt) >= 3:
                    garbled_quads.append(quad)

        if has_angle_tilt:
            # Drop isolated 1-word shattered fragments from 3D tilted boards so PP-OCRv4_det handles them cleanly
            clean_lines = [
                ln for ln in clean_lines if (" " in ln.text.strip() and ln.height <= 36.0)
            ]

        return clean_lines, garbled_quads, has_3d_tilt

    def _recognize_quads_rapidocr(
        self, full_rgb: np.ndarray, quads: Sequence[np.ndarray]
    ) -> List[OcrLine]:
        """Recognize specific quad boxes with RapidOCR using visual crop cache + wide-crop splitting."""
        n_boxes = len(quads)
        if n_boxes == 0:
            return []

        results_txt: List[Optional[str]] = [None] * n_boxes
        results_conf: List[float] = [0.0] * n_boxes
        valid_quads: List[Optional[np.ndarray]] = [None] * n_boxes

        missing_chunks: List[np.ndarray] = []
        chunk_owners: List[int] = []
        missing_sigs: dict[int, Optional[Tuple[np.ndarray, float]]] = {}

        for idx, quad_f32 in enumerate(quads):
            valid_quads[idx] = quad_f32
            try:
                crop = self._get_rotate_crop_image(full_rgb, quad_f32.copy())
            except Exception:
                continue

            sig_info = self._compute_crop_signature(crop)
            if sig_info is not None:
                cached = self._lookup_crop_cache(sig_info[0], sig_info[1])
                if cached is not None:
                    results_txt[idx] = cached[0]
                    results_conf[idx] = cached[1]
                    continue

            missing_sigs[idx] = sig_info
            rec_crop = crop
            ch_c, cw_c = rec_crop.shape[:2]
            if 6 <= ch_c < 14 and cw_c >= 8:
                s_up = 20.0 / float(ch_c)
                rec_crop = cv2.resize(
                    rec_crop,
                    (max(12, int(round(cw_c * s_up))), 20),
                    interpolation=cv2.INTER_CUBIC,
                )
            crop_std = float(rec_crop.std())
            if 4.5 <= crop_std < 18.0:
                rec_crop = cv2.normalize(rec_crop, None, 16, 240, cv2.NORM_MINMAX)
            for ch_img in _split_wide_crop(rec_crop, max_ar=15.0):
                missing_chunks.append(ch_img)
                chunk_owners.append(idx)

        if missing_chunks:
            try:
                rec_res = self._get_rec_engine().recognize_txt(missing_chunks)
                rec_txts = getattr(rec_res, "txts", None) or []
                rec_scores = getattr(rec_res, "scores", None) or []
                grouped_txts: dict[int, List[str]] = {}
                grouped_scores: dict[int, List[float]] = {}
                for owner_idx, txt, sc in zip(chunk_owners, rec_txts, rec_scores):
                    part = str(txt).strip()
                    if part:
                        grouped_txts.setdefault(owner_idx, []).append(part)
                        grouped_scores.setdefault(owner_idx, []).append(float(sc))

                for owner_idx, parts in grouped_txts.items():
                    t_str = _clean_ocr_text(" ".join(parts))
                    c_val = float(np.mean(grouped_scores[owner_idx]))
                    results_txt[owner_idx] = t_str
                    results_conf[owner_idx] = c_val
                    sig_info = missing_sigs.get(owner_idx)
                    if sig_info is not None:
                        self._store_crop_cache(sig_info[0], sig_info[1], t_str, c_val)
            except Exception as exc:
                log.debug("recognize_txt failed: %s", exc)

        out: List[OcrLine] = []
        for idx in range(n_boxes):
            quad = valid_quads[idx]
            txt = results_txt[idx]
            conf = results_conf[idx]
            if quad is None or not txt or conf < self.config.min_ocr_confidence:
                continue
            if not is_translatable_text(txt, self.config.min_text_length):
                continue
            src_chk = (self.config.source_lang or "auto").lower()
            dst_chk = (self.config.target_lang or "ru").lower()
            if dst_chk in ("ru", "uk", "bg", "be", "kk") and src_chk not in ("ru", "uk", "bg", "be", "kk") and is_cyrillic_translit_gibberish(txt):
                continue
            bw = float(np.linalg.norm(quad[1] - quad[0]))
            bh = float(np.linalg.norm(quad[3] - quad[0]))
            # Filter hallucinated pure-Kanji icon noise on game HUD icons (never drop real Japanese kana or crisp Kanji >=0.72)
            if (self.config.source_lang or "auto").lower() in ("auto", "en"):
                has_jp_kana = any("\u3040" <= ch <= "\u30ff" for ch in txt)
                cjk_cnt = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
                lat_cnt = sum(1 for ch in txt if ("a" <= ch.lower() <= "z"))
                if not has_jp_kana and cjk_cnt > 0 and lat_cnt == 0 and len(txt) <= 5 and conf < 0.72:
                    continue
            if len(txt) <= 8 and " " not in txt:
                max_expected_w = bh * (0.72 * len(txt) + 1.4)
                if bw > max_expected_w * 1.25 and bh > 8.0:
                    ratio = max_expected_w / bw
                    quad = quad.copy()
                    quad[1] = quad[0] + ratio * (quad[1] - quad[0])
                    quad[2] = quad[3] + ratio * (quad[2] - quad[3])
            out.append(OcrLine(quad=quad, text=txt, confidence=conf))
        return out

    def detect(
        self,
        frame_bgr: np.ndarray,
        mask_quads: Optional[Sequence[np.ndarray]] = None,
        fast_only: bool = False,
        roi_y: Optional[Tuple[int, int]] = None,
    ) -> List[OcrLine]:
        fh, fw = frame_bgr.shape[:2]
        reg = self.config.scan_region_norm
        reg_x0, reg_y0 = 0, 0
        sub_roi_y = roi_y
        if reg is not None and len(reg) == 4:
            rx0 = max(0, min(fw - 40, int(round(reg[0] * fw))))
            ry0 = max(0, min(fh - 40, int(round(reg[1] * fh))))
            rx1 = max(rx0 + 40, min(fw, int(round(reg[2] * fw))))
            ry1 = max(ry0 + 40, min(fh, int(round(reg[3] * fh))))
            base_bgr = frame_bgr[ry0:ry1, rx0:rx1]
            reg_x0, reg_y0 = rx0, ry0
            if roi_y is not None:
                iy0 = max(0, int(roi_y[0]) - ry0)
                iy1 = min(ry1 - ry0, int(roi_y[1]) - ry0)
                sub_roi_y = (iy0, iy1) if (iy1 - iy0) >= 32 else None
        else:
            base_bgr = frame_bgr

        lines = self._detect_in_crop(base_bgr, mask_quads=mask_quads, fast_only=fast_only, roi_y=sub_roi_y)
        if reg_x0 != 0 or reg_y0 != 0:
            offset = np.array([[float(reg_x0), float(reg_y0)]], dtype=np.float32)
            for ln in lines:
                ln.quad = ln.quad + offset
        return lines

    def _detect_in_crop(
        self,
        frame_bgr: np.ndarray,
        mask_quads: Optional[Sequence[np.ndarray]] = None,
        fast_only: bool = False,
        roi_y: Optional[Tuple[int, int]] = None,
    ) -> List[OcrLine]:
        h, w = frame_bgr.shape[:2]
        work_bgr = frame_bgr.copy() if mask_quads else frame_bgr
        if mask_quads:
            for q in mask_quads:
                pts = np.asarray(q, dtype=np.float32).reshape(4, 2).astype(np.int32)
                cv2.fillConvexPoly(work_bgr, pts, (32, 32, 32))

        win_lines, garbled_quads, has_3d_tilt = self._winocr_detect(
            work_bgr, fast_scale=fast_only, roi_y=roi_y if fast_only else None
        )
        # Fast path: pure WinOCR (~28-55ms) during English motion/subtitles; if 'auto' finds zero English lines
        # (e.g. Japanese/Chinese/Korean screen without a Windows CJK pack), fall through to fast RapidOCR cleanly.
        src_l = (self.config.source_lang or "auto").lower()
        if (
            fast_only
            and not has_3d_tilt
            and self._resolve_winocr_lang() is not None
            and (win_lines or src_l not in ("auto", "ja", "ko", "zh-cn", "zh-tw"))
        ):
            merged_fast = _merge_horizontal_ocr_lines(win_lines, frame_bgr=work_bgr)
            return self._finalize_detected_lines(work_bgr, merged_fast, fast_only=True)

        det_bgr = work_bgr
        det_y_off = 0
        if roi_y is not None:
            ry0 = max(0, min(h - 48, int(roi_y[0])))
            ry1 = max(ry0 + 48, min(h, int(roi_y[1])))
            if (ry1 - ry0) < int(h * 0.72):
                det_bgr = work_bgr[ry0:ry1, :]
                det_y_off = ry0

        dh, dw = det_bgr.shape[:2]
        max_side = max(dh, dw)
        if fast_only:
            dbnet_limit = min(self.config.ocr_max_side, 960 if src_l in ("ja", "ko", "zh-cn", "zh-tw") else 800)
        else:
            dbnet_limit = self.config.ocr_max_side
        scale = 1.0
        if max_side > dbnet_limit:
            scale = dbnet_limit / float(max_side)
            inp = cv2.resize(
                det_bgr,
                (int(round(dw * scale)), int(round(dh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            inp = det_bgr

        ori_img = self._ocr.load_img(inp)
        proc_img, op_record = self._ocr.preprocess_img(ori_img)
        try:
            cropped_list, det_res = self._ocr.detect_and_crop(proc_img, op_record)
        except Exception:
            return win_lines

        raw_boxes = getattr(det_res, "boxes", None)
        if raw_boxes is None or not cropped_list:
            return win_lines

        ori_h, ori_w = ori_img.shape[:2]
        mapped_boxes = self._map_boxes_to_original(raw_boxes.copy(), op_record, ori_h, ori_w)

        inv_scale = 1.0 / scale
        n_raw = min(len(mapped_boxes), len(cropped_list))
        candidate_quads: List[np.ndarray] = []
        for idx in range(n_raw):
            quad = _normalize_quad(mapped_boxes[idx]) * inv_scale
            if det_y_off > 0:
                quad[:, 1] += float(det_y_off)
            u_vec = quad[1] - quad[0]
            bw = float(np.linalg.norm(u_vec))
            bh = float(np.linalg.norm(quad[3] - quad[0]))
            if bw < 12.0 or bh < 7.0:
                continue
            # Slight horizontal pad prevents DBNet tight crops from clipping edge letters like 'M' in Members/Missions
            u_unit = (u_vec / max(1.0, bw)).astype(np.float32)
            pad_x = min(6.0, 0.25 * bh)
            quad[0] -= u_unit * pad_x
            quad[3] -= u_unit * pad_x
            quad[1] += u_unit * pad_x
            quad[2] += u_unit * pad_x
            quad[:, 0] = np.clip(quad[:, 0], 0.0, float(w))
            quad[:, 1] = np.clip(quad[:, 1], 0.0, float(h))
            bw = float(np.linalg.norm(quad[1] - quad[0]))
            center = quad.mean(axis=0)
            cx, cy = float(center[0]), float(center[1])
            # Ignore AR Translate status strip and tiny permanent corner icon badges (not UI buttons like Auto/Skip)
            if (
                (cx < 0.32 * w and cy < 0.04 * h)
                or (cx < 0.08 * w and cy < 0.09 * h and bw < 90.0)
                or (cx > 0.88 * w and cy > 0.88 * h and bw < 95.0)
                or (bh <= 15.5 and (cy > 0.94 * h or cy < 0.04 * h))
            ):
                continue
            candidate_quads.append(quad.astype(np.float32))

        merged_quads = _split_horizontal_button_quads(
            work_bgr,
            _split_multiline_detector_quads(
                work_bgr, _merge_same_baseline_quads(candidate_quads, w, h)
            ),
        )
        if not merged_quads:
            return win_lines

        # Match detected quads against clean win_lines so we only run PP-OCRv6_rec on genuinely uncovered boxes
        uncovered_quads: List[np.ndarray] = []
        for q_det in merged_quads:
            p_det = q_det.reshape(4, 2).astype(np.float32)
            a_det = max(1.0, float(cv2.contourArea(p_det)))
            u_det_vec = q_det[1] - q_det[0]
            bw_det = max(1.0, float(np.linalg.norm(u_det_vec)))
            u_det_unit = (u_det_vec / bw_det).astype(np.float32)
            det_u0 = float((p_det @ u_det_unit).min())
            det_u1 = float((p_det @ u_det_unit).max())

            total_inter = 0.0
            width_cov_sum = 0.0
            best_w_idx = -1
            best_iou = 0.0
            for w_idx, w_ln in enumerate(win_lines):
                p_w = w_ln.quad.reshape(4, 2).astype(np.float32)
                a_w = max(1.0, float(cv2.contourArea(p_w)))
                try:
                    inter_a, _ = cv2.intersectConvexConvex(p_det, p_w)
                except Exception:
                    inter_a = 0.0
                inter = float(inter_a)
                if inter <= 0.0:
                    continue
                total_inter += inter
                w_proj = p_w @ u_det_unit
                wu0 = max(det_u0, float(w_proj.min()))
                wu1 = min(det_u1, float(w_proj.max()))
                if wu1 > wu0:
                    width_cov_sum += wu1 - wu0
                iou = inter / max(1.0, a_det + a_w - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_w_idx = w_idx

            width_cov = width_cov_sum / max(1.0, det_u1 - det_u0)
            ang_det = abs(math.degrees(math.atan2(float(u_det_vec[1]), float(u_det_vec[0]))))
            if (not has_3d_tilt or ang_det < 1.8) and (
                width_cov >= 0.58 or (total_inter / a_det) >= 0.42 or best_iou >= 0.38
            ):
                # Already covered by clean horizontal winocr line(s)
                if best_w_idx >= 0 and best_iou >= 0.38 and ang_det >= 2.2:
                    win_lines[best_w_idx].quad = q_det
            else:
                uncovered_quads.append(q_det)

        if uncovered_quads:
            max_uncovered = 14 if fast_only else 110
            if len(uncovered_quads) > max_uncovered:
                uncovered_quads.sort(
                    key=lambda q: float(cv2.contourArea(q.reshape(4, 2).astype(np.float32))),
                    reverse=True,
                )
                uncovered_quads = uncovered_quads[:max_uncovered]
            # Convert only tight union crop to RGB instead of full 1080p buffer to minimize memory bandwidth under load
            ux0 = max(0, int(min(q[:, 0].min() for q in uncovered_quads)) - 8)
            uy0 = max(0, int(min(q[:, 1].min() for q in uncovered_quads)) - 8)
            ux1 = min(w, int(max(q[:, 0].max() for q in uncovered_quads)) + 8)
            uy1 = min(h, int(max(q[:, 1].max() for q in uncovered_quads)) + 8)
            if (ux1 - ux0) > 8 and (uy1 - uy0) > 8:
                sub_rgb = cv2.cvtColor(work_bgr[uy0:uy1, ux0:ux1], cv2.COLOR_BGR2RGB)
                off = np.array([[float(ux0), float(uy0)]], dtype=np.float32)
                shifted_quads = [q - off for q in uncovered_quads]
                extra_lines = self._recognize_quads_rapidocr(sub_rgb, shifted_quads)
                for ex_ln in extra_lines:
                    ex_ln.quad = ex_ln.quad + off
            else:
                extra_lines = []
            if extra_lines:
                # Never let a single wide DBNet line swallow >=2 separate horizontal WinOCR buttons
                superseded_ids_by_ex: dict[int, List[int]] = {}
                for ex_i, ex_ln in enumerate(extra_lines):
                    p_ex = ex_ln.quad.reshape(4, 2).astype(np.float32)
                    hits: List[int] = []
                    for w_i, w_ln in enumerate(win_lines):
                        p_w = w_ln.quad.reshape(4, 2).astype(np.float32)
                        a_w = max(1.0, float(cv2.contourArea(p_w)))
                        try:
                            ia, _ = cv2.intersectConvexConvex(p_w, p_ex)
                        except Exception:
                            ia = 0.0
                        if (float(ia) / a_w) >= 0.45:
                            hits.append(w_i)
                    superseded_ids_by_ex[ex_i] = hits
                blocked_ex = {
                    ex_i for ex_i, h_list in superseded_ids_by_ex.items() if len(h_list) >= 2
                }
                if blocked_ex:
                    extra_lines = [ex_ln for ex_i, ex_ln in enumerate(extra_lines) if ex_i not in blocked_ex]

                # Remove any partial or un-rotated win_line duplicates superseded by a more accurate extra_line
                filtered_win: List[OcrLine] = []
                for w_ln in win_lines:
                    p_w = w_ln.quad.reshape(4, 2).astype(np.float32)
                    a_w = max(1.0, float(cv2.contourArea(p_w)))
                    wx0, wx1 = float(p_w[:, 0].min()), float(p_w[:, 0].max())
                    wy_c = float(p_w[:, 1].mean())
                    w_txt = w_ln.text.strip().lower()
                    superseded = False
                    for ex_ln in extra_lines:
                        p_ex = ex_ln.quad.reshape(4, 2).astype(np.float32)
                        a_ex = max(1.0, float(cv2.contourArea(p_ex)))
                        try:
                            inter_a, _ = cv2.intersectConvexConvex(p_w, p_ex)
                        except Exception:
                            inter_a = 0.0
                        if (float(inter_a) / a_w) >= 0.45 and a_w < 0.85 * a_ex:
                            superseded = True
                            break
                        # Also replace axis-aligned winocr line if tilted detector box matches same text row
                        ex0, ex1 = float(p_ex[:, 0].min()), float(p_ex[:, 0].max())
                        ey_c = float(p_ex[:, 1].mean())
                        x_ov = min(wx1, ex1) - max(wx0, ex0)
                        ex_txt = ex_ln.text.strip().lower()
                        if (
                            (
                                abs(math.degrees(w_ln.angle_rad)) < 1.0
                                and x_ov >= 0.45 * min(wx1 - wx0, ex1 - ex0)
                                and abs(wy_c - ey_c) <= 1.25 * max(w_ln.height, ex_ln.height)
                                and (w_txt in ex_txt or ex_txt in w_txt)
                            )
                            or (
                                w_txt == ex_txt
                                and len(w_txt) >= 3
                                and x_ov >= 0.55 * min(wx1 - wx0, ex1 - ex0)
                                and abs(wy_c - ey_c) <= 2.6 * max(w_ln.height, ex_ln.height)
                            )
                        ):
                            superseded = True
                            break
                    if not superseded:
                        filtered_win.append(w_ln)

                non_dup_extra: List[OcrLine] = []
                for ex_ln in extra_lines:
                    p_ex = ex_ln.quad.reshape(4, 2).astype(np.float32)
                    a_ex = max(1.0, float(cv2.contourArea(p_ex)))
                    dup = False
                    for w_ln in filtered_win:
                        p_w = w_ln.quad.reshape(4, 2).astype(np.float32)
                        a_w = max(1.0, float(cv2.contourArea(p_w)))
                        try:
                            inter_a, _ = cv2.intersectConvexConvex(p_w, p_ex)
                        except Exception:
                            inter_a = 0.0
                        if (float(inter_a) / min(a_w, a_ex)) >= 0.35:
                            dup = True
                            break
                    if not dup:
                        non_dup_extra.append(ex_ln)
                win_lines = filtered_win + non_dup_extra

        merged_final = _merge_horizontal_ocr_lines(win_lines, frame_bgr=work_bgr)
        return self._finalize_detected_lines(work_bgr, merged_final, fast_only=fast_only)

    @staticmethod
    def _trim_trailing_number_line(line: OcrLine) -> OcrLine:
        """Separate trailing numeric HUD counter tokens from short 1-2 word labels so digits stay live at 60 FPS."""
        parts = line.text.strip().split()
        if len(parts) < 2 or len(parts) > 3:
            return line
        last_tok = parts[-1]
        if not is_numeric_value_token(last_tok):
            return line
        if len(last_tok) == 4 and last_tok.isdigit() and 1900 <= int(last_tok) <= 2099:
            return line
        prefix_toks = parts[:-1]
        if any(is_numeric_value_token(p) for p in prefix_toks):
            return line
        prefix = " ".join(prefix_toks).strip()
        if len(prefix) < 2 or not any(ch.isalpha() for ch in prefix):
            return line
        total_len = max(1, len(line.text.strip()))
        keep_frac = max(0.32, min(0.88, float(len(prefix)) / float(total_len)))
        q = line.quad.copy()
        q[1] = q[0] + keep_frac * (q[1] - q[0])
        q[2] = q[3] + keep_frac * (q[2] - q[3])
        return OcrLine(quad=q.astype(np.float32), text=prefix, confidence=line.confidence)

    @staticmethod
    def _is_suspect_cyrillic_translit(txt: str) -> bool:
        """True if ASCII text looks suspiciously like misread Russian (e.g. mixed caps or odd consonant sequences)."""
        toks = [w.strip(".,:;!?()[]{}\"'`~-*+/") for w in txt.split()]
        toks = [w for w in toks if len(w) >= 3 and any("a" <= c.lower() <= "z" for c in w)]
        if not toks:
            return False
        for tok in toks:
            if any("0" <= c <= "9" for c in tok) and any("a" <= c.lower() <= "z" for c in tok):
                return True
            if re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]{1,2}[A-Z]", tok):
                return True
            # Words ending in common Russian->Latin endings with zero standard English suffix
            if len(tok) >= 4 and not tok.isascii():
                return True
        return False

    def _finalize_detected_lines(
        self, frame_bgr: np.ndarray, lines: List[OcrLine], fast_only: bool = False
    ) -> List[OcrLine]:
        src_l = (self.config.source_lang or "auto").lower()
        dst_l = (self.config.target_lang or "ru").lower()
        check_native_ru = (src_l not in ("ru", "uk", "bg", "be", "kk")) and (dst_l in ("ru", "uk", "bg", "be", "kk"))
        ru_tag = next((t for t in self._winocr_langs if t.lower().startswith("ru")), None)

        cleaned: List[OcrLine] = []
        suspect_indices: List[int] = []
        _short_ui_keep = {"ok", "no", "ui", "hp", "mp", "lv", "lee", "liv", "go", "on", "off"}
        for ln in lines:
            trimmed = self._trim_trailing_number_line(ln)
            txt = trimmed.text.strip()
            if not is_translatable_text(txt, self.config.min_text_length):
                continue
            has_cjk_ch = any(
                ("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff") or ("\uac00" <= c <= "\ud7af")
                for c in txt
            )
            letters_only = [c for c in txt if c.isalpha()]
            if (
                not has_cjk_ch
                and len(letters_only) <= 3
                and " " not in txt
                and txt.lower() not in _short_ui_keep
                and trimmed.height < 18.0
                and trimmed.width < 52.0
            ):
                continue
            cyr_pair = src_l in ("uk", "bg", "kk", "be") and dst_l in ("ru", "uk", "bg", "kk", "be")
            if src_l != dst_l and not cyr_pair and is_already_target_language(txt, dst_l):
                continue
            if check_native_ru and is_cyrillic_translit_gibberish(txt):
                continue
            cleaned.append(trimmed)
            if check_native_ru and ru_tag and not fast_only and self._is_suspect_cyrillic_translit(txt):
                suspect_indices.append(len(cleaned) - 1)

        if suspect_indices and self._winocr is not None and ru_tag is not None:
            # Verify suspect lines in ONE batched contact strip with Russian WinOCR (~20ms)
            h_f, w_f = frame_bgr.shape[:2]
            strip_parts: List[np.ndarray] = []
            slot_to_idx: List[Tuple[int, int, int]] = []  # (cleaned_idx, y0, y1)
            cur_y = 12
            target_w = 320
            for c_idx in suspect_indices[:24]:
                q = cleaned[c_idx].quad
                x0 = max(0, int(q[:, 0].min()) - 6)
                y0 = max(0, int(q[:, 1].min()) - 6)
                x1 = min(w_f, int(q[:, 0].max()) + 6)
                y1 = min(h_f, int(q[:, 1].max()) + 6)
                if (x1 - x0) < 12 or (y1 - y0) < 8:
                    continue
                crop = frame_bgr[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                if ch < 28:
                    sc = 32.0 / float(ch)
                    crop = cv2.resize(crop, (max(16, int(round(cw * sc))), 32), interpolation=cv2.INTER_CUBIC)
                elif crop.shape[1] > target_w:
                    sc = float(target_w) / float(crop.shape[1])
                    crop = cv2.resize(crop, (target_w, max(16, int(round(ch * sc)))), interpolation=cv2.INTER_AREA)
                bg_col = np.median(crop[0, :], axis=0).astype(np.uint8)
                pad_box = np.empty((crop.shape[0] + 24, target_w, 3), dtype=np.uint8)
                pad_box[:, :] = bg_col
                pw = min(target_w - 8, crop.shape[1])
                pad_box[12 : 12 + crop.shape[0], 4 : 4 + pw] = crop[:, :pw]
                strip_parts.append(pad_box)
                slot_to_idx.append((c_idx, cur_y - 12, cur_y + crop.shape[0] + 12))
                cur_y += pad_box.shape[0]

            if strip_parts:
                strip = np.vstack(strip_parts)
                try:
                    ru_res = self._winocr.recognize_cv2_sync(strip, ru_tag)
                    ru_lines = (ru_res.get("lines") if isinstance(ru_res, dict) else getattr(ru_res, "lines", None)) or []
                    drop_c_idxs: set[int] = set()
                    for rl in ru_lines:
                        words = (rl.get("words") if isinstance(rl, dict) else getattr(rl, "words", None)) or []
                        if not words:
                            continue
                        r_txt = " ".join(str(w["text"] if isinstance(w, dict) else w.text) for w in words)
                        uniq_cyr = len(re.findall(r"[бвгджзийлпфцчшщъыьэюяёБВГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯЁ]", r_txt))
                        if uniq_cyr >= 2:
                            w0 = words[0]["bounding_rect"] if isinstance(words[0], dict) else words[0].bounding_rect
                            wy = float(w0["y"] if isinstance(w0, dict) else w0.y) + 0.5 * float(w0["height"] if isinstance(w0, dict) else w0.height)
                            for c_idx, sy0, sy1 in slot_to_idx:
                                if sy0 <= wy <= sy1:
                                    drop_c_idxs.add(c_idx)
                    if drop_c_idxs:
                        cleaned = [ln for idx, ln in enumerate(cleaned) if idx not in drop_c_idxs]
                except Exception:
                    pass
        if len(cleaned) >= 2:
            polys = [ln.quad.reshape(4, 2).astype(np.float32) for ln in cleaned]
            areas = [max(1.0, float(cv2.contourArea(p))) for p in polys]
            keep_mask = [True] * len(cleaned)
            for i in range(len(cleaned)):
                if not keep_mask[i]:
                    continue
                for j in range(i + 1, len(cleaned)):
                    if not keep_mask[j]:
                        continue
                    try:
                        inter_a, _ = cv2.intersectConvexConvex(polys[i], polys[j])
                    except Exception:
                        inter_a = 0.0
                    if (float(inter_a) / min(areas[i], areas[j])) >= 0.60:
                        si = len(cleaned[i].text.strip())
                        sj = len(cleaned[j].text.strip())
                        if (si, areas[i]) >= (sj, areas[j]):
                            keep_mask[j] = False
                        else:
                            keep_mask[i] = False
                            break
            if not all(keep_mask):
                cleaned = [ln for ln, k in zip(cleaned, keep_mask) if k]
        return cleaned


def _merge_horizontal_ocr_lines(
    lines: List[OcrLine], frame_bgr: Optional[np.ndarray] = None
) -> List[OcrLine]:
    """Merge horizontal OcrLine fragments separated by a small inline gap on the same baseline."""
    if len(lines) < 2:
        return lines
    used = [False] * len(lines)
    merged: List[OcrLine] = []
    # Sort top-to-bottom, then left-to-right
    order = sorted(range(len(lines)), key=lambda idx: (round(float(lines[idx].center[1]) / 8.0), float(lines[idx].quad[:, 0].min())))
    i_pos = 0
    while i_pos < len(order):
        idx_a = order[i_pos]
        i_pos += 1
        if used[idx_a]:
            continue
        cur = lines[idx_a]
        used[idx_a] = True
        ang_a = abs(math.degrees(cur.angle_rad))
        if ang_a <= 3.5:
            changed = True
            while changed:
                changed = False
                ax0, ax1 = float(cur.quad[:, 0].min()), float(cur.quad[:, 0].max())
                ay0, ay1 = float(cur.quad[:, 1].min()), float(cur.quad[:, 1].max())
                acy = 0.5 * (ay0 + ay1)
                ah = max(8.0, cur.height)
                best_j = -1
                best_gap = 1e9
                for idx_b in order:
                    if used[idx_b]:
                        continue
                    cand = lines[idx_b]
                    if abs(math.degrees(cand.angle_rad)) > 3.5:
                        continue
                    bh = max(8.0, cand.height)
                    if max(ah, bh) / min(ah, bh) > 1.48:
                        continue
                    bx0, bx1 = float(cand.quad[:, 0].min()), float(cand.quad[:, 0].max())
                    by0, by1 = float(cand.quad[:, 1].min()), float(cand.quad[:, 1].max())
                    bcy = 0.5 * (by0 + by1)
                    if abs(acy - bcy) > 0.45 * min(ah, bh):
                        continue
                    gap_x = bx0 - ax1
                    min_h_ab = min(ah, bh)
                    max_inline_gap = (
                        1.25 * min_h_ab
                        if cur.text.rstrip().endswith(("、", "。", "，", "！", "？", "…"))
                        else 0.85 * min_h_ab
                    )
                    if -0.35 * min_h_ab <= gap_x <= max_inline_gap:
                        if gap_x > 0.42 * min_h_ab and not _same_surface_bg(frame_bgr, cur, cand):
                            continue
                        if gap_x < best_gap:
                            best_gap = gap_x
                            best_j = idx_b
                if best_j >= 0:
                    cand = lines[best_j]
                    used[best_j] = True
                    nx0 = min(ax0, float(cand.quad[:, 0].min()))
                    nx1 = max(ax1, float(cand.quad[:, 0].max()))
                    ny0 = min(ay0, float(cand.quad[:, 1].min()))
                    ny1 = max(ay1, float(cand.quad[:, 1].max()))
                    new_quad = np.array(
                        [[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]],
                        dtype=np.float32,
                    )
                    t_a = cur.text.strip()
                    t_b = cand.text.strip()
                    cjk_join = (
                        t_a
                        and t_b
                        and (("\u3040" <= t_a[-1] <= "\u9fff") or t_a[-1] in "、。，！？…")
                        and ("\u3040" <= t_b[0] <= "\u9fff")
                    )
                    joined_txt = f"{t_a}{t_b}" if cjk_join else f"{t_a} {t_b}".strip()
                    cur = OcrLine(
                        quad=new_quad,
                        text=joined_txt,
                        confidence=min(cur.confidence, cand.confidence),
                    )
                    changed = True
        merged.append(cur)
    return merged


def _split_multiline_detector_quads(
    frame_bgr: np.ndarray, quads: List[np.ndarray]
) -> List[np.ndarray]:
    """Split wide detector boxes that accidentally merged 2 stacked paragraph rows vertically."""
    out: List[np.ndarray] = []
    h_img, w_img = frame_bgr.shape[:2]
    for q in quads:
        u_vec = q[1] - q[0]
        bw = float(np.linalg.norm(u_vec))
        bh = float(np.linalg.norm(q[3] - q[0]))
        ang_deg = abs(math.degrees(math.atan2(float(u_vec[1]), float(u_vec[0]))))
        if bw < 520.0 or bh < 44.0 or (bw / bh) < 16.0 or ang_deg > 2.2:
            out.append(q)
            continue
        x0 = max(0, int(q[:, 0].min()))
        y0 = max(0, int(q[:, 1].min()))
        x1 = min(w_img, int(q[:, 0].max()))
        y1 = min(h_img, int(q[:, 1].max()))
        rh = y1 - y0
        if rh < 44 or (x1 - x0) < 200:
            out.append(q)
            continue
        roi_g = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        row_energy = np.abs(roi_g - np.median(roi_g)).mean(axis=1)
        mid_lo = int(rh * 0.35)
        mid_hi = int(rh * 0.65)
        if mid_hi <= mid_lo:
            out.append(q)
            continue
        valley_rel = mid_lo + int(np.argmin(row_energy[mid_lo:mid_hi]))
        valley_val = float(row_energy[valley_rel])
        top_peak = float(row_energy[:mid_lo].max()) if mid_lo > 0 else 0.0
        bot_peak = float(row_energy[mid_hi:].max()) if mid_hi < rh else 0.0
        if top_peak >= 8.0 and bot_peak >= 8.0 and valley_val <= 0.48 * min(top_peak, bot_peak):
            frac = float(valley_rel) / float(rh)
            left_mid = q[0] + frac * (q[3] - q[0])
            right_mid = q[1] + frac * (q[2] - q[1])
            q_top = np.array([q[0], q[1], right_mid, left_mid], dtype=np.float32)
            q_bot = np.array([left_mid, right_mid, q[2], q[3]], dtype=np.float32)
            out.append(q_top)
            out.append(q_bot)
        else:
            out.append(q)
    return out


def _split_horizontal_button_quads(
    frame_bgr: np.ndarray, quads: List[np.ndarray]
) -> List[np.ndarray]:
    """Split DBNet wide horizontal polygons that accidentally bridged two side-by-side buttons/labels."""
    h_img, w_img = frame_bgr.shape[:2]
    queue = list(quads)
    out: List[np.ndarray] = []
    iters = 0
    while queue and iters < 256:
        iters += 1
        q = queue.pop(0)
        u_vec = q[1] - q[0]
        v_vec = q[3] - q[0]
        bw = float(np.linalg.norm(u_vec))
        bh = float(np.linalg.norm(v_vec))
        ang_deg = abs(math.degrees(math.atan2(float(u_vec[1]), float(u_vec[0]))))
        if bw < max(90.0, 3.8 * bh) or bh < 14.0 or bh > 96.0 or ang_deg > 6.5:
            out.append(q)
            continue
        pw = max(16, int(round(bw)))
        ph = max(8, int(round(bh)))
        dst = np.array([[0.0, 0.0], [pw, 0.0], [pw, ph], [0.0, ph]], dtype=np.float32)
        try:
            M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
            patch = cv2.warpPerspective(frame_bgr, M, (pw, ph), flags=cv2.INTER_LINEAR)
        except Exception:
            out.append(q)
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inner = gray[max(1, ph // 6) : max(2, ph - ph // 6), :]
        if inner.shape[1] < 24:
            out.append(q)
            continue
        gx = np.abs(np.diff(inner, axis=1))
        col_ink = np.percentile(gx, 88, axis=0)
        p95 = float(np.percentile(col_ink, 95))
        if p95 < 10.0:
            out.append(q)
            continue
        col_lum = inner.mean(axis=0)
        ink_thr = max(5.2, 0.22 * p95)
        min_gap_cols = max(18, int(round(0.85 * ph)))
        margin = max(12, int(round(0.85 * ph)))

        # Find contiguous empty-stroke run inside interior columns
        best_gap: Optional[Tuple[int, int]] = None
        best_len = 0
        run_start: Optional[int] = None
        for cx in range(margin, len(col_ink) - margin):
            if col_ink[cx] < ink_thr:
                if run_start is None:
                    run_start = cx
            else:
                if run_start is not None:
                    if (cx - run_start) > best_len:
                        best_len = cx - run_start
                        best_gap = (run_start, cx)
                    run_start = None
        if run_start is not None and (len(col_ink) - margin - run_start) > best_len:
            best_len = len(col_ink) - margin - run_start
            best_gap = (run_start, len(col_ink) - margin)

        if best_gap is not None and best_len >= min_gap_cols:
            g0, g1 = best_gap
            left_has_ink = float(col_ink[:g0].max()) >= 11.0
            right_has_ink = float(col_ink[g1:].max()) >= 11.0
            gap_lum = float(np.median(col_lum[g0:g1]))
            side_lum = 0.5 * (float(np.median(col_lum[:g0])) + float(np.median(col_lum[g1:])))
            strong_lum_shift = abs(gap_lum - side_lum) >= 24.0
            if left_has_ink and right_has_ink and (best_len >= max(24, int(round(1.05 * ph))) or strong_lum_shift):
                f_l = float(min(pw - 4, g0 + 3)) / float(pw)
                f_r = float(max(4, g1 - 3)) / float(pw)
                top_l = q[0] + f_l * u_vec
                bot_l = q[3] + f_l * (q[2] - q[3])
                top_r = q[0] + f_r * u_vec
                bot_r = q[3] + f_r * (q[2] - q[3])
                ql = np.array([q[0], top_l, bot_l, q[3]], dtype=np.float32)
                qr = np.array([top_r, q[1], q[2], bot_r], dtype=np.float32)
                ql[:, 0] = np.clip(ql[:, 0], 0.0, float(w_img))
                ql[:, 1] = np.clip(ql[:, 1], 0.0, float(h_img))
                qr[:, 0] = np.clip(qr[:, 0], 0.0, float(w_img))
                qr[:, 1] = np.clip(qr[:, 1], 0.0, float(h_img))
                queue.insert(0, qr)
                queue.insert(0, ql)
                continue
        out.append(q)
    return out


def _angle_diff_deg(a: float, b: float) -> float:
    diff = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(math.degrees(diff))


def _merge_same_baseline_quads(
    quads: List[np.ndarray], frame_w: int, frame_h: int
) -> List[np.ndarray]:
    """Merge collinear sentence fragments on the exact same baseline before recognition."""
    n = len(quads)
    if n <= 1:
        return quads
    used = [False] * n
    merged: List[np.ndarray] = []

    for i in range(n):
        if used[i]:
            continue
        group = [quads[i]]
        used[i] = True
        changed = True
        while changed:
            changed = False
            all_pts = np.concatenate(group, axis=0)
            u_vec = group[0][1] - group[0][0]
            un = float(np.linalg.norm(u_vec))
            if un < 1e-3:
                break
            u = (u_vec / un).astype(np.float32)
            v = np.array([-u[1], u[0]], dtype=np.float32)
            uv_a = all_pts @ np.stack([u, v], axis=1)
            au0, av0 = uv_a.min(axis=0)
            au1, av1 = uv_a.max(axis=0)
            ha = max(1.0, float(av1 - av0))
            ang_a = math.atan2(float(u[1]), float(u[0]))

            for j in range(n):
                if used[j]:
                    continue
                qb = quads[j]
                ub = qb[1] - qb[0]
                ang_b = math.atan2(float(ub[1]), float(ub[0]))
                if _angle_diff_deg(ang_a, ang_b) > 7.5:
                    continue
                uv_b = qb @ np.stack([u, v], axis=1)
                bu0, bv0 = uv_b.min(axis=0)
                bu1, bv1 = uv_b.max(axis=0)
                hb = max(1.0, float(bv1 - bv0))
                if max(ha, hb) / min(ha, hb) > 1.42:
                    continue
                v_ov = float(min(av1, bv1) - max(av0, bv0))
                u_gap = max(0.0, float(max(au0 - bu1, bu0 - au1)))
                avg_h = 0.5 * (ha + hb)
                if v_ov >= 0.78 * min(ha, hb) and max(ha, hb) / min(ha, hb) <= 1.32 and u_gap <= 0.42 * avg_h:
                    group.append(qb)
                    used[j] = True
                    changed = True

        if len(group) == 1:
            merged.append(group[0])
        else:
            all_pts = np.concatenate(group, axis=0)
            u_vec = group[0][1] - group[0][0]
            u = (u_vec / max(float(np.linalg.norm(u_vec)), 1e-6)).astype(np.float32)
            v = np.array([-u[1], u[0]], dtype=np.float32)
            uv = all_pts @ np.stack([u, v], axis=1)
            u0, v0 = uv.min(axis=0)
            u1, v1 = uv.max(axis=0)
            mq = np.array(
                [u0 * u + v0 * v, u1 * u + v0 * v, u1 * u + v1 * v, u0 * u + v1 * v],
                dtype=np.float32,
            )
            mq[:, 0] = np.clip(mq[:, 0], 0.0, float(frame_w))
            mq[:, 1] = np.clip(mq[:, 1], 0.0, float(frame_h))
            merged.append(mq)
    return merged


def _sample_line_bg(
    frame_bgr: np.ndarray,
    quad: np.ndarray,
    clamp_x: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x0 = max(0, int(quad[:, 0].min()) - 4)
    y0 = max(0, int(quad[:, 1].min()) - 2)
    x1 = min(w, int(quad[:, 0].max()) + 4)
    y1 = min(h, int(quad[:, 1].max()) + 2)
    if clamp_x is not None:
        cx0 = max(0, min(w - 4, clamp_x[0] - 4))
        cx1 = max(cx0 + 4, min(w, clamp_x[1] + 4))
        if min(x1, cx1) - max(x0, cx0) >= 8:
            x0 = max(x0, cx0)
            x1 = min(x1, cx1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros(3, dtype=np.float32)
    roi = frame_bgr[y0:y1, x0:x1]
    pts = np.concatenate([roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1]], axis=0)
    return np.median(pts, axis=0).astype(np.float32)


def _same_surface_bg(frame_bgr: Optional[np.ndarray], a: OcrLine, b: OcrLine) -> bool:
    if frame_bgr is None:
        return True
    h, w = frame_bgr.shape[:2]
    ax0, ax1 = int(a.quad[:, 0].min()), int(a.quad[:, 0].max())
    bx0, bx1 = int(b.quad[:, 0].min()), int(b.quad[:, 0].max())
    ov_x0, ov_x1 = max(ax0, bx0), min(ax1, bx1)
    clamp_x = (ov_x0, ov_x1) if (ov_x1 - ov_x0) >= 16 else None

    bga = _sample_line_bg(frame_bgr, a.quad, clamp_x=clamp_x)
    bgb = _sample_line_bg(frame_bgr, b.quad, clamp_x=clamp_x)
    if float(np.linalg.norm(bga - bgb)) > 36.0:
        return False
    mid = 0.5 * (a.center + b.center)
    mx_val = 0.5 * (ov_x0 + ov_x1) if clamp_x is not None else float(mid[0])
    mx, my = int(np.clip(mx_val, 2, w - 3)), int(np.clip(mid[1], 2, h - 3))
    bg_mid = np.median(frame_bgr[my - 2 : my + 3, mx - 2 : mx + 3].reshape(-1, 3), axis=0).astype(
        np.float32
    )
    if min(float(np.linalg.norm(bga - bg_mid)), float(np.linalg.norm(bgb - bg_mid))) > 38.0:
        return False
    return True


def _lines_belong_together(
    a: OcrLine,
    b: OcrLine,
    cfg: AppConfig,
    frame_bgr: Optional[np.ndarray] = None,
) -> bool:
    ha, hb = max(a.height, 1.0), max(b.height, 1.0)
    h_ratio = max(ha, hb) / min(ha, hb)
    if h_ratio > 2.85:
        return False

    avg_h = 0.5 * (ha + hb)
    # Fast AABB pre-filter before trig/matrix ops
    ay0, ay1 = float(a.quad[:, 1].min()), float(a.quad[:, 1].max())
    by0, by1 = float(b.quad[:, 1].min()), float(b.quad[:, 1].max())
    if max(ay0 - by1, by0 - ay1) > 4.2 * avg_h:
        return False
    ax0, ax1 = float(a.quad[:, 0].min()), float(a.quad[:, 0].max())
    bx0, bx1 = float(b.quad[:, 0].min()), float(b.quad[:, 0].max())
    if max(ax0 - bx1, bx0 - ax1) > 2.5 * avg_h:
        return False

    if _angle_diff_deg(a.angle_rad, b.angle_rad) > cfg.cluster_angle_deg:
        return False
    u = a.u_vec
    v = np.array([-u[1], u[0]], dtype=np.float32)

    # Project both quads onto A's local (u, v) coordinates
    pts_a = a.quad @ np.stack([u, v], axis=1)
    pts_b = b.quad @ np.stack([u, v], axis=1)

    au_min, av_min = pts_a.min(axis=0)
    au_max, av_max = pts_a.max(axis=0)
    bu_min, bv_min = pts_b.min(axis=0)
    bu_max, bv_max = pts_b.max(axis=0)

    wa = max(1.0, float(au_max - au_min))
    wb = max(1.0, float(bu_max - bu_min))
    min_w = min(wa, wb)
    max_w = max(wa, wb)
    min_h = max(1.0, float(min(av_max - av_min, bv_max - bv_min)))

    u_gap = max(0.0, float(max(au_min - bu_max, bu_min - au_max)))
    v_gap = max(0.0, float(max(av_min - bv_max, bv_min - av_max)))
    u_ov = max(0.0, float(min(au_max, bu_max) - max(au_min, bu_min)))
    v_ov = max(0.0, float(min(av_max, bv_max) - max(av_min, bv_min)))

    # 1. Adjacent words on the exact same horizontal line/baseline
    if (
        h_ratio <= cfg.cluster_height_ratio
        and v_ov >= 0.58 * min_h
        and u_gap <= min(cfg.cluster_x_gap_factor, 0.72) * avg_h
    ):
        return _same_surface_bg(frame_bgr, a, b)

    top_w, bot_w = (wa, wb) if float(av_min) <= float(bv_min) else (wb, wa)
    top_h, bot_h = (ha, hb) if float(av_min) <= float(bv_min) else (hb, ha)
    top_u0, bot_u0 = (float(au_min), float(bu_min)) if float(av_min) <= float(bv_min) else (float(bu_min), float(au_min))
    top_u1, bot_u1 = (float(au_max), float(bu_max)) if float(av_min) <= float(bv_min) else (float(bu_max), float(au_max))
    top_txt = (a.text if float(av_min) <= float(bv_min) else b.text).strip()
    bot_txt = (b.text if float(av_min) <= float(bv_min) else a.text).strip()
    top_wc = len(top_txt.split())
    top_uc = 0.5 * (top_u0 + top_u1)
    bot_uc = 0.5 * (bot_u0 + bot_u1)
    if (
        1 <= top_wc <= 3
        and len(top_txt) <= 28
        and top_txt[-1:] not in ".!?,;:-"
        and v_gap >= 0.22 * avg_h
        and abs(top_u0 - bot_u0) <= 2.5 * avg_h
        and (
            (frame_bgr is not None and min(float(ay0), float(by0)) >= 0.65 * frame_bgr.shape[0] and v_gap >= 0.55 * avg_h)
            or bot_h >= top_h * 1.16
            or (bot_w >= max(top_w * 1.45, 7.5 * avg_h) and top_uc < bot_uc - 0.12 * bot_w)
            or (
                abs(math.degrees(a.angle_rad)) < 2.0
                and v_gap >= 0.32 * avg_h
                and top_txt[:1].isupper()
                and bot_txt[:1].isupper()
                and not top_txt.isupper()
                and abs(top_u0 - bot_u0) <= 1.2 * avg_h
                and not (abs(top_uc - bot_uc) <= 0.6 * avg_h and abs(top_u0 - bot_u0) > 0.8 * avg_h)
            )
        )
    ):
        return False

    center_v_dist = abs(float((a.center - b.center) @ v))

    # 2. Tightly stacked lines inside the same card/button (v_gap <= 0.48 * avg_h)
    if (
        h_ratio <= cfg.cluster_height_ratio
        and v_gap <= 0.48 * avg_h
        and center_v_dist <= 1.58 * min_h
        and u_ov >= 0.42 * min_w
        and ((max_w / min_w) <= 5.0 or top_w >= 5.5 * avg_h)
    ):
        if v_gap <= 0.12 * avg_h and u_ov >= 0.58 * min_w:
            return _same_surface_bg(frame_bgr, a, b) if frame_bgr is not None else True
        return _same_surface_bg(frame_bgr, a, b)

    is_small_flat_ui = (
        abs(math.degrees(a.angle_rad)) < 1.8
        and abs(math.degrees(b.angle_rad)) < 1.8
        and avg_h < 34.0
    )
    max_para_v_gap = (0.72 * avg_h) if is_small_flat_ui else (cfg.cluster_y_gap_factor * avg_h)

    # 3. Multi-word lines on a larger signboard/paragraph
    if (
        h_ratio <= cfg.cluster_height_ratio
        and v_gap <= max_para_v_gap
        and min_w >= 3.8 * avg_h
        and (u_ov / max_w) >= 0.45
    ):
        return _same_surface_bg(frame_bgr, a, b)

    # 4. Centered multi-word signboard/picture-frame lines (e.g. Title + small subtitle on one board)
    au_c = 0.5 * float(au_min + au_max)
    bu_c = 0.5 * float(bu_min + bu_max)
    if (
        not is_small_flat_ui
        and h_ratio <= 1.75
        and v_gap <= 2.45 * avg_h
        and wa >= 3.8 * ha
        and wb >= 3.8 * hb
        and (u_ov / min_w) >= 0.65
        and abs(au_c - bu_c) <= 0.35 * max_w
    ):
        return _same_surface_bg(frame_bgr, a, b)

    # 5. Top/bottom framing lines of the same wide signboard (when small middle text is faint)
    if (
        not is_small_flat_ui
        and h_ratio <= 1.30
        and v_gap <= 3.85 * avg_h
        and min_w >= 6.5 * avg_h
        and (u_ov / max_w) >= 0.76
    ):
        return _same_surface_bg(frame_bgr, a, b)

    # 6. Left-aligned wrapped paragraph continuation (upper line is wide, lower line wraps at same left margin)
    if (
        h_ratio <= 1.40
        and v_gap <= 0.95 * avg_h
        and top_w >= 5.5 * avg_h
        and abs(float(au_min - bu_min)) <= 1.5 * avg_h
    ):
        if (
            abs(math.degrees(a.angle_rad)) <= 1.8
            and abs(math.degrees(b.angle_rad)) <= 1.8
            and top_w >= 8.0 * avg_h
            and abs(float(au_min - bu_min)) <= 12.0
            and v_gap <= 22.0
        ):
            return True
        return _same_surface_bg(frame_bgr, a, b)

    return False


def cluster_lines_into_planes(
    lines: List[OcrLine],
    frame_shape: Tuple[int, int],
    cfg: AppConfig,
    frame_bgr: Optional[np.ndarray] = None,
) -> List[SignCluster]:
    """Group nearby co-oriented OCR lines into planar SignClusters."""
    n = len(lines)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            if _lines_belong_together(lines[i], lines[j], cfg, frame_bgr=frame_bgr):
                union(i, j)

    groups: dict[int, List[OcrLine]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(lines[i])

    frame_h, frame_w = frame_shape[:2]
    clusters: List[SignCluster] = []

    for group in groups.values():
        # Weighted average reading direction u_axis
        u_sum = np.zeros(2, dtype=np.float64)
        for line in group:
            u_sum += line.u_vec.astype(np.float64) * max(line.width, 10.0)
        norm = float(np.linalg.norm(u_sum))
        u_axis = (u_sum / max(norm, 1e-6)).astype(np.float32)
        v_axis = np.array([-u_axis[1], u_axis[0]], dtype=np.float32)

        sig_txt = " ".join(ln.text.strip() for ln in group if ln.text.strip())
        if (
            cfg.source_lang.lower() != cfg.target_lang.lower()
            and is_already_target_language(sig_txt, cfg.target_lang)
        ):
            continue

        # Sort lines top-to-bottom, then left-to-right
        avg_h = float(np.mean([l.height for l in group]))
        group.sort(
            key=lambda l: (
                round(float(l.center @ v_axis) / max(avg_h * 0.6, 1.0)),
                float(l.center @ u_axis),
            )
        )

        all_pts = np.concatenate([l.quad for l in group], axis=0)
        uv = all_pts @ np.stack([u_axis, v_axis], axis=1)
        u_min, v_min = uv.min(axis=0)
        u_max, v_max = uv.max(axis=0)

        raw_w = float(u_max - u_min)
        raw_h = float(v_max - v_min)
        if len(group) >= 3 and raw_w >= 240.0:
            pad_u = float(np.clip(raw_w * 0.05, 10.0, 26.0))
            pad_v = float(np.clip(raw_h * 0.07, 8.0, 22.0))
        else:
            pad_u = float(np.clip(raw_w * cfg.plane_padding_ratio, 8.0, 22.0))
            pad_v = float(np.clip(raw_h * cfg.plane_padding_ratio, 6.0, 18.0))

        u0, u1 = float(u_min - pad_u), float(u_max + pad_u)
        u_mid = 0.5 * (u0 + u1)

        # Estimate top edge and bottom edge 3D perspective slopes in (u_axis, v_axis) coordinates
        m_top = 0.0
        m_bot = 0.0
        if len(group) >= 2 and raw_w >= 90.0:
            top_cands = group[: min(2, len(group))]
            top_ref = max(top_cands, key=lambda l: l.width)
            if top_ref.width >= 0.35 * raw_w:
                t_uv = top_ref.quad @ np.stack([u_axis, v_axis], axis=1)
                du_t = float(t_uv[1, 0] - t_uv[0, 0])
                if abs(du_t) > 20.0:
                    m_top = float(np.clip((t_uv[1, 1] - t_uv[0, 1]) / du_t, -0.32, 0.32))

            bot_cands = group[-min(2, len(group)) :]
            bot_ref = max(bot_cands, key=lambda l: l.width)
            if bot_ref.width >= 0.35 * raw_w:
                b_uv = bot_ref.quad @ np.stack([u_axis, v_axis], axis=1)
                du_b = float(b_uv[2, 0] - b_uv[3, 0])
                if abs(du_b) > 20.0:
                    m_bot = float(np.clip((b_uv[2, 1] - b_uv[3, 1]) / du_b, -0.32, 0.32))

        pts_u = uv[:, 0]
        pts_v = uv[:, 1]
        b_top = float(np.min(pts_v - m_top * (pts_u - u_mid))) - pad_v
        b_bot = float(np.max(pts_v - m_bot * (pts_u - u_mid))) + pad_v

        v_tl = b_top + m_top * (u0 - u_mid)
        v_tr = b_top + m_top * (u1 - u_mid)
        v_br = b_bot + m_bot * (u1 - u_mid)
        v_bl = b_bot + m_bot * (u0 - u_mid)

        if min(v_bl - v_tl, v_br - v_tr) < 12.0:
            v_tl = v_tr = float(v_min - pad_v)
            v_bl = v_br = float(v_max + pad_v)

        screen_quad = np.array(
            [
                u0 * u_axis + v_tl * v_axis,
                u1 * u_axis + v_tr * v_axis,
                u1 * u_axis + v_br * v_axis,
                u0 * u_axis + v_bl * v_axis,
            ],
            dtype=np.float32,
        )
        # Keep initial screen_quad strictly within frame bounds
        screen_quad[:, 0] = np.clip(screen_quad[:, 0], 0.0, float(frame_w))
        screen_quad[:, 1] = np.clip(screen_quad[:, 1], 0.0, float(frame_h))

        plane_w = float(np.linalg.norm(screen_quad[1] - screen_quad[0]))
        plane_h = float(np.linalg.norm(screen_quad[3] - screen_quad[0]))
        if plane_w < 24.0 or plane_h < 14.0:
            continue

        # Render canonical planes at ~2x supersampling (up to 1600px) so text is crisp even on wide dialogues & small HUD
        max_dim = max(plane_w, plane_h)
        if max_dim > 800.0:
            render_scale = min(1.85, 1600.0 / max_dim)
        elif plane_w < 200.0:
            render_scale = min(2.6, max(2.0, 320.0 / plane_w))
        else:
            render_scale = 2.0
        canon_w = max(96, min(1600, int(round(plane_w * render_scale))))
        canon_h = max(48, min(1600, int(round(plane_h * render_scale))))

        canon_quad = np.array(
            [[0.0, 0.0], [canon_w, 0.0], [canon_w, canon_h], [0.0, canon_h]],
            dtype=np.float32,
        )
        H_init = cv2.getPerspectiveTransform(canon_quad, screen_quad)
        H_inv = np.linalg.inv(H_init)

        line_canon_quads: List[np.ndarray] = []
        for line in group:
            mapped = cv2.perspectiveTransform(line.quad.reshape(1, 4, 2), H_inv).reshape(4, 2)
            line_canon_quads.append(mapped.astype(np.float32))

        clusters.append(
            SignCluster(
                lines=group,
                screen_quad=screen_quad,
                canon_w=canon_w,
                canon_h=canon_h,
                canon_quad=canon_quad,
                H_init=H_init,
                line_canon_quads=line_canon_quads,
            )
        )

    if len(clusters) > cfg.max_active_signs:
        clusters.sort(
            key=lambda c: float(cv2.contourArea(c.screen_quad.reshape(4, 2))),
            reverse=True,
        )
        clusters = clusters[: cfg.max_active_signs]

    return clusters
