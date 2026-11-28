from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import logging
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import urllib3.util.connection as _urllib3_conn

# Prefer IPv4 on Windows to prevent 2000ms dead-IPv6 SYN timeouts when opening translation sockets
_urllib3_conn.allowed_gai_family = lambda: socket.AF_INET

log = logging.getLogger(__name__)

_HAS_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_ONLY_DIGITS_PUNCT_RE = re.compile(r"^[\d\s.,:/\\\-+%$€£¥#!?()\[\]{}|×xX]+$")
_COMPACT_NUM_UNIT_RE = re.compile(r"^[+\-×xX]?\d+(?:[.,:/\-]\d+)*\s*(?:%|ms|fps|px|hp|mp|xp|lv|s|m|h|k|K|M|B)?$", re.IGNORECASE)
_DIGIT_SEQ_RE = re.compile(r"\d+(?:[.,]\d+)?")
_UNIQUE_CYR_RE = re.compile(r"[бвгджзийлпфцчшщъыьэюяёБВГДЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯЁ]")
_CYR_HOMOGLYPH_TO_CYR = str.maketrans("ABEKMHOPCTXabekmhopctxy", "АВЕКМНОРСТХавекмнорстху")
_TRANSLIT_DIGIT_WORD_RE = re.compile(r"(?:^[03468][A-Za-z]{2,}|[A-Za-z]{2,}[013468][A-Za-z]+|[A-Za-z]{2,}[036]$|[A-Za-z],[0-9][A-Za-z])")
_TRANSLIT_CASE_JUMP_RE = re.compile(r"(?:^[A-Z]?[a-z]{1,6}[A-Z][a-zA-Z]*$|^[A-Z]{2,}[a-z]{1,4}[A-Z]+)")
_TRANSLIT_SAFE_CAMEL = {
    "youtube", "tiktok", "github", "gitlab", "paypal", "iphone", "ipad", "ipod",
    "macos", "ios", "opengl", "directx", "pyside", "pyqt", "winocr", "rapidocr",
    "javascript", "typescript", "powershell", "omniframe", "uniframe", "haloweak",
    "screentranslator", "grayscale", "antigravity",
}
_TRANSLIT_NON_EN_PREFIX_RE = re.compile(r"\b(?:np[aeiouy][a-z]{2,}|nonc[a-z]+|cueh[a-z]+|zax[a-z]+|zanm[a-z]+|aor\s+noum|mepsl)\b", re.IGNORECASE)
_NORM_KEY_RE = re.compile(r"[^\w]+", re.UNICODE)
_COMPACT_KEY_RE = re.compile(r"[^\w]+", re.UNICODE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_MIXED_TOKEN_NOISE_RE = re.compile(r"(?:[A-Za-z]\d+[A-Za-z]{2,}|[A-Za-z]{2,}\)[A-Za-z])")
_IGNORE_EXACT = {
    "esc", "tab", "shift", "ctrl", "alt", "space",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
}
_SHORT_RU_OVERRIDES = {
    "hide ui": "Скрыть UI",
    "hassen": "Хассен",
    "lee": "Ли",
    "lucia": "Люсия",
    "liv": "Лив",
    "ayla": "Айла",
    "watanabe": "Ватанабэ",
    "celica": "Селика",
    "kamui": "Камуи",
    "karenina": "Каренина",
    "nanami": "Нанами",
    "bianca": "Бьянка",
    "vera": "Вера",
    "chrome": "Хром",
    "selena": "Селена",
    "luna": "Луна",
    "alpha": "Альфа",
}
_TELEMETRY_ID_RE = re.compile(r"^(?:0x[0-9a-zA-Z]+|[A-Z]{1,5}\d+[A-Z0-9]*|\d+[A-Z]{1,4}\d*)$")
_HUD_HOTKEY_BAR_RE = re.compile(r"^(esc|tab|ctrl|alt|shift|f\d+|\d|[a-z])(\s+(esc|tab|ctrl|alt|shift|f\d+|\d|[a-z]))+$", re.IGNORECASE)


def is_numeric_value_token(tok: str) -> bool:
    """True for pure counters, ratios, percentages, timers, or compact unit values like 1/40, x10, 12s, +250."""
    t = tok.strip()
    if not t or not any("0" <= c <= "9" for c in t):
        return False
    if _COMPACT_NUM_UNIT_RE.match(t):
        return True
    # Also ratios/timers like 1/40, 22:28, 12-4
    if re.match(r"^[+\-×xX]?\d+(?:[.,:/\-]\d+)+%?$", t):
        return True
    return False


def is_cyrillic_translit_gibberish(text: str) -> bool:
    """Detect Russian UI text corrupted into fake ASCII leet/mixed-case translit (e.g. '3BYKa', 'CueHa', 'HagaTs')."""
    t = text.strip()
    if not t:
        return False
    # Exotic Greek/box symbols often emitted alongside Russian glyphs
    if any(ch in t for ch in ("∏", "□", "α", "β", "γ", "∂", "∆")):
        return True
    if _TRANSLIT_NON_EN_PREFIX_RE.search(t):
        return True
    toks = [w.strip(".,:;!?()[]{}\"'`~-*+/") for w in t.split()]
    toks = [w for w in toks if len(w) >= 2 and "_" not in w and not w.endswith((".py", ".bat", ".exe", ".ps1", ".json", ".png", ".jpg"))]
    if not toks:
        return False
    susp = 0
    for tok in toks:
        if _TRANSLIT_DIGIT_WORD_RE.search(tok):
            return True
        if tok.lower() in _TRANSLIT_SAFE_CAMEL:
            continue
        if _TRANSLIT_CASE_JUMP_RE.search(tok):
            susp += 1
    if susp >= 1 and (susp / len(toks)) >= 0.40:
        return True
    if susp >= 2:
        return True
    return False


def is_translatable_text(text: str, min_len: int = 2) -> bool:
    cleaned = text.strip()
    has_cjk = bool(_CJK_CHAR_RE.search(cleaned))
    eff_min = 1 if has_cjk else max(2, min_len)
    if len(cleaned) < eff_min:
        return False
    low = cleaned.lower()
    if low in _IGNORE_EXACT or "ar translate" in low:
        return False
    if _HUD_HOTKEY_BAR_RE.match(low):
        return False
    if is_numeric_value_token(cleaned):
        return False
    if low.startswith(("ctrl+", "alt+", "shift+")) and " " not in low:
        return False
    if _MIXED_TOKEN_NOISE_RE.search(cleaned):
        return False
    if " " not in cleaned and _TELEMETRY_ID_RE.match(cleaned):
        return False
    if re.search(r"\b(?:uid|id)\s*[:：]\s*\d+", low) or re.match(r"^\d+\s*ms(?:\s|$)", low):
        return False
    if ("cpu:" in low or "gpu:" in low) and ("fps" in low or re.search(r"\d+\.\d+", low)):
        return False
    if re.match(r"^(?:lv\.?|lvl\.?)\s*\d+$", low):
        return False
    if re.match(
        r"^(?:[rl][123]|lt|rt|lb|rb|ls|rs|esc|tab)(?:\s*[+/]\s*(?:[rl][123]|lt|rt|lb|rb|○|□|△|×|✕|0|o|x|y|a|b|\+))*\s*\+?$",
        low,
    ):
        return False
    # Reject single repeated-letter OCR texture glitches (e.g. "iii", "Tliiliilii", "mmm");
    # never reject genuine Japanese kana words like "いいえ" or "ははは".
    letters_only = [c for c in low if c.isalpha()]
    if not has_cjk and len(letters_only) < 2:
        return False
    # Reject UI/waveform/divider artifacts like "???川………" (audio bars misread as barcode kanji + dots)
    if has_cjk:
        _BARCODE_KANJI = {"川", "一", "二", "三", "丨", "工", "十", "山", "小", "州"}
        if len(letters_only) == 1 and len(cleaned) >= 4:
            return False
        if len(letters_only) <= 2 and all(c in _BARCODE_KANJI for c in letters_only):
            punct_cnt = sum(1 for c in cleaned if not c.isalnum() and not c.isspace())
            if punct_cnt >= 2:
                return False
    if not has_cjk and len(letters_only) >= 3:
        most_common = max(letters_only.count(ch) for ch in set(letters_only))
        if (most_common / len(letters_only)) >= 0.65 and " " not in low:
            return False
    if not _HAS_LETTER_RE.search(cleaned):
        return False
    if _ONLY_DIGITS_PUNCT_RE.match(cleaned):
        return False
    return True


def is_already_target_language(text: str, target_lang: str) -> bool:
    """Skip translating lines that are already predominantly written in target script."""
    tl = (target_lang or "").lower()
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return True
    if tl in ("ru", "uk", "bg", "be", "kk"):
        if tl == "ru" and any(ch in "іїєґўқғңұүһәөІЇЄҐЎҚҒҢҰҮҺӘӨ" for ch in text):
            return False
        cyr_raw = sum(1 for ch in letters if "\u0400" <= ch <= "\u04ff")
        if cyr_raw == 0:
            return False
        # Homoglyph-aware per-word check catches mixed OCR reads like 'Hacтpoйки' or 'Привет OBS'
        words = [w for w in re.split(r"\s+", text.strip()) if any(c.isalpha() for c in w)]
        cyr_words = 0
        eff_cyr_letters = 0
        for w in words:
            w_lets = [c for c in w if c.isalpha()]
            has_c = any("\u0400" <= c <= "\u04ff" for c in w_lets)
            if has_c:
                norm_w = w.translate(_CYR_HOMOGLYPH_TO_CYR)
                c_in_w = sum(1 for c in norm_w if "\u0400" <= c <= "\u04ff")
                if c_in_w >= max(1, int(0.6 * len(w_lets))):
                    cyr_words += 1
                    eff_cyr_letters += len(w_lets)
                else:
                    eff_cyr_letters += sum(1 for c in w_lets if "\u0400" <= c <= "\u04ff")
            else:
                eff_cyr_letters += sum(1 for c in w_lets if "\u0400" <= c <= "\u04ff")
        if eff_cyr_letters / len(letters) > 0.48:
            return True
        if words and cyr_raw >= 2 and cyr_words >= len(words) * 0.5:
            return True
        return False
    if tl == "ja":
        ja = sum(1 for ch in letters if ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff"))
        return (ja / len(letters)) > 0.75
    if tl == "ko":
        ko = sum(1 for ch in letters if ("\uac00" <= ch <= "\ud7af") or ("\u1100" <= ch <= "\u11ff"))
        return (ko / len(letters)) > 0.75
    if tl.startswith("zh"):
        zh = sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff")
        return (zh / len(letters)) > 0.75
    if tl == "ar":
        ar = sum(1 for ch in letters if "\u0600" <= ch <= "\u06ff")
        return (ar / len(letters)) > 0.75
    if tl == "he":
        he = sum(1 for ch in letters if "\u0590" <= ch <= "\u05ff")
        return (he / len(letters)) > 0.75
    if tl == "th":
        th = sum(1 for ch in letters if "\u0e00" <= ch <= "\u0e7f")
        return (th / len(letters)) > 0.75
    if tl == "el":
        el = sum(1 for ch in letters if "\u0370" <= ch <= "\u03ff")
        return (el / len(letters)) > 0.75
    return False


_LIVE_VANISH_TTL_SEC = 10.0
_AUTO_STABLE_HITS = 3
_MAX_LIVE_SEGMENTS = 96
_MAX_STABLE_SLOTS = 240


@dataclass
class ScreenSegmentEntry:
    """Short-lived live screen segment, auto-promoted to stable when recurring in the same spot."""

    seg_key: str
    slot_key: str
    norm_src: str
    orig_src: str
    dst: str
    bbox_norm: Tuple[float, float, float, float]
    hits: int = 1
    last_hit_ts: float = 0.0
    last_seen_ts: float = 0.0
    vanished_ts: float = 0.0
    visible: bool = True
    is_stable: bool = False
    overlay_rgba: Optional[np.ndarray] = None
    ref_thumb: Optional[np.ndarray] = None
    screen_quad: Optional[np.ndarray] = None
    canon_wh: Tuple[int, int] = (0, 0)
    line_count: int = 1


class GoogleTranslatorService:
    """Cached batched Google Translate client with Mini Screen Memory, auto-stable slots, and Pinned store."""

    _GTX_URL = "https://translate.googleapis.com/translate_a/single"
    _GCOM_URL = "https://translate.google.com/translate_a/single"
    _CLIENTS5_URL = "https://clients5.google.com/translate_a/t"
    _MYMEMORY_URL = "https://api.mymemory.translated.net/get"
    _JP_DASH_FIX_RE = re.compile(r"(?<=[\u3041-\u3096\u30a1-\u30f6])一(?=[\u3041-\u3096\u30a1-\u30f6]|$)")

    def __init__(
        self,
        source_lang: str = "auto",
        target_lang: str = "ru",
        cache_path: Optional[Path] = None,
        pinned_path: Optional[Path] = None,
        warmup: bool = True,
    ) -> None:
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.cache_path = cache_path
        self.pinned_path = pinned_path or (
            cache_path.parent / "pinned_translations.json" if cache_path else None
        )
        self.stable_path = (
            self.pinned_path.parent / "stable_slots.json" if self.pinned_path else None
        )
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        self._digit_templates: Dict[str, Tuple[str, int]] = {}  # tpl_key -> (dst_with_{#i}, num_count)
        self._pinned: Dict[str, Tuple[str, str, str, str]] = {}  # key -> (src_lang, dst_lang, orig_src, dst)
        self._pinned_compact: Dict[str, str] = {}
        self._live_segments: Dict[str, ScreenSegmentEntry] = {}
        self._stable_slots: Dict[str, Tuple[str, str, str, str, Tuple[float, float, float, float], int]] = {}
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        _ua_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36"
            ),
            "Connection": "keep-alive",
        }
        self._session.headers.update(_ua_headers)
        self._hedge_session = requests.Session()
        hedge_adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
        self._hedge_session.mount("https://", hedge_adapter)
        self._hedge_session.mount("http://", hedge_adapter)
        self._hedge_session.headers.update(_ua_headers)
        self._pool = ThreadPoolExecutor(max_workers=3)
        self._hedge_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="TrHedge")
        self._last_request_ts = 0.0
        self._last_save_ts = 0.0
        self._last_stable_save_ts = 0.0
        self._gtx_backoff_until = 0.0
        self._at_backoff_until = 0.0
        self._clients5_backoff_until = 0.0
        self._load_cache()
        self._load_pinned()
        self._load_stable_slots()
        if warmup:
            threading.Thread(target=self._warmup_connection, daemon=True).start()

    def _warmup_connection(self) -> None:
        try:
            self._session.get(
                self._CLIENTS5_URL,
                params={"client": "dict-chrome-ex", "sl": "en", "tl": "ru", "q": "ok"},
                timeout=(1.0, 1.2),
            )
        except Exception:
            pass
        try:
            self._hedge_session.get(
                self._GCOM_URL,
                params={"client": "gtx", "sl": "en", "tl": "ru", "dt": "t", "q": "ok"},
                timeout=(1.0, 1.2),
            )
        except Exception:
            pass

    def set_languages(self, source_lang: str, target_lang: str) -> None:
        with self._lock:
            self.source_lang = source_lang
            self.target_lang = target_lang

    def _cache_key(self, text: str) -> str:
        norm = _NORM_KEY_RE.sub(" ", text.strip().lower()).strip()
        return f"{self.source_lang}->{self.target_lang}::{norm or text.strip().lower()}"

    def _compact_cache_key(self, text: str) -> Optional[str]:
        comp = _COMPACT_KEY_RE.sub("", text.strip().lower())
        if len(comp) < 12:
            return None
        return f"{self.source_lang}->{self.target_lang}#cmp::{comp}"

    def _pinned_key(self, text: str, src_lang: Optional[str] = None, dst_lang: Optional[str] = None) -> str:
        s_l = src_lang or self.source_lang
        d_l = dst_lang or self.target_lang
        norm = _NORM_KEY_RE.sub(" ", text.strip().lower()).strip() or text.strip().lower()
        return f"{s_l}->{d_l}::{norm}"

    def _pinned_cmp_key(self, text: str, src_lang: Optional[str] = None, dst_lang: Optional[str] = None) -> Optional[str]:
        s_l = src_lang or self.source_lang
        d_l = dst_lang or self.target_lang
        comp = _COMPACT_KEY_RE.sub("", text.strip().lower())
        if len(comp) < 6:
            return None
        return f"{s_l}->{d_l}#cmp::{comp}"

    def _rebuild_pinned_compact_locked(self) -> None:
        self._pinned_compact.clear()
        for s_l, d_l, orig_src, dst_txt in self._pinned.values():
            ck = self._pinned_cmp_key(orig_src, s_l, d_l)
            if ck is not None:
                self._pinned_compact[ck] = dst_txt

    def _load_pinned(self) -> None:
        if not self.pinned_path or not self.pinned_path.exists():
            return
        try:
            raw = json.loads(self.pinned_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    s_l = str(item.get("src_lang", "auto"))
                    d_l = str(item.get("dst_lang", "ru"))
                    src = str(item.get("src", "")).strip()
                    dst = str(item.get("dst", "")).strip()
                    if src and dst:
                        pk = self._pinned_key(src, s_l, d_l)
                        self._pinned[pk] = (s_l, d_l, src, dst)
                self._rebuild_pinned_compact_locked()
        except Exception as exc:
            log.debug("Failed to load pinned store: %s", exc)

    def _save_pinned_locked(self) -> None:
        if not self.pinned_path:
            return
        try:
            items = [
                {"src_lang": s_l, "dst_lang": d_l, "src": src, "dst": dst}
                for s_l, d_l, src, dst in self._pinned.values()
            ]
            self.pinned_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log.debug("Failed to save pinned store: %s", exc)

    def pin_many(self, pairs: List[Tuple[str, str]]) -> int:
        added = 0
        with self._lock:
            for raw_src, raw_dst in pairs:
                src = raw_src.strip()
                dst = raw_dst.strip()
                if not src or not dst or not is_translatable_text(src):
                    continue
                pk = self._pinned_key(src)
                self._pinned[pk] = (self.source_lang, self.target_lang, src, dst)
                norm_s = self._norm_text(src)
                for seg in self._live_segments.values():
                    if seg.norm_src == norm_s:
                        seg.dst = dst
                        seg.overlay_rgba = None
                added += 1
            if added:
                self._rebuild_pinned_compact_locked()
                self._save_pinned_locked()
        return added

    def remove_pinned(self, src_text: str, src_lang: Optional[str] = None, dst_lang: Optional[str] = None) -> bool:
        with self._lock:
            pk = self._pinned_key(src_text, src_lang, dst_lang)
            if pk in self._pinned:
                del self._pinned[pk]
                self._rebuild_pinned_compact_locked()
                self._save_pinned_locked()
                return True
        return False

    def clear_pinned(self) -> None:
        with self._lock:
            self._pinned.clear()
            self._pinned_compact.clear()
            self._save_pinned_locked()

    def list_pinned(self) -> List[Tuple[str, str, str, str]]:
        with self._lock:
            return list(self._pinned.values())

    def _lookup_pinned_locked(self, text: str) -> Optional[str]:
        # Match exact language pair first, then any source ("auto") for the same target language
        for s_l in (self.source_lang, "auto"):
            pk = self._pinned_key(text, s_l, self.target_lang)
            hit = self._pinned.get(pk)
            if hit is not None:
                return hit[3]
            ck = self._pinned_cmp_key(text, s_l, self.target_lang)
            if ck is not None and ck in self._pinned_compact:
                return self._pinned_compact[ck]
        return None

    @staticmethod
    def _norm_text(text: str) -> str:
        return _NORM_KEY_RE.sub(" ", text.strip().lower()).strip() or text.strip().lower()

    @staticmethod
    def _slot_key(bbox_norm: Tuple[float, float, float, float]) -> str:
        cx = 0.5 * (bbox_norm[0] + bbox_norm[2])
        cy = 0.5 * (bbox_norm[1] + bbox_norm[3])
        return f"{int(round(cx * 36.0))}_{int(round(cy * 24.0))}"

    @staticmethod
    def _bbox_close(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
        acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
        bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        if abs(acx - bcx) <= 0.045 and abs(acy - bcy) <= 0.045:
            return True
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        inter = (ix1 - ix0) * (iy1 - iy0)
        area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        return (inter / max(1e-6, area_a + area_b - inter)) >= 0.30

    def _load_stable_slots(self) -> None:
        if not self.stable_path or not self.stable_path.exists():
            return
        try:
            raw = json.loads(self.stable_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    s_l = str(item.get("src_lang", "auto"))
                    d_l = str(item.get("dst_lang", "ru"))
                    src = str(item.get("src", "")).strip()
                    dst = str(item.get("dst", "")).strip()
                    bb = item.get("bbox_norm")
                    hits = int(item.get("hits", _AUTO_STABLE_HITS))
                    if src and dst and isinstance(bb, list) and len(bb) == 4:
                        bbox = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
                        n_src = self._norm_text(src)
                        sk = self._slot_key(bbox)
                        key = f"{s_l}->{d_l}@{sk}::{n_src}"
                        self._stable_slots[key] = (s_l, d_l, src, dst, bbox, max(_AUTO_STABLE_HITS, hits))
                        if key not in self._live_segments:
                            self._live_segments[key] = ScreenSegmentEntry(
                                seg_key=key,
                                slot_key=sk,
                                norm_src=n_src,
                                orig_src=src,
                                dst=dst,
                                bbox_norm=bbox,
                                hits=max(_AUTO_STABLE_HITS, hits),
                                visible=False,
                                is_stable=True,
                            )
        except Exception as exc:
            log.debug("Failed to load stable slots: %s", exc)

    def _save_stable_slots_locked(self, force: bool = False) -> None:
        if not self.stable_path:
            return
        now = time.perf_counter()
        if not force and (now - self._last_stable_save_ts) < 6.0:
            return
        self._last_stable_save_ts = now
        try:
            items = [
                {
                    "src_lang": s_l,
                    "dst_lang": d_l,
                    "src": src,
                    "dst": dst,
                    "bbox_norm": [round(float(v), 4) for v in bbox],
                    "hits": int(hits),
                }
                for s_l, d_l, src, dst, bbox, hits in list(self._stable_slots.values())[-_MAX_STABLE_SLOTS:]
            ]
            self.stable_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log.debug("Failed to save stable slots: %s", exc)

    def _find_segment_locked(
        self, norm_src: str, bbox_norm: Optional[Tuple[float, float, float, float]] = None
    ) -> Optional[ScreenSegmentEntry]:
        best: Optional[ScreenSegmentEntry] = None
        for seg in self._live_segments.values():
            if seg.norm_src != norm_src:
                continue
            if bbox_norm is None:
                if seg.visible or seg.is_stable:
                    return seg
                best = seg
            elif self._bbox_close(seg.bbox_norm, bbox_norm):
                return seg
        return best

    def _lookup_mini_store_locked(self, text: str) -> Optional[str]:
        norm_src = self._norm_text(text)
        for seg in self._live_segments.values():
            if seg.norm_src == norm_src and (seg.visible or seg.is_stable) and seg.dst:
                return seg.dst
        for s_l, d_l, orig_src, dst, _bb, _hits in self._stable_slots.values():
            if d_l == self.target_lang and self._norm_text(orig_src) == norm_src:
                return dst
        return None

    def record_screen_segment(
        self,
        orig_src: str,
        dst: str,
        bbox_norm: Tuple[float, float, float, float],
        overlay_rgba: Optional[np.ndarray] = None,
        ref_thumb: Optional[np.ndarray] = None,
        screen_quad: Optional[np.ndarray] = None,
        canon_wh: Tuple[int, int] = (0, 0),
        line_count: int = 1,
        now_t: Optional[float] = None,
    ) -> Optional[ScreenSegmentEntry]:
        """Store or update an active screen translation segment; auto-promote recurring spots to stable."""
        src = orig_src.strip()
        dst_c = dst.strip()
        if not src or not dst_c or not is_translatable_text(src):
            return None
        now = time.perf_counter() if now_t is None else float(now_t)
        norm_src = self._norm_text(src)
        sk = self._slot_key(bbox_norm)
        seg_key = f"{self.source_lang}->{self.target_lang}@{sk}::{norm_src}"

        with self._lock:
            seg = self._live_segments.get(seg_key)
            if seg is None:
                seg = self._find_segment_locked(norm_src, bbox_norm)

            promoted = False
            if seg is None:
                seg = ScreenSegmentEntry(
                    seg_key=seg_key,
                    slot_key=sk,
                    norm_src=norm_src,
                    orig_src=src,
                    dst=dst_c,
                    bbox_norm=bbox_norm,
                    hits=1,
                    last_hit_ts=now,
                    last_seen_ts=now,
                    visible=True,
                    is_stable=False,
                    overlay_rgba=overlay_rgba,
                    ref_thumb=ref_thumb,
                    screen_quad=screen_quad.copy() if screen_quad is not None else None,
                    canon_wh=canon_wh,
                    line_count=line_count,
                )
                self._live_segments[seg_key] = seg
            else:
                was_visible = seg.visible
                if (not was_visible) or (now - seg.last_hit_ts) >= 2.2:
                    seg.hits += 1
                    seg.last_hit_ts = now
                seg.visible = True
                seg.vanished_ts = 0.0
                seg.last_seen_ts = now
                seg.orig_src = src
                seg.dst = dst_c
                seg.bbox_norm = bbox_norm
                if overlay_rgba is not None:
                    seg.overlay_rgba = overlay_rgba
                    seg.canon_wh = canon_wh
                if ref_thumb is not None:
                    seg.ref_thumb = ref_thumb
                if screen_quad is not None:
                    seg.screen_quad = screen_quad.copy()
                seg.line_count = line_count

            if seg.hits >= _AUTO_STABLE_HITS and not seg.is_stable:
                seg.is_stable = True
                promoted = True

            if seg.is_stable:
                st_key = f"{self.source_lang}->{self.target_lang}@{seg.slot_key}::{norm_src}"
                self._stable_slots[st_key] = (
                    self.source_lang,
                    self.target_lang,
                    seg.orig_src,
                    seg.dst,
                    seg.bbox_norm,
                    seg.hits,
                )
                if promoted:
                    self._save_stable_slots_locked(force=False)

            if len(self._live_segments) > _MAX_LIVE_SEGMENTS:
                self._prune_live_locked(now)
            return seg

    def _prune_live_locked(self, now: float) -> None:
        expired = [
            k
            for k, s in self._live_segments.items()
            if (not s.visible) and (not s.is_stable) and (now - s.vanished_ts) > _LIVE_VANISH_TTL_SEC
        ]
        for k in expired:
            del self._live_segments[k]
        if len(self._live_segments) > _MAX_LIVE_SEGMENTS:
            non_vis = sorted(
                ((k, s.last_seen_ts) for k, s in self._live_segments.items() if not s.visible),
                key=lambda x: x[1],
            )
            drop_n = len(self._live_segments) - _MAX_LIVE_SEGMENTS
            for k, _ in non_vis[:drop_n]:
                del self._live_segments[k]

    def sync_visible_segments(
        self,
        visible_items: Sequence[Tuple[str, Tuple[float, float, float, float]]],
        now_t: Optional[float] = None,
    ) -> None:
        """Mark off-screen live segments as vanished and expire short-TTL ephemeral items."""
        now = time.perf_counter() if now_t is None else float(now_t)
        vis_norm = [(self._norm_text(s), bb) for s, bb in visible_items if s.strip()]
        with self._lock:
            for seg in self._live_segments.values():
                matched = any(
                    ns == seg.norm_src and self._bbox_close(seg.bbox_norm, bb)
                    for ns, bb in vis_norm
                )
                if matched:
                    seg.visible = True
                    seg.vanished_ts = 0.0
                    seg.last_seen_ts = now
                else:
                    if seg.visible:
                        seg.visible = False
                        seg.vanished_ts = now
                        # Release bulky bitmap from expiring non-stable segments once off screen
                        if not seg.is_stable:
                            seg.overlay_rgba = None
            self._prune_live_locked(now)

    def lookup_screen_segment(
        self, src_text: str, bbox_norm: Optional[Tuple[float, float, float, float]] = None
    ) -> Optional[ScreenSegmentEntry]:
        """Instant 0ms lookup of active live segment or auto-stable spatial entry."""
        src = src_text.strip()
        if not src:
            return None
        norm_src = self._norm_text(src)
        with self._lock:
            seg = self._find_segment_locked(norm_src, bbox_norm)
            if seg is not None:
                return seg
            if bbox_norm is not None:
                for s_l, d_l, orig_s, dst_s, bb, hits in self._stable_slots.values():
                    if d_l == self.target_lang and self._norm_text(orig_s) == norm_src and self._bbox_close(bb, bbox_norm):
                        return ScreenSegmentEntry(
                            seg_key=f"{s_l}->{d_l}@{self._slot_key(bb)}::{norm_src}",
                            slot_key=self._slot_key(bb),
                            norm_src=norm_src,
                            orig_src=orig_s,
                            dst=dst_s,
                            bbox_norm=bb,
                            hits=hits,
                            visible=False,
                            is_stable=True,
                        )
            return None

    def get_stable_resurrection_candidates(self) -> List[ScreenSegmentEntry]:
        """Return off-screen stable slots that retain cached overlay+thumb for instant 0ms UI recovery."""
        with self._lock:
            return [
                seg
                for seg in self._live_segments.values()
                if seg.is_stable
                and not seg.visible
                and seg.overlay_rgba is not None
                and seg.ref_thumb is not None
                and seg.screen_quad is not None
            ]

    def list_mini_store_entries(self) -> List[Dict[str, Any]]:
        """List pinned, auto-stable, and currently active live entries for UI display."""
        out: List[Dict[str, Any]] = []
        with self._lock:
            for s_l, d_l, src, dst in self._pinned.values():
                out.append({"kind": "pinned", "src_lang": s_l, "dst_lang": d_l, "src": src, "dst": dst, "hits": 0, "visible": False})
            seen_stable = set()
            for key, seg in self._live_segments.items():
                if seg.is_stable:
                    seen_stable.add(key)
                    out.append(
                        {
                            "kind": "stable",
                            "key": seg.seg_key,
                            "slot": seg.slot_key,
                            "src_lang": self.source_lang,
                            "dst_lang": self.target_lang,
                            "src": seg.orig_src,
                            "dst": seg.dst,
                            "hits": seg.hits,
                            "visible": seg.visible,
                        }
                    )
            for key, (s_l, d_l, src, dst, _bb, hits) in self._stable_slots.items():
                if key not in seen_stable:
                    out.append(
                        {
                            "kind": "stable",
                            "key": key,
                            "slot": "",
                            "src_lang": s_l,
                            "dst_lang": d_l,
                            "src": src,
                            "dst": dst,
                            "hits": hits,
                            "visible": False,
                        }
                    )
            for seg in self._live_segments.values():
                if seg.visible and not seg.is_stable:
                    out.append(
                        {
                            "kind": "live",
                            "key": seg.seg_key,
                            "slot": seg.slot_key,
                            "src_lang": self.source_lang,
                            "dst_lang": self.target_lang,
                            "src": seg.orig_src,
                            "dst": seg.dst,
                            "hits": seg.hits,
                            "visible": True,
                        }
                    )
        return out

    def remove_mini_store_entry(self, kind: str, key_or_src: str, src_lang: Optional[str] = None, dst_lang: Optional[str] = None) -> bool:
        if kind == "pinned":
            return self.remove_pinned(key_or_src, src_lang, dst_lang)
        with self._lock:
            removed = False
            if key_or_src in self._stable_slots:
                del self._stable_slots[key_or_src]
                removed = True
            if key_or_src in self._live_segments:
                del self._live_segments[key_or_src]
                removed = True
            if removed:
                self._save_stable_slots_locked(force=True)
            return removed

    def clear_auto_stable(self) -> None:
        with self._lock:
            self._stable_slots.clear()
            self._live_segments = {
                k: v for k, v in self._live_segments.items() if v.visible
            }
            for seg in self._live_segments.values():
                seg.is_stable = False
                seg.hits = 1
            self._save_stable_slots_locked(force=True)

    def _load_cache(self) -> None:
        if self.cache_path and self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._cache = {str(k): str(v) for k, v in data.items()}
            except Exception as exc:
                log.debug("Failed to load translation cache: %s", exc)

    def save_cache(self, force: bool = True) -> None:
        if not self.cache_path:
            return
        now = time.perf_counter()
        if not force and (now - self._last_save_ts) < 8.0:
            return
        self._last_save_ts = now
        try:
            with self._lock:
                payload = json.dumps(self._cache, ensure_ascii=False, indent=2)
                if force and self._stable_slots:
                    self._save_stable_slots_locked(force=True)
            self.cache_path.write_text(payload, encoding="utf-8")
        except Exception as exc:
            log.debug("Failed to save translation cache: %s", exc)

    @staticmethod
    def _make_digit_template(text: str) -> Optional[Tuple[str, List[str]]]:
        nums: List[str] = []
        def _rep(m: re.Match[str]) -> str:
            idx = len(nums)
            nums.append(m.group(0))
            return f"{{#{idx}}}"
        tpl = _DIGIT_SEQ_RE.sub(_rep, text.strip())
        if not nums or len(nums) > 4:
            return None
        return tpl, nums

    def _template_cache_key(self, tpl: str) -> str:
        norm = _NORM_KEY_RE.sub(" ", tpl.lower()).strip()
        return f"{self.source_lang}->{self.target_lang}#tpl::{norm}"

    def _lookup_digit_template_locked(self, text: str) -> Optional[str]:
        made = self._make_digit_template(text)
        if made is None:
            return None
        tpl, nums = made
        tkey = self._template_cache_key(tpl)
        entry = self._digit_templates.get(tkey)
        if entry is None:
            return None
        dst_tpl, cnt = entry
        if cnt != len(nums):
            return None
        out = dst_tpl
        for i, val in enumerate(nums):
            out = out.replace(f"{{#{i}}}", val)
        return out

    def _learn_digit_template_locked(self, src: str, dst: str) -> None:
        made = self._make_digit_template(src)
        if made is None:
            return
        tpl, nums = made
        dst_nums = _DIGIT_SEQ_RE.findall(dst)
        if len(dst_nums) != len(nums):
            return
        if sorted(dst_nums) != sorted(nums):
            return
        # Map occurrences safely by token value in order
        dst_tpl = dst
        used_idx: set[int] = set()
        def _rep_dst(m: re.Match[str]) -> str:
            val = m.group(0)
            for idx, nval in enumerate(nums):
                if idx not in used_idx and nval == val:
                    used_idx.add(idx)
                    return f"{{#{idx}}}"
            return val
        dst_tpl = _DIGIT_SEQ_RE.sub(_rep_dst, dst)
        if len(used_idx) == len(nums):
            tkey = self._template_cache_key(tpl)
            if len(self._digit_templates) >= 512:
                oldest = list(self._digit_templates.keys())[:128]
                for ok in oldest:
                    self._digit_templates.pop(ok, None)
            self._digit_templates[tkey] = (dst_tpl, len(nums))

    def translate_cached_lines(self, lines: List[str]) -> List[Optional[str]]:
        return self._resolve_cached_lines(lines)[0]

    def _resolve_cached_lines(
        self, lines: List[str]
    ) -> Tuple[List[Optional[str]], Dict[str, List[int]], List[str]]:
        results: List[Optional[str]] = [None] * len(lines)
        unique_missing: List[str] = []
        key_to_indices: Dict[str, List[int]] = {}

        with self._lock:
            cyr_pair = (self.source_lang or "").lower() in ("uk", "bg", "kk", "be") and (self.target_lang or "").lower() in ("ru", "uk", "bg", "kk", "be")
            for idx, raw in enumerate(lines):
                text = raw.strip()
                if not is_translatable_text(text) or (not cyr_pair and is_already_target_language(text, self.target_lang)):
                    results[idx] = text
                    continue
                pinned = self._lookup_pinned_locked(text)
                if pinned is not None:
                    results[idx] = pinned
                    continue
                mini_hit = self._lookup_mini_store_locked(text)
                if mini_hit is not None:
                    results[idx] = mini_hit
                    continue
                if self.target_lang.lower() == "ru" and text.lower() in _SHORT_RU_OVERRIDES:
                    results[idx] = _SHORT_RU_OVERRIDES[text.lower()]
                    continue
                ckey = self._cache_key(text)
                cached = self._cache.get(ckey)
                if cached is None:
                    cmp_key = self._compact_cache_key(text)
                    if cmp_key is not None:
                        cached = self._cache.get(cmp_key)
                if cached is None:
                    cached = self._lookup_digit_template_locked(text)
                if cached is not None:
                    results[idx] = cached
                else:
                    if ckey not in key_to_indices:
                        key_to_indices[ckey] = []
                        unique_missing.append(text)
                    key_to_indices[ckey].append(idx)

        return results, key_to_indices, unique_missing

    def translate_lines(self, lines: List[str]) -> List[str]:
        languages = (self.source_lang, self.target_lang)
        results, key_to_indices, unique_missing = self._resolve_cached_lines(lines)
        if not unique_missing:
            return [r if r is not None else "" for r in results]

        translated_unique = self._translate_batch_remote(unique_missing)

        with self._lock:
            if languages != (self.source_lang, self.target_lang):
                return [value if value is not None else raw for value, raw in zip(results, lines)]
            for src, dst_opt in zip(unique_missing, translated_unique):
                ckey = self._cache_key(src)
                if dst_opt is not None and dst_opt.strip():
                    clean_dst = dst_opt.strip()
                    self._cache[ckey] = clean_dst
                    cmp_key = self._compact_cache_key(src)
                    if cmp_key is not None:
                        self._cache[cmp_key] = clean_dst
                    self._learn_digit_template_locked(src, clean_dst)
                    out_txt = clean_dst
                else:
                    # Do NOT poison cache when a network timeout occurs; keep source temporarily
                    out_txt = src
                for idx in key_to_indices.get(ckey, []):
                    results[idx] = out_txt

        self.save_cache(force=False)
        return [r if r is not None else "" for r in results]

    @staticmethod
    def _clean_cjk_query(text: str) -> str:
        if any("\u3040" <= ch <= "\u30ff" for ch in text):
            return GoogleTranslatorService._JP_DASH_FIX_RE.sub("ー", text)
        return text

    @staticmethod
    def _infer_script_lang(text: str, configured: str) -> str:
        c = (configured or "auto").strip()
        if c and c.lower() != "auto":
            return c
        if any("\u3040" <= ch <= "\u30ff" for ch in text):
            return "ja"
        if any("\uac00" <= ch <= "\ud7af" for ch in text):
            return "ko"
        if any("\u4e00" <= ch <= "\u9fff" for ch in text):
            return "zh-CN"
        if any("\u0400" <= ch <= "\u04ff" for ch in text):
            return "ru"
        if any("\u0e00" <= ch <= "\u0e7f" for ch in text):
            return "th"
        if any("\u0600" <= ch <= "\u06ff" for ch in text):
            return "ar"
        if any("\u0590" <= ch <= "\u05ff" for ch in text):
            return "he"
        if any("\u0900" <= ch <= "\u097f" for ch in text):
            return "hi"
        if any("\u0370" <= ch <= "\u03ff" for ch in text):
            return "el"
        return "en"

    def _query_google_single_client(self, text: str, client_tag: str, use_hedge: bool = False) -> Optional[str]:
        now = time.perf_counter()
        if not use_hedge and client_tag == "gtx" and now < self._gtx_backoff_until:
            return None
        if client_tag == "at" and now < self._at_backoff_until:
            return None
        q = self._clean_cjk_query(text)
        sess = self._hedge_session if use_hedge else self._session
        url = self._GCOM_URL if use_hedge else self._GTX_URL
        try:
            resp = sess.get(
                url,
                params={
                    "client": client_tag,
                    "sl": self.source_lang,
                    "tl": self.target_lang,
                    "dt": "t",
                    "q": q,
                },
                timeout=(1.1, 2.2),
            )
            if resp.status_code == 200 and resp.text:
                data = resp.json()
                res = "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()
                return res or None
            if resp.status_code == 429:
                if client_tag == "gtx":
                    self._gtx_backoff_until = time.perf_counter() + 180.0
                elif client_tag == "at":
                    self._at_backoff_until = time.perf_counter() + 180.0
        except Exception:
            pass
        return None

    def _query_clients5(self, q: str, timeout: Tuple[float, float] = (1.1, 2.2), use_hedge: bool = False) -> Optional[str]:
        if time.perf_counter() < self._clients5_backoff_until:
            return None
        sess = self._hedge_session if use_hedge else self._session
        try:
            resp = sess.get(
                self._CLIENTS5_URL,
                params={
                    "client": "dict-chrome-ex",
                    "sl": self.source_lang,
                    "tl": self.target_lang,
                    "q": q,
                },
                timeout=timeout,
            )
            if resp.status_code == 200 and resp.text:
                data = resp.json()
                if isinstance(data, list) and data:
                    first = data[0]
                    cand = first[0] if isinstance(first, list) and first else first
                    if isinstance(cand, str) and cand.strip():
                        return cand.strip()
            elif resp.status_code == 429:
                self._clients5_backoff_until = time.perf_counter() + 180.0
        except Exception:
            pass
        return None

    def _query_gtx_chunk(self, joined: str, expected_len: int, client_tag: str = "gtx", use_hedge: bool = True) -> Optional[List[Optional[str]]]:
        now = time.perf_counter()
        if not use_hedge and client_tag == "gtx" and now < self._gtx_backoff_until:
            return None
        if client_tag == "at" and now < self._at_backoff_until:
            return None
        sess = self._hedge_session if use_hedge else self._session
        url = self._GCOM_URL if use_hedge else self._GTX_URL
        try:
            resp = sess.get(
                url,
                params={
                    "client": client_tag,
                    "sl": self.source_lang,
                    "tl": self.target_lang,
                    "dt": "t",
                    "q": joined,
                },
                timeout=(1.1, 2.2),
            )
            if resp.status_code == 200 and resp.text:
                data = resp.json()
                combined = "".join(seg[0] for seg in data[0] if seg and seg[0])
                parts = [p.strip() for p in combined.split("\n")]
                if len(parts) == expected_len and any(parts):
                    return [p if p else None for p in parts]
            elif resp.status_code == 429:
                if client_tag == "gtx":
                    self._gtx_backoff_until = time.perf_counter() + 180.0
                else:
                    self._at_backoff_until = time.perf_counter() + 180.0
        except Exception as exc:
            log.debug("Google chunk translate (%s) failed: %s", client_tag, exc)
        return None

    def _translate_chunk_gtx(self, chunk: List[str]) -> List[Optional[str]]:
        if len(chunk) == 1:
            return [self._translate_single_gtx(chunk[0])]
        cleaned_chunk = [self._clean_cjk_query(item) for item in chunk]
        joined = "\n".join(cleaned_chunk)
        expected_n = len(chunk)

        def _try_c5(hedge: bool = False) -> Optional[List[Optional[str]]]:
            c5 = self._query_clients5(joined, timeout=(1.1, 2.2), use_hedge=hedge)
            if c5:
                parts = [p.strip() for p in c5.split("\n")]
                if len(parts) == expected_n and any(parts):
                    return [p if p else None for p in parts]
            return None

        # Hedged parallel race: fire clients5 immediately; if >85ms, fire translate.google.com in parallel!
        now = time.perf_counter()
        if now >= self._clients5_backoff_until:
            f_c5 = self._hedge_pool.submit(_try_c5, False)
            done, _ = wait([f_c5], timeout=0.085)
            if done:
                r_c5 = f_c5.result()
                if r_c5 is not None:
                    return r_c5
            f_gcom = self._hedge_pool.submit(self._query_gtx_chunk, joined, expected_n, "gtx", True)
            pending_fs = {f_c5, f_gcom} if not f_c5.done() else {f_gcom}
            while pending_fs:
                done_race, pending_fs = wait(pending_fs, timeout=2.2, return_when=FIRST_COMPLETED)
                if not done_race:
                    break
                for f_done in done_race:
                    res_race = f_done.result()
                    if res_race is not None:
                        return res_race

        gtx_direct = self._query_gtx_chunk(joined, expected_n, "gtx", use_hedge=True)
        if gtx_direct is not None:
            return gtx_direct

        at_res = self._query_gtx_chunk(joined, expected_n, "at", use_hedge=False)
        if at_res is not None:
            return at_res
        # Binary-split large arrays before per-item fallback if Google merged a newline inside a big menu batch
        if len(cleaned_chunk) >= 4:
            mid = len(cleaned_chunk) // 2
            return self._translate_chunk_gtx(cleaned_chunk[:mid]) + self._translate_chunk_gtx(cleaned_chunk[mid:])
        # Never re-submit onto self._pool from inside a pooled _translate_chunk_gtx task (would deadlock).
        return [self._translate_single_gtx(item) for item in cleaned_chunk]

    def _translate_batch_remote(self, texts: List[str]) -> List[Optional[str]]:
        self._last_request_ts = time.perf_counter()

        clean_inputs = [t.replace("\r", " ").replace("\n", " ") for t in texts]
        if len(clean_inputs) == 1:
            return [self._translate_single_gtx(clean_inputs[0])]
        if len(clean_inputs) <= 24 and sum(len(x) for x in clean_inputs) <= 1800:
            return self._translate_chunk_gtx(clean_inputs)

        chunks: List[List[str]] = []
        cur: List[str] = []
        cur_chars = 0
        for item in clean_inputs:
            if cur and (len(cur) >= 24 or cur_chars + len(item) > 1800):
                chunks.append(cur)
                cur = []
                cur_chars = 0
            cur.append(item)
            cur_chars += len(item) + 1
        if cur:
            chunks.append(cur)

        out: List[Optional[str]] = []
        for sub_res in self._pool.map(self._translate_chunk_gtx, chunks):
            out.extend(sub_res)
        return out

    def _translate_single_gtx(self, text: str) -> Optional[str]:
        q = self._clean_cjk_query(text)
        now = time.perf_counter()
        if now >= self._clients5_backoff_until:
            f_c5 = self._hedge_pool.submit(self._query_clients5, q, (1.1, 2.2), False)
            done, _ = wait([f_c5], timeout=0.085)
            if done:
                res = f_c5.result()
                if res:
                    return res
            f_gcom = self._hedge_pool.submit(self._query_google_single_client, q, "gtx", True)
            pending_fs = {f_c5, f_gcom} if not f_c5.done() else {f_gcom}
            while pending_fs:
                done_race, pending_fs = wait(pending_fs, timeout=2.2, return_when=FIRST_COMPLETED)
                if not done_race:
                    break
                for f_done in done_race:
                    r_val = f_done.result()
                    if r_val:
                        return r_val
        for client_tag in ("gtx", "at"):
            res = self._query_google_single_client(q, client_tag, use_hedge=(client_tag == "gtx"))
            if res:
                return res
        return self._translate_single_fallback(q)

    def _translate_single_fallback(self, text: str) -> Optional[str]:
        # Fallback mirror 2: MyMemory public translation API (immune to Google 429 bursts)
        sl = self._infer_script_lang(text, self.source_lang)
        tl = self.target_lang
        if sl.lower() != tl.lower():
            try:
                resp = self._session.get(
                    self._MYMEMORY_URL,
                    params={"q": text, "langpair": f"{sl}|{tl}"},
                    timeout=(1.5, 3.5),
                )
                if resp.status_code == 200 and resp.text:
                    data = resp.json()
                    txt = str(data.get("responseData", {}).get("translatedText", "") or "").strip()
                    if txt and txt.lower() != text.lower() and "mymemory warning" not in txt.lower():
                        return txt
            except Exception:
                pass
        try:
            from deep_translator import GoogleTranslator  # type: ignore

            res = GoogleTranslator(source=self.source_lang, target=self.target_lang).translate(text)
            cleaned = (res or "").strip()
            return cleaned or None
        except Exception as exc:
            log.debug("Fallback translate failed for %r: %s", text, exc)
            return None
