from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests

log = logging.getLogger(__name__)

_HAS_LETTER_RE = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")
_ONLY_DIGITS_PUNCT_RE = re.compile(r"^[\d\s.,:/\\\-+%$€£#!?()\[\]{}|×xX]+$")
_NORM_KEY_RE = re.compile(r"[^a-zа-яё0-9]+")
_COMPACT_KEY_RE = re.compile(r"[^a-zа-яё0-9]+")
_MIXED_TOKEN_NOISE_RE = re.compile(r"(?:[A-Za-z]\d+[A-Za-z]{2,}|[A-Za-z]{2,}\)[A-Za-z])")
_IGNORE_EXACT = {
    "esc", "tab", "shift", "ctrl", "alt", "space",
    "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
}
_SHORT_RU_OVERRIDES = {
    "hide ui": "Скрыть UI",
}
_HUD_HOTKEY_BAR_RE = re.compile(r"^(esc|tab|ctrl|alt|shift|f\d+|\d|[a-z])(\s+(esc|tab|ctrl|alt|shift|f\d+|\d|[a-z]))+$", re.IGNORECASE)


def is_translatable_text(text: str, min_len: int = 2) -> bool:
    cleaned = text.strip()
    if len(cleaned) < min_len:
        return False
    low = cleaned.lower()
    if low in _IGNORE_EXACT or "ar translate" in low:
        return False
    if _HUD_HOTKEY_BAR_RE.match(low):
        return False
    if low.startswith(("ctrl+", "alt+", "shift+")) and " " not in low:
        return False
    if _MIXED_TOKEN_NOISE_RE.search(cleaned):
        return False
    # Reject single repeated-letter OCR texture glitches (e.g. "iii", "Tliiliilii", "mmm")
    letters_only = [c for c in low if "a" <= c <= "z"]
    if len(letters_only) >= 3:
        most_common = max(letters_only.count(ch) for ch in set(letters_only))
        if (most_common / len(letters_only)) >= 0.65 and " " not in low:
            return False
    if not _HAS_LETTER_RE.search(cleaned):
        return False
    if _ONLY_DIGITS_PUNCT_RE.match(cleaned):
        return False
    return True


def is_already_target_cyrillic(text: str, target_lang: str) -> bool:
    """Skip translating lines that are already predominantly Cyrillic when target is ru/uk/bg."""
    if target_lang.lower() not in ("ru", "uk", "bg", "be"):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return True
    cyr = sum(1 for ch in letters if "\u0400" <= ch <= "\u04ff")
    return (cyr / len(letters)) > 0.75


class GoogleTranslatorService:
    """Cached batched Google Translate client with gtx endpoint + deep-translator fallback."""

    _GTX_URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(
        self,
        source_lang: str = "auto",
        target_lang: str = "ru",
        cache_path: Optional[Path] = None,
    ) -> None:
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        self._session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36"
                ),
                "Connection": "keep-alive",
            }
        )
        self._pool = ThreadPoolExecutor(max_workers=6)
        self._last_request_ts = 0.0
        self._last_save_ts = 0.0
        self._load_cache()

    def _cache_key(self, text: str) -> str:
        norm = _NORM_KEY_RE.sub(" ", text.strip().lower()).strip()
        return f"{self.source_lang}->{self.target_lang}::{norm or text.strip().lower()}"

    def _compact_cache_key(self, text: str) -> Optional[str]:
        comp = _COMPACT_KEY_RE.sub("", text.strip().lower())
        if len(comp) < 12:
            return None
        return f"{self.source_lang}->{self.target_lang}#cmp::{comp}"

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
            self.cache_path.write_text(payload, encoding="utf-8")
        except Exception as exc:
            log.debug("Failed to save translation cache: %s", exc)

    def translate_lines(self, lines: List[str]) -> List[str]:
        """Translate a list of strings, using normalized + spaceless cache and concurrent batching."""
        if not lines:
            return []

        results: List[Optional[str]] = [None] * len(lines)
        unique_missing: List[str] = []
        key_to_indices: Dict[str, List[int]] = {}

        with self._lock:
            for idx, raw in enumerate(lines):
                text = raw.strip()
                if not is_translatable_text(text) or is_already_target_cyrillic(text, self.target_lang):
                    results[idx] = text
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
                if cached is not None:
                    results[idx] = cached
                else:
                    if ckey not in key_to_indices:
                        key_to_indices[ckey] = []
                        unique_missing.append(text)
                    key_to_indices[ckey].append(idx)

        if not unique_missing:
            return [r if r is not None else "" for r in results]

        translated_unique = self._translate_batch_remote(unique_missing)

        with self._lock:
            for src, dst in zip(unique_missing, translated_unique):
                clean_dst = dst.strip() or src
                ckey = self._cache_key(src)
                self._cache[ckey] = clean_dst
                cmp_key = self._compact_cache_key(src)
                if cmp_key is not None:
                    self._cache[cmp_key] = clean_dst
                for idx in key_to_indices.get(ckey, []):
                    results[idx] = clean_dst

        self.save_cache(force=False)
        return [r if r is not None else "" for r in results]

    def _translate_chunk_gtx(self, chunk: List[str]) -> List[str]:
        if len(chunk) == 1:
            return [self._translate_single_gtx(chunk[0])]
        joined = "\n".join(chunk)
        try:
            resp = self._session.get(
                self._GTX_URL,
                params={
                    "client": "gtx",
                    "sl": self.source_lang,
                    "tl": self.target_lang,
                    "dt": "t",
                    "q": joined,
                },
                timeout=1.25,
            )
            if resp.status_code == 200:
                data = resp.json()
                combined = "".join(seg[0] for seg in data[0] if seg and seg[0])
                parts = [p.strip() for p in combined.split("\n")]
                if len(parts) == len(chunk):
                    return parts
        except Exception as exc:
            log.debug("GTX chunk translate failed: %s", exc)
        return list(self._pool.map(self._translate_single_gtx, chunk))

    def _translate_batch_remote(self, texts: List[str]) -> List[str]:
        self._last_request_ts = time.perf_counter()

        clean_inputs = [t.replace("\r", " ").replace("\n", " ") for t in texts]
        if len(clean_inputs) == 1:
            return [self._translate_single_gtx(clean_inputs[0])]
        if len(clean_inputs) <= 8:
            return self._translate_chunk_gtx(clean_inputs)

        chunks: List[List[str]] = []
        cur: List[str] = []
        cur_chars = 0
        for item in clean_inputs:
            if cur and (len(cur) >= 8 or cur_chars + len(item) > 750):
                chunks.append(cur)
                cur = []
                cur_chars = 0
            cur.append(item)
            cur_chars += len(item) + 1
        if cur:
            chunks.append(cur)

        out: List[str] = []
        for sub_res in self._pool.map(self._translate_chunk_gtx, chunks):
            out.extend(sub_res)
        return out

    def _translate_single_gtx(self, text: str) -> str:
        try:
            resp = self._session.get(
                self._GTX_URL,
                params={
                    "client": "gtx",
                    "sl": self.source_lang,
                    "tl": self.target_lang,
                    "dt": "t",
                    "q": text,
                },
                timeout=1.25,
            )
            if resp.status_code == 200:
                data = resp.json()
                return "".join(seg[0] for seg in data[0] if seg and seg[0]).strip() or text
        except requests.Timeout:
            return text
        except Exception:
            pass
        return self._translate_single_fallback(text)

    def _translate_single_fallback(self, text: str) -> str:
        try:
            from deep_translator import GoogleTranslator  # type: ignore

            res = GoogleTranslator(source=self.source_lang, target=self.target_lang).translate(text)
            return (res or text).strip()
        except Exception as exc:
            log.debug("Fallback translate failed for %r: %s", text, exc)
            return text
