# ScreenTranslator AR

**Created by [devdipe](https://github.com/devdipe)** • Open-Source (MIT License)

Fast, real-time augmented-reality (AR) screen translator for games, applications, visual novels, and videos on Windows.

Unlike traditional screen translators that cover your screen with opaque rectangles, **ScreenTranslator AR** tracks moving UI and 3D camera motion with optical flow and homography, reconstructs smooth gradient clean-plates, extracts original text ink colors, and smoothly blends translated text directly into the scene.

---

## Key Features

- **Seamless Visual Blending**: Reconstructs local multi-directional background gradients and preserves original glyph ink colors (with dark-ink/yellow-subtitle color guards and soft feathered borders).
- **Subtitle Turbo (`auto` / `always` / `off`)**: Automatically switches between full-screen precision scans for 3D game menus and high-speed (`~20ms`) bottom-band scanning for rapid video/anime subtitles, plus a forced **`always`** bottom subtitle mode.
- **Unified X-Interval & Digit Detectors**:
  - Immediately triggers re-OCR when a typing/centered subtitle grows along the X axis and drops overlays cleanly when text vanishes from screen.
  - Separates trailing numeric HUD counters (`x10`, `1/40`, `12s`, `+250`) so live numbers keep updating at native FPS while inline numeric phrases use `0ms` offline template substitution.
- **Two-Tier Mini Screen Storage (`📌 Запомнить` / `📦 Хранилище`)**: Keeps short-lived active screen translations in memory, automatically promotes recurring menu/HUD slots (`3+` hits in the same region) into permanent offline **Stable** slots (`stable_slots.json`), and lets you pin/edit manual overrides (`pinned_translations.json`).
- **Already-Target-Language & Translit Shield**: Skips text already written in your target language and filters broken Latin/Cyrillic translit reads on desktop apps.
- **3D-AR Optical Flow Tracking & Static Mode (`F6` / `F9`)**: Locks translations onto swaying 3D holographic panels and moving camera targets, or freezes static pages with zero idle CPU usage.
- **Hybrid High-Speed OCR Pipeline**: Combines native Windows OCR (fast path) with RapidOCR (`PP-OCR` ONNX + perceptual crop cache) and async batched Google Translate.

---

## Hotkeys (Global / In-Game)

| Key | Action |
| :--- | :--- |
| `F6` | Toggle **3D-AR Tracking** vs **Static Mode** |
| `F7` | Save a verification screenshot (`screenshots/`) |
| `F8` | Pause / Resume translation (or `Esc` during region selection) |
| `F9` | Force re-scan / Freeze current frame in Static Mode |
| `F10` | Stop translation overlay cleanly |
| `F11` | Switch target monitor (Auto-Follow / Fixed Screen) |

---

## Quick Start (Windows `.exe`)

Download **`ScreenTranslatorAR-win64.zip`** from Releases (or local `release/` folder):
1. Extract the archive anywhere (e.g. `D:\Apps\ScreenTranslatorAR`).
2. Run `ScreenTranslatorAR.exe`.
3. Choose Source & Target languages, select **3D-AR** or **Static** (and **Субтитры** mode if watching videos), then click **Запустить перевод** (Start Translation).

---

## Running from Source

### Prerequisites
- Windows 10 / 11 (x64)
- Python 3.11+

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

> **Tip (Windows OCR Language Packs)**: For maximum speed on non-English games (Japanese, Chinese, Korean, etc.), optionally install the matching Windows OCR language feature in Windows Settings (`Time & Language -> Language & region`). If a Windows OCR pack isn't installed, RapidOCR handles detection and recognition automatically.

### Launch
```powershell
.\.venv\Scripts\python.exe main_alt.py
```
Or double-click `Start_Alt_Translator.bat` (or run `main_alt.py --no-gui` to start overlay directly without the launcher window).

---

## Building Standalone Windows `.exe`

```powershell
.\build_exe.ps1
```
This script generates `assets/icon.ico` and packages `main_alt.py` + `rapidocr` ONNX models + `PySide6` + `winocr` into `dist\ScreenTranslatorAR\ScreenTranslatorAR.exe`.

---

## Project Structure

- `main_alt.py` — GUI + CLI entrypoint (current primary edition)
- `screen_translator_alt/` — Core engine:
  - `config.py` — Language catalog, persisted user settings, and tuning parameters
  - `ocr_engine.py` — Hybrid Windows OCR + RapidOCR detector/recognizer, multi-line plane clustering & region cropping
  - `translator.py` — Async batched translator + normalized disk/memory cache
  - `tracker.py` — LK optical flow + RANSAC homography tracking
  - `renderer.py` — Gradient clean-plate reconstruction, original ink sampling, and typography fitting
  - `overlay.py` — Transparent hardware-friendly Qt AR overlay with fade transitions
  - `pipeline.py` — Capture (`dxcam` / `mss`), live scheduler, history & hotkeys
  - `ui.py` — Desktop control panel, screen region selector, and system tray
- `main.py` & `screen_translator/` — Earlier baseline snapshot preserved for comparison
- `build_exe.ps1` — PyInstaller packaging script

---

## Author & License

Created by **[devdipe](https://github.com/devdipe)**.

MIT License — see [LICENSE](LICENSE).
