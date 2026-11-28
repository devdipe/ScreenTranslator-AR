"""Download and stage ScreenTranslator AR releases for the Windows installer."""

from __future__ import annotations

import base64
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Callable
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile


REPOSITORY = "devdipe/ScreenTranslator-AR"
RELEASE_FILES = Path(__file__).resolve().parent
VERSION = (RELEASE_FILES / "release_version.txt").read_text(encoding="utf-8").strip()
VERSION_FILE = "_internal/screen_translator_alt/release_version.txt"
EXE_NAME = "ScreenTranslatorAR.exe"
PACKAGE_NAME = "ScreenTranslatorAR"
MAX_DOWNLOAD = 1024**3
MAX_UNPACKED = 4 * 1024**3
GITHUB_HOSTS = {"api.github.com", "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}


@dataclass(frozen=True)
class Release:
    version: str
    url: str
    size: int
    sha256: str


class GitHubRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in GITHUB_HOSTS:
            raise ValueError("Unexpected GitHub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_github(url: str, accept: str):
    headers = {"User-Agent": f"{PACKAGE_NAME}/{VERSION}", "Accept": accept}
    if urlsplit(url).netloc == "api.github.com":
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    return build_opener(GitHubRedirects()).open(Request(url, headers=headers), timeout=20)


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def find_update() -> Release | None:
    newest = None
    current = _version_key(VERSION)
    page = 1
    while True:
        url = f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=100&page={page}"
        with _open_github(url, "application/vnd.github+json") as response:
            releases = json.load(response)
        for item in releases:
            if item["draft"] or item["prerelease"]:
                continue
            tag = item["tag_name"]
            match = re.fullmatch(r"v((?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5}))", tag)
            if not match:
                continue
            version = match[1]
            if _version_key(version) <= current:
                continue
            name = f"{PACKAGE_NAME}-v{version}-win64.zip"
            for asset in item["assets"]:
                if asset["name"] == name and asset["state"] == "uploaded":
                    current = _version_key(version)
                    newest = version, f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}", asset
                    break
        if len(releases) < 100:
            break
        page += 1
    if newest is None:
        return None
    version, url, asset = newest
    digest = re.fullmatch(r"sha256:([0-9a-fA-F]{64})", asset.get("digest") or "")
    size = int(asset["size"])
    if asset["browser_download_url"] != url or not digest or not 0 < size <= MAX_DOWNLOAD:
        raise ValueError("Invalid release metadata or missing SHA-256 on GitHub")
    return Release(version, url, size, digest[1].lower())


def _unpack(archive: Path, destination: Path, version: str) -> None:
    with ZipFile(archive) as package:
        members = package.infolist()
        if sum(file.file_size for file in members) > MAX_UNPACKED:
            raise ValueError("The release expands beyond the supported size")
        for file in members:
            parts = file.filename.removesuffix("/").split("/")
            if (
                not parts or parts[0] != PACKAGE_NAME
                or any(os.path.isreserved(part) or not part or part in (".", "..") for part in parts)
                or "\\" in file.filename
                or stat.S_ISLNK(file.external_attr >> 16)
                or file.external_attr & 0x400
            ):
                raise ValueError("Invalid path in the release archive")
            if file.is_dir():
                continue
            relative = parts[1:]
            if relative in (["README.md"], ["LICENSE"]):
                continue
            if relative != [EXE_NAME] and not (len(relative) > 1 and relative[0] == "_internal"):
                raise ValueError("Unexpected file in the release archive")
            target = destination.joinpath(*relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(file) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024**2)
    if (destination / VERSION_FILE).read_text(encoding="utf-8").strip() != version:
        raise ValueError("The version inside the archive does not match the release")
    with (destination / EXE_NAME).open("rb") as executable:
        if executable.read(2) != b"MZ":
            raise ValueError("The archive is missing a Windows executable")


def stage_update(release: Release, root: Path, progress: Callable[[int], None]) -> Path:
    stage = Path(tempfile.mkdtemp(prefix=".ar-update-", dir=root))
    try:
        archive = stage / "release.zip"
        digest = hashlib.sha256()
        downloaded = 0
        with _open_github(release.url, "application/octet-stream") as source, archive.open("xb") as output:
            while chunk := source.read(1024**2):
                downloaded += len(chunk)
                if downloaded > release.size:
                    raise ValueError("The download is larger than the GitHub release")
                digest.update(chunk)
                output.write(chunk)
                progress(min(99, downloaded * 100 // release.size))
        if downloaded != release.size or digest.hexdigest() != release.sha256:
            raise ValueError("The downloaded archive did not pass the SHA-256 check")
        _unpack(archive, stage / "next", release.version)
        archive.unlink()
        return stage
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def launch_installer(stage: Path, executable: Path, autostart: bool) -> None:
    script = (RELEASE_FILES / "install_update.ps1").read_text(encoding="utf-8")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    env = dict(
        os.environ,
        SCREEN_TRANSLATOR_UPDATE_STAGE=str(stage),
        SCREEN_TRANSLATOR_UPDATE_ROOT=str(executable.parent),
        SCREEN_TRANSLATOR_UPDATE_PID=str(os.getpid()),
        SCREEN_TRANSLATOR_UPDATE_CURRENT=VERSION,
        SCREEN_TRANSLATOR_UPDATE_AUTOSTART="1" if autostart else "0",
        PYINSTALLER_RESET_ENVIRONMENT="1",
    )
    bundled_dlls = getattr(sys, "_MEIPASS", None)
    if bundled_dlls is not None:
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    try:
        subprocess.Popen(
            [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            env=env,
            cwd=powershell.parent,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        if bundled_dlls is not None:
            ctypes.windll.kernel32.SetDllDirectoryW(bundled_dlls)
