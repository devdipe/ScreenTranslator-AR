"""Exercise release selection and download staging for the Windows updater."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from screen_translator_alt import updater


def github_release(version, *, name=None, prerelease=False):
    name = name or f"ScreenTranslatorAR-v{version}-win64.zip"
    return {
        "draft": False,
        "prerelease": prerelease,
        "tag_name": f"v{version}",
        "assets": [{
            "state": "uploaded",
            "name": name,
            "size": 1000,
            "digest": "sha256:" + "e" * 64,
            "browser_download_url": f"https://github.com/{updater.REPOSITORY}/releases/download/v{version}/{name}",
        }],
    }


def archive_bytes(*, unsafe_path=None):
    output = io.BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(f"ScreenTranslatorAR/{updater.EXE_NAME}", b"MZ")
        archive.writestr(f"ScreenTranslatorAR/{updater.VERSION_FILE}", "1.0.10\n")
        archive.writestr("ScreenTranslatorAR/_internal/model.onnx", b"new OCR model")
        if unsafe_path:
            archive.writestr(unsafe_path, b"unsafe")
    return output.getvalue()


class ReleaseTests(unittest.TestCase):
    def test_chooses_newest_stable_matching_release(self):
        payload = [
            github_release("1.0.4"),
            github_release("1.0.10"),
            github_release("1.1.0", prerelease=True),
            github_release("1.2.0", name="ScreenTranslatorAR-win64.zip"),
        ]
        with patch.object(updater, "VERSION", "1.0.3"), \
                patch.object(updater, "_open_github", return_value=io.BytesIO(json.dumps(payload).encode())):
            self.assertEqual(updater.find_update().version, "1.0.10")

    def test_does_not_select_a_release_without_verified_metadata(self):
        release = github_release("1.0.10")
        release["assets"][0]["digest"] = None
        with patch.object(updater, "VERSION", "1.0.3"), \
                patch.object(updater, "_open_github", return_value=io.BytesIO(json.dumps([release]).encode())):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                updater.find_update()

    def test_stages_matching_package_without_changing_installed_files(self):
        payload = archive_bytes()
        release = updater.Release("1.0.10", "test", len(payload), hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(updater, "_open_github", return_value=io.BytesIO(payload)):
            root = Path(directory)
            (root / updater.EXE_NAME).write_bytes(b"old release")
            (root / "settings.json").write_bytes(b"settings")
            stage = updater.stage_update(release, root, lambda _: None)
            self.assertEqual((stage / "next" / updater.EXE_NAME).read_bytes(), b"MZ")
            self.assertEqual((root / updater.EXE_NAME).read_bytes(), b"old release")
            self.assertEqual((root / "settings.json").read_bytes(), b"settings")

    def test_rejects_corruption_and_archive_path_escape(self):
        payload = archive_bytes(unsafe_path="ScreenTranslatorAR/_internal/../../escape")
        for sha256, error in [("0" * 64, "SHA-256"), (hashlib.sha256(payload).hexdigest(), "Invalid path")]:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory, \
                    patch.object(updater, "_open_github", return_value=io.BytesIO(payload)):
                root = Path(directory)
                release = updater.Release("1.0.10", "test", len(payload), sha256)
                with self.assertRaisesRegex(ValueError, error):
                    updater.stage_update(release, root, lambda _: None)
                self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
