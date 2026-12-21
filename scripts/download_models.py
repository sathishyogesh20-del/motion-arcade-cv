"""Download MediaPipe task model files required by motion-arcade-cv.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

MODEL_SPECS = [
    {
        "filename": "pose_landmarker_lite.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
        ),
        "description": "MediaPipe Pose Landmarker (lite, float16)",
    },
    {
        "filename": "hand_landmarker.task",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        ),
        "description": "MediaPipe Hand Landmarker (float16)",
    },
]


def _print_powershell_fallback(url: str, destination: Path) -> None:
    print("\nFallback PowerShell download command:")
    print(
        f'  Invoke-WebRequest -Uri "{url}" '
        f'-OutFile "{destination}"'
    )


def download_model(url: str, destination: Path, *, force: bool = False) -> bool:
    """Download a single model file and verify non-zero size."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        size = destination.stat().st_size
        if size > 0:
            print(f"[OK] Already exists: {destination} ({size:,} bytes). Use --force to re-download.")
            return True
        print(f"[WARN] Existing file is empty (0 bytes), re-downloading: {destination}")

    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"[DOWNLOAD] Fetching {url}")
    print(f"           -> {destination}")

    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "motion-arcade-cv/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response, open(tmp_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)

        size = tmp_path.stat().st_size
        if size <= 0:
            tmp_path.unlink(missing_ok=True)
            print(f"[ERROR] Downloaded file is empty (0 bytes): {destination}", file=sys.stderr)
            _print_powershell_fallback(url, destination)
            return False

        tmp_path.replace(destination)
        print(f"[OK] Saved {destination} ({size:,} bytes).")
        return True
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"[ERROR] Failed to download {url}: {exc}", file=sys.stderr)
        _print_powershell_fallback(url, destination)
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download MediaPipe .task models for motion-arcade-cv."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download model files even if they already exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ok = True
    for spec in MODEL_SPECS:
        dest = MODELS_DIR / spec["filename"]
        print(f"\n=== {spec['description']} ===")
        if not download_model(spec["url"], dest, force=args.force):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
