"""Find (or download once) the YuNet face-detection model."""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

NAME = "face_detection_yunet_2023mar.onnx"
URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + NAME
SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "facemovie"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def find_model(explicit: str | None = None, download: bool = True) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(explicit)
        return explicit
    # digiKam already ships/downloads the same file
    for p in (Path.home() / ".local/share/digikam/facesengine" / NAME, _cache_dir() / NAME):
        if p.is_file() and _sha(p) == SHA256:
            return str(p)
    if not download:
        raise FileNotFoundError(NAME)
    dest = _cache_dir() / NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading face model to {dest} ...", file=sys.stderr)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    if _sha(tmp) != SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch downloading {URL}; use --model FILE")
    tmp.replace(dest)
    return str(dest)
