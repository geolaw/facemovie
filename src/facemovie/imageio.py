"""Load a photo as an upright BGR array (EXIF/HEIF rotation applied)."""
from __future__ import annotations

import os
import shutil
import subprocess

import cv2
import numpy as np

try:  # optional: HEIC/HEIF/AVIF through Pillow
    from PIL import Image, ImageOps
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        HAVE_HEIF = True
    except ImportError:
        HAVE_HEIF = False
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = HAVE_HEIF = False

HEIF_EXT = {".heic", ".heif", ".hif", ".avif"}


def _ffmpeg_decode(path: str) -> np.ndarray:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("HEIC needs pillow-heif or ffmpeg")
    png = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", "1",
                          "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True, check=True).stdout
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("ffmpeg could not decode it")
    return img


def load(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in HEIF_EXT and not HAVE_HEIF:
        return _ffmpeg_decode(path)  # ffmpeg applies the HEIF rotation itself
    if HAVE_PIL:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # OpenCV applies EXIF orientation by default
    if img is None:
        raise RuntimeError("unreadable image")
    return img
