"""Colours and video output."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

import cv2

COLORS = {
    "black": "#000000", "white": "#ffffff", "gray": "#808080", "grey": "#808080",
    "pink": "#ffc0cb", "lightpink": "#ffb6c1", "hotpink": "#ff69b4",
    "blue": "#4a90d9", "lightblue": "#add8e6", "navy": "#001f3f",
    "green": "#2e8b57", "mint": "#bdfcc9", "purple": "#800080", "lavender": "#e6e6fa", "yellow": "#ffd700",
}


def parse_color(color: str) -> tuple[int, int, int]:
    """'pink', '#ffc0cb' or 'ffc0cb' -> OpenCV BGR tuple."""
    c = COLORS.get(color.lower(), color).lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", c):
        raise ValueError(f"bad colour {color!r}: use a name ({', '.join(COLORS)}) or #rrggbb")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def total_frames(n, hold, fade, fps):
    return n * hold + max(0, n - 1) * fade + fps


def write_video(frame_files, out, size, fps=30, hold=10, fade=8, music=None, music_fade=3.0):
    """Cross-fade the aligned frames into an H.264 MP4 (optionally with a soundtrack). Returns seconds."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH")
    dur = total_frames(len(frame_files), hold, fade, fps) / fps
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{size}x{size}", "-r", str(fps), "-i", "-"]
    if music:
        if not os.path.isfile(music):
            raise FileNotFoundError(f"music file not found: {music}")
        mf = min(music_fade, dur / 2)
        cmd += ["-stream_loop", "-1", "-i", music, "-map", "0:v", "-map", "1:a",
                "-af", f"afade=t=out:st={dur - mf:.2f}:d={mf:.2f}", "-c:a", "aac", "-b:a", "192k",
                "-t", f"{dur:.3f}"]
    cmd += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    prev = None
    try:
        for f in frame_files:
            cur = cv2.imread(f)
            if prev is not None:
                for k in range(1, fade + 1):
                    t = k / (fade + 1)
                    ff.stdin.write(cv2.addWeighted(prev, 1 - t, cur, t, 0).tobytes())
            for _ in range(hold):
                ff.stdin.write(cur.tobytes())
            prev = cur
        for _ in range(fps):  # hold the last frame one second
            ff.stdin.write(prev.tobytes())
    finally:
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    return dur
