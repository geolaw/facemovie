"""Find the eyes, decide whether a face is usable, and align it into a square frame."""
from __future__ import annotations

import cv2
import numpy as np

FACE_FRAC = 0.5      # face-box size as a fraction of the frame
EYE_LINE = 0.42      # eye height as a fraction of the frame


def detector(model_path: str):
    return cv2.FaceDetectorYN.create(model_path, "", (320, 320), 0.6)


def find_eyes(img, rect, det):
    """Eye landmarks (subject's right eye, left eye) of the detected face nearest digiKam's rect, or None."""
    x, y, w, h = rect
    H, W = img.shape[:2]
    px, py = int(w * 0.6), int(h * 0.6)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(W, x + w + px), min(H, y + h + py)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    s = min(1.0, 640.0 / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    det.setInputSize((small.shape[1], small.shape[0]))
    _, found = det.detect(small)
    if found is None:
        return None
    cx, cy = x + w / 2, y + h / 2
    best, bestd = None, float("inf")
    for fc in found:
        fx, fy, fw, fh = fc[:4] / s
        d = (x0 + fx + fw / 2 - cx) ** 2 + (y0 + fy + fh / 2 - cy) ** 2
        if d < bestd:
            best, bestd = fc, d
    if bestd > (max(w, h) * 0.5) ** 2:
        return None
    r = np.array([x0 + best[4] / s, y0 + best[5] / s])
    l = np.array([x0 + best[6] / s, y0 + best[7] / s])
    return r, l


def reject(shape, eyes, rect, min_ratio=0.17, min_edge=0.25):
    """Reason to skip the face (both eyes must be visible), or None to keep it.

    min_ratio: eye spacing / face size; side-on profiles measure ~0.07-0.16.
    min_edge:  distance from an eye to the photo edge / eye spacing (far eye cut off by the edge)."""
    if eyes is None:
        return "no eyes detected"
    H, W = shape[:2]
    r, l = eyes
    dist = float(np.hypot(*(l - r)))
    fsz = (rect[2] * rect[3]) ** 0.5
    if fsz <= 0 or dist < min_ratio * fsz:
        return f"profile (eye spacing {dist / fsz if fsz else 0:.2f} of face)"
    edge = min(r[0], l[0], W - r[0], W - l[0], r[1], l[1], H - r[1], H - l[1])
    if edge < min_edge * dist:
        return f"eye at photo edge ({edge / dist:.2f})"
    return None


def transform(eyes, rect, size):
    """2x3 matrix: scale from digiKam's face box, centre + tilt from the eyes when frontal enough."""
    x, y, w, h = rect
    fsz = (w * h) ** 0.5
    scale = size * FACE_FRAC / fsz
    angle = 0.0
    centre = np.array([x + w / 2, y + h * EYE_LINE])
    if eyes is not None:
        r, l = eyes
        d = l - r
        mid = (r + l) / 2
        if np.hypot(*d) > 0.22 * fsz:
            angle = float(np.clip(np.degrees(np.arctan2(d[1], d[0])), -40, 40))
            centre = mid
        else:
            centre = np.array([x + w / 2, mid[1]])
    M = cv2.getRotationMatrix2D((float(centre[0]), float(centre[1])), angle, scale)
    M[0, 2] += size * 0.5 - centre[0]
    M[1, 2] += size * EYE_LINE - centre[1]
    return M, scale


def blurred_background(img, size, strength):
    H, W = img.shape[:2]
    f = size / 2 / max(H, W)
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    c = max(size / small.shape[1], size / small.shape[0])
    back = cv2.resize(small, None, fx=c, fy=c, interpolation=cv2.INTER_LINEAR)
    oy, ox = (back.shape[0] - size) // 2, (back.shape[1] - size) // 2
    back = back[oy:oy + size, ox:ox + size]
    k = int(size * strength / 100) | 1
    back = cv2.GaussianBlur(back, (k, k), 0)
    return cv2.convertScaleAbs(back, alpha=0.75, beta=0)


def render_frame(img, eyes, rect, size, bg=(0, 0, 0), blur=0.0):
    M, scale = transform(eyes, rect, size)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    fr = cv2.warpAffine(img, M, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    if not blur:
        return fr
    H, W = img.shape[:2]
    back = blurred_background(img, size, blur)
    mask = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (size, size),
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32)[..., None] / 255.0
    return (fr * mask + back * (1 - mask)).astype(np.uint8)


def label(frame, text):
    h = frame.shape[0]
    sc = h / 720 * 0.8
    org = (int(h * 0.03), int(h * 0.96))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 1 + int(sc), cv2.LINE_AA)
