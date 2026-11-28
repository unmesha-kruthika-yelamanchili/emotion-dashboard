"""Video loading, face cropping and overlapping-window generation.

Pipeline (all streaming, so long videos do not fill memory):
    video -> sample frames on a fixed grid (SAMPLE_FPS)
          -> detect the face in each sampled frame
          -> every VIDEO_HOP_SEC emit a window of N_FRAMES consecutive sampled frames
          -> crop all frames of a window with ONE stable face box, resize to 224x224

Defaults: 8 fps x 16 frames = 2 s windows, a new window every 0.5 s (75 % overlap).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import (FACE_MARGIN, FACE_MODEL_PATH, INPUT_SIZE, MIN_FACE_FRAC, N_FRAMES,
                     SAMPLE_FPS, VIDEO_HOP_SEC)

_DETECTOR = None


def _get_detector():
    """YuNet (accurate, handles turned heads) if its .onnx file is present, else OpenCV Haar."""
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    if FACE_MODEL_PATH.exists() and FACE_MODEL_PATH.stat().st_size > 10_000 and hasattr(cv2, "FaceDetectorYN"):
        _DETECTOR = ("yunet", cv2.FaceDetectorYN.create(str(FACE_MODEL_PATH), "", (320, 320), 0.7, 0.3, 5000))
        return _DETECTOR
    data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    casc = cv2.CascadeClassifier(data_dir + "haarcascade_frontalface_default.xml") if data_dir else None
    if casc is None or casc.empty():
        raise RuntimeError(
            "No face detector available. Download YuNet into the weights folder:\n"
            f"  wget -O {FACE_MODEL_PATH} https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx\n"
            "(or install an OpenCV build that ships the Haar cascades, e.g. opencv-python-headless<5)")
    _DETECTOR = ("haar", casc)
    return _DETECTOR


def detect_face(frame_rgb: np.ndarray):
    """Largest face as (x, y, w, h) in full-frame pixels, or None."""
    kind, det = _get_detector()
    h, w = frame_rgb.shape[:2]
    scale = 480.0 / max(h, w) if max(h, w) > 480 else 1.0
    small = cv2.resize(frame_rgb, (int(w * scale), int(h * scale))) if scale != 1.0 else frame_rgb
    if kind == "yunet":
        bgr = np.ascontiguousarray(small[:, :, ::-1])
        det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = det.detect(bgr)                      # rows: x, y, w, h, 10 landmarks, score
        if faces is None or len(faces) == 0:
            return None
        x, y, fw, fh = max(faces[:, :4], key=lambda f: f[2] * f[3])
    else:
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return (float(x) / scale, float(y) / scale, float(fw) / scale, float(fh) / scale)


def _square_crop_box(boxes, img_h, img_w, margin=FACE_MARGIN):
    """One stable square box from the per-frame detections of a window (median)."""
    b = np.median(np.array(boxes, dtype=np.float64), axis=0)
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    side = min(max(b[2], b[3]) * margin, img_h, img_w)
    x0 = int(round(np.clip(cx - side / 2, 0, img_w - side)))
    y0 = int(round(np.clip(cy - side / 2, 0, img_h - side)))
    s = int(round(side))
    return x0, y0, s


def _center_box(img_h, img_w):
    s = min(img_h, img_w)
    return (img_w - s) // 2, (img_h - s) // 2, s


@dataclass
class Window:
    start: float
    end: float
    frames: np.ndarray   # (N_FRAMES, INPUT_SIZE, INPUT_SIZE, 3) uint8 RGB
    face_ok: bool        # False -> too few frames had a face; do not trust the prediction


def _make_window(buf, n_frames) -> Window:
    items = list(buf)
    if len(items) != n_frames:                      # very short video: resample to n_frames
        idx = np.linspace(0, len(items) - 1, n_frames).round().astype(int)
        items = [items[i] for i in idx]
    boxes = [it[2] for it in items if it[2] is not None]
    face_ok = len(boxes) >= MIN_FACE_FRAC * n_frames
    h, w = items[0][1].shape[:2]
    x0, y0, s = _square_crop_box(boxes, h, w) if boxes else _center_box(h, w)
    crops = [cv2.resize(it[1][y0:y0 + s, x0:x0 + s], (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
             for it in items]
    return Window(start=items[0][0], end=items[-1][0] + 1.0 / SAMPLE_FPS,
                  frames=np.stack(crops).astype(np.uint8), face_ok=face_ok)


def iter_windows(path, hop_sec: float = VIDEO_HOP_SEC, n_frames: int = N_FRAMES,
                 sample_fps: float = SAMPLE_FPS, max_side: int = 960):
    """Yield Window objects, in time order, for a video file path.

    Raises ValueError if the file cannot be opened or has no frames.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    hop_steps = max(1, int(round(hop_sec * sample_fps)))

    buf: deque = deque(maxlen=n_frames)
    next_t, idx, since_emit, emitted_any = 0.0, 0, 0, False
    try:
        while True:
            if not cap.grab():
                break
            t = idx / fps
            idx += 1
            if t + 1e-9 < next_t:
                continue                              # not a grid frame: skip without decoding
            ok, bgr = cap.retrieve()
            if not ok:
                continue
            next_t += 1.0 / sample_fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if max(h, w) > max_side:
                k = max_side / max(h, w)
                rgb = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
                h, w = rgb.shape[:2]
            face = detect_face(rgb)
            buf.append((t, rgb, face))
            since_emit += 1
            if len(buf) == n_frames and (not emitted_any or since_emit >= hop_steps):
                yield _make_window(buf, n_frames)
                emitted_any, since_emit = True, 0
        # tail: frames after the last window, or a video shorter than one window
        if buf and (not emitted_any or since_emit > 0):
            yield _make_window(buf, n_frames)
            emitted_any = True
    finally:
        cap.release()
    if not emitted_any:
        raise ValueError(f"No frames could be read from: {path}")
