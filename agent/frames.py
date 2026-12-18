"""Frames, cheap change detection and image encoding.

The observe loop grabs frames far faster than any model can consume them.
Instead of queueing frames (which only builds latency), we keep a single
"latest" reference and compare cheap greyscale thumbnails to decide whether
the screen changed enough to be worth a model call.
"""
from __future__ import annotations

import io
import itertools
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

try:  # OpenCV is faster for resize/greyscale; Pillow is the fallback.
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

_frame_ids = itertools.count(1)


@dataclass
class Frame:
    pixels: np.ndarray                 # H x W x 3, uint8, RGB
    small: np.ndarray                  # greyscale thumbnail, uint8
    ts: float = field(default_factory=time.monotonic)
    id: int = field(default_factory=lambda: next(_frame_ids))
    meta: dict = field(default_factory=dict)  # used by the simulator only

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.pixels.shape[:2]
        return w, h


def thumbnail(pixels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if cv2 is not None:
        grey = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        return cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    img = Image.fromarray(pixels).convert("L").resize(size, Image.BILINEAR)
    return np.asarray(img)


def make_frame(pixels: np.ndarray, size: tuple[int, int], meta: dict | None = None) -> Frame:
    return Frame(pixels=pixels, small=thumbnail(pixels, size), meta=meta or {})


def change_fraction(a: Frame, b: Frame, pixel_change: int) -> float:
    """Fraction of thumbnail pixels that changed by more than `pixel_change`."""
    diff = np.abs(a.small.astype(np.int16) - b.small.astype(np.int16))
    return float(np.mean(diff > pixel_change))


def patch_delta(a: Frame, b: Frame, x: float, y: float, half: int) -> float:
    """Mean grey-level difference in a square around normalised (x, y).

    Used to check whether the thing the model wanted to click is still where
    the model saw it.
    """
    w, h = a.size
    if b.size != (w, h):
        return 255.0
    cx, cy = int(x * w), int(y * h)
    x0, x1 = max(cx - half, 0), min(cx + half, w)
    y0, y1 = max(cy - half, 0), min(cy + half, h)
    pa = a.pixels[y0:y1, x0:x1].astype(np.int16)
    pb = b.pixels[y0:y1, x0:x1].astype(np.int16)
    if pa.size == 0:
        return 255.0
    return float(np.mean(np.abs(pa - pb)))


def encode_jpeg(frame: Frame, max_width: int, quality: int) -> bytes:
    """Downscale (keeping aspect ratio) and JPEG-encode for the model."""
    w, h = frame.size
    px = frame.pixels
    if w > max_width:
        nh = int(h * max_width / w)
        if cv2 is not None:
            px = cv2.resize(px, (max_width, nh), interpolation=cv2.INTER_AREA)
        else:
            px = np.asarray(Image.fromarray(px).resize((max_width, nh), Image.BILINEAR))
    buf = io.BytesIO()
    Image.fromarray(px).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class ScreenSource:
    """Real screen capture with `mss`.

    mss handles are not thread-safe, so each worker thread gets its own.
    """

    def __init__(self, monitor: int = 1, diff_size=(160, 90)):
        self.monitor_index = monitor
        self.diff_size = diff_size
        self._local = threading.local()
        self.bounds = None  # left, top, width, height in physical pixels

    def _mss(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            import mss  # imported lazily so the simulator runs without it

            sct = mss.mss()
            self._local.sct = sct
        return sct

    def grab(self) -> Frame:
        sct = self._mss()
        mon = sct.monitors[self.monitor_index]
        self.bounds = (mon["left"], mon["top"], mon["width"], mon["height"])
        shot = sct.grab(mon)
        bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
        return make_frame(rgb, self.diff_size)
