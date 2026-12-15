from __future__ import annotations

import math
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp"})


class ImageDirFrameSource:
    """Offline frame source that yields BGR images from a directory in sorted order."""

    def __init__(self, directory: str | Path, fps: float = 2.0) -> None:
        if not math.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"fps must be a finite positive number, got {fps}")
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Image directory does not exist: {dir_path}")
        if not dir_path.is_dir():
            raise ValueError(f"Path is not a directory: {dir_path}")

        self.directory = dir_path
        self.fps = fps
        self.files = sorted(
            (p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS),
            key=lambda p: p.name,
        )
        self._idx = 0
        self._closed = False

    def grab(self) -> np.ndarray | None:
        if self._closed or self._idx >= len(self.files):
            return None
        path = self.files[self._idx]
        self._idx += 1
        data = path.read_bytes()
        if not data:
            raise ValueError(f"Empty image file: {path}")
        buf = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image file: {path}")
        return img

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> ImageDirFrameSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class VideoFrameSource:
    """Offline frame source that samples BGR frames from a video file at target FPS."""

    def __init__(self, video_path: str | Path, sample_fps: float = 2.0) -> None:
        if not math.isfinite(sample_fps) or sample_fps <= 0.0:
            raise ValueError(f"sample_fps must be a finite positive number, got {sample_fps}")
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Video path is not a file: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Unable to open video file: {path}")

        try:
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            src_fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
            ratio = src_fps / sample_fps
            if not math.isfinite(ratio):
                raise ValueError(
                    f"Non-finite frame stride ratio for src_fps={src_fps}, sample_fps={sample_fps}"
                )
            stride = max(1, int(round(ratio)))
        except Exception:
            cap.release()
            raise

        self.video_path = path
        self.sample_fps = sample_fps
        self.src_fps = src_fps
        self._cap = cap
        self._stride = stride
        self._frame_num = 0
        self._closed = False

    @property
    def stride(self) -> int:
        return self._stride

    def grab(self) -> np.ndarray | None:
        if self._closed:
            return None
        while self._cap.isOpened():
            if not self._cap.grab():
                return None
            idx = self._frame_num
            self._frame_num += 1
            if idx % self._stride == 0:
                ok, frame = self._cap.retrieve()
                if not ok or frame is None:
                    return None
                return frame
        return None

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cap.release()

    def __enter__(self) -> VideoFrameSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
