"""Frames <-> numpy for constant-format RGB clips."""

from __future__ import annotations

import numpy as np
import vapoursynth as vs


def is_supported(fmt: vs.VideoFormat | None) -> bool:
    if fmt is None or fmt.color_family != vs.RGB:
        return False
    if fmt.sample_type == vs.FLOAT:
        return fmt.bits_per_sample in (16, 32)
    return 8 <= fmt.bits_per_sample <= 16


def frame_to_rgb(frame: vs.VideoFrame) -> np.ndarray:
    """Frame -> (h, w, 3) float32 RGB array in 0..1."""
    planes = np.stack([np.asarray(frame[plane]) for plane in range(3)], axis=2)
    if frame.format.sample_type == vs.FLOAT:
        return np.clip(planes.astype(np.float32), 0.0, 1.0)
    return planes.astype(np.float32) / float((1 << frame.format.bits_per_sample) - 1)


def rgb_to_frame(img: np.ndarray, frame: vs.VideoFrame) -> vs.VideoFrame:
    """Write a (h, w, 3) float32 RGB array in 0..1 into a writable frame of any supported format; returns the frame."""
    integer = frame.format.sample_type == vs.INTEGER
    peak = float((1 << frame.format.bits_per_sample) - 1)
    for plane in range(3):
        target = np.asarray(frame[plane])
        source = img[:, :, plane]
        if integer:
            source = np.clip(source * peak + 0.5, 0.0, peak)
        np.copyto(target, source.astype(target.dtype, copy=False))
    return frame
