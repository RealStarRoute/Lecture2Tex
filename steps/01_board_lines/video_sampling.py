"""Efficient, time-ordered frame sampling for OpenCV video readers.

Adjacent samples are reached with ``grab`` instead of repeatedly seeking to a
keyframe and decoding the same GOP. A large gap still uses a seek, so a chunk
starting late in a long video does not decode everything before it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import cv2
import numpy as np


def sampled_frames(
    cap: cv2.VideoCapture,
    times: Iterable[float],
    fps: float,
    *,
    max_grab_seconds: float = 4.0,
) -> Iterator[tuple[float, bool, np.ndarray | None]]:
    """Read monotonically increasing timestamps, yielding one result per time.

    ``CAP_PROP_POS_FRAMES`` points to the next frame to read. OpenCV's FFmpeg
    backend rounds ``CAP_PROP_POS_MSEC`` to the nearest frame; using that frame
    index preserves the old sampling positions for constant-frame-rate video.
    The current position is re-read each time because callers may read extra
    frames (for example while skipping a fade-in).
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    last_target = -1
    max_grabs = max(1, int(round(max_grab_seconds * fps)))
    for value in times:
        t = float(value)
        target = max(0, int(round(t * fps)))
        if target < last_target:
            raise ValueError("sample times must be nondecreasing")
        last_target = target
        position = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        gap = target - position
        if gap < 0 or gap > max_grabs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        else:
            for _ in range(gap):
                if not cap.grab():
                    break
        ok, frame = cap.read()
        yield t, ok, frame
