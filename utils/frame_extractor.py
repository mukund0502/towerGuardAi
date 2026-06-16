"""Extract unique and visually important frames from drone tower inspection video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class KeyFrame:
    frame_index: int
    timestamp_sec: float
    score: float
    image_path: Path


def _frame_histogram(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def _histogram_distance(hist_a: np.ndarray, hist_b: np.ndarray) -> float:
    return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))


def _sharpness_score(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_key_frames(
    video_path: str | Path,
    output_dir: str | Path,
    max_frames: int = 6,
    sample_interval: int = 15,
    min_hist_distance: float = 0.12,
) -> list[KeyFrame]:
    """
    Sample video frames and keep those that are sharp and visually distinct.

    Uses histogram-based scene-change detection plus Laplacian sharpness
    to prioritize frames that are both unique and in focus.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    candidates: list[tuple[int, float, float, np.ndarray]] = []
    prev_hist: np.ndarray | None = None
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % sample_interval == 0:
            hist = _frame_histogram(frame)
            hist_dist = (
                _histogram_distance(prev_hist, hist) if prev_hist is not None else 1.0
            )
            sharpness = _sharpness_score(frame)

            if hist_dist >= min_hist_distance or prev_hist is None:
                uniqueness = hist_dist if prev_hist is not None else 1.0
                score = uniqueness * 0.7 + min(sharpness / 500.0, 1.0) * 0.3
                candidates.append((frame_index, score, hist_dist, frame.copy()))
                prev_hist = hist

        frame_index += 1

    cap.release()

    if not candidates:
        cap = cv2.VideoCapture(str(video_path))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise ValueError("Video contains no readable frames.")
        candidates = [(0, 1.0, 1.0, frame)]

    candidates.sort(key=lambda item: item[1], reverse=True)
    selected = sorted(candidates[:max_frames], key=lambda item: item[0])

    key_frames: list[KeyFrame] = []
    for idx, (frame_idx, score, _, frame) in enumerate(selected):
        timestamp = frame_idx / fps
        image_path = output_dir / f"keyframe_{idx:02d}_t{timestamp:.1f}s.jpg"
        cv2.imwrite(str(image_path), frame)
        key_frames.append(
            KeyFrame(
                frame_index=frame_idx,
                timestamp_sec=round(timestamp, 2),
                score=round(score, 4),
                image_path=image_path,
            )
        )

    return key_frames
