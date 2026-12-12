import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.components.containers.detections import (
    DetectionResult as MediaPipeDetectionResult,
)

# 候補枠の下半分で、RGB各チャンネルがこの値未満の画素を暗部として数える。
LOW_RGB_CHANNEL_THRESHOLD = 80
# 候補枠の下半分で暗部の割合がこの値以上なら候補を除外する（0～1の割合）。
LOW_RGB_RATIO_THRESHOLD = 0.75


@dataclass(frozen=True)
class DetectionSuccess:
    image_bytes: bytes
    dimensions: tuple[int, int]
    score: float
    low_rgb_ratio: float


@dataclass(frozen=True)
class DetectionFailure:
    message: str
    status_code: int


type FaceDetectionOutcome = DetectionSuccess | DetectionFailure


class FaceDetector:
    """Owns the MediaPipe Task and serializes access to its mutable state."""

    def __init__(self, model_path: Path, min_confidence: float) -> None:
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path),
                delegate=mp.tasks.BaseOptions.Delegate.CPU,
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)
        self._lock = threading.Lock()

    def process(self, image: np.ndarray) -> MediaPipeDetectionResult:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        media_pipe_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image,
        )
        with self._lock:
            return self._detector.detect(media_pipe_image)

    def close(self) -> None:
        self._detector.close()


def detect_face(
    image: np.ndarray,
    detector: FaceDetector,
    score_threshold: float | None,
    min_size: int,
    padding: int = 0,
    source_image: np.ndarray | None = None,
    source_origin: tuple[int, int] = (0, 0),
    max_size: int | None = None,
) -> FaceDetectionOutcome:
    results = detector.process(image)
    if not results.detections:
        return DetectionFailure("NO_FACE_DETECTED: No face detected.", 404)

    image_height, image_width = image.shape[:2]
    faces: list[tuple[float, int, int, int, int, float]] = []
    rejection_reasons: set[str] = set()
    for detection in results.detections:
        if not detection.categories:
            continue
        score = float(detection.categories[0].score)
        bbox = detection.bounding_box
        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)
        x2 = min(image_width, bbox.origin_x + bbox.width)
        y2 = min(image_height, bbox.origin_y + bbox.height)
        width, height = x2 - x1, y2 - y1
        within_max_size = max_size is None or (width <= max_size and height <= max_size)
        low_rgb_ratio = 1.0
        if width > 0 and height > 0:
            candidate = image[y1:y2, x1:x2]
            lower_half = candidate[height // 2 :, :, :]
            low_rgb_ratio = float(
                np.mean(np.all(lower_half < LOW_RGB_CHANNEL_THRESHOLD, axis=2))
            )
        if score_threshold is not None and score < score_threshold:
            rejection_reasons.add("SCORE_BELOW_THRESHOLD")
            continue
        if width < min_size or height < min_size:
            rejection_reasons.add("BELOW_MIN_SIZE")
            continue
        if not within_max_size:
            rejection_reasons.add("ABOVE_MAX_SIZE")
            continue
        if low_rgb_ratio >= LOW_RGB_RATIO_THRESHOLD:
            rejection_reasons.add("HIGH_LOWER_HALF_DARK_RGB_RATIO")
            continue
        faces.append(
            (
                score,
                x1,
                y1,
                width,
                height,
                low_rgb_ratio,
            )
        )

    if not faces:
        if rejection_reasons:
            reasons = ", ".join(sorted(rejection_reasons))
            return DetectionFailure(
                f"NO_CANDIDATE_PASSED_FILTERS: Rejected by {reasons}.", 404
            )
        return DetectionFailure("NO_VALID_CANDIDATE: No valid face candidate.", 404)

    score, x, y, width, height, low_rgb_ratio = max(faces, key=lambda face: face[0])
    output_image = image if source_image is None else source_image
    output_height, output_width = output_image.shape[:2]
    origin_x, origin_y = source_origin
    absolute_x = origin_x + x
    absolute_y = origin_y + y
    x1 = max(0, absolute_x - padding)
    y1 = max(0, absolute_y - padding)
    x2 = min(output_width, absolute_x + width + padding)
    y2 = min(output_height, absolute_y + height + padding)
    face_image = output_image[y1:y2, x1:x2]
    encoded, buffer = cv2.imencode(".jpg", face_image)
    if not encoded:
        return DetectionFailure(
            "JPEG_ENCODING_FAILED: Could not encode the face as JPEG.", 500
        )
    return DetectionSuccess(
        buffer.tobytes(),
        (x2 - x1, y2 - y1),
        score,
        low_rgb_ratio,
    )
