"""MediaPipe Tasks PoseLandmarker wrapper (Python 3.13+ compatible)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POSE_MODEL = REPO_ROOT / "models" / "pose_landmarker_lite.task"

# Core body connections for quick skeleton overlays (BlazePose indices)
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
)


@dataclass
class PoseResult:
    """Single detected body pose with pixel midpoints and normalized landmarks."""

    landmarks: list[object]
    points_px: list[tuple[int, int]]

    def point(self, idx: int) -> tuple[int, int]:
        """Return pixel (x, y) for BlazePose landmark index."""
        return self.points_px[idx]

    def norm_point(self, idx: int) -> tuple[float, float, float]:
        """Return normalized (x, y, z) for BlazePose landmark index."""
        lm = self.landmarks[idx]
        return (float(lm.x), float(lm.y), float(lm.z))

    def visibility(self, idx: int) -> float:
        """Return landmark visibility score in [0, 1] when available."""
        lm = self.landmarks[idx]
        return float(getattr(lm, "visibility", 1.0) or 0.0)

    @property
    def shoulder_mid(self) -> tuple[int, int]:
        """Return pixel midpoint between left (11) and right (12) shoulders."""
        lx, ly = self.points_px[11]
        rx, ry = self.points_px[12]
        return ((lx + rx) // 2, (ly + ry) // 2)

    @property
    def hip_mid(self) -> tuple[int, int]:
        """Return pixel midpoint between left (23) and right (24) hips."""
        lx, ly = self.points_px[23]
        rx, ry = self.points_px[24]
        return ((lx + rx) // 2, (ly + ry) // 2)


def draw_pose_skeleton(
    frame: np.ndarray,
    pose_data: PoseResult,
    line_color: tuple[int, int, int] = (90, 255, 120),
    joint_color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw core pose skeleton lines and joint circles onto frame."""
    for a, b in POSE_CONNECTIONS:
        if pose_data.visibility(a) > 0.35 and pose_data.visibility(b) > 0.35:
            cv2.line(frame, pose_data.points_px[a], pose_data.points_px[b], line_color, thickness, cv2.LINE_AA)
    for idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if pose_data.visibility(idx) > 0.35:
            cv2.circle(frame, pose_data.points_px[idx], max(2, thickness + 2), joint_color, -1, cv2.LINE_AA)
    return frame


class PoseTracker:
    """Tracks up to `num_poses` poses using MediaPipe Tasks PoseLandmarker (VIDEO mode)."""

    def __init__(
        self,
        num_poses: int = 2,
        model_path: str | Path | None = None,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_POSE_MODEL
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Pose landmarker model not found: {self.model_path}\n"
                "Run: python scripts/download_models.py"
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max(1, int(num_poses)),
            min_pose_detection_confidence=float(min_detection_confidence),
            min_pose_presence_confidence=float(min_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        self._closed = False

    def _next_timestamp_ms(self) -> int:
        ts_ms = time.monotonic_ns() // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    def detect(self, frame: np.ndarray) -> list[PoseResult]:
        """Detect poses in a BGR OpenCV frame and return PoseResult objects."""
        if self._closed or frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        poses: list[PoseResult] = []
        if not result.pose_landmarks:
            return poses

        for lm_list in result.pose_landmarks:
            points_px = [
                (int(round(lm.x * w)), int(round(lm.y * h)))
                for lm in lm_list
            ]
            poses.append(PoseResult(landmarks=list(lm_list), points_px=points_px))
        return poses

    def close(self) -> None:
        """Release underlying MediaPipe PoseLandmarker resources."""
        if self._closed:
            return
        self._closed = True
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
