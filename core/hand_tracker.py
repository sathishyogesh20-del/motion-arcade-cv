"""MediaPipe Tasks HandLandmarker wrapper (Python 3.13+ compatible)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HAND_MODEL = REPO_ROOT / "models" / "hand_landmarker.task"

# Standard 21-landmark hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),                                 # Palm base
)

FINGERTIP_INDEX: dict[str, int] = {
    "wrist": 0,
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

# (tip_idx, pip_idx) pairs for extension check
_FINGER_PAIRS: tuple[tuple[int, int], ...] = (
    (8, 6),   # Index
    (12, 10), # Middle
    (16, 14), # Ring
    (20, 18), # Pinky
)


@dataclass
class HandResult:
    """Single detected hand with normalized and pixel-mapped coordinates."""

    landmarks: list[object]
    points_px: list[tuple[int, int]]
    handedness: str = "Unknown"
    score: float = 0.0

    def point(self, idx: int) -> tuple[int, int]:
        """Return pixel (x, y) for landmark index 0..20."""
        return self.points_px[idx]

    def norm_point(self, idx: int) -> tuple[float, float, float]:
        """Return normalized (x, y, z) for landmark index 0..20."""
        lm = self.landmarks[idx]
        return (float(lm.x), float(lm.y), float(lm.z))

    def fingertip(self, name: str) -> tuple[int, int]:
        """Return pixel (x, y) for a named fingertip ('thumb', 'index', 'middle', 'ring', 'pinky')."""
        key = name.lower().strip()
        if key not in FINGERTIP_INDEX:
            raise KeyError(f"Unknown fingertip name: {name!r}. Expected one of {tuple(FINGERTIP_INDEX)}.")
        return self.points_px[FINGERTIP_INDEX[key]]

    @property
    def center(self) -> tuple[int, int]:
        """Return approximate palm center (average of wrist and MCP joints)."""
        ids = (0, 5, 9, 13, 17)
        sx = sum(self.points_px[i][0] for i in ids)
        sy = sum(self.points_px[i][1] for i in ids)
        return (sx // len(ids), sy // len(ids))

    def is_open_palm(self, min_extended: int = 4) -> bool:
        """Return True when the hand is open with at least `min_extended` fingers extended."""
        wrist = self.landmarks[0]
        extended = 0
        for tip_idx, pip_idx in _FINGER_PAIRS:
            tip = self.landmarks[tip_idx]
            pip = self.landmarks[pip_idx]
            tip_dist = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
            pip_dist = math.hypot(pip.x - wrist.x, pip.y - wrist.y)
            if tip_dist > pip_dist * 1.12:
                extended += 1

        # Thumb extension check relative to pinky MCP
        thumb_tip = self.landmarks[4]
        thumb_ip = self.landmarks[3]
        pinky_mcp = self.landmarks[17]
        thumb_tip_d = math.hypot(thumb_tip.x - pinky_mcp.x, thumb_tip.y - pinky_mcp.y)
        thumb_ip_d = math.hypot(thumb_ip.x - pinky_mcp.x, thumb_ip.y - pinky_mcp.y)
        if thumb_tip_d > thumb_ip_d * 1.08:
            extended += 1

        return extended >= int(min_extended)

    def is_pinching(self, threshold: float = 0.055) -> bool:
        """Return True when thumb tip and index tip are close in normalized space."""
        t = self.landmarks[4]
        i = self.landmarks[8]
        return math.hypot(t.x - i.x, t.y - i.y) < float(threshold)


def draw_hand_skeleton(
    frame: np.ndarray,
    hand: HandResult,
    line_color: tuple[int, int, int] = (255, 240, 0),
    joint_color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw hand skeleton connections and landmark dots onto frame."""
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, hand.points_px[a], hand.points_px[b], line_color, thickness, cv2.LINE_AA)
    for pt in hand.points_px:
        cv2.circle(frame, pt, max(2, thickness + 1), joint_color, -1, cv2.LINE_AA)
    return frame


class HandTracker:
    """Tracks up to `num_hands` hands using MediaPipe Tasks HandLandmarker (VIDEO mode)."""

    def __init__(
        self,
        num_hands: int = 2,
        model_path: str | Path | None = None,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_HAND_MODEL
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Hand landmarker model not found: {self.model_path}\n"
                "Run: python scripts/download_models.py"
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max(1, int(num_hands)),
            min_hand_detection_confidence=float(min_detection_confidence),
            min_hand_presence_confidence=float(min_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        self._closed = False

    def _next_timestamp_ms(self) -> int:
        ts_ms = time.monotonic_ns() // 1_000_000
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        return ts_ms

    def detect(self, frame: np.ndarray) -> list[HandResult]:
        """Detect hands in a BGR OpenCV frame and return pixel-mapped HandResult objects."""
        if self._closed or frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        hands: list[HandResult] = []
        if not result.hand_landmarks:
            return hands

        for idx, lm_list in enumerate(result.hand_landmarks):
            points_px = [
                (int(round(lm.x * w)), int(round(lm.y * h)))
                for lm in lm_list
            ]
            label = "Unknown"
            score = 0.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                label = str(getattr(cat, "category_name", "Unknown") or "Unknown")
                score = float(getattr(cat, "score", 0.0) or 0.0)
            hands.append(
                HandResult(
                    landmarks=list(lm_list),
                    points_px=points_px,
                    handedness=label,
                    score=score,
                )
            )
        return hands

    def draw(
        self,
        frame: np.ndarray,
        hands: Iterable[HandResult],
        line_color: tuple[int, int, int] = (255, 240, 0),
        joint_color: tuple[int, int, int] = (255, 255, 255),
        thickness: int = 2,
    ) -> np.ndarray:
        """Convenience helper to draw multiple detected hands."""
        for hand in hands:
            draw_hand_skeleton(frame, hand, line_color=line_color, joint_color=joint_color, thickness=thickness)
        return frame

    def close(self) -> None:
        """Release underlying MediaPipe HandLandmarker resources."""
        if self._closed:
            return
        self._closed = True
        try:
            self._landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
