"""Shared webcam lifecycle, frame display, countdown, and signal helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.draw_utils import CYAN, DARK_BG, GOLD, MUTED_TEXT, WHITE, draw_panel, put_text, text_centered
from core.sounds import SoundBank

WINDOW_NAME = "motion-arcade-cv"

QUIT = "QUIT"
BACK = "BACK"


class FrameClock:
    """Monotonic frame clock returning clamped dt values and smoothed FPS."""

    def __init__(self) -> None:
        self._last = time.perf_counter()
        self.dt = 1.0 / 30.0
        self.fps = 30.0

    def tick(self) -> float:
        now = time.perf_counter()
        raw_dt = now - self._last
        self._last = now
        dt = max(1e-4, min(raw_dt, 0.1))
        self.dt = dt
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        self.fps = self.fps * 0.9 + inst_fps * 0.1
        return dt

    def reset(self) -> None:
        self._last = time.perf_counter()


@dataclass
class GameContext:
    """Shared runtime context passed into every arcade game module."""

    cap: cv2.VideoCapture
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    window_name: str = WINDOW_NAME
    clock: FrameClock = field(default_factory=FrameClock)
    sounds: SoundBank = field(default_factory=SoundBank)
    last_key: int = -1
    _closed: bool = False

    def read_frame(self, mirror: bool = True) -> np.ndarray | None:
        """Capture one frame from the webcam and optionally mirror horizontally."""
        if self._closed or self.cap is None or not self.cap.isOpened():
            return None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        if mirror:
            frame = cv2.flip(frame, 1)
        self.height, self.width = frame.shape[:2]
        return frame

    def poll_signal(self) -> str | None:
        """Poll OpenCV keyboard/window events and return QUIT, BACK, or None."""
        return poll_signal(self)

    def key_pressed(self, *keys: int | str) -> bool:
        """Check whether the most recently polled key matches any given key code/char."""
        if self.last_key < 0:
            return False
        pressed = self.last_key
        for k in keys:
            if isinstance(k, str):
                if len(k) == 1 and (pressed == ord(k.lower()) or pressed == ord(k.upper())):
                    return True
            elif pressed == int(k):
                return True
        return False

    def close(self) -> None:
        """Release camera handle, stop audio, and destroy OpenCV windows safely."""
        if self._closed:
            return
        self._closed = True
        try:
            self.sounds.close()
        except Exception:
            pass
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def __enter__(self) -> "GameContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def open_context(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    window_name: str = WINDOW_NAME,
) -> GameContext:
    """Open the webcam, configure the display window, and return a GameContext."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (index {camera_index}). "
            "Check camera permissions or close other apps using the camera."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or fps

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, actual_w, actual_h)

    return GameContext(
        cap=cap,
        width=actual_w,
        height=actual_h,
        fps=actual_fps,
        window_name=window_name,
        clock=FrameClock(),
        sounds=SoundBank(),
    )


def poll_signal(ctx: GameContext | None = None) -> str | None:
    """Poll window close and key input.

    ESC -> BACK
    Q or window X button -> QUIT
    """
    key = cv2.waitKey(1) & 0xFF
    if key == 255:
        key = -1

    if ctx is not None:
        ctx.last_key = key
        try:
            prop = cv2.getWindowProperty(ctx.window_name, cv2.WND_PROP_VISIBLE)
            if prop < 1:
                return QUIT
        except cv2.error:
            return QUIT

    if key == 27:  # ESC
        return BACK
    if key in (ord("q"), ord("Q")):
        return QUIT
    return None


def footer_hint(
    frame: np.ndarray,
    text: str = "R: Restart   SPACE: Start/Rematch   ESC: Menu   Q: Quit",
) -> np.ndarray:
    """Draw a sleek semi-transparent bottom hint strip."""
    h, w = frame.shape[:2]
    bar_h = 34
    draw_panel(frame, 0, h - bar_h, w, h, color=DARK_BG, alpha=0.68)
    text_centered(frame, text, h - 11, scale=0.52, color=MUTED_TEXT, thickness=1, shadow=False)
    return frame


def show(ctx: GameContext, frame: np.ndarray, show_fps: bool = True) -> np.ndarray:
    """Display frame in the shared window and update FPS readout."""
    ctx.clock.tick()
    ctx.fps = ctx.clock.fps
    if show_fps:
        put_text(
            frame,
            f"FPS {int(round(ctx.fps))}",
            (frame.shape[1] - 96, 26),
            scale=0.52,
            color=MUTED_TEXT,
            thickness=1,
            shadow=True,
        )
    cv2.imshow(ctx.window_name, frame)
    return frame


def countdown(ctx: GameContext, seconds: int = 3, title: str = "GET READY") -> bool:
    """Show a live webcam countdown overlay. Returns False if aborted via ESC/Q."""
    total = max(1, int(seconds))
    start = time.perf_counter()
    ctx.clock.reset()

    while True:
        elapsed = time.perf_counter() - start
        remaining = total - elapsed
        if remaining <= 0.0:
            return True

        frame = ctx.read_frame(mirror=True)
        if frame is None:
            return False

        h, w = frame.shape[:2]
        draw_panel(frame, 0, 0, w, h, color=DARK_BG, alpha=0.45)

        number = int(np.ceil(remaining))
        text_centered(frame, title, int(h * 0.34), scale=1.4, color=CYAN, thickness=3)
        text_centered(frame, str(number), int(h * 0.56), scale=4.2, color=GOLD, thickness=8)
        footer_hint(frame, "ESC: Back to Menu   Q: Quit")

        show(ctx, frame, show_fps=False)
        sig = ctx.poll_signal()
        if sig in (BACK, QUIT):
            return False
