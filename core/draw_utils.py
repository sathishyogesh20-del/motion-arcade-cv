"""Shared OpenCV drawing helpers for neon arcade visuals and HUD panels."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

# BGR color palette used across games
CYAN = (255, 240, 0)
MAGENTA = (200, 0, 255)
NEON_GREEN = (90, 255, 120)
GOLD = (0, 215, 255)
ORANGE = (0, 140, 255)
RED = (60, 60, 255)
BLUE = (255, 150, 40)
WHITE = (255, 255, 255)
DARK_BG = (18, 18, 28)
MUTED_TEXT = (190, 195, 210)


def _odd_kernel(size: int) -> int:
    k = max(3, int(size))
    return k if k % 2 == 1 else k + 1


def draw_glow_layer(
    frame: np.ndarray,
    draw_fn: Callable[[np.ndarray], None],
    blur: int = 21,
    strength: float = 0.85,
) -> np.ndarray:
    """Render bright vector elements onto a temp layer, blur, and additively blend."""
    if frame is None or frame.size == 0:
        return frame

    layer = np.zeros_like(frame, dtype=np.uint8)
    draw_fn(layer)

    k = _odd_kernel(blur)
    blurred = cv2.GaussianBlur(layer, (k, k), 0)

    # Combine crisp core with soft outer bloom
    glow = cv2.addWeighted(blurred, float(strength), layer, 1.0, 0)
    cv2.add(frame, glow, dst=frame)
    return frame


def draw_panel(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int] = DARK_BG,
    alpha: float = 0.6,
    border_color: tuple[int, int, int] | None = None,
    border_thickness: int = 1,
    radius: int = 0,
) -> np.ndarray:
    """Draw a translucent rectangular panel (with optional border) on frame."""
    h, w = frame.shape[:2]
    x1c, y1c = max(0, int(x1)), max(0, int(y1))
    x2c, y2c = min(w, int(x2)), min(h, int(y2))
    if x2c <= x1c or y2c <= y1c:
        return frame

    a = max(0.0, min(1.0, float(alpha)))
    roi = frame[y1c:y2c, x1c:x2c]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, a, roi, 1.0 - a, 0, dst=roi)

    if border_color is not None and border_thickness > 0:
        if radius > 0:
            _draw_rounded_border(frame, x1c, y1c, x2c, y2c, border_color, border_thickness, radius)
        else:
            cv2.rectangle(frame, (x1c, y1c), (x2c, y2c), border_color, border_thickness, cv2.LINE_AA)
    return frame


def _draw_rounded_border(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int,
    radius: int,
) -> None:
    r = max(1, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


def put_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float = 0.7,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 2,
    shadow: bool = True,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> np.ndarray:
    """Draw anti-aliased text with an optional dark drop shadow for readability."""
    x, y = int(org[0]), int(org[1])
    if shadow:
        cv2.putText(frame, text, (x + 2, y + 2), font, scale, (10, 10, 14), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return frame


def text_centered(
    frame: np.ndarray,
    text: str,
    y: int,
    scale: float = 1.0,
    color: tuple[int, int, int] = WHITE,
    thickness: int = 2,
    x_center: int | None = None,
    shadow: bool = True,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> np.ndarray:
    """Draw text horizontally centered at x_center (defaults to frame midpoint)."""
    (tw, _th), _ = cv2.getTextSize(text, font, scale, thickness)
    cx = frame.shape[1] // 2 if x_center is None else int(x_center)
    x = cx - tw // 2
    return put_text(frame, text, (x, int(y)), scale=scale, color=color, thickness=thickness, shadow=shadow, font=font)


def draw_health_bar(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    color: tuple[int, int, int] = NEON_GREEN,
    bg_color: tuple[int, int, int] = (35, 35, 48),
    border_color: tuple[int, int, int] = WHITE,
    align: str = "left",
    label: str | None = None,
) -> np.ndarray:
    """Draw a horizontal health bar clamped to [0.0, 1.0]."""
    x, y, w, h = int(x), int(y), max(4, int(w)), max(4, int(h))
    r = max(0.0, min(1.0, float(ratio)))

    cv2.rectangle(frame, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int(round(w * r))
    if fill_w > 0:
        if align == "right":
            cv2.rectangle(frame, (x + w - fill_w, y), (x + w, y + h), color, -1)
        else:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), border_color, 2, cv2.LINE_AA)

    if label:
        put_text(frame, label, (x, max(16, y - 8)), scale=0.55, color=border_color, thickness=1)
    return frame


def draw_meter(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    color: tuple[int, int, int] = GOLD,
    bg_color: tuple[int, int, int] = (28, 28, 40),
    border_color: tuple[int, int, int] = (170, 175, 195),
    label: str | None = None,
) -> np.ndarray:
    """Draw a compact segmented power/energy meter clamped to [0.0, 1.0]."""
    x, y, w, h = int(x), int(y), max(4, int(w)), max(4, int(h))
    r = max(0.0, min(1.0, float(ratio)))

    cv2.rectangle(frame, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int(round(w * r))
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + h), color, -1)

    # Subtle segment dividers
    segments = 10
    for i in range(1, segments):
        sx = x + int(w * i / segments)
        cv2.line(frame, (sx, y), (sx, y + h), (20, 20, 30), 1)

    cv2.rectangle(frame, (x, y), (x + w, y + h), border_color, 1, cv2.LINE_AA)

    if label:
        put_text(frame, label, (x, y + h + 16), scale=0.45, color=MUTED_TEXT, thickness=1)
    return frame
