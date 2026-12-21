"""Air Draw: Paint glowing neon strokes in mid-air with fingertip tracking."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from core.app import BACK, QUIT, GameContext, footer_hint, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MAGENTA,
    NEON_GREEN,
    ORANGE,
    WHITE,
    draw_panel,
    put_text,
    text_centered,
)
from core.hand_tracker import HandTracker

KEY_DEBOUNCE = 0.35

PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("CYAN", CYAN),
    ("MAGENTA", MAGENTA),
    ("GREEN", NEON_GREEN),
    ("GOLD", GOLD),
    ("ORANGE", ORANGE),
    ("WHITE", WHITE),
]


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Air Draw creative neon painting mode."""
    hand_tracker = HandTracker(num_hands=1)
    canvas: np.ndarray | None = None
    prev_point: tuple[int, int] | None = None
    selected_idx = 0
    brush_radius = 7
    eraser_radius = 38
    last_r_t = -10.0
    showcase_start = time.perf_counter()

    try:
        while True:
            frame = ctx.read_frame(mirror=True)
            if frame is None:
                return BACK

            now = time.perf_counter()
            if max_duration is not None and (now - showcase_start) >= max_duration:
                return None

            h, w = frame.shape[:2]
            if canvas is None or canvas.shape[:2] != (h, w):
                canvas = np.zeros((h, w, 3), dtype=np.uint8)
                prev_point = None

            palette_h = 74
            swatch_w = min(130, (w - 80) // len(PALETTE))
            total_pw = swatch_w * len(PALETTE)
            px_start = (w - total_pw) // 2

            hands = hand_tracker.detect(frame)
            mode_label = "DRAW"

            if hands:
                hand = hands[0]
                if hand.is_open_palm(min_extended=4):
                    mode_label = "ERASE"
                    cx, cy = hand.center
                    cv2.circle(canvas, (cx, cy), eraser_radius, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(frame, (cx, cy), eraser_radius, WHITE, 2, cv2.LINE_AA)
                    prev_point = None
                else:
                    ix, iy = hand.fingertip("index")
                    pinching = hand.is_pinching()

                    # Palette hover/pinch selection
                    if iy < palette_h + 12 and px_start <= ix <= px_start + total_pw:
                        idx = min(len(PALETTE) - 1, max(0, (ix - px_start) // swatch_w))
                        selected_idx = idx
                        mode_label = "COLOR"
                        prev_point = None
                    elif not pinching:
                        # Smooth neon line on persistent canvas
                        color = PALETTE[selected_idx][1]
                        if prev_point is not None:
                            dist = math.hypot(ix - prev_point[0], iy - prev_point[1])
                            if dist < 160:
                                cv2.line(canvas, prev_point, (ix, iy), color, brush_radius * 2, cv2.LINE_AA)
                        cv2.circle(canvas, (ix, iy), brush_radius, color, -1, cv2.LINE_AA)
                        prev_point = (ix, iy)
                    else:
                        mode_label = "PAUSE"
                        prev_point = None

                    cv2.circle(frame, (ix, iy), brush_radius + 4, PALETTE[selected_idx][1], 2, cv2.LINE_AA)
            else:
                prev_point = None

            # Additive neon glow blend from persistent canvas
            blurred = cv2.GaussianBlur(canvas, (21, 21), 0)
            glow = cv2.addWeighted(blurred, 0.85, canvas, 1.0, 0)
            cv2.add(frame, glow, dst=frame)

            # Top color palette bar
            draw_panel(frame, 0, 0, w, palette_h, color=DARK_BG, alpha=0.76)
            for idx, (label, col) in enumerate(PALETTE):
                sx1 = px_start + idx * swatch_w + 6
                sx2 = px_start + (idx + 1) * swatch_w - 6
                sy1, sy2 = 12, palette_h - 14
                cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), col, -1)
                if idx == selected_idx:
                    cv2.rectangle(frame, (sx1 - 3, sy1 - 3), (sx2 + 3, sy2 + 3), WHITE, 3, cv2.LINE_AA)
                text_centered(
                    frame,
                    f"{idx + 1}:{label[:3]}",
                    sy2 - 12,
                    scale=0.48,
                    color=(15, 15, 22),
                    thickness=2,
                    x_center=(sx1 + sx2) // 2,
                    shadow=False,
                )

            put_text(frame, f"AIR DRAW  [{mode_label}]", (18, palette_h - 24), scale=0.62, color=PALETTE[selected_idx][1], thickness=2)

            footer_hint(frame, "Index: Draw   Pinch: Pause   Open Palm: Erase   1-6: Color   R: Clear   ESC: Menu")
            show(ctx, frame)

            sig = ctx.poll_signal()
            if sig == QUIT:
                return QUIT
            if sig == BACK:
                return BACK

            if ctx.key_pressed("r") and (now - last_r_t) >= KEY_DEBOUNCE:
                last_r_t = now
                canvas.fill(0)
                prev_point = None
            else:
                for idx in range(len(PALETTE)):
                    if ctx.key_pressed(str(idx + 1)):
                        selected_idx = idx
                        break
    finally:
        hand_tracker.close()
