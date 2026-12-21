"""Air Guitar: 5 glowing strings, chord fretting, strum detection, zero-latency audio."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from core.app import BACK, QUIT, GameContext, footer_hint, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MAGENTA,
    MUTED_TEXT,
    NEON_GREEN,
    ORANGE,
    WHITE,
    draw_glow_layer,
    draw_panel,
    put_text,
    text_centered,
)
from core.hand_tracker import HandTracker, draw_hand_skeleton
from core.particles import ParticleSystem

CHORDS: list[tuple[str, tuple[float, ...], tuple[int, int, int]]] = [
    ("G MAJOR", (196.0, 246.94, 293.66, 392.0), CYAN),
    ("C MAJOR", (130.81, 164.81, 196.0, 261.63), NEON_GREEN),
    ("D MAJOR", (146.83, 185.0, 220.0, 293.66), GOLD),
    ("E MINOR", (164.81, 196.0, 246.94, 329.63), MAGENTA),
    ("A MINOR", (110.0, 164.81, 220.0, 261.63), ORANGE),
]

STRUM_COOLDOWN = 0.14


@dataclass
class GuitarString:
    label: str
    y_ratio: float
    color: tuple[int, int, int]
    vibration: float = 0.0
    last_strum_t: float = -10.0


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Air Guitar interactive instrument mode."""
    # Pre-generate chord buffers for zero-latency playback
    for idx, (cname, freqs, _col) in enumerate(CHORDS):
        ctx.sounds.register_chord(f"guitar_chord_{idx}", freqs, duration=0.82)

    hand_tracker = HandTracker(num_hands=2)
    particles = ParticleSystem(max_particles=280)

    strings = [
        GuitarString("E", 0.34, CYAN),
        GuitarString("A", 0.44, NEON_GREEN),
        GuitarString("D", 0.54, GOLD),
        GuitarString("G", 0.64, ORANGE),
        GuitarString("B", 0.74, MAGENTA),
    ]

    selected_chord = 0
    prev_strum_y: float | None = None
    last_frame_t = time.perf_counter()
    showcase_start = last_frame_t
    strum_count = 0

    try:
        while True:
            frame = ctx.read_frame(mirror=True)
            if frame is None:
                return BACK

            now = time.perf_counter()
            dt = now - last_frame_t
            last_frame_t = now
            dt = max(0.0, min(dt, 0.1))

            if max_duration is not None and (now - showcase_start) >= max_duration:
                return None

            h, w = frame.shape[:2]
            mid_x = w // 2
            x_left = int(w * 0.10)
            x_right = int(w * 0.90)

            draw_panel(frame, 0, 0, w, h, color=(10, 10, 20), alpha=0.30)

            hands = hand_tracker.detect(frame)
            strum_pos: tuple[int, int] | None = None

            for hand in hands:
                cx, cy = hand.center
                if cx < mid_x:
                    # Left side: fret/chord selection
                    draw_hand_skeleton(frame, hand, line_color=GOLD, joint_color=WHITE, thickness=2)
                    ix, iy = hand.fingertip("index")
                    if hand.is_pinching() or iy < int(h * 0.85):
                        norm_y = max(0.0, min(0.999, (iy - h * 0.25) / (h * 0.58)))
                        selected_chord = int(norm_y * len(CHORDS))
                else:
                    # Right side: strumming hand
                    draw_hand_skeleton(frame, hand, line_color=CHORDS[selected_chord][2], joint_color=WHITE, thickness=2)
                    strum_pos = hand.fingertip("index")

            if strum_pos is not None:
                sx, sy = strum_pos
                cv2.circle(frame, (sx, sy), 10, GOLD, -1, cv2.LINE_AA)
                if prev_strum_y is not None:
                    for s in strings:
                        line_y = h * s.y_ratio
                        crossed = (prev_strum_y - line_y) * (sy - line_y) <= 0.0 and abs(sy - prev_strum_y) > 4.0
                        if crossed and (now - s.last_strum_t) >= STRUM_COOLDOWN:
                            s.last_strum_t = now
                            s.vibration = 1.0
                            strum_count += 1
                            particles.spawn_sparks(sx, line_y, count=14, color=s.color)
                            ctx.sounds.play(f"guitar_chord_{selected_chord}", volume=0.72)
                prev_strum_y = float(sy)
            else:
                prev_strum_y = None

            if dt > 0.0:
                for s in strings:
                    s.vibration = max(0.0, s.vibration - dt * 2.6)
            particles.update(dt)

            # Draw glowing vibrating strings
            def _strings_layer(layer: np.ndarray) -> None:
                for s in strings:
                    base_y = int(h * s.y_ratio)
                    thick = 3 + int(5 * s.vibration)
                    if s.vibration > 0.05:
                        amp = s.vibration * 18.0 * math.sin(now * 62.0)
                        pts = []
                        steps = 20
                        for i in range(steps + 1):
                            t = i / float(steps)
                            px = int(x_left + (x_right - x_left) * t)
                            py = int(base_y + math.sin(t * math.pi) * amp)
                            pts.append([px, py])
                        arr = np.array(pts, dtype=np.int32)
                        cv2.polylines(layer, [arr], False, s.color, thick, cv2.LINE_AA)
                    else:
                        cv2.line(layer, (x_left, base_y), (x_right, base_y), s.color, thick, cv2.LINE_AA)

            draw_glow_layer(frame, _strings_layer, blur=21, strength=0.92)
            particles.draw(frame)

            # String note labels
            for s in strings:
                put_text(frame, s.label, (x_left - 34, int(h * s.y_ratio) + 7), scale=0.72, color=s.color, thickness=2)

            # Header HUD + chord selector strip
            cname, _freqs, ccol = CHORDS[selected_chord]
            draw_panel(frame, 0, 0, w, 86, color=DARK_BG, alpha=0.78)
            text_centered(frame, "AIR GUITAR", 30, scale=0.86, color=GOLD, thickness=2)
            text_centered(frame, f"CHORD: {cname}", 62, scale=0.76, color=ccol, thickness=2)
            put_text(frame, f"STRUMS: {strum_count}", (w - 190, 48), scale=0.66, color=WHITE, thickness=2)

            # Chord pills along left side
            for idx, (lbl, _f, col) in enumerate(CHORDS):
                py = int(h * 0.28 + idx * 46)
                active = idx == selected_chord
                draw_panel(frame, 18, py - 18, 134, py + 16, color=col if active else DARK_BG, alpha=0.82 if active else 0.6, border_color=col, border_thickness=2 if active else 1)
                put_text(frame, f"{idx + 1}: {lbl[:5]}", (26, py + 6), scale=0.48, color=(15, 15, 22) if active else WHITE, thickness=2 if active else 1, shadow=not active)

            footer_hint(frame, "Left Hand / 1-5: Chord   Right Hand: Strum Strings   ESC: Menu   Q: Quit")
            show(ctx, frame)

            sig = ctx.poll_signal()
            if sig == QUIT:
                return QUIT
            if sig == BACK:
                return BACK

            for idx in range(len(CHORDS)):
                if ctx.key_pressed(str(idx + 1)):
                    selected_chord = idx
                    ctx.sounds.play(f"guitar_chord_{idx}", volume=0.65)
                    break
    finally:
        hand_tracker.close()
