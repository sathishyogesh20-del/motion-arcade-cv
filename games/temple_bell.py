"""Temple Bell: 2-player 30-second bell-ringing arcade game using hands & jumps."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from core.app import BACK, QUIT, GameContext, countdown, footer_hint, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MAGENTA,
    MUTED_TEXT,
    WHITE,
    draw_glow_layer,
    draw_panel,
    put_text,
    text_centered,
)
from core.hand_tracker import HandTracker, draw_hand_skeleton
from core.particles import ParticleSystem
from core.pose_tracker import PoseTracker

ROUND_SECONDS = 30.0
RING_COOLDOWN = 0.28
COMBO_WINDOW = 1.6
MAX_COMBO = 8
JUMP_PIXELS = 28.0
KEY_DEBOUNCE = 0.35


@dataclass
class PlayerState:
    name: str
    color: tuple[int, int, int]
    score: int = 0
    combo: int = 1
    last_ring_t: float = -10.0
    pulse: float = 0.0
    baseline_y: float | None = None
    last_trigger_label: str = ""

    def reset(self) -> None:
        self.score = 0
        self.combo = 1
        self.last_ring_t = -10.0
        self.pulse = 0.0
        self.baseline_y = None
        self.last_trigger_label = ""


def _draw_bell_shape(
    layer: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: tuple[int, int, int],
    pulse: float,
) -> None:
    r = int(radius * (1.0 + 0.16 * pulse))
    ring_thick = max(3, int(5 + 4 * pulse))
    cv2.circle(layer, (cx, cy), r, color, ring_thick, cv2.LINE_AA)
    cv2.circle(layer, (cx, cy), max(8, int(r * 0.72)), WHITE if pulse > 0.35 else color, 2, cv2.LINE_AA)

    # Stylized temple bell silhouette inside the zone
    top_y = cy - int(r * 0.48)
    bot_y = cy + int(r * 0.32)
    pts = np.array(
        [
            [cx - int(r * 0.26), top_y],
            [cx + int(r * 0.26), top_y],
            [cx + int(r * 0.46), bot_y],
            [cx - int(r * 0.46), bot_y],
        ],
        dtype=np.int32,
    )
    cv2.polylines(layer, [pts], True, color, max(2, int(3 + 3 * pulse)), cv2.LINE_AA)
    cv2.circle(layer, (cx, top_y - 8), 8, color, 2, cv2.LINE_AA)
    cv2.circle(layer, (cx, bot_y + 8), int(max(6, r * 0.13)), GOLD if pulse > 0.25 else color, -1, cv2.LINE_AA)


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Temple Bell 2-player game loop."""
    if not skip_countdown:
        if not countdown(ctx, seconds=3, title="TEMPLE BELL"):
            return BACK

    hand_tracker = HandTracker(num_hands=2)
    pose_tracker = PoseTracker(num_poses=2)
    particles = ParticleSystem(max_particles=420)

    players = [
        PlayerState(name="P1", color=CYAN),
        PlayerState(name="P2", color=MAGENTA),
    ]

    round_start = time.perf_counter()
    showcase_start = round_start
    last_frame_t = round_start
    last_r_t = -10.0
    last_space_t = -10.0
    finished = False

    def reset_round() -> None:
        nonlocal round_start, finished
        for p in players:
            p.reset()
        particles.clear()
        round_start = time.perf_counter()
        finished = False

    def try_ring(player: PlayerState, now: float, bx: int, by: int, reason: str) -> None:
        if now - player.last_ring_t < RING_COOLDOWN:
            return
        if now - player.last_ring_t <= COMBO_WINDOW:
            player.combo = min(MAX_COMBO, player.combo + 1)
        else:
            player.combo = 1
        player.last_ring_t = now
        player.score += 10 * player.combo
        player.pulse = 1.0
        player.last_trigger_label = reason
        particles.spawn_confetti(bx, by, count=24)
        ctx.sounds.play("bell_ring", volume=0.85)

    try:
        while True:
            frame = ctx.read_frame(mirror=True)
            if frame is None:
                return BACK

            now = time.perf_counter()
            dt = now - last_frame_t
            last_frame_t = now
            if dt > 0.0:
                dt = min(dt, 0.1)
                particles.update(dt)
                for p in players:
                    p.pulse = max(0.0, p.pulse - dt * 3.2)

            if max_duration is not None and (now - showcase_start) >= max_duration:
                return None

            h, w = frame.shape[:2]
            mid_x = w // 2
            bell_radius = max(58, min(w, h) // 7)
            bell_centers = (
                (w // 4, int(h * 0.34)),
                ((w * 3) // 4, int(h * 0.34)),
            )

            elapsed = max(0.0, now - round_start)
            remaining = max(0.0, ROUND_SECONDS - elapsed)
            if remaining <= 0.0:
                finished = True

            # Dim backdrop slightly for neon clarity
            draw_panel(frame, 0, 0, w, h, color=(12, 12, 22), alpha=0.28)
            cv2.line(frame, (mid_x, 0), (mid_x, h - 34), (70, 75, 95), 2, cv2.LINE_AA)

            hands = hand_tracker.detect(frame)
            bodies = pose_tracker.detect(frame)

            # Visual feedback for hands
            for hand in hands:
                owner = 0 if hand.center[0] < mid_x else 1
                col = players[owner].color
                draw_hand_skeleton(frame, hand, line_color=col, joint_color=WHITE, thickness=2)

            if not finished:
                # 1) Hand fingertip contact with bell zone
                for hand in hands:
                    for tip_name in ("index", "middle"):
                        tx, ty = hand.fingertip(tip_name)
                        cv2.circle(frame, (tx, ty), 8, GOLD, -1, cv2.LINE_AA)
                        for pid, (bx, by) in enumerate(bell_centers):
                            if math.hypot(tx - bx, ty - by) <= bell_radius * 1.12:
                                try_ring(players[pid], now, bx, by, f"{tip_name.upper()} RING!")

                # 2) Jump detection via smoothed shoulder baseline delta
                for body in bodies:
                    sx, sy = body.shoulder_mid
                    pid = 0 if sx < mid_x else 1
                    player = players[pid]
                    if player.baseline_y is None:
                        player.baseline_y = float(sy)
                    else:
                        # Update baseline slowly downward/neutral so jumps stand out
                        delta = player.baseline_y - float(sy)
                        if delta > JUMP_PIXELS:
                            bx, by = bell_centers[pid]
                            try_ring(player, now, bx, by, "JUMP RING!")
                            player.baseline_y = player.baseline_y * 0.96 + float(sy) * 0.04
                        else:
                            player.baseline_y = player.baseline_y * 0.88 + float(sy) * 0.12

                    cv2.circle(frame, (sx, sy), 6, player.color, -1, cv2.LINE_AA)

            # Draw glowing bells
            def _bells_layer(layer: np.ndarray) -> None:
                for pid, (bx, by) in enumerate(bell_centers):
                    _draw_bell_shape(layer, bx, by, bell_radius, players[pid].color, players[pid].pulse)

            draw_glow_layer(frame, _bells_layer, blur=25, strength=0.95)
            particles.draw(frame)

            # HUD header
            draw_panel(frame, 0, 0, w, 78, color=DARK_BG, alpha=0.72)
            text_centered(frame, "TEMPLE BELL", 30, scale=0.82, color=GOLD, thickness=2)
            timer_col = (60, 80, 255) if remaining <= 5.0 and not finished else WHITE
            text_centered(frame, f"{int(math.ceil(remaining)):02d}s", 64, scale=1.05, color=timer_col, thickness=3)

            for pid, x_pad in ((0, 24), (1, mid_x + 24)):
                p = players[pid]
                put_text(frame, f"{p.name}  {p.score}", (x_pad, 38), scale=0.95, color=p.color, thickness=2)
                combo_active = (now - p.last_ring_t) <= COMBO_WINDOW and p.combo > 1
                combo_str = f"COMBO x{p.combo}" if combo_active else "x1"
                put_text(frame, combo_str, (x_pad, 66), scale=0.62, color=GOLD if combo_active else MUTED_TEXT, thickness=2)
                if p.pulse > 0.25 and p.last_trigger_label:
                    text_centered(frame, p.last_trigger_label, bell_centers[pid][1] + bell_radius + 34, scale=0.65, color=GOLD, thickness=2, x_center=bell_centers[pid][0])

            # Finish overlay
            if finished:
                draw_panel(frame, w // 2 - 250, h // 2 - 90, w // 2 + 250, h // 2 + 95, color=DARK_BG, alpha=0.86, border_color=GOLD, border_thickness=2, radius=16)
                if players[0].score > players[1].score:
                    headline, hcol = "P1 WINS!", CYAN
                elif players[1].score > players[0].score:
                    headline, hcol = "P2 WINS!", MAGENTA
                else:
                    headline, hcol = "TIE GAME!", GOLD
                text_centered(frame, headline, h // 2 - 24, scale=1.6, color=hcol, thickness=4)
                text_centered(frame, f"P1: {players[0].score}   |   P2: {players[1].score}", h // 2 + 24, scale=0.9, color=WHITE, thickness=2)
                text_centered(frame, "Press SPACE for Rematch  |  R to Restart", h // 2 + 66, scale=0.62, color=MUTED_TEXT, thickness=1)

            footer_hint(frame, "Hit bell with fingertip OR JUMP!   R: Restart   SPACE: Rematch   ESC: Menu   Q: Quit")
            show(ctx, frame)

            sig = ctx.poll_signal()
            if sig == QUIT:
                return QUIT
            if sig == BACK:
                return BACK

            if ctx.key_pressed("r") and (now - last_r_t) >= KEY_DEBOUNCE:
                last_r_t = now
                reset_round()
            elif finished and ctx.key_pressed(" ") and (now - last_space_t) >= KEY_DEBOUNCE:
                last_space_t = now
                reset_round()
    finally:
        hand_tracker.close()
        pose_tracker.close()
