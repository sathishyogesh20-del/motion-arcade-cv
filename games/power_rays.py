"""Power Rays: 2-player open-palm energy beam clash game."""

from __future__ import annotations

import math
import time
from collections import deque

import cv2
import numpy as np

from core.app import BACK, QUIT, GameContext, countdown, footer_hint, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MAGENTA,
    MUTED_TEXT,
    ORANGE,
    RED,
    WHITE,
    draw_glow_layer,
    draw_health_bar,
    draw_meter,
    draw_panel,
    text_centered,
)
from core.hand_tracker import HandTracker, draw_hand_skeleton
from core.particles import ParticleSystem

KEY_DEBOUNCE = 0.35
SHAKE_WINDOW_MIN = 0.05
SHAKE_WINDOW_MAX = 0.35
DRAIN_RATE = 26.0
BEAM_SPEED = 0.42
HUM_RETRIGGER_INTERVAL = 0.34


def _compute_shake_power(history: deque[tuple[float, int, int]], now: float) -> float:
    """Compute normalized shake power [0..1] using a timestamped deque with window >= 0.05s."""
    while history and (now - history[0][0]) > SHAKE_WINDOW_MAX:
        history.popleft()
    if len(history) < 2:
        return 0.0

    elapsed = max(SHAKE_WINDOW_MIN, now - history[0][0])
    dist = 0.0
    for i in range(1, len(history)):
        dx = history[i][1] - history[i - 1][1]
        dy = history[i][2] - history[i - 1][2]
        dist += math.hypot(dx, dy)
    speed = dist / elapsed
    return max(0.0, min(1.0, speed / 1500.0))


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Power Rays 2-player beam clash game."""
    if not skip_countdown:
        if not countdown(ctx, seconds=3, title="POWER RAYS"):
            return BACK

    hand_tracker = HandTracker(num_hands=2)
    particles = ParticleSystem(max_particles=450)

    # Game state
    clash_ratio = 0.5  # 0.0 = left_bound, 1.0 = right_bound
    hp = [100.0, 100.0]
    power = [0.0, 0.0]
    firing = [False, False]
    histories: list[deque[tuple[float, int, int]]] = [deque(), deque()]
    ko_winner: int | None = None
    hum_playing = False
    last_hum_t = -10.0

    showcase_start = time.perf_counter()
    last_frame_t = showcase_start
    last_r_t = -10.0
    last_space_t = -10.0

    def stop_hum() -> None:
        nonlocal hum_playing
        if hum_playing:
            ctx.sounds.stop("beam_hum")
            hum_playing = False

    def reset_match() -> None:
        nonlocal clash_ratio, ko_winner, last_hum_t
        stop_hum()
        clash_ratio = 0.5
        hp[0], hp[1] = 100.0, 100.0
        power[0], power[1] = 0.0, 0.0
        firing[0], firing[1] = False, False
        histories[0].clear()
        histories[1].clear()
        ko_winner = None
        last_hum_t = -10.0
        particles.clear()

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
            left_bound = int(w * 0.14)
            right_bound = int(w * 0.86)
            danger_left = 0.20
            danger_right = 0.80

            draw_panel(frame, 0, 0, w, h, color=(10, 10, 20), alpha=0.30)

            hands = hand_tracker.detect(frame)
            p_origins: list[tuple[int, int]] = [
                (left_bound, int(h * 0.56)),
                (right_bound, int(h * 0.56)),
            ]
            firing[0], firing[1] = False, False

            for hand in hands:
                cx, cy = hand.center
                pid = 0 if cx < mid_x else 1
                col = CYAN if pid == 0 else MAGENTA
                draw_hand_skeleton(frame, hand, line_color=col, joint_color=WHITE, thickness=2)
                p_origins[pid] = (cx, cy)
                histories[pid].append((now, cx, cy))
                if hand.is_open_palm():
                    firing[pid] = True

            # Update powers and beam clash
            if ko_winner is None and dt > 0.0:
                for pid in (0, 1):
                    shake = _compute_shake_power(histories[pid], now)
                    target = (0.35 + 0.65 * shake) if firing[pid] else 0.0
                    power[pid] = power[pid] * 0.72 + target * 0.28

                net = power[0] - power[1]
                clash_ratio = max(0.0, min(1.0, clash_ratio + net * BEAM_SPEED * dt))

                # Drain HP in danger zones
                if clash_ratio <= danger_left:
                    hp[0] = max(0.0, hp[0] - DRAIN_RATE * dt)
                elif clash_ratio >= danger_right:
                    hp[1] = max(0.0, hp[1] - DRAIN_RATE * dt)

                if hp[0] <= 0.0:
                    ko_winner = 1
                    stop_hum()
                    ctx.sounds.play("ko", volume=0.95)
                    particles.spawn_confetti(w // 2, h // 2, count=55)
                elif hp[1] <= 0.0:
                    ko_winner = 0
                    stop_hum()
                    ctx.sounds.play("ko", volume=0.95)
                    particles.spawn_confetti(w // 2, h // 2, count=55)

            any_beam = (firing[0] or firing[1]) and ko_winner is None
            if any_beam:
                if (not hum_playing) or (now - last_hum_t >= HUM_RETRIGGER_INTERVAL):
                    ctx.sounds.play("beam_hum", volume=0.35)
                    hum_playing = True
                    last_hum_t = now
            else:
                stop_hum()

            clash_x = int(left_bound + (right_bound - left_bound) * clash_ratio)
            clash_y = int((p_origins[0][1] + p_origins[1][1]) * 0.5)

            # Danger zone markers
            dl_x = int(left_bound + (right_bound - left_bound) * danger_left)
            dr_x = int(left_bound + (right_bound - left_bound) * danger_right)
            cv2.line(frame, (dl_x, int(h * 0.28)), (dl_x, h - 42), (40, 40, 170), 1, cv2.LINE_AA)
            cv2.line(frame, (dr_x, int(h * 0.28)), (dr_x, h - 42), (40, 40, 170), 1, cv2.LINE_AA)

            # Sparks at clash point
            if any_beam:
                spark_col = GOLD if abs(power[0] - power[1]) < 0.15 else (CYAN if power[0] > power[1] else MAGENTA)
                particles.spawn_sparks(clash_x, clash_y, count=4, color=spark_col)
            particles.update(dt)

            # Draw glowing energy beams
            def _beams_layer(layer: np.ndarray) -> None:
                if ko_winner is None:
                    t1 = int(6 + 24 * power[0]) if firing[0] else 0
                    t2 = int(6 + 24 * power[1]) if firing[1] else 0
                    if t1 > 0:
                        cv2.line(layer, p_origins[0], (clash_x, clash_y), CYAN, t1, cv2.LINE_AA)
                        cv2.line(layer, p_origins[0], (clash_x, clash_y), WHITE, max(2, t1 // 3), cv2.LINE_AA)
                    if t2 > 0:
                        cv2.line(layer, p_origins[1], (clash_x, clash_y), MAGENTA, t2, cv2.LINE_AA)
                        cv2.line(layer, p_origins[1], (clash_x, clash_y), WHITE, max(2, t2 // 3), cv2.LINE_AA)
                    if any_beam:
                        orb_r = int(20 + 26 * max(power[0], power[1]))
                        cv2.circle(layer, (clash_x, clash_y), orb_r, GOLD, -1, cv2.LINE_AA)
                        cv2.circle(layer, (clash_x, clash_y), max(8, orb_r // 2), WHITE, -1, cv2.LINE_AA)

            draw_glow_layer(frame, _beams_layer, blur=27, strength=1.0)
            particles.draw(frame)

            # Non-overlapping HUD panel at top
            hud_h = 128
            draw_panel(frame, 0, 0, w, hud_h, color=DARK_BG, alpha=0.76)
            bar_w = max(180, int(w * 0.34))
            # Row 1: health bars
            draw_health_bar(frame, 28, 30, bar_w, 22, hp[0] / 100.0, color=CYAN, align="left", label="P1 HEALTH")
            draw_health_bar(frame, w - 28 - bar_w, 30, bar_w, 22, hp[1] / 100.0, color=MAGENTA, align="right", label="P2 HEALTH")
            text_centered(frame, "POWER RAYS", 46, scale=0.82, color=GOLD, thickness=2)

            # Row 2: power meters
            draw_meter(frame, 28, 66, bar_w, 14, power[0], color=CYAN, label="P1 POWER")
            draw_meter(frame, w - 28 - bar_w, 66, bar_w, 14, power[1], color=MAGENTA, label="P2 POWER")

            # Row 3: instruction line strictly BELOW health bars & power meters
            text_centered(
                frame,
                "Show OPEN PALM to fire beam  |  SHAKE hand faster for more power!",
                118,
                scale=0.56,
                color=WHITE,
                thickness=1,
            )

            # KO banner
            if ko_winner is not None:
                winner_name = "P1" if ko_winner == 0 else "P2"
                winner_col = CYAN if ko_winner == 0 else MAGENTA
                draw_panel(frame, w // 2 - 240, h // 2 - 86, w // 2 + 240, h // 2 + 86, color=DARK_BG, alpha=0.88, border_color=ORANGE, border_thickness=3, radius=16)
                text_centered(frame, "K.O.!", h // 2 - 26, scale=1.9, color=RED, thickness=5)
                text_centered(frame, f"{winner_name} WINS!", h // 2 + 22, scale=1.2, color=winner_col, thickness=3)
                text_centered(frame, "Press SPACE for Rematch  |  R to Restart", h // 2 + 64, scale=0.60, color=MUTED_TEXT, thickness=1)

            footer_hint(frame, "R: Restart   SPACE: Rematch (after KO)   ESC: Menu   Q: Quit")
            show(ctx, frame)

            sig = ctx.poll_signal()
            if sig == QUIT:
                return QUIT
            if sig == BACK:
                return BACK

            if ctx.key_pressed("r") and (now - last_r_t) >= KEY_DEBOUNCE:
                last_r_t = now
                reset_match()
            elif ko_winner is not None and ctx.key_pressed(" ") and (now - last_space_t) >= KEY_DEBOUNCE:
                last_space_t = now
                reset_match()
    finally:
        stop_hum()
        hand_tracker.close()
