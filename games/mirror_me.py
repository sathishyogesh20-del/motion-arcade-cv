"""Mirror Me: Pose-copying rounds scored by distance-invariant joint angles."""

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
    MUTED_TEXT,
    NEON_GREEN,
    ORANGE,
    WHITE,
    draw_meter,
    draw_panel,
    put_text,
    text_centered,
)
from core.particles import ParticleSystem
from core.pose_tracker import PoseResult, PoseTracker, draw_pose_skeleton

ROUND_DURATION = 9.0
KEY_DEBOUNCE = 0.35
PERFECT_THRESHOLD = 88.0


@dataclass(frozen=True)
class TargetPose:
    name: str
    hint: str
    # Target angles in degrees for (L_elbow, R_elbow, L_shoulder, R_shoulder)
    angles: tuple[float, float, float, float]
    # Stylized normalized preview joints for stick-figure diagram
    joints: dict[str, tuple[float, float]]


TARGETS: tuple[TargetPose, ...] = (
    TargetPose(
        name="SUPERHERO T-POSE",
        hint="Arms straight out to the sides!",
        angles=(172.0, 172.0, 92.0, 92.0),
        joints={
            "ls": (-0.25, -0.25), "rs": (0.25, -0.25),
            "le": (-0.55, -0.25), "re": (0.55, -0.25),
            "lw": (-0.85, -0.25), "rw": (0.85, -0.25),
            "lh": (-0.18, 0.25), "rh": (0.18, 0.25),
        },
    ),
    TargetPose(
        name="VICTORY Y-POSE",
        hint="Raise both arms high into a big Y!",
        angles=(168.0, 168.0, 145.0, 145.0),
        joints={
            "ls": (-0.25, -0.22), "rs": (0.25, -0.22),
            "le": (-0.48, -0.52), "re": (0.48, -0.52),
            "lw": (-0.70, -0.82), "rw": (0.70, -0.82),
            "lh": (-0.18, 0.26), "rh": (0.18, 0.26),
        },
    ),
    TargetPose(
        name="POWER FLEX",
        hint="Bend both elbows up like a champion!",
        angles=(82.0, 82.0, 90.0, 90.0),
        joints={
            "ls": (-0.25, -0.22), "rs": (0.25, -0.22),
            "le": (-0.58, -0.22), "re": (0.58, -0.22),
            "lw": (-0.58, -0.62), "rw": (0.58, -0.62),
            "lh": (-0.18, 0.26), "rh": (0.18, 0.26),
        },
    ),
    TargetPose(
        name="DISC JOCKEY WAVE",
        hint="Left arm high, right arm bent low!",
        angles=(165.0, 95.0, 140.0, 48.0),
        joints={
            "ls": (-0.25, -0.22), "rs": (0.25, -0.22),
            "le": (-0.50, -0.52), "re": (0.52, -0.02),
            "lw": (-0.72, -0.80), "rw": (0.72, -0.24),
            "lh": (-0.18, 0.26), "rh": (0.18, 0.26),
        },
    ),
)


def _joint_angle_deg(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    """Compute angle ABC in degrees (distance- and scale-invariant)."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    cos_ang = (v1x * v2x + v1y * v2y) / (n1 * n2)
    cos_ang = max(-1.0, min(1.0, cos_ang))
    return math.degrees(math.acos(cos_ang))


def _score_pose(body: PoseResult, target: TargetPose) -> float:
    """Return similarity score in [0, 100] comparing key arm angles."""
    ls = body.norm_point(11)
    rs = body.norm_point(12)
    le = body.norm_point(13)
    re = body.norm_point(14)
    lw = body.norm_point(15)
    rw = body.norm_point(16)
    lh = body.norm_point(23)
    rh = body.norm_point(24)

    measured = (
        _joint_angle_deg(ls, le, lw),   # Left elbow
        _joint_angle_deg(rs, re, rw),   # Right elbow
        _joint_angle_deg(lh, ls, le),   # Left shoulder
        _joint_angle_deg(rh, rs, re),   # Right shoulder
    )
    diffs = [abs(m - t) for m, t in zip(measured, target.angles)]
    avg_diff = sum(diffs) / float(len(diffs))
    # 0 deg diff -> 100, 65+ deg avg diff -> 0
    return max(0.0, min(100.0, 100.0 * (1.0 - avg_diff / 65.0)))


def _draw_target_card(frame: np.ndarray, target: TargetPose, x1: int, y1: int, size: int) -> None:
    x2, y2 = x1 + size, y1 + size
    draw_panel(frame, x1, y1, x2, y2, color=DARK_BG, alpha=0.82, border_color=CYAN, border_thickness=2, radius=12)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2 + 12
    scale = size * 0.36

    def pt(key: str) -> tuple[int, int]:
        jx, jy = target.joints[key]
        return (int(cx + jx * scale), int(cy + jy * scale))

    # Head
    cv2.circle(frame, (cx, int(cy - 0.56 * scale)), max(8, int(size * 0.085)), GOLD, 2, cv2.LINE_AA)
    # Torso & limbs
    for a, b in (
        ("ls", "rs"), ("ls", "lh"), ("rs", "rh"), ("lh", "rh"),
        ("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw"),
    ):
        cv2.line(frame, pt(a), pt(b), NEON_GREEN, 4, cv2.LINE_AA)
    for k in target.joints:
        cv2.circle(frame, pt(k), 5, WHITE, -1, cv2.LINE_AA)

    text_centered(frame, "COPY ME", y1 + 24, scale=0.55, color=CYAN, thickness=2, x_center=cx)


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Mirror Me pose-copying game loop."""
    if not skip_countdown:
        if not countdown(ctx, seconds=3, title="MIRROR ME"):
            return BACK

    pose_tracker = PoseTracker(num_poses=1)
    particles = ParticleSystem(max_particles=320)

    target_idx = 0
    round_start = time.perf_counter()
    showcase_start = round_start
    last_frame_t = round_start
    smooth_score = 0.0
    best_score = 0.0
    perfect_celebrated = False
    total_points = 0
    last_r_t = -10.0

    def next_pose() -> None:
        nonlocal target_idx, round_start, smooth_score, best_score, perfect_celebrated
        target_idx = (target_idx + 1) % len(TARGETS)
        round_start = time.perf_counter()
        smooth_score = 0.0
        best_score = 0.0
        perfect_celebrated = False

    def reset_game() -> None:
        nonlocal target_idx, total_points
        target_idx = 0
        total_points = 0
        particles.clear()
        next_pose()
        target_idx = 0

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
            target = TARGETS[target_idx]
            elapsed = now - round_start
            remaining = max(0.0, ROUND_DURATION - elapsed)
            if remaining <= 0.0:
                total_points += int(round(best_score))
                next_pose()
                target = TARGETS[target_idx]
                remaining = ROUND_DURATION

            draw_panel(frame, 0, 0, w, h, color=(12, 12, 24), alpha=0.22)

            bodies = pose_tracker.detect(frame)
            raw_score = 0.0
            if bodies:
                body = bodies[0]
                draw_pose_skeleton(frame, body, line_color=NEON_GREEN, joint_color=WHITE, thickness=3)
                raw_score = _score_pose(body, target)
            smooth_score = smooth_score * 0.8 + raw_score * 0.2
            best_score = max(best_score, smooth_score)

            if smooth_score >= PERFECT_THRESHOLD and not perfect_celebrated:
                perfect_celebrated = True
                total_points += 50
                particles.spawn_confetti(w // 2, h // 2, count=42)
                ctx.sounds.play("bell_ring", volume=0.75)

            particles.update(dt)
            particles.draw(frame)

            # Header HUD
            draw_panel(frame, 0, 0, w, 82, color=DARK_BG, alpha=0.78)
            text_centered(frame, f"MIRROR ME  -  {target.name}", 32, scale=0.82, color=GOLD, thickness=2)
            text_centered(frame, target.hint, 62, scale=0.58, color=MUTED_TEXT, thickness=1)
            put_text(frame, f"TOTAL: {total_points}", (24, 46), scale=0.68, color=CYAN, thickness=2)
            put_text(frame, f"{int(math.ceil(remaining))}s", (w - 150, 48), scale=0.88, color=WHITE, thickness=2)

            # Target diagram card on right
            card_size = min(220, int(h * 0.34))
            _draw_target_card(frame, target, w - card_size - 24, 98, card_size)

            # Similarity score meter
            score_col = NEON_GREEN if smooth_score >= PERFECT_THRESHOLD else (GOLD if smooth_score >= 60 else ORANGE)
            put_text(frame, f"MATCH: {int(round(smooth_score))}/100", (24, 126), scale=0.88, color=score_col, thickness=2)
            draw_meter(frame, 24, 140, 260, 18, smooth_score / 100.0, color=score_col)

            if smooth_score >= PERFECT_THRESHOLD:
                draw_panel(frame, w // 2 - 200, h // 2 - 42, w // 2 + 200, h // 2 + 34, color=DARK_BG, alpha=0.84, border_color=NEON_GREEN, border_thickness=3, radius=14)
                text_centered(frame, "PERFECT MIRROR!", h // 2 + 8, scale=1.18, color=NEON_GREEN, thickness=3)

            footer_hint(frame, "Copy the pose!   N: Next Pose   R: Restart   ESC: Menu   Q: Quit")
            show(ctx, frame)

            sig = ctx.poll_signal()
            if sig == QUIT:
                return QUIT
            if sig == BACK:
                return BACK

            if ctx.key_pressed("r") and (now - last_r_t) >= KEY_DEBOUNCE:
                last_r_t = now
                reset_game()
            elif ctx.key_pressed("n") and (now - last_r_t) >= KEY_DEBOUNCE:
                last_r_t = now
                next_pose()
    finally:
        pose_tracker.close()
