"""Arcade Showcase: Rotating party/demo sampler cycling across all arcade modes."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from core.app import BACK, QUIT, GameContext, footer_hint, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MUTED_TEXT,
    NEON_GREEN,
    WHITE,
    draw_panel,
    text_centered,
)
from core.pose_tracker import DEFAULT_POSE_MODEL
from games import (
    air_draw,
    air_guitar,
    balloon_pop_race,
    drawing_alive,
    mirror_me,
    power_rays,
    temple_bell,
)

DEMO_SECONDS = 12.0

SHOWCASE_MODES: list[tuple[str, Callable[..., str | None], bool]] = [
    ("TEMPLE BELL", temple_bell.run, True),
    ("POWER RAYS", power_rays.run, False),
    ("AIR DRAW", air_draw.run, False),
    ("DRAWING ALIVE", drawing_alive.run, False),
    ("BALLOON POP RACE", balloon_pop_race.run, False),
    ("MIRROR ME", mirror_me.run, True),
    ("AIR GUITAR", air_guitar.run, False),
]


def _interstitial(ctx: GameContext, title: str, subtitle: str, seconds: float = 2.0) -> str | None:
    start = time.perf_counter()
    while (time.perf_counter() - start) < seconds:
        frame = ctx.read_frame(mirror=True)
        if frame is None:
            return BACK
        h, w = frame.shape[:2]
        draw_panel(frame, 0, 0, w, h, color=DARK_BG, alpha=0.68)
        text_centered(frame, "ARCADE SHOWCASE", int(h * 0.36), scale=0.95, color=CYAN, thickness=2)
        text_centered(frame, title, int(h * 0.50), scale=1.7, color=GOLD, thickness=4)
        text_centered(frame, subtitle, int(h * 0.60), scale=0.72, color=MUTED_TEXT, thickness=1)
        footer_hint(frame, "ESC: Menu   Q: Quit")
        show(ctx, frame, show_fps=False)
        sig = ctx.poll_signal()
        if sig in (BACK, QUIT):
            return sig
    return None


def run(ctx: GameContext) -> str | None:
    """Cycle through available arcade modes automatically or jump by number key."""
    idx = 0
    pose_ready = DEFAULT_POSE_MODEL.exists()

    while True:
        name, runner, needs_pose = SHOWCASE_MODES[idx]
        if needs_pose and not pose_ready:
            res = _interstitial(ctx, name, "Skipped (pose model missing - run download_models.py)", seconds=1.8)
            if res in (BACK, QUIT):
                return res
            idx = (idx + 1) % len(SHOWCASE_MODES)
            continue

        # Brief selection/banner screen
        res = _interstitial(ctx, f"NEXT: {name}", f"Playing {int(DEMO_SECONDS)}s highlight...", seconds=1.8)
        if res in (BACK, QUIT):
            return res

        try:
            outcome = runner(ctx, max_duration=DEMO_SECONDS, skip_countdown=True)
        except FileNotFoundError as exc:
            # Gracefully skip if a .task model file is missing
            err_res = _interstitial(ctx, f"SKIPPED: {name}", str(exc).splitlines()[0], seconds=2.2)
            if err_res in (BACK, QUIT):
                return err_res
            idx = (idx + 1) % len(SHOWCASE_MODES)
            continue

        if outcome == QUIT:
            return QUIT
        if outcome == BACK:
            # Return cleanly to main menu
            return BACK

        idx = (idx + 1) % len(SHOWCASE_MODES)
