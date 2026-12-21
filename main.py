"""motion-arcade-cv launcher: Interactive webcam arcade menu for all 8 modes."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Callable

from core.app import BACK, QUIT, GameContext, footer_hint, open_context, show
from core.draw_utils import (
    CYAN,
    DARK_BG,
    GOLD,
    MAGENTA,
    MUTED_TEXT,
    NEON_GREEN,
    ORANGE,
    WHITE,
    draw_panel,
    put_text,
    text_centered,
)
from core.hand_tracker import DEFAULT_HAND_MODEL
from core.pose_tracker import DEFAULT_POSE_MODEL
from games import (
    air_draw,
    air_guitar,
    arcade_showcase,
    balloon_pop_race,
    drawing_alive,
    mirror_me,
    power_rays,
    temple_bell,
)

DOWNLOAD_CMD = "python scripts/download_models.py"


@dataclass(frozen=True)
class MenuItem:
    key: str
    title: str
    subtitle: str
    runner: Callable[[GameContext], str | None]
    color: tuple[int, int, int]
    needs_pose: bool = False
    needs_hand: bool = False


MENU_ITEMS: tuple[MenuItem, ...] = (
    MenuItem("1", "Temple Bell", "2P 30s bell ringing (hands + jump)", temple_bell.run, CYAN, needs_pose=True, needs_hand=True),
    MenuItem("2", "Power Rays", "2P open-palm energy beam clash", power_rays.run, MAGENTA, needs_hand=True),
    MenuItem("3", "Air Draw", "Neon fingertip painting & palm erase", air_draw.run, NEON_GREEN, needs_hand=True),
    MenuItem("4", "Drawing Alive", "Capture paper sketch into live sprite", drawing_alive.run, GOLD),
    MenuItem("5", "Balloon Pop Race", "2P rising balloon & bonus target race", balloon_pop_race.run, ORANGE, needs_hand=True),
    MenuItem("6", "Mirror Me", "Pose-copying challenge scored / 100", mirror_me.run, NEON_GREEN, needs_pose=True),
    MenuItem("7", "Air Guitar", "5 glowing strings + instant chord synth", air_guitar.run, CYAN, needs_hand=True),
    MenuItem("8", "Arcade Showcase", "Rotating 8-game party demo sampler", arcade_showcase.run, GOLD),
)


def _check_models(item: MenuItem) -> str | None:
    """Return an error message if a required .task model file is missing."""
    missing: list[str] = []
    if item.needs_pose and not DEFAULT_POSE_MODEL.exists():
        missing.append(str(DEFAULT_POSE_MODEL))
    if item.needs_hand and not DEFAULT_HAND_MODEL.exists():
        missing.append(str(DEFAULT_HAND_MODEL))
    if not missing:
        return None
    msg = (
        f"Missing required model file(s) for {item.title}: "
        + ", ".join(missing)
        + f"\nRun: {DOWNLOAD_CMD}"
    )
    print(f"\n[MODEL MISSING] {msg}\n", file=sys.stderr)
    return msg


def _draw_menu(frame, selected: int, toast_msg: str, toast_active: bool) -> None:
    h, w = frame.shape[:2]
    draw_panel(frame, 0, 0, w, h, color=(12, 12, 22), alpha=0.68)

    text_centered(frame, "MOTION-ARCADE-CV", 56, scale=1.35, color=GOLD, thickness=3)
    text_centered(frame, "Select a mode (1-8) or UP/DOWN + ENTER", 92, scale=0.62, color=MUTED_TEXT, thickness=1)

    grid_cols = 2
    card_w = min(460, (w - 110) // 2)
    card_h = 88
    gap_x = 28
    gap_y = 20
    start_x = (w - (grid_cols * card_w + gap_x)) // 2
    start_y = 122

    for idx, item in enumerate(MENU_ITEMS):
        col_idx = idx % grid_cols
        row_idx = idx // grid_cols
        x1 = start_x + col_idx * (card_w + gap_x)
        y1 = start_y + row_idx * (card_h + gap_y)
        x2 = x1 + card_w
        y2 = y1 + card_h

        is_sel = idx == selected
        border_col = item.color if is_sel else (85, 92, 118)
        draw_panel(
            frame,
            x1,
            y1,
            x2,
            y2,
            color=(32, 34, 52) if is_sel else DARK_BG,
            alpha=0.90 if is_sel else 0.72,
            border_color=border_col,
            border_thickness=3 if is_sel else 1,
            radius=12,
        )
        put_text(frame, f"[{item.key}] {item.title}", (x1 + 18, y1 + 36), scale=0.80, color=item.color, thickness=2)
        put_text(frame, item.subtitle, (x1 + 18, y1 + 66), scale=0.50, color=MUTED_TEXT, thickness=1)

        if item.needs_pose and not DEFAULT_POSE_MODEL.exists():
            put_text(frame, "POSE MODEL MISSING", (x2 - 172, y1 + 26), scale=0.42, color=ORANGE, thickness=1, shadow=False)

    if toast_active and toast_msg:
        draw_panel(frame, 48, h - 98, w - 48, h - 46, color=(45, 22, 18), alpha=0.92, border_color=ORANGE, border_thickness=2, radius=8)
        text_centered(frame, toast_msg, h - 66, scale=0.54, color=WHITE, thickness=1, shadow=False)

    footer_hint(frame, "1-8: Launch   ENTER: Play Selected   ESC / Q: Quit")


def main() -> int:
    if not DEFAULT_POSE_MODEL.exists():
        print(
            "[INFO] Pose model not found at models/pose_landmarker_lite.task.\n"
            f"       To enable pose-based games, run: {DOWNLOAD_CMD}"
        )

    try:
        ctx = open_context(camera_index=0, width=1280, height=720, fps=30.0)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    selected = 0
    toast_msg = ""
    toast_until = 0.0

    with ctx:
        while True:
            frame = ctx.read_frame(mirror=True)
            if frame is None:
                break

            now = time.perf_counter()
            _draw_menu(frame, selected, toast_msg, now < toast_until)
            show(ctx, frame, show_fps=True)

            sig = ctx.poll_signal()
            if sig in (BACK, QUIT):
                break

            chosen: MenuItem | None = None
            key = ctx.last_key
            if key in (ord("w"), ord("W"), 82):  # W / Up arrow
                selected = (selected - 2) % len(MENU_ITEMS)
            elif key in (ord("s"), ord("S"), 84):  # S / Down arrow
                selected = (selected + 2) % len(MENU_ITEMS)
            elif key in (ord("a"), ord("A"), 81):  # A / Left arrow
                selected = (selected - 1) % len(MENU_ITEMS)
            elif key in (ord("d"), ord("D"), 83):  # D / Right arrow
                selected = (selected + 1) % len(MENU_ITEMS)
            elif key in (13, 10):  # Enter
                chosen = MENU_ITEMS[selected]
            else:
                for idx, item in enumerate(MENU_ITEMS):
                    if ctx.key_pressed(item.key):
                        selected = idx
                        chosen = item
                        break

            if chosen is not None:
                err = _check_models(chosen)
                if err is not None:
                    toast_msg = f"Missing model for {chosen.title}! Run: {DOWNLOAD_CMD}"
                    toast_until = now + 4.0
                    continue

                outcome = chosen.runner(ctx)
                if outcome == QUIT:
                    break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
