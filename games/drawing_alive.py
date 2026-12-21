"""Drawing Alive: Capture a marker sketch on white paper and animate it live."""

from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field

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
    draw_panel,
    put_text,
    text_centered,
)
from core.particles import ParticleSystem

KEY_DEBOUNCE = 0.35
MAX_SPRITES = 14
SPRITE_MAX_DIM = 150

TRAIL_COLORS = (CYAN, MAGENTA, GOLD, NEON_GREEN, ORANGE)


@dataclass
class LivingSprite:
    image: np.ndarray        # BGR sprite cropped to sketch
    mask: np.ndarray         # uint8 [0..255] alpha mask
    x: float
    y: float
    vx: float
    vy: float
    phase: float
    bob_amp: float
    color: tuple[int, int, int]
    trail: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=18))

    @property
    def w(self) -> int:
        return self.image.shape[1]

    @property
    def h(self) -> int:
        return self.image.shape[0]


def _extract_sketch_sprite(roi: np.ndarray, target_size: int = SPRITE_MAX_DIM) -> tuple[np.ndarray, np.ndarray] | None:
    """Segment a dark marker drawing on white paper and return (sprite_bgr, alpha_mask)."""
    if roi is None or roi.size == 0:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold handles uneven room lighting across paper
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        12,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.dilate(cleaned, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= 80.0]
    if not valid:
        return None

    # Compute bounding box over all meaningful ink strokes
    xs, ys, x2s, y2s = [], [], [], []
    for c in valid:
        bx, by, bw, bh = cv2.boundingRect(c)
        xs.append(bx)
        ys.append(by)
        x2s.append(bx + bw)
        y2s.append(by + bh)

    x1 = max(0, min(xs) - 6)
    y1 = max(0, min(ys) - 6)
    x2 = min(roi.shape[1], max(x2s) + 6)
    y2 = min(roi.shape[0], max(y2s) + 6)
    if x2 - x1 < 18 or y2 - y1 < 18:
        return None

    crop_mask = cleaned[y1:y2, x1:x2]
    crop_bgr = roi[y1:y2, x1:x2].copy()

    # Tint the ink strokes with a vivid neon outline/fill feel while keeping white bg gone
    tint = np.array(random.choice(TRAIL_COLORS), dtype=np.float32)
    ink = crop_mask > 0
    if not np.any(ink):
        return None
    crop_bgr[ink] = np.clip(crop_bgr[ink].astype(np.float32) * 0.25 + tint * 0.75, 0, 255).astype(np.uint8)

    # Normalize sprite size preserving aspect ratio
    ch, cw = crop_mask.shape[:2]
    scale = float(target_size) / float(max(ch, cw))
    nw = max(24, int(round(cw * scale)))
    nh = max(24, int(round(ch * scale)))

    sprite_bgr = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    sprite_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_AREA)
    return sprite_bgr, sprite_mask


def _blend_sprite(frame: np.ndarray, sprite: LivingSprite, draw_y: float) -> None:
    fh, fw = frame.shape[:2]
    sw, sh = sprite.w, sprite.h
    x1 = int(round(sprite.x - sw * 0.5))
    y1 = int(round(draw_y - sh * 0.5))
    x2 = x1 + sw
    y2 = y1 + sh

    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(fw, x2), min(fh, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return

    sx1, sy1 = cx1 - x1, cy1 - y1
    sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

    roi = frame[cy1:cy2, cx1:cx2]
    fg = sprite.image[sy1:sy2, sx1:sx2]
    alpha = (sprite.mask[sy1:sy2, sx1:sx2].astype(np.float32) / 255.0)[..., None]

    blended = fg.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    frame[cy1:cy2, cx1:cx2] = blended.astype(np.uint8)


def run(ctx: GameContext, max_duration: float | None = None, skip_countdown: bool = False) -> str | None:
    """Run the Drawing Alive sketch-capture animation mode."""
    sprites: list[LivingSprite] = []
    particles = ParticleSystem(max_particles=300)

    status_msg = "Hold a black marker sketch on white paper inside the box"
    status_color = WHITE
    status_until = 0.0

    last_frame_t = time.perf_counter()
    showcase_start = last_frame_t
    last_space_t = -10.0
    last_r_t = -10.0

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
        box_w = min(440, int(w * 0.42))
        box_h = min(320, int(h * 0.46))
        bx1 = (w - box_w) // 2
        by1 = (h - box_h) // 2
        bx2 = bx1 + box_w
        by2 = by1 + box_h

        # Capture ROI BEFORE drawing UI boxes over it
        clean_roi = frame[by1:by2, bx1:bx2].copy()

        # Subtle background dimming
        draw_panel(frame, 0, 0, w, h, color=(14, 14, 24), alpha=0.22)

        # Update & draw bouncing/floating sprites with trails
        particles.update(dt)
        for s in sprites:
            if dt > 0.0:
                s.x += s.vx * dt
                s.y += s.vy * dt
                s.phase += dt * 3.8
                half_w = s.w * 0.5
                half_h = s.h * 0.5
                if s.x - half_w < 12:
                    s.x = 12 + half_w
                    s.vx = abs(s.vx)
                elif s.x + half_w > w - 12:
                    s.x = w - 12 - half_w
                    s.vx = -abs(s.vx)
                if s.y - half_h < 78:
                    s.y = 78 + half_h
                    s.vy = abs(s.vy)
                elif s.y + half_h > h - 46:
                    s.y = h - 46 - half_h
                    s.vy = -abs(s.vy)

            draw_y = s.y + math.sin(s.phase) * s.bob_amp
            s.trail.append((int(s.x), int(draw_y)))

            pts = list(s.trail)
            for i in range(1, len(pts)):
                ratio = i / max(1, len(pts))
                tcol = (
                    int(s.color[0] * ratio),
                    int(s.color[1] * ratio),
                    int(s.color[2] * ratio),
                )
                cv2.line(frame, pts[i - 1], pts[i], tcol, max(1, int(ratio * 7)), cv2.LINE_AA)

            _blend_sprite(frame, s, draw_y)

        particles.draw(frame)

        # Paper capture box
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), GOLD, 3, cv2.LINE_AA)
        corner = 26
        for (cx, cy, dx, dy) in (
            (bx1, by1, 1, 1),
            (bx2, by1, -1, 1),
            (bx1, by2, 1, -1),
            (bx2, by2, -1, -1),
        ):
            cv2.line(frame, (cx, cy), (cx + dx * corner, cy), WHITE, 5, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * corner), WHITE, 5, cv2.LINE_AA)

        # Header HUD
        draw_panel(frame, 0, 0, w, 72, color=DARK_BG, alpha=0.76)
        text_centered(frame, "DRAWING ALIVE", 30, scale=0.88, color=GOLD, thickness=2)
        active_msg = status_msg if now < status_until else "Hold black marker sketch on white paper inside box  ->  Press SPACE"
        active_col = status_color if now < status_until else MUTED_TEXT
        text_centered(frame, active_msg, 58, scale=0.56, color=active_col, thickness=1)
        put_text(frame, f"SPRITES: {len(sprites)}", (22, 42), scale=0.62, color=CYAN, thickness=2)

        footer_hint(frame, "SPACE: Capture Sketch   R: Clear Sprites   ESC: Menu   Q: Quit")
        show(ctx, frame)

        sig = ctx.poll_signal()
        if sig == QUIT:
            return QUIT
        if sig == BACK:
            return BACK

        if ctx.key_pressed(" ") and (now - last_space_t) >= KEY_DEBOUNCE:
            last_space_t = now
            extracted = _extract_sketch_sprite(clean_roi)
            if extracted is None:
                status_msg = "No clear sketch found! Try thicker black marker on white paper."
                status_color = ORANGE
                status_until = now + 2.4
            else:
                sbgr, smask = extracted
                if len(sprites) >= MAX_SPRITES:
                    sprites.pop(0)
                angle = random.uniform(0.0, math.tau)
                speed = random.uniform(110.0, 210.0)
                col = random.choice(TRAIL_COLORS)
                sprites.append(
                    LivingSprite(
                        image=sbgr,
                        mask=smask,
                        x=float(w // 2),
                        y=float(h // 2),
                        vx=math.cos(angle) * speed,
                        vy=math.sin(angle) * speed,
                        phase=random.uniform(0.0, math.tau),
                        bob_amp=random.uniform(6.0, 14.0),
                        color=col,
                    )
                )
                particles.spawn_confetti(w // 2, h // 2, count=30)
                ctx.sounds.play("pop", volume=0.8)
                status_msg = "Sketch brought to life!"
                status_color = NEON_GREEN
                status_until = now + 1.8
        elif ctx.key_pressed("r") and (now - last_r_t) >= KEY_DEBOUNCE:
            last_r_t = now
            sprites.clear()
            particles.clear()
            status_msg = "Cleared all sprites."
            status_color = CYAN
            status_until = now + 1.5
