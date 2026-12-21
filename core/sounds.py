"""Procedural Pygame/NumPy sound bank with graceful silent fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

SAMPLE_RATE = 44100


def _try_import_pygame():
    try:
        import pygame

        return pygame
    except Exception:
        return None


def _to_sound(pygame_mod, mono_wave: np.ndarray):
    """Convert a float32 [-1, 1] mono array into a stereo pygame.mixer.Sound."""
    clipped = np.clip(mono_wave, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    init = pygame_mod.mixer.get_init()
    if init is None:
        return None
    channels = init[2]
    if channels == 2:
        data = np.column_stack((pcm, pcm))
    else:
        data = pcm
    return pygame_mod.sndarray.make_sound(np.ascontiguousarray(data))


def _make_bell_ring() -> np.ndarray:
    duration = 0.65
    t = np.linspace(0.0, duration, int(SAMPLE_RATE * duration), endpoint=False, dtype=np.float32)
    env = np.exp(-5.2 * t)
    wave = (
        0.55 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 1760.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2637.0 * t)
    )
    return (wave * env * 0.65).astype(np.float32)


def _make_beam_hum() -> np.ndarray:
    duration = 0.45
    t = np.linspace(0.0, duration, int(SAMPLE_RATE * duration), endpoint=False, dtype=np.float32)
    # Smooth envelope to avoid clicks when re-triggered
    fade = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (duration - t) / 0.04)
    wobble = 1.0 + 0.18 * np.sin(2.0 * np.pi * 11.0 * t)
    wave = (
        0.45 * np.sin(2.0 * np.pi * 110.0 * t * wobble)
        + 0.30 * np.sin(2.0 * np.pi * 165.0 * t)
        + 0.18 * np.sin(2.0 * np.pi * 220.0 * t)
    )
    return (wave * fade * 0.45).astype(np.float32)


def _make_ko() -> np.ndarray:
    duration = 0.85
    t = np.linspace(0.0, duration, int(SAMPLE_RATE * duration), endpoint=False, dtype=np.float32)
    freq = np.linspace(420.0, 75.0, t.size, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-2.8 * t)
    rng = np.random.default_rng(42)
    noise = rng.uniform(-1.0, 1.0, t.size).astype(np.float32) * np.exp(-9.0 * t) * 0.28
    wave = 0.72 * np.sin(phase) * env + noise
    return (wave * 0.7).astype(np.float32)


def _make_pop() -> np.ndarray:
    duration = 0.14
    t = np.linspace(0.0, duration, int(SAMPLE_RATE * duration), endpoint=False, dtype=np.float32)
    freq = np.linspace(780.0, 160.0, t.size, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-28.0 * t)
    return (np.sin(phase) * env * 0.75).astype(np.float32)


def make_chord_wave(frequencies: Iterable[float], duration: float = 0.75) -> np.ndarray:
    """Synthesize a plucked guitar-like chord waveform as float32 mono samples."""
    freqs = [float(f) for f in frequencies if f > 0]
    n = max(1, int(SAMPLE_RATE * duration))
    if not freqs:
        return np.zeros(n, dtype=np.float32)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    wave = np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(freqs):
        # Slight strum offset across strings
        delay = idx * 0.014
        local_t = np.maximum(0.0, t - delay)
        active = (t >= delay).astype(np.float32)
        env = np.exp(-4.2 * local_t) * np.minimum(1.0, local_t / 0.008) * active
        string_wave = (
            0.60 * np.sin(2.0 * np.pi * f * local_t)
            + 0.28 * np.sin(2.0 * np.pi * 2.0 * f * local_t)
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * f * local_t)
        )
        wave += string_wave * env
    wave /= max(1.0, float(len(freqs)) * 0.65)
    return (np.clip(wave, -1.0, 1.0) * 0.7).astype(np.float32)


def _make_strum() -> np.ndarray:
    # Classic open G/C bright chord feel
    return make_chord_wave((196.0, 246.94, 293.66, 392.0), duration=0.55)


class SoundBank:
    """Manages optional .wav assets plus synthesized fallback tones."""

    REQUIRED_SOUNDS = ("bell_ring", "beam_hum", "ko", "pop", "strum")

    def __init__(self, assets_dir: Path | None = None, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._pygame = _try_import_pygame() if self.enabled else None
        self._sounds: dict[str, object] = {}
        self._channels: dict[str, object] = {}
        self._ready = False

        if self._pygame is None:
            return

        try:
            if self._pygame.mixer.get_init() is None:
                self._pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
            self._pygame.mixer.set_num_channels(16)
            self._ready = True
        except Exception:
            self._ready = False
            return

        synth_builders = {
            "bell_ring": _make_bell_ring,
            "beam_hum": _make_beam_hum,
            "ko": _make_ko,
            "pop": _make_pop,
            "strum": _make_strum,
        }

        for name, builder in synth_builders.items():
            sound = None
            if assets_dir is not None:
                wav_path = Path(assets_dir) / f"{name}.wav"
                if wav_path.exists():
                    try:
                        sound = self._pygame.mixer.Sound(str(wav_path))
                    except Exception:
                        sound = None
            if sound is None:
                try:
                    sound = _to_sound(self._pygame, builder())
                except Exception:
                    sound = None
            if sound is not None:
                self._sounds[name] = sound

    @property
    def ready(self) -> bool:
        return self._ready

    def register_chord(self, name: str, frequencies: Iterable[float], duration: float = 0.75) -> None:
        """Pre-generate and cache a synthesized chord buffer by name."""
        if not self._ready or self._pygame is None:
            return
        try:
            sound = _to_sound(self._pygame, make_chord_wave(frequencies, duration=duration))
            if sound is not None:
                self._sounds[name] = sound
        except Exception:
            pass

    def play(self, name: str, loops: int = 0, volume: float = 1.0) -> None:
        """Play a sound by name without ever raising on missing audio devices."""
        if not self.enabled or not self._ready:
            return
        sound = self._sounds.get(name)
        if sound is None:
            return
        try:
            sound.set_volume(max(0.0, min(1.0, float(volume))))
            ch = sound.play(loops=loops)
            if ch is not None:
                self._channels[name] = ch
        except Exception:
            pass

    def stop(self, name: str | None = None) -> None:
        """Stop one named sound or all sounds."""
        if not self._ready:
            return
        try:
            if name is None:
                self._pygame.mixer.stop()
                self._channels.clear()
                return
            ch = self._channels.pop(name, None)
            if ch is not None:
                ch.stop()
            sound = self._sounds.get(name)
            if sound is not None:
                sound.stop()
        except Exception:
            pass

    def is_playing(self, name: str) -> bool:
        if not self._ready:
            return False
        ch = self._channels.get(name)
        if ch is None:
            return False
        try:
            return bool(ch.get_busy())
        except Exception:
            return False

    def close(self) -> None:
        self.stop()
        self._sounds.clear()
        self._channels.clear()
