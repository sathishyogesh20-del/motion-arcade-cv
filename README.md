# motion-arcade-cv

A local webcam motion-gaming arcade built with **OpenCV**, **MediaPipe Tasks** (`0.10.30+` / `1.x`, Python 3.13 compatible — zero legacy `mp.solutions` imports), **NumPy**, and **Pygame**.

## Games Included (8 Modes)

| # | Game | Players | Controls / Tracking | Highlights |
|---|------|---------|---------------------|------------|
| 1 | **Temple Bell** | 2P | Hand fingertips (`index`, `middle`) + jump detection (`PoseTracker`) | 30s round, `x1`–`x8` combo window, confetti & synthesized bell ring |
| 2 | **Power Rays** | 2P | Open palm + hand shake speed (`HandTracker`) | Beam clash, danger-zone HP drain, `K.O.!` banner, non-overlapping HUD |
| 3 | **Air Draw** | 1P | Index fingertip draw, pinch pause, open palm erase | Persistent neon canvas, top color palette (`1`–`6` or hover) |
| 4 | **Drawing Alive** | 1P | Paper capture box + `SPACE` | Adaptive thresholding, white background removal, animated bouncing sprites with trails |
| 5 | **Balloon Pop Race** | 2P | Fingertip & wrist collisions | Rising P1/P2 balloons + gold `+3` bonus targets, pop SFX, winner banner |
| 6 | **Mirror Me** | 1P | Full-body angle matching (`PoseTracker`) | Distance-invariant joint-angle score `/100`, `"PERFECT MIRROR!"` badge |
| 7 | **Air Guitar** | 1P | Left hand chord fret (`1`–`5`) + right hand strum | 5 glowing vibrating strings, pre-generated NumPy/Pygame chord buffers |
| 8 | **Arcade Showcase** | 1P–2P | Automatic cycling sampler | Rotates through games with 12s highlights |

## Windows PowerShell + Python 3.13 Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Download MediaPipe task models into models/
python scripts/download_models.py

# 4. Launch the arcade menu
python main.py
```

## Model Download

`models/*.task` files are git-ignored. Run:

```powershell
python scripts/download_models.py
```

To force a fresh download:

```powershell
python scripts/download_models.py --force
```

If automatic download fails, `scripts/download_models.py` prints a fallback PowerShell `Invoke-WebRequest` command:

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task" -OutFile "models\pose_landmarker_lite.task"
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
```

## Controls Cheat Sheet

- **`1`–`8`**: Launch a game from the menu
- **`W/A/S/D` or Arrow Keys + `ENTER`**: Navigate and start from menu
- **`R`**: Restart current game / clear canvas or sprites (debounced)
- **`SPACE`**: Rematch after finish/KO, or capture sketch in **Drawing Alive**
- **`N`**: Next pose in **Mirror Me**
- **`1`–`5` / `1`–`6`**: Select chords (**Air Guitar**) or brush color (**Air Draw**)
- **`ESC`**: Return to the main menu
- **`Q` or Window Close (`X`)**: Quit cleanly

## Troubleshooting

### `AttributeError: module 'mediapipe' has no attribute 'solutions'`
MediaPipe `0.10.30+` / `1.x` removed the legacy `solutions` namespace on newer Python builds (including Python 3.13). This repository uses the **MediaPipe Tasks API** (`mediapipe.tasks.python.vision.HandLandmarker` and `PoseLandmarker`) exclusively. Make sure you are running `python main.py` from this repository and that `models/*.task` files are downloaded via `python scripts/download_models.py`.

### Webcam fails to open
- Check **Windows Settings → Privacy & security → Camera** and allow desktop apps access.
- Close Zoom, Teams, Discord, OBS, or browser tabs currently holding the camera.
- Verify the camera index in `main.py` (`open_context(camera_index=0)`).

### No audio output
- Ensure a default playback device is selected in Windows Sound settings.
- `core/sounds.py` synthesizes fallback Pygame/NumPy tones (`bell_ring`, `beam_hum`, `ko`, `pop`, `strum`) automatically when no `.wav` files are present, and fails silently if no audio device is available so games never crash.
