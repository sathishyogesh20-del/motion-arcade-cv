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
