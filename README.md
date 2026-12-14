# VoxCPM2 Local Voice Studio

A clean, local-only voice cloning & multilingual text-to-speech studio powered by **[OpenBMB/VoxCPM2](https://modelscope.cn/models/OpenBMB/VoxCPM2)** (48 kHz audio, 30+ languages including Burmese/Myanmar, Apache 2.0).

---

## 1-Click Setup (Windows & Mac)

No need to install Python or `ffmpeg` beforehand — the launchers install everything automatically into a local `.venv` folder.

### Windows PC
1. Download or clone this folder.
2. Double-click **`Start-Windows.bat`**.
3. Wait for the one-time setup to finish — your browser will open automatically at **http://127.0.0.1:7860**.

### macOS (Apple Silicon M1–M4)
1. Download or clone this folder.
2. **Right-click → Open** on **`Start-Mac.command`** *(first time only, to allow unsigned scripts)*.
   *(If macOS says it isn't executable, open Terminal in the folder and run `chmod +x Start-Mac.command` once.)*
3. Wait for the one-time setup to finish — your browser will open automatically at **http://127.0.0.1:7860**.

> **First generation note:** The first time you click **Generate Speech**, VoxCPM2 downloads its model weights (~5 GB) once and caches them locally. Every run after that stays loaded in memory.

---

## Hardware Guide

| System | Experience |
| :--- | :--- |
| **Windows + NVIDIA GPU (8 GB+ VRAM)** | Fast (GPU accelerated via CUDA) |
| **Apple Silicon Mac (M1–M4, 16 GB+ RAM)** | Good (GPU accelerated via Apple MPS) |
| **Windows with < 7 GB VRAM or CPU only (16 GB+ RAM)** | Automatically falls back to CPU (works, ~5–15× slower) |

*(Power users on a 6 GB NVIDIA GPU who want to force GPU mode can set `VOXCPM_DEVICE=cuda` before launching.)*

---

## CLI Usage (Optional)

You can also run voice cloning directly from the terminal using [clone_voice.py](file:///c:/Users/Emilia/Desktop/Development/Learning/voiceclone/clone_voice.py):

```powershell
# Natural voice cloning
.\.venv\Scripts\python.exe clone_voice.py --ref "samples\voice.m4a" --cfg 1.8 --text "Hello world!" --output "out.wav"

# Ultimate cloning (reference audio + exact transcript)
.\.venv\Scripts\python.exe clone_voice.py --ref "samples\voice.m4a" --ref-text "Exact words in clip" --text "Hello world!" --output "out.wav"
```
