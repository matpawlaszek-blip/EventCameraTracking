# EventCameraTracking

Real-time event-camera hand tracking, multi-person human pose estimation (**MoveEnet** on **EROS**), 1v1 Duel player-ownership resolution, low-latency TCP streaming (**EVS2** protocol for Unity / EventSlash), and an interactive OpenCV visual debugging & profiling suite built on **Prophesee Metavision SDK** and **PyTorch**.

---

## Highlights

- **60 FPS Hybrid Hand & Pose Tracking** — Combines Metavision hardware-accelerated event denoising (`ActivityNoiseFilterAlgorithm`) and sparse optical flow (`SparseOpticalFlowAlgorithm`) with asynchronous 13-keypoint **MoveEnet** skeletal pose estimation.
- **Solo / Co-op Mode (1–4 People)** — `SoloMultiBodyTracker` dynamically segments and tracks up to 4 people simultaneously, running independent per-person MoveEnet ROIs and scaling hand-cluster limits automatically.
- **1v1 Duel Mode (2 Players / up to 4 Hands)** — `DuelArenaTracker` resolves cross-arena hand ownership using 16 px shoulder-geodesic distance maps, 8-connected arm-silhouette linkage, log-likelihood ratio (LLR) track locking, adaptive contrast normalization, and acyclic MoveEnet shoulder/torso priors.
- **Lock-Free SharedMemory Multiprocessing** — `MoveEnetAdapter` offloads EROS surface updates and TorchScript MoveEnet inference to a dedicated OS process (`MoveEnetProcess`) via an 8-slot lock-free event ring buffer and double-buffered skeleton SharedMemory (zero Python GIL stalls, zero Windows Pipe deadlocks).
- **60 FPS Kinematic Limb Refinement** — `KinematicLimbRefiner` fuses ~45–55 Hz MoveEnet semantic pose priors with 60 FPS live event silhouettes and optical-flow hand clusters using 2D torso-box posture memory, 3-tier wrist fusion, vectorized 2-bone analytical arm IK, and clamped One-Euro filtering.
- **Interactive Debug Tracking Suite** — `debug_tracking.py` (`start_debug_tracking.bat`) provides 10 toggleable visual overlays, live threshold trackbars, a hover pixel/cell/geodesic cursor inspector, PNG+JSON snapshots, JSONL telemetry logging, MP4/AVI video recording, headless profiling, and optional Unity TCP mirroring.
- **Unity-Ready Binary TCP Stream (`EVS2`)** — `event_stream_server.py` streams mirrored bottom-up RGB frames, a `32×24` motion grid, and normalized hand clusters `(u, v, vu, vv, intensity, player_id)` over `127.0.0.1:5055` with automatic live-camera reconnection and RAW playback fallback.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    SRC["Event Source (Live Metavision / SilkyEvCam or .raw)"] --> FLT["ActivityNoiseFilter + Event Storm Cap"]
    FLT --> FLOW["SparseOpticalFlow (FastObjects Preset)"]
    FLOW --> CELL["8x8 Cell Grid (fill, thick5, fast5, sway filter)"]

    CELL --> SOLO["SoloMultiBodyTracker (1-4 people)"]
    CELL --> DUEL["DuelArenaTracker (1v1 geodesics + LLR tracks)"]

    FLT -->|"Lock-Free SHM Ring"| WORKER["MoveEnetProcess (EROS ~320x240 + TorchScript CNN)"]
    SOLO -->|"16px-Quantized ROIs"| WORKER
    DUEL -->|"16px-Quantized ROIs"| WORKER
    WORKER -->|"Double-Buffered SHM 13-Keypoint Priors"| DUEL
    WORKER -->|"Double-Buffered SHM 13-Keypoint Priors"| IK["KinematicLimbRefiner (60 FPS Wrist Fusion + 2-Bone IK + One-Euro)"]

    SOLO -->|"Hand Clusters"| IK
    DUEL -->|"Hand Clusters"| IK
    IK -->|"Rendered RGB + Motion Grid + Clusters"| SRV["event_stream_server.py (EVS2 TCP 127.0.0.1:5055)"]
    IK -->|"Debug State + Overlays"| DBG["debug_tracking.py (OpenCV GUI / Telemetry / Video / Unity Mirror)"]
```

### Tracker Backends (`--tracker`)

| Backend | Description |
| :--- | :--- |
| `flow` *(default)* | Primary 60 FPS optical-flow + event-density hand-cluster detector (`MetavisionHandTracker`). Runs MoveEnet asynchronously in a separate process for skeleton rendering and (in 1v1 Duel mode) `skeleton_assist` player-ownership priors. |
| `movenet` | Synchronous MoveEnet wrist-velocity tracker. Runs `_MoveEnetCore` in-process and converts tracked left/right wrist keypoints (`7: handR`, `8: handL`) directly into normalized hand clusters when wrist speed exceeds `min_speed`. |

### Tracking Modes

- **Solo / Co-op (`duel_mode=False`, `--mode raw` or `--mode live`)** — Tracks 1–4 people (`SoloMultiBodyTracker`), filters whole-body sway per contiguous torso run, and emits hand clusters with `player_id = 0` (in `flow` mode; person ID in `movenet` mode). Skeleton overlay uses Cyan, Emerald, Gold, and Magenta palettes per person.
- **1v1 Duel (`--mode duel` or `--duel-mode 1`)** — Tracks two players (`P1` Cyan, `P2` Orange-Gold) with up to 4 simultaneous hands (`max_hands` locked to `4`). In `--mode duel`, opens a live event camera if connected and automatically falls back to the configured `.raw` file if unavailable.

---

## Repository Structure

```text
EventCameraTracking/
├── event_stream_server.py      # Production EVS2 TCP server, MetavisionHandTracker, DuelArenaTracker, SoloMultiBodyTracker
├── movenet_adapter.py          # MoveEnetAdapter, ErosSurface, _MoveEnetCore, lock-free SHM worker, KinematicLimbRefiner, OneEuro2D
├── debug_tracking.py           # Interactive OpenCV debug visualizer, CLI profiler, telemetry/video logger, optional Unity TCP mirror
├── debug_config.json           # Persistent configuration for debug_tracking.py (mode, thresholds, overlays, playback)
├── setup_venv.bat              # Automated Windows virtual environment setup (.venv + CPU PyTorch + requirements + SDK check)
├── start_debug_tracking.bat    # One-click Windows launcher for debug_tracking.py (sets Metavision & CenturyArks HAL paths)
├── start_env.bat               # Interactive Windows shell preconfigured with Metavision SDK & SilkyEvCam HAL environment
├── test_live.py                # Minimal live event-camera viewer sanity check
├── test_offline.py             # Minimal offline .raw playback sanity check
├── requirements.txt            # Python runtime dependencies (numpy, opencv-python, h5py, torch)
├── Potrzebne linki.txt         # Reference links for Python installer and Prophesee Windows installation docs
├── models/                     # Default fallback MoveEnet checkpoint (e97_valacc0.81209.pth)
├── pycore/
│   ├── moveenet/               # MoveEnet MobileNetV2 architecture, losses, metrics, data & visualization helpers (hpe-core)
│   └── movenet_rgb/            # Reference TensorFlow Hub RGB MoveNet runner for evaluation/comparison
├── example/
│   └── movenet/                # Upstream MoveEnet offline/online inference scripts, C++ EROS framer, Dockerfiles & checkpoints
│       └── models/             # Pretrained MoveEnet .pth checkpoints (DHP19 front/side/all, H36M, MPII, upper, e97)
├── datasets/                   # Dataset conversion & preprocessing scripts for DHP19, Human3.6M, and MPII (hpe-core)
├── raw_recordings/             # Directory for Metavision .raw recordings (*.raw gitignored)
└── debug_output/               # Output directory for debug snapshots, JSONL logs, and recorded videos (gitignored)
```

---

## Prerequisites & Installation (Windows)

### System Prerequisites

1. **64-bit Python matching your Prophesee Metavision SDK** — Check `C:\Program Files\Prophesee\lib\python3\site-packages` for `cp3X-win_amd64.pyd` (typically **Python 3.9 64-bit** for Metavision SDK 4.6.x).
2. **Prophesee Metavision SDK** installed at `C:\Program Files\Prophesee` (providing `metavision_core` and `metavision_sdk_cv`). See [Prophesee Windows Python installation docs](https://docs.prophesee.ai/4.6.2/installation/windows.html#python-packages).
3. **CenturyArks SilkyEvCam HAL Plugins** *(only required for live SilkyEvCam cameras)* installed at `C:\Program Files\CenturyArks\plugins`.

### Automated Setup (Recommended)

Run [`setup_venv.bat`](setup_venv.bat) from the repository root:

```bat
setup_venv.bat
```

The script automatically:
1. Detects `py -3.9` (or falls back to `python` on `PATH`) and creates `.venv\`.
2. Upgrades `pip` and installs the lightweight **CPU PyTorch** wheel first (avoiding a ~2.5 GB CUDA download).
3. Installs [`requirements.txt`](requirements.txt) (`numpy>=1.24.0`, `opencv-python>=4.8.0`, `h5py>=3.8.0`, `torch>=2.1.0`).
4. Verifies imports for `numpy`, `cv2`, `h5py`, `torch`, and `metavision_core.event_io.EventsIterator`.

### Manual Setup

```powershell
py -3.9 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Required Metavision Environment Variables

When launching Python scripts directly (outside `start_debug_tracking.bat`), ensure Metavision binaries and HAL plugins are on your environment:

```bat
set PATH=C:\Program Files\Prophesee\bin;C:\Program Files\Prophesee\third_party\bin;%PATH%
set PYTHONPATH=C:\Program Files\Prophesee\lib\python3\site-packages;%PYTHONPATH%
set MV_HAL_PLUGIN_SEARCH_MODE=PLUGIN_PATH_ONLY
set MV_HAL_PLUGIN_PATH=C:\Program Files\CenturyArks\plugins
```

> **Note on `start_env.bat`:** [`start_env.bat`](start_env.bat) opens an interactive command prompt configured with Metavision and CenturyArks paths and runs `metavision_platform_info`, but its activation line points to a legacy `EventSlash\PythonBackend\event_env` path. Update line 3 to `call "%~dp0.venv\Scripts\activate"` if using it in a standalone checkout.

### Optional GPU Inference

`movenet_adapter.py` defaults to deterministic **CPU + TorchScript** (`~9 ms` for 1 person, `~12 ms` for 2 people) to avoid CUDA driver/JIT stalls and VRAM contention with Unity URP. To opt into GPU inference:
1. Install a CUDA-enabled PyTorch wheel into `.venv`.
2. Set `EVENTSLASH_MOVENET_DEVICE=cuda` (or pass `--device cuda` / `--device auto` to `debug_tracking.py`). If CUDA initialization fails, it automatically falls back to CPU.

---

## Quick Start

### 1. Sanity-Check Event Input

Place Metavision `.raw` recordings in `raw_recordings/` (ignored by git) and run:

```bat
REM Live event camera test
.venv\Scripts\python.exe test_live.py

REM Offline .raw file test (edit path inside test_offline.py if needed)
.venv\Scripts\python.exe test_offline.py
```

### 2. Launch the Interactive Debug Tracking Environment

Double-click [`start_debug_tracking.bat`](start_debug_tracking.bat) to open the interactive console menu (choose Solo/Duel, Live/RAW, `.raw` file, tracker backend, CPU/CUDA, or Unity TCP mirror), or pass CLI flags directly:

```bat
REM Interactive menu
start_debug_tracking.bat

REM Skip menu and launch offline 1v1 Duel directly
start_debug_tracking.bat --no-menu --mode raw --duel-mode 1

REM Live camera in Solo/Co-op mode with Unity TCP mirror enabled
start_debug_tracking.bat --no-menu --mode live --serve-unity --port 5055

REM Headless benchmark for 300 frames with JSONL log and snapshot at frame 150
start_debug_tracking.bat --no-menu --headless --mode raw --max-frames 300 --snapshot-at 150 --log
```

### 3. Start the Unity EVS2 TCP Stream Server

```bat
REM Stream offline RAW recording in Solo/Co-op mode on 127.0.0.1:5055
.venv\Scripts\python.exe event_stream_server.py --mode raw --file raw_recordings/recording_2026-12-09_10-52-28.raw

REM Stream live event camera in Solo/Co-op mode
.venv\Scripts\python.exe event_stream_server.py --mode live

REM Stream 1v1 Duel mode (uses live camera if available, else falls back to --file)
.venv\Scripts\python.exe event_stream_server.py --mode duel --file raw_recordings/recording_2026-12-09_10-52-28.raw
```

---

## Interactive Debug Tracking Environment (`debug_tracking.py`)

`debug_tracking.py` wraps the exact same `MetavisionHandTracker` used in production (`collect_debug=True`) and adds real-time visualization, inspection, live threshold tuning, and recording.

### Configuration (`debug_config.json`)

Default settings are loaded from [`debug_config.json`](debug_config.json) and can be overridden via CLI flags or saved back at runtime by pressing `X`:

- **Source & Mode:** `mode` (`raw` / `live` / `duel`), `raw_file` (explicit path or `"auto"` — checks `../config.txt` `RAW_FILE` and falls back to the latest `raw_recordings/*.raw`), `duel_mode`, `loop_raw`, `playback_speed`.
- **Tracking Parameters:** `tracker` (`flow` / `movenet`), `ckpt`, `movenet_device`, `delta_t` (`16666` µs ≈ 60 Hz), `denoise`, `min_speed`, `min_thickness`, `max_hands`, `sway_filter`, `draw_skeleton`, `skeleton_assist`, `movenet_conf`.
- **Display & Outputs:** `background` (`wood` / `dark` / `gray`), `window_scale`, `output_dir` (`debug_output`), `auto_log_jsonl`, `serve_unity`, `unity_port`, and per-layer `overlays`.

### CLI Reference (`debug_tracking.py`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--config` | `debug_config.json` | Path to JSON configuration file |
| `--menu` / `--no-menu` | `False` | Force or skip the interactive console launcher menu |
| `--mode` | `raw` | Input source mode: `raw`, `live`, or `duel` (live with RAW fallback) |
| `--file` | `auto` | Path or filename of `.raw` recording |
| `--duel-mode` | `0` | Enable (`1`) or disable (`0`) 1v1 Duel mode |
| `--tracker` | `flow` | Hand tracker backend: `flow` or `movenet` |
| `--ckpt` | `example/movenet/models/dhp19_frontcams_e88_valacc0.97142.pth` | Path to MoveEnet `.pth` checkpoint |
| `--device` | `cpu` | MoveEnet PyTorch device: `cpu`, `cuda`, or `auto` |
| `--delta-t` | `16666` | Event accumulation slice duration in microseconds |
| `--denoise` | `1` | Enable (`1`) or disable (`0`) Metavision activity noise filtering |
| `--min-speed` | `155.0` | Minimum hand speed threshold (px/s, clamped `50–800`) |
| `--min-thickness` | `260.0` | Minimum 5×5 neighborhood thickness score (clamped `100–600`) |
| `--max-hands` | `2` | Max hands per person in Solo mode (`0` = unlimited; Duel always uses `4`) |
| `--sway-filter` | `1` | Enable (`1`) or disable (`0`) torso/body sway suppression |
| `--draw-skeleton` | `1` | Enable (`1`) or disable (`0`) skeleton overlay rendering |
| `--skeleton-assist` | `1` | Enable (`1`) or disable (`0`) MoveEnet priors in 1v1 Duel ownership |
| `--movenet-conf` | `0.22` | Minimum MoveEnet keypoint confidence threshold |
| `--bg` | `wood` | Canvas background style: `wood`, `dark`, or `gray` |
| `--scale` | `1.5` | GUI window display scale factor |
| `--speed` | `1.0` | Offline RAW playback speed multiplier (`0` = uncapped MAX) |
| `--serve-unity` | `False` | Simultaneously mirror the EVS2 stream over TCP for Unity |
| `--port` | `5055` | TCP port for the Unity mirror |
| `--log` | `False` | Start JSONL frame telemetry logging immediately |
| `--headless` | `False` | Run without OpenCV GUI windows (for automated profiling/tests) |
| `--max-frames` | `0` | Stop automatically after `N` frames (`0` = unlimited) |
| `--snapshot-at` | `0` | Save a debug PNG + JSON snapshot at frame `N` |

### Keyboard Shortcuts & Visual Overlays

| Key | Action |
| :--- | :--- |
| `Space` | Pause / Resume playback |
| `.` or `N` | Step forward +1 frame (while paused) |
| `R` | Restart `.raw` stream and reset tracker state |
| `[` / `]` | Switch to previous / next `.raw` file in `raw_recordings/` |
| `C` | Toggle between Live Camera and RAW file |
| `M` | Toggle Solo / Co-op ↔ 1v1 Duel mode |
| `T` | Toggle Tracker backend (`flow` ↔ `movenet`) |
| `B` | Cycle background theme (`wood` → `dark` → `gray`) |
| `D` / `W` / `K` | Toggle Denoise / Sway Filter / 1v1 Skeleton Assist |
| `+` / `-` | Increase / decrease RAW playback speed (`0.1x`, `0.25x`, `0.5x`, `1x`, `2x`, `MAX`) |
| `1` | Toggle Overlay: **Hands, Trails & Velocity** |
| `2` | Toggle Overlay: **Refined Skeleton (60 FPS IK)** |
| `3` | Toggle Overlay: **Raw CNN Skeleton** |
| `4` | Toggle Overlay: **Body Anchors & MoveEnet ROIs** |
| `5` | Toggle Overlay: **Torso & Sway Cooldown Masks** |
| `6` | Toggle Overlay: **Sparse Optical Flow Vectors** |
| `7` | Toggle Overlay: **Activity Heatmap (`fast5` / `thick5`)** |
| `8` | Toggle Overlay: **1v1 Duel Shoulder-Geodesic Ownership Map** |
| `9` | Toggle Overlay: **32×24 Motion Grid** |
| `0` | Toggle Overlay: **Raw Candidates & Internal Duel Tracks** |
| `I` | Show / hide telemetry sidebar |
| `P` | Open / close live **EventSlash Tuning** trackbar panel (`Min Speed`, `Min Thickness`, `Max Hands`, `MoveNet Conf`) |
| `S` | Save PNG + JSON frame snapshot to `debug_output/` |
| `L` | Start / stop per-frame JSONL telemetry logging (`debug_output/trace_*.jsonl`) |
| `V` | Start / stop MP4 (or fallback AVI) video recording (`debug_output/debug_*.mp4`) |
| `X` | Save current runtime parameters & overlay states to `debug_config.json` |
| `H` | Toggle on-screen shortcut help overlay |
| `Q` / `Esc` | Quit |

> **Cursor Inspector:** Hovering over the camera view updates the bottom status bar in real time with mirrored pixel coordinates `(mx, py)`, Unity normalized `(u, v)`, 8×8 grid cell `(cx, cy)` with `fill`/`thick5`/`fast5`/`dense5` values, and (in 1v1 Duel mode) geodesic distances `g1`, `g2` and connected-component ID `cc`.

---

## TCP Stream Server (`event_stream_server.py`) & EVS2 Protocol

`event_stream_server.py` binds to `127.0.0.1` on `--port` (default `5055`) with `TCP_NODELAY` enabled and continuously streams frames to a connected client (such as a Unity application). When streaming a `.raw` file, it paces frames to `delta_t` and loops seamlessly upon EOF; when streaming live hardware, it attempts up to 5 automatic reopens if the USB stream drops unexpectedly.

### Server CLI Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `raw` | `raw`, `live`, or `duel` (live camera with fallback to `--file`) |
| `--file` | `raw_recordings/recording_2026-10-14_11-42-46.raw` | Path to `.raw` recording |
| `--port` | `5055` | Localhost TCP listening port |
| `--delta-t` | `16666` | Event slice period in microseconds (default ≈ 60 FPS) |
| `--denoise` | `1` | Activity noise filter (`1` = on, `0` = off) |
| `--min-speed` | `155.0` | Minimum optical-flow / wrist speed (px/s) |
| `--min-thickness` | `260.0` | Minimum 5×5 event thickness threshold |
| `--max-hands` | `2` | Max hands per player in Solo mode (`0` = unlimited) |
| `--sway-filter` | `1` | Whole-body sway suppression (`1` = on, `0` = off) |
| `--duel-mode` | `0` | Force 1v1 Duel mode (`1` = on; automatically on when `--mode duel`) |
| `--tracker` | `flow` | `flow` (optical flow + async MoveEnet) or `movenet` (sync MoveEnet wrists) |
| `--ckpt` | `example/movenet/models/dhp19_frontcams_e88_valacc0.97142.pth` | MoveEnet `.pth` weights path |
| `--movenet-conf` | `0.22` | Minimum MoveEnet confidence threshold |
| `--draw-skeleton` | `1` | Draw refined 13-keypoint skeletons onto the streamed RGB frame |
| `--skeleton-assist` | `1` | Feed raw MoveEnet priors into 1v1 Duel player ownership |
| `--once` | `False` | Exit the server cleanly after the first client disconnects |

### EVS2 Binary Wire Format

Every frame is sent back-to-back over TCP in **little-endian** byte order:

1. **Header — 18 bytes (`<4sHHHHHi`)**

   | Field | Type | Value / Description |
   | :--- | :--- | :--- |
   | `magic` | `char[4]` | ASCII `"EVS2"` |
   | `width` | `uint16` | Frame width in pixels |
   | `height` | `uint16` | Frame height in pixels |
   | `grid_w` | `uint16` | Motion grid width (`32`) |
   | `grid_h` | `uint16` | Motion grid height (`24`) |
   | `cluster_count` | `uint16` | Number of detected hand clusters in this frame |
   | `frame_byte_len` | `int32` | Byte length of the trailing RGB image (`width * height * 3`) |

2. **Clusters — `cluster_count × 24` bytes (each `<5fi`)**

   | Field | Type | Description |
   | :--- | :--- | :--- |
   | `u` | `float32` | Normalized horizontal position in `[0, 1]` (horizontally mirrored: `1 - px / width`) |
   | `v` | `float32` | Normalized vertical position in `[0, 1]` (bottom-up: `1 - py / height`, matching Unity UV) |
   | `vu` | `float32` | Normalized horizontal velocity (`-vx / width`, normalized units/sec) |
   | `vv` | `float32` | Normalized vertical velocity (`-vy / height`, normalized units/sec) |
   | `intensity` | `float32` | Normalized motion/slash intensity in `[0, 1]` |
   | `player_id` | `int32` | `0` in Solo `flow` mode; `1` or `2` in 1v1 Duel mode; person ID in `movenet` mode |

3. **Motion Grid — `768` bytes (`24 × 32` `uint8`, row-major)**
   - Values `0–255`, with each cluster stamping a 3×3 neighborhood at its `(u, v)` grid cell.

4. **RGB Frame — `width × height × 3` bytes (`uint8`, RGB24)**
   - Procedurally textured light-wood background with denoised positive (warm cream) and negative (dark espresso) events and optional anti-aliased skeleton overlays.
   - Horizontally mirrored and vertically flipped (bottom-up) for direct upload to Unity `Texture2D.LoadRawTextureData`.

---

## MoveEnet Pose Estimation & Pretrained Models

[`movenet_adapter.py`](movenet_adapter.py) adapts the 13-keypoint MobileNetV2 **MoveEnet** model (`pycore/moveenet/models/movenet_mobilenetv2.py`) for real-time event-camera tracking:

- **EROS Representation (`ErosSurface`)** — Sub-sliced Exponentially-Reduced Ordinal Surface operating at DHP19-matched resolution (~320×240) with 2D torso-box persistence so stationary bodies remain crisp while arm wakes clear quickly.
- **5-Pillar Core Stabilization (`_MoveEnetCore`)** — Prior-guided torso-center decoding + 48×48 temporal heatmap EMA + sub-pixel 3×3 refinement, smooth gain control & body-presence gate, EROS spatial support & 1v1 opponent-territory guard, anatomical proportion & L/R shoulder swap guards, and 1-frame teleport rejection + clamped One-Euro filtering.
- **60 FPS Limb Refinement (`KinematicLimbRefiner`)** — 3-tier wrist fusion (bipartite-matched optical-flow slash hand → MoveEnet semantic wrist with arm-ridge glide → silhouette-verified fallback), vectorized 2-bone analytical arm IK, and non-crossing parallel leg bounds.

### 13-Keypoint Order (`hpe-core`)

```text
0: head        1: shoulderR   2: shoulderL   3: elbowR    4: elbowL
5: hipL        6: hipR        7: handR       8: handL
9: kneeR      10: kneeL      11: footR      12: footL
```

### Bundled Checkpoints

Checkpoint resolution checks the requested `--ckpt` path first, then falls back through `dhp19_frontcams_e88_valacc0.97142.pth` → `example/movenet/models/e97_valacc0.81209.pth` → `models/e97_valacc0.81209.pth`.

| Checkpoint Path | Notes |
| :--- | :--- |
| `example/movenet/models/dhp19_frontcams_e88_valacc0.97142.pth` | **Default** — trained on DHP19 front-facing event cameras (97.14% val acc) |
| `example/movenet/models/dhp19_allcams_e33_valacc0.87996.pth` | Trained on all DHP19 camera views (88.00% val acc) |
| `example/movenet/models/dhp19_sidecams_e44_valacc0.87217.pth` | Trained on DHP19 side camera views (87.22% val acc) |
| `example/movenet/models/e97_valacc0.81209.pth` | General MoveEnet checkpoint (81.21% val acc; also mirrored in `models/`) |
| `example/movenet/models/h36m_finetuned.pth` | Fine-tuned on event Human3.6M |
| `example/movenet/models/h36m_only-trained.pth` | Trained only on event Human3.6M |
| `example/movenet/models/mpii_pre-trained.pth` | Pre-trained on MPII |
| `example/movenet/models/upper.pth` | Upper-body focused checkpoint |

---

## Dataset Tools & Upstream `hpe-core` Modules

This repository also includes upstream **hpe-core** training, evaluation, and dataset-conversion tooling:

- **MoveEnet Core & RGB Baseline (`pycore/`)** — PyTorch MoveEnet model, losses, augmentation, and metrics (`pycore/moveenet/`), plus a TensorFlow Hub RGB MoveNet comparison script (`pycore/movenet_rgb/run_movenet.py`).
- **MoveEnet Examples (`example/movenet/`)** — Offline/online YARP/Docker inference runners (`moveEnet-offline.py`, `movenet_online.py`, `evaluate.py`, `eros-framer.cpp`). See [example/movenet/README.md](example/movenet/README.md).
- **Dataset Conversion (`datasets/`)** — Preprocessing and EROS/event-frame/YARP export pipelines for **DHP19**, **Human3.6M**, and **MPII**. See [datasets/README.md](datasets/README.md), [datasets/dhp19/README.md](datasets/dhp19/README.md), [datasets/h36m/README.MD](datasets/h36m/README.MD), and [datasets/mpii/README.md](datasets/mpii/README.md).

---

## Troubleshooting

- **`metavision_core` fails to import:** Verify Prophesee Metavision SDK is installed at `C:\Program Files\Prophesee` and that your `.venv` Python minor version matches the `cp3X-win_amd64.pyd` binaries inside `C:\Program Files\Prophesee\lib\python3\site-packages`.
- **Live SilkyEvCam camera not detected:** Confirm CenturyArks HAL plugins exist at `C:\Program Files\CenturyArks\plugins` and that `MV_HAL_PLUGIN_SEARCH_MODE=PLUGIN_PATH_ONLY` and `MV_HAL_PLUGIN_PATH` are set (handled automatically by `start_debug_tracking.bat`).
- **No `.raw` recordings found:** `.raw` files are excluded from Git by `.gitignore`. Place your Metavision `.raw` recordings inside `raw_recordings/` or pass `--file <path>`.
- **PyTorch / MoveEnet unavailable:** If `torch` cannot be imported or the worker exits unexpectedly, `MetavisionHandTracker` logs a warning and gracefully continues optical-flow hand tracking without the skeleton overlay.

---

## Acknowledgements

- [Prophesee Metavision SDK](https://docs.prophesee.ai/) & CenturyArks SilkyEvCam HAL
- **MoveEnet / `hpe-core`** — Goyal et al., *"MoveEnet: Online High-Frequency Human Pose Estimation With an Event Camera"*, CVPRW 2023 ([event-driven-robotics/hpe-core](https://github.com/event-driven-robotics/hpe-core))
- **Movenet.Pytorch** — [fire717/movenet.pytorch](https://github.com/fire717/movenet.pytorch) (MIT License in [`example/movenet/LICENSE`](example/movenet/LICENSE))
- **One-Euro Filter** — Casiez, Roussel, and Vogel, CHI 2012
