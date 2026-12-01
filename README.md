# DriverCheck
DriverCheck is a command-line driver alertness monitor that uses a webcam and analyzes the feed frame by frame to determine whether the driver's eyes are open or closed using a small neural network trained with PyTorch, and raises escalating alerts (on screen, in the terminal, and with sound) when the driver shows signs of drowsiness. Every session is logged to a `.csv` file, and a `report` command summarizes it afterwards.

> **This is a student prototype, not a safety device.** It was built for a university course (ENGR 5200G, Ontario Tech University) to demonstrate computer vision, model training, and software design. Do not rely on it to keep anyone safe.

<p align="center">
  <img src="states_Screenshots/alertState.png" width="32%" alt="ALERT state">
  <img src="states_Screenshots/warningState.png" width="32%" alt="WARNING state">
  <img src="states_Screenshots/criticalState.png" width="32%" alt="CRITICAL state">
</p>
<p align="center"><em>The three alert states: ALERT, WARNING, and CRITICAL.</em></p>

## What it does

- Finds the driver's face and eyes in every frame (MediaPipe Face Landmarker).
- Classifies each eye as **open** or **closed** with a fine-tuned MobileNetV3-Small (PyTorch).
- Computes **PERCLOS**, the share of recent time the eyes were closed, and tracks how long the eyes have been continuously closed.
- Moves through three alert states, **ALERT → WARNING → CRITICAL**, with a double beep for a warning and a looping siren for a critical alert.
- Records every session to a CSV file and summarises it with `python main.py report`.
- Runs from the command line on Linux and Windows. It can also analyse a recorded video instead of a live camera.

## How it works

```mermaid
flowchart LR
    A["Camera or video file<br/>frames.py"] --> B["Face and eye finding<br/>face.py (MediaPipe)"]
    B --> C["Eye-state model<br/>classifier.py (PyTorch)"]
    C --> D["Fatigue metrics<br/>metrics.py (PERCLOS)"]
    D --> E["Alert state machine<br/>alerts.py"]
    E --> F["Sound<br/>audio.py"]
    E --> G["Session log<br/>session.py (CSV)"]
    E --> H["Display<br/>display.py"]
    G --> I["Report<br/>report.py"]
```

Monitoring runs on a **worker thread** (`pipeline.py`), and the main thread only draws the window and reads the keyboard. If the window system takes the main thread away (for example while a window is dragged on Windows), alerts, sound, and logging carry on.

## Requirements

- Python 3.11 or newer. It has been tested with **Python 3.15.2** on both machines below. PyTorch 2.15 supports Python 3.11 to 3.15, but other versions have not been tested here.
- A webcam (or a video file, using `--video`).
- Tested on **Windows** and **Fedora Linux 45**. Nothing is specific to one Linux distribution.
- WSL is *not* supported for live camera use. 
  - WSL2 runs Linux inside a virtual machine, and Windows does not pass webcams through to it by default (the standard WSL kernel also typically lacks webcam drivers), so DriverCheck cannot see a camera there.
  - Use native Windows or a native Linux install; analysing a recorded video with --video may work under WSL, but that has not been tested.
- A GPU is optional and only speeds up training. Running the monitor works fine on a CPU.

## Setup

### Linux (tested on Fedora 45 Workstation)

```bash
git clone https://github.com/ehow0406/DriverCheck-Driver-Alertness-System.git
cd DriverCheck-Driver-Alertness-System

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Windows (PowerShell)

```powershell
git clone https://github.com/ehow0406/DriverCheck-Driver-Alertness-System.git
cd DriverCheck-Driver-Alertness-System

py -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

If PowerShell refuses to run the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

PyTorch is installed separately on purpose, because the right build depends on the machine (the default Linux wheel pulls in gigabytes of GPU libraries). For training on an NVIDIA GPU, use the CUDA command from [pytorch.org/get-started](https://pytorch.org/get-started/locally/) instead of the CPU one. The `requirements.txt` file has the details.

### Quick start

```bash
python main.py cameras      # list working cameras
python main.py monitor      # start monitoring
```

The trained eye-state model (`models/eye_state.pt`) is included in the repository, so nothing needs training to try the app. The face-landmark model (`models/face_landmarker.task`) is downloaded automatically the first time it is needed if it is missing.

## Usage

| Command | What it does |
|---|---|
| `python main.py cameras` | Lists the cameras that deliver frames. Use the index with `--camera`. |
| `python main.py preview` | Plain camera preview, to check that the camera works. |
| `python main.py detect` | Shows face and eye boxes (no model needed). |
| `python main.py eyes` | Shows each eye as open or closed with the model's confidence. Press `s` to save the eye crops it sees. |
| `python main.py monitor` | **The main application:** live alertness monitoring, alerts, sound, and logging. |
| `python main.py report` | Summarises the most recent session. |
| `python main.py train --data-dir <folder>` | Trains the eye-state model (see below). |

Useful options:

```bash
python main.py monitor --camera 1            # pick a specific camera
python main.py monitor --video clip.mp4      # analyse a recording instead of a camera
python main.py monitor --no-display          # no window: alerts print in the terminal
python main.py monitor --mute                # no sound
python main.py monitor --window 15           # PERCLOS window in seconds (default 30)
python main.py monitor --duration 60         # stop after 60 seconds of footage
python main.py monitor --no-log              # don't write a session file
python main.py report --session sessions/session_20261122_221141.csv
```

Every command has `--help`.

**Keys in the window**

| Key | Action |
|---|---|
| `q` | Quit |
| `f` | Toggle fullscreen (the window can also be resized freely) |
| `r` | Reset PERCLOS and the alert state (`monitor`) |
| `m` | Mute or unmute sound (`monitor`) |
| `s` | Save the current eye crops to `captures/` (`eyes`) |

## Alert logic

| Condition | State |
|---|---|
| Eyes closed continuously for 1.0 s | WARNING (double beep) |
| Eyes closed continuously for 2.0 s | CRITICAL (looping siren, flashing **WAKE UP!**) |
| PERCLOS at 20% or more | WARNING |
| PERCLOS at 35% or more | CRITICAL |
| No face visible for 3 s | WARNING ("driver not visible") |

- **PERCLOS** is measured over a rolling 30-second window and only counts once the window holds 10 seconds of data, so a single event at the start of a session can't trigger a false alarm.
- **Waking up:** after a CRITICAL alert caused by a long closure, if the eyes stay open and visible for 1.0 s the state returns straight to ALERT, the siren stops, and the PERCLOS history is cleared.
- **Other recoveries** step down one level at a time, after conditions have stayed better for 2 s, so alerts don't flicker.
- The numbers are defaults in the `Thresholds` class in `drivercheck/alerts.py`. They are reasonable starting points, not clinically validated values.
- Sound plays through the system's default output device. If no audio device is available, the app prints a note and continues with visual alerts only.

## Sessions and reports

Each monitoring run writes `sessions/session_<date>_<time>.csv` with one row every half second:

`time_s, state, perclos, closed_s, longest_closure_s, p_open, face_found`

`python main.py report` turns the latest session into a summary, for example:

```
Time in each state
  ALERT      0:39  ( 47%)
  WARNING    0:38  ( 47%)
  CRITICAL   0:05  (  6%)

Alerts raised: 4 warning(s), 2 critical
Longest continuous eye closure: 2.8 s
PERCLOS: average 18%, peak 34%
Face visible: 100% of the session

Fatigue timeline (bar = average PERCLOS; full bar = 50% or more)
  0:08-0:12  |#######             |  21%  CRITICAL
  ...
```

## The eye-state model

- **Architecture:** MobileNetV3-Small pretrained on ImageNet, with a new two-class output (closed, open), fine-tuned on 96×96 grayscale eye crops. Normalisation is built into the model, so a saved file carries its own preprocessing.
- **Data:** the [MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) (infrared eye images from 37 people). The images are split **by person** (26 for training, 6 for validation, 5 for testing), so no one appears in two sets and the accuracy isn't inflated.
- **Augmentation:** random rotation, shift, scale, mirroring, brightness, contrast, blur, and noise, applied on the GPU. These help bridge the gap between the infrared training images and an ordinary RGB webcam.
- **Results on the 5 held-out people** (see `models/eye_state.json` for the exact figures):

| Metric | Value |
|---|---|
| Test accuracy | 94.1% |
| Balanced accuracy | 93.1% |
| Closed eyes correctly detected | 95.6% |
| Open eyes correctly detected | 90.5% |

- **Informal webcam checks** (author's own webcam, with and without glasses): open eyes read as open and closed eyes as closed with high confidence; half-open eyes read as closed; confidence drops with glasses glare; very low light makes readings unstable.

### Training your own model

1. Download the MRL Eye Dataset and unzip it **outside the repository** (it is large and git-ignored). The loader reads the person and eye state from file names like `s0001_01842_0_0_1_0_0_01.png`, and ignores any train/val/test folders.
2. Train:

```bash
python main.py train --data-dir path/to/dataset            # 8 epochs, saves models/eye_state.pt
python main.py train --data-dir path/to/dataset --epochs 1 --max-images 2000 --output scratch/test.pt   # quick test run
```

Training uses an NVIDIA GPU automatically if the CUDA build of PyTorch is installed, and falls back to the CPU otherwise. The saved model is portable: train on one machine and run on another.

## Project Structure

```
main.py                   entry point
requirements.txt          runtime dependencies (PyTorch installed separately)
requirements-dev.txt      adds pytest
drivercheck/
    cli.py                command-line interface (all subcommands)
    camera.py             finds and opens cameras (per-OS backends)
    frames.py             one frame source for a webcam or a video file
    face.py               face and eye localisation (MediaPipe)
    models.py             locating and downloading model files
    model.py              the eye-state network and checkpoint loading
    dataset.py            MRL loader, split by person, augmentation
    train.py              training and evaluation
    classifier.py         runs the trained model on eye crops
    metrics.py            PERCLOS and eye-closure tracking
    alerts.py             the alert state machine
    audio.py              sound alerts
    session.py            CSV session logging
    report.py             session summaries
    display.py            window, scaling, and on-screen drawing
    pipeline.py           the monitoring worker thread
    monitor.py            the live monitoring command
models/                   trained eye-state model and face model
tests/                    pytest unit tests
```

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests cover the fatigue metrics, the alert state machine, session reports, sound logic, drawing and scaling, and the monitoring thread. They use fake cameras, models, and audio devices, so they need no hardware. Use `python -m pytest` (not plain `pytest`) so that the project folder is on Python's path.

## Troubleshooting

- **No camera found, or the wrong picture.** Run `python main.py cameras` and pass the right index with `--camera`. Software such as OBS or Teams adds virtual cameras that can come first in the list. On Linux you may need to be in the `video` group, and no other app can be using the camera.
- **Linux window messages about Qt, fonts, or Wayland.** DriverCheck sets the needed environment variables itself (in `drivercheck/__init__.py`), so you should see no warnings. If a font warning ever returns, install DejaVu fonts (Fedora: `sudo dnf install dejavu-sans-fonts`).
- **No sound on Linux.** Sound needs the PortAudio library (Fedora: `sudo dnf install portaudio`; Ubuntu: `sudo apt install libportaudio2`). Without it, DriverCheck runs with visual alerts only.
- **`ModuleNotFoundError: torch`.** PyTorch is installed separately; see Setup.
- **Install errors on a new Python version.** PyTorch and MediaPipe wheels can lag behind new Python releases. If `pip install` fails, create the virtual environment with an older Python (3.12, for example).
- **Paths with spaces** can trip up some tools. Quote them in the terminal, or keep the project in a folder without spaces.

## Limitations

- **Infrared to RGB gap.** The model was trained on infrared eye images, while a normal webcam is RGB. It works well in good light, but real driver-monitoring systems use infrared cameras.
- **Glasses and low light** can reduce confidence, and very low light makes readings unstable.
- **Looking down reads as eyes closed.** A glance at a phone looks like a closed eye to a single front camera. Head-pose detection would be the proper fix.
- **Fixed thresholds.** They are not calibrated per driver or validated against real drowsiness data. Drowsiness is only simulated during testing (held-closed eyes and slow blinks).
- **PERCLOS has memory.** A warning caused by a pattern of closures can last up to one window length after the driver recovers. A long closure followed by waking up is handled separately and clears quickly.
- **Windows window dragging.** While a window edge is held with the mouse on Windows, the picture can't redraw until the button is released. Monitoring, alerts, and sound continue. Fullscreen (`f`) avoids it, and on Linux the picture keeps updating.

## Future work

- Head-pose detection to separate "looking away" from "drowsy".
- Per-driver calibration of the thresholds.
- Yawn detection and blink-rate features.
- Training on RGB or infrared-style data from a real in-car camera.
- A configuration file for thresholds, camera, and sound.

## Credits and licenses

- **MRL Eye Dataset**, https://mrl.cs.vsb.cz/eyedataset.html. Eduard Sojka, Jan Gaura, Tomáš Fabián, Radovan Fusek, Michal Krumnikl, Martin Němec. The copy used here was a train/val/test fork found on Kaggle; DriverCheck ignores that split and re-splits by person.
- [MediaPipe](https://ai.google.dev/edge/mediapipe) Face Landmarker (face and eye localisation). See its documentation for the model's license.
- [PyTorch](https://pytorch.org) and torchvision (MobileNetV3-Small, ImageNet-pretrained weights).
- [OpenCV](https://opencv.org) (camera access, windows, and drawing) and [sounddevice](https://python-sounddevice.readthedocs.io) (audio).
- Parts of the code were developed with the help of **Claude Sonnet 5.5**, by *Anthropic*. 