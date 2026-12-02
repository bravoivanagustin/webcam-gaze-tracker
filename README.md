# webcam-gaze-tracker

[![CI](https://github.com/bravoivanagustin/webcam-gaze-tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/bravoivanagustin/webcam-gaze-tracker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.14-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Gaze tracking with an ordinary webcam. It detects the face with
[MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker),
estimates gaze direction with [ETH-XGaze](https://ait.ethz.ch/xgaze) (a ResNet-18 trained on
1M+ face images, quantized to INT8 and run with onnxruntime), and maps it to screen
coordinates with a per-user calibration. The same pipeline drives a live gaze point, a
validation step that measures the real on-screen error, and three ways of pointing with
the gaze on Windows. Every calibration stores its raw samples, so sessions can be
re-analyzed offline, which makes the project usable as a cheap gaze-recording tool for
experiments as well as an input device.

It is a personal research project: it works, it is tested, and its limits are measured
(see [Findings](#findings)). It is not a replacement for an infrared eye tracker.

## Features

- **Pipeline** — camera (720p, 30 fps) → MediaPipe landmarks → head pose (PnP) → Zhang
  normalization of the face → ETH-XGaze INT8 → gaze ray intersected with the camera plane →
  polynomial mapper → filter. The CNN runs one frame behind detection on a worker thread to
  stay within the frame period.
- **Estimators** behind one interface, selectable with `--estimator`: ETH-XGaze (default)
  and geometric iris-in-eye features (40 variants evaluated).
- **Calibration** — 4×4 grid (configurable), per-point quality checks (valid samples,
  noise and stability relative to the estimator's measured noise), outlier rejection with a
  rigid model, and a leave-one-out quality gate. Failed points are retried.
- **Validation** — points the mapper never saw; median error in pixels, per axis.
- **Artifacts** — each calibration is saved atomically with its config, mapper, report
  and raw samples of every attempt (accepted and rejected); can be refit offline.
- **Recording and replay** — `--record` saves frames with capture timestamps; any
  calibration can be reprocessed with another estimator on the same frames.
- **Filters** — One Euro and a fixation filter (mean since the last saccade).
- **Pointing (Windows)** — `--pointer`:
  - `mirada`: the cursor follows the gaze, Right Ctrl clicks (hold to drag);
  - `mouse`: conservative MAGIC pointing — the cursor jumps to the gaze when you start
    moving the mouse, the hand does the fine positioning;
  - `zoom`: Right Ctrl magnifies 3× the region you look at, a second press clicks where
    you look in the magnified view.
- **In-use tools** — one-point drift correction (F8) and revalidation from the pause screen.
- **Simulation** — a synthetic user (reaction, saccades, noise, blinks) that runs the full
  calibration flow without camera or screen; used by the integration tests.

## Findings

Measured on the author's own recordings (one person, one laptop webcam, 1920×1080 screen).
The scripts are in `preliminaries/`; the recordings are not published.

- **ETH-XGaze beats geometric iris features.** Leave-one-out error over a 4×4 grid:
  33–90 px against 84–204 px for the interocular geometric variant, in 6 of 6 guided
  recordings; the vertical axis is where geometry fails.
- **The error floor is about 60–80 px.** Good calibrations validate at 35–57 px, but the
  estimate wanders 50–150 px within a single fixation, and validation varies a lot between
  consecutive calibrations (37–209 px within minutes).
- **That wander is not head movement.** With the head still (0.1–1.4 cm, < 5°), head pose
  explains none of it (R² ≈ 0). Moving the head does multiply the error by 2–3.
- **Things that did not lower the floor:** collecting 2 s per point instead of 1, a longer
  settling time, a linear probe on the network's 512-d embeddings, and
  [L2CS-Net](https://github.com/Ahmednull/L2CS-Net) (Gaze360 weights: 106 px against 83 px
  for ETH-XGaze over 12 sets, and 26× slower on CPU).
- **Hence the pointing modes:** with a ~70 px error, pointing works best when the gaze only
  does the coarse jump (mouse refinement or a magnified second step).

## Installation

Requirements: Windows 10/11 (cursor control, global keys and screen capture use the Win32
API), a webcam, Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bravoivanagustin/webcam-gaze-tracker.git && cd webcam-gaze-tracker
uv sync
uv run scripts/download_model.py        # MediaPipe Face Landmarker -> models/
```

The ETH-XGaze INT8 model is built locally, because quantization calibrates on your own
face images. It needs the `spike` dependency group (PyTorch, timm, ptgaze, onnx) and two
short recordings, which the app can make with the geometric estimator (no model needed):

```bash
uv run gaze-tracker --estimator iris_eye_frame/v1 --record     # twice; frames go to recordings/app/
uv run --group spike scripts/build_gaze_model.py --calib recordings/app/<first> --test recordings/app/<second>
```

This writes `models/eth_xgaze_int8.onnx` (11 MB) and reports the angular difference
against the original network (about 0.1–0.4°).

Dependency groups: `dev` (pytest, ruff) is installed by default; `spike` adds what the
model build and the experiments in `preliminaries/` need.

## Usage

```bash
uv run gaze-tracker                       # calibrate, validate, then show the gaze point
uv run gaze-tracker --pointer zoom        # control the cursor (also: mirada, mouse)
uv run gaze-tracker --calibration latest  # reuse the latest calibration
uv run gaze-tracker --help                # all options
```

Keys: `space` starts the calibration, `c` recalibrates, `q` or `Esc` quits. While
controlling the cursor: F9 pauses (then `v` revalidates, `r` corrects drift), F8 corrects
drift, Right Ctrl clicks. `--diagnostic` keeps and validates calibrations that fail the
quality gate; `--record` saves the camera frames for offline analysis.

Run the commands from the repository root: `models/`, `calibrations/` and `recordings/` are
resolved relative to it. Calibrations are saved under `calibrations/<profile>/` (`--profile` groups them by place).
The interface messages are in Spanish.

## Third-party models

None are redistributed in this repository; they are downloaded or built into `models/`.

| Model | Source | License |
|---|---|---|
| MediaPipe Face Landmarker | [Google](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (downloaded by `scripts/download_model.py`) | Apache-2.0 |
| ETH-XGaze ResNet-18 | [ETH-XGaze](https://ait.ethz.ch/xgaze), weights via [ptgaze](https://github.com/hysts/pytorch_mpiigaze_demo) | weights trained on a dataset for **non-commercial research use only** |
| L2CS-Net (experiments only) | [Ahmednull/L2CS-Net](https://github.com/Ahmednull/L2CS-Net), safetensors from [py-feat/l2cs](https://huggingface.co/py-feat/l2cs) | MIT code; Gaze360 weights **non-commercial** |

The MIT license below covers this repository's code only, not these weights.

## Project layout

```
src/gaze_tracker/
├── core/          shared types (Frame, FaceObs, GazeFeat, Invalid)
├── sources/       camera, recording and replay
├── detection/     MediaPipe Face Landmarker
├── estimation/    ETH-XGaze (ONNX), geometric iris features, registry
├── calibration/   point layout, session state machine, fit, artifacts
├── mapping/       polynomial mapper, drift offset
├── filtering/     One Euro, fixation filter
├── eval/          validation, estimator metrics, reprocessing
├── control/       cursor glide, MAGIC pointing, zoom, Win32 input and capture
├── ui/            pure renderer and fullscreen window
├── sim/           synthetic user for tests
└── app/           single loop, modes (state pattern), CLI
scripts/           model download and ETH-XGaze INT8 build
preliminaries/     exploratory scripts and manual hardware checks
tests/             pytest, no camera or screen needed
```

Design rules the code follows: a single loop owns time (modules advance with
`step(data, t)` using capture timestamps), logic never draws, and raw data is saved before
any modeling transform. Code comments are in Spanish.

`preliminaries/` holds the experiments behind the findings and manual checks
(`check_camera.py`, `check_cursor.py`, `check_screen_grab.py`, ...). Most experiments read
recordings that are not included; record your own with `--record`.

## Tests

```bash
uv run pytest           # a few tests skip without the models and a private face clip
uv run ruff check .
uv run ruff format --check .
```

## References

- X. Zhang, S. Park, T. Beeler, D. Bradley, S. Tang, O. Hilliges. *ETH-XGaze: A Large Scale
  Dataset for Gaze Estimation under Extreme Head Pose and Gaze Variation.* ECCV 2020.
- X. Zhang, Y. Sugano, A. Bulling. *Revisiting Data Normalization for Appearance-Based Gaze
  Estimation.* ETRA 2018.
- S. Zhai, C. Morimoto, S. Ihde. *Manual and Gaze Input Cascaded (MAGIC) Pointing.* CHI 1999.
- G. Casiez, N. Roussel, D. Vogel. *1€ Filter: A Simple Speed-based Low-pass Filter for
  Noisy Input in Interactive Systems.* CHI 2012.
- A. A. Abdelrahman, T. Hempel, A. Khalifa, A. Al-Hamadi. *L2CS-Net: Fine-Grained Gaze
  Estimation in Unconstrained Environments.* 2022.

## License

MIT — see [LICENSE](LICENSE). Third-party model weights keep their own licenses (see above).
