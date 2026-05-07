# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Run / build / test

The project has no test suite, no formatter, no CI. Iteration is "run it and watch the FPS / preview." Always run inside the project's `venv`.

- CUDA (NVIDIA): `python run.py --execution-provider cuda` — also `run-cuda.bat` / `lancer-deeplive.bat`
- DirectML (AMD/Intel on Windows): `python run.py --execution-provider dml` — also `run-directml.bat`
- CoreML (Apple Silicon): `python3.11 run.py --execution-provider coreml` (Python 3.11 is mandatory on macOS)
- CPU: `python run.py`
- Headless / CLI mode: passing any of `-s`, `-t`, or `-o` flips `modules.globals.headless = True`, which calls `core.start()` directly without launching the Tk UI.
- Type-check: `mypy modules/` reads `mypi.ini` (yes, the filename is misspelled). Settings are strict-ish (`disallow_untyped_defs`, etc.) but not enforced anywhere; treat as advisory.
- Pipeline benchmark (no UI): `python benchmark_pipeline.py` — opens the webcam, runs 200 frames through the full pipeline, prints per-stage ms / FPS. Use this to validate perf changes to `face_swapper.swap_face` / `_fast_paste_back` / face detection.

CUDA setup on Windows is fragile. `run.py` prepends `venv/Lib/site-packages/torch/lib` and every `venv/Lib/site-packages/nvidia/*/bin` to `PATH` so onnxruntime-gpu can find cuDNN. If you're touching startup, preserve that block.

## High-level architecture

Entry point: `run.py` → `modules/core.py:run()` → `parse_args()` populates `modules/globals.py`, then either `core.start()` (headless) or `ui.init().mainloop()` (GUI).

### Global mutable state

`modules/globals.py` is the source of truth for runtime configuration. **Almost every other module reads from and writes to it directly** — paths, toggles, frame-processor list, execution providers, mouth-mask sliders, opacity, interpolation weight. Treat it like a struct, not a config file. When adding a feature toggle, add the global there; the UI mutates it on widget callbacks and the frame processors `getattr(modules.globals, ...)` it per-frame.

### Frame processors (pluggable swap/enhance pipeline)

`modules/processors/frame/` contains the actual image work. `core.py:load_frame_processor_module()` `importlib`-loads each requested processor and verifies it exports the interface: `pre_check`, `pre_start`, `process_frame`, `process_image`, `process_video`. Allowed names are hardcoded in `ALLOWED_PROCESSORS`:

- `face_swapper` — inswapper_128 (the main thing)
- `face_enhancer` — GFPGAN-1024 ONNX
- `face_enhancer_gpen256` / `face_enhancer_gpen512` — GPEN-BFR variants

`fp_ui` toggles in globals drive which enhancers are active; `set_frame_processors_modules_from_ui()` syncs UI state into the live processor list each frame, so toggling an enhancer doesn't require restart.

### Two video pipelines

`core.start()` decides between two paths for video:

1. **In-memory FFmpeg pipe** (`processors/frame/core.py:process_video_in_memory`) — used when `map_faces` is False. Spawns a reader ffmpeg (decode → raw BGR24 on stdout) and writer ffmpeg (raw BGR24 on stdin → encode), processes each frame in Python between them. Tries hardware encoder first (`h264_nvenc` / `hevc_nvenc` / `h264_amf` / `hevc_amf` based on execution provider), then falls back to `libx264`. **No PNG disk I/O — this is the fast path.** Also runs face detection for frame N+1 on a worker thread while frame N is being swapped (different hardware unit, so it overlaps).
2. **Disk-based fallback** (`utilities.extract_frames` → `multi_process_frame` → `create_video`) — required for `map_faces` mode (needs per-frame paths to look up pre-analyzed face maps), or used when the in-memory pipeline returns False.

### Simple vs. map_faces modes

- **Simple mode** (`map_faces=False`): one source face → swapped onto every detected target face. `process_frame()` in `face_swapper.py`. The in-memory pipeline pre-detects on the next frame in a worker thread — when adding processors, accept an optional `target_face=` kwarg so detection isn't redundant (the loop falls back to `process_frame(source_face, frame)` via TypeError catch if you don't).
- **map_faces mode** (`map_faces=True`): explicit source↔target mapping via `globals.source_target_map` (per-frame face entries built by `face_analyser.get_unique_faces_from_target_video()` clustering) or `globals.simple_map` (live mode — embedding-nearest-neighbor matching via `find_closest_centroid`). `process_frame_v2()` handles both.

### Face analysis

`modules/face_analyser.py` wraps insightface's `buffalo_l` model. Custom `_analyse_faces()` replaces `FaceAnalysis.get()` to **skip the landmark_2d_106 model when only the swapper is active** (saves ~1ms/face). `_needs_landmark()` is the gate — it only loads landmarks when mouth_mask is on or any face_enhancer is in `frame_processors`. There are also `detect_one_face_fast` / `detect_many_faces_fast` (detection only, no recognition) used for hot paths.

### Provider-specific code paths

- **CUDA**: `face_swapper._init_cuda_graph_session()` records the inswapper kernel launches into a CUDA graph (static 1×3×128×128 + 1×512 inputs) and replays per-frame for near-zero CPU overhead. The session is wrapped in `_CudaGraphSessionAdapter` so insightface's INSwapper sees an unchanged API. The graph replay is serialized via `_cuda_graph_lock` because it mutates shared GPU buffers.
- **DirectML**: ORT's DML provider is not thread-safe. Every inference call must be wrapped in `with modules.globals.dml_lock:` — see `face_analyser._is_dml()` and `face_swapper.swap_face()` for the pattern.
- **Apple Silicon (CoreML)**: `modules/onnx_optimize.py` rewrites ONNX models so the entire graph runs on the Neural Engine without CPU↔ANE round-trips. Four passes: Shape/Gather constant folding (RetinaFace), Pad(reflect)→Slice+Concat (inswapper), Split→Slice (GFPGAN), scalar Gather widening (StyleGAN-style). Optimized models are cached next to the original with `_coreml` suffix. Detection is routed to `CPUAndGPU` while swap stays on `ALL` (ANE) so they overlap.

### Paste-back optimization (the perf-critical path)

`face_swapper._fast_paste_back()` is the post-swap blend. Reads:
- A **cached feathered alpha template** in aligned-face space (`_get_soft_alpha`, square 128×128) — warped per-frame instead of running per-frame erode+blur in output coordinates. The old per-frame work was quartic in face linear size; this is O(crop_area).
- Crops the target frame to just the bbox of the affine-warped face square (plus a 2px interpolation pad), and composes the alpha blend with cv2 SIMD uint8 ops (no float32 round-trip) — or torch CUDA tensors when CUDA is available.

The asserted invariant is that inswapper's aligned face is square (128×128). If you change models, recheck `_get_soft_alpha`.

### `gpu_processing.py` is disabled by default

OpenCV CUDA wrappers (`gpu_gaussian_blur`, `gpu_resize`, etc.) are no-ops on the CPU path because per-call upload/download dwarfs the speedup at webcam resolution. The heavy lifting runs through onnxruntime's CUDA EP, which is where GPU matters. Set `OPENCV_CUDA_PROCESSING=1` to opt-in.

### UI

`modules/ui.py` uses customtkinter. There's a Tk 9.0 compat patch at the top that monkey-patches `DropdownMenu._add_menu_commands` (empty-menu crash) and `tkinter_fix.py` defines `::tk::ScreenChanged` to silence Tcl errors. Keep both if you touch UI startup. Translations live in `locales/*.json`, loaded by `gettext.LanguageManager` with `--lang` selecting which.

## Conventions

- **Models live in `models/`** and are gitignored. `pre_check()` for each processor downloads the right ONNX from Hugging Face on first run; do not commit them.
- **Frame processor `process_frame` signature** is `(source_face, frame, target_face=None)`. The in-memory pipeline passes `target_face` to skip detection; older processors fall back via `TypeError` catch in `_run_pipe_pipeline`. New processors should accept the kwarg.
- **`PREVIOUS_FRAME_RESULT` interpolation state** must be reset to `None` between videos — see how `process_video`, `process_image`, and the in-memory pipeline all clear it explicitly. Forgetting this causes ghosting from the previous video.
- **Pre-PR checklist (from `CONTRIBUTING.md`):** real-time face swap with enhancer on/off, map_faces on/off, camera enumeration, no FPS regression, no boot-time regression, 15-minute stability test for GPU overheating.
- **Branching:** push to `premain` first; `experimental` for large changes; `main` only merges after testing on `premain`.
- **Linux/macOS Python:** use `python3.11` explicitly on macOS — newer Pythons (3.12/3.13) break the dependency stack.
