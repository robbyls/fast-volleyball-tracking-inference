# Fast Volleyball Ball Tracking -> Vertical Reels

## Live demos
- VPS: [Tracking - ball](https://demo.vb-ai.ru/)
- Hugging Face: [Tracking - ball](https://huggingface.co/spaces/asigatchov/volleyball-tracking)

High-speed pipeline for volleyball ball detection, rally extraction, and automatic generation of 9:16 reels.

[![RAVEL-VB-013: players + touch](examples/player-touch.gif)](https://youtu.be/1ha7WU9sH2k)

## Pipeline
1. `src/inference_onnx_seq_gray_v2.py` -> detects ball and writes `ball.csv` (and optional `predict.mp4`).
2. `src/track_calculator.py` -> converts `ball.csv` to rally tracks (`track_*.json`).
3. `src/track_processor.py` -> creates combined video (`combined.mp4`) or split rally clips;
   `src/track_processor_ffmpeg.py` -> alternatively extracts clean rally footage from
   the original video without tracking overlays.
4. `src/make_reels.py` -> creates vertical 9:16 reels centered around ball trajectory.

`src/track_calculator_with_court.py` is the court-aware variant of step 2. Given
player detections it also finds ball touches with their technique and tells a
rally apart from a ball handed over for the next serve - see
[PLAYER_CONTACTS.md](PLAYER_CONTACTS.md).

## Installation
```bash
git clone https://github.com/asigatchov/fast-volleyball-tracking-inference.git
cd fast-volleyball-tracking-inference
uv sync
```

The pipeline itself needs nothing beyond that - `--visualize` works on the base install,
since `opencv-python` already ships the GUI backend. The `dev` extra adds `matplotlib`
for the diagnostic plots in `src/test_models.py` and `src/serv_det*.py`, and `pytest`
to run the suite under `tests/`:
```bash
uv sync --extra dev
```

## Quick start (tested)
Example input:
- video: `examples/gtu_20250316_002.mp4`
- model: `models/VballNetFastV1_seq9_grayscale_233_h288_w512.onnx`

```bash
VIDEO="examples/gtu_20250316_002.mp4"
MODEL="models/VballNetFastV1_seq9_grayscale_233_h288_w512.onnx"
OUT="output"

# 1) Detection -> ball.csv
uv run src/inference_onnx_seq_gray_v2.py \
  --video_path "$VIDEO" \
  --model_path "$MODEL" \
  --output_dir "$OUT" \
  --only_csv

# 2) Tracks from CSV -> track_*.json
uv run src/track_calculator.py \
  --csv_path "$OUT/gtu_20250316_002/ball.csv" \
  --output_dir "$OUT"

# 3) Optional: combined horizontal rally video
uv run src/track_processor.py \
  --video_path "$VIDEO" \
  --output_dir "$OUT"

# 4) Vertical reels from tracks
uv run src/make_reels.py \
  --video_path "$VIDEO" \
  --json_dir "$OUT/gtu_20250316_002/tracks" \
  --output_dir "$OUT"
```

## Docker + GPU

`Dockerfile.gpu` is `./Dockerfile` with the CPU `onnxruntime` swapped for
`onnxruntime-gpu` (CUDA 13 + cuDNN 9 arrive as `nvidia-*` wheels, so the base
image stays `python:3.14-slim`). `docker-compose.gpu.yml` runs the quick start
step 1 on the GPU:

```bash
docker compose -f docker-compose.gpu.yml build
docker compose -f docker-compose.gpu.yml run --rm inference   # detection on the GPU
docker compose -f docker-compose.gpu.yml run --rm shell       # bash for the rest of the pipeline
```

`./output` is mounted, so `output/gtu_20250316_002/ball.csv` appears in the repo.
The startup log confirms the device: `ONNX Runtime 1.29.0, providers:
['CUDAExecutionProvider', 'CPUExecutionProvider']`.

Host prerequisites - an NVIDIA driver and `nvidia-container-toolkit`, checked with:

```bash
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi -L
```

Notes:
- OpenVINO (`src/inference_player_ball_openvino.py`, `src/classify_contacts.py`,
  the celery worker) has no NVIDIA backend. In the GPU image it still runs on the
  CPU plugin: keep `--device CPU` / `INFERENCE_DEVICE=CPU`.
- `UV_NO_SYNC=1` is set in the image so `uv run` does not swap the GPU build of
  onnxruntime back to the CPU one pinned in `uv.lock`.

## Output structure
```text
output/gtu_20250316_002/
├── ball.csv
├── tracks/
│   └── track_0000.json
├── combined.mp4
└── reels/
    └── reel_gtu_20250316_002_0000.mp4
```

## Key CLI options

### `src/inference_onnx_seq_gray_v2.py`
- `--confidence_threshold` - heatmap threshold for detection postprocess.
- `--visualize` - show live preview.
- `--only_csv` - skip writing output video.

### `src/track_calculator.py`
- `--court_json_path` - optional court annotation JSON. If passed, net/court-aware rally filtering is enabled.
- `--fps`, `--max_distance`, `--min_duration_sec` - main tracking/filtering params.

### `src/track_processor.py`
- By default, only tracks with `rally_classification.is_rally=true` are exported;
  `not_rally` and unclassified tracks are skipped.
- `--include-not-rally` - include all tracks for diagnostic exports.
- `--padding` - seconds to add before and after every rally in the exported video.
- `--output_dir` - auto-resolves `tracks` and `combined.mp4` by video basename.
- `--json_dir` - explicit tracks folder.
- `--split_dir` - export each rally into a separate clip.

### `src/track_processor_ffmpeg.py`
This alternative uses the existing `track_*.json` rally classifications and extracts
the selected time ranges directly from the original video. It does not run inference
or draw any overlays. `portable-ffmpeg-full` supplies platform-matched FFmpeg and
ffprobe executables inside the project virtual environment; `uv sync` restores them
without changing the system installation or PATH.

```bash
uv run src/track_processor_ffmpeg.py \
  --video_path ./IMG_8873.MOV \
  --json_dir ./output/IMG_8873/tracks \
  --output_dir ./output \
  --padding 0.333
```

The combined result is `combined_clean.mp4`. By default FFmpeg stream-copies the
original video and primary audio stream, preserving their encoded quality,
resolution, frame rate, aspect ratio and colour metadata. Stream-copy cuts can
start or end at a nearby keyframe. Add `--reencode` for frame-accurate video cuts
with high-quality HEVC encoding (`libx265`, CRF 16, slow preset); audio remains
stream-copied. The source's
first audio stream is retained. Some iPhone MOVs include additional Apple spatial
audio streams that MP4 cannot store, so those secondary streams are omitted.
`--split_dir PATH` also writes one clean
`rally_####.mp4` per merged interval into that folder. Overlapping or touching rally
intervals are merged before extraction, so their footage appears once. `--padding`
sets the seconds kept on both sides of each rally; it defaults to 10/30 seconds.

Add `--transition 0.5` to crossfade between adjacent rally clips over half a second.
A nonzero transition automatically enables high-quality video re-encoding and
crossfades the primary audio stream too. This shortens the combined video by the
transition length for each join. `--crf 20` or `--crf 22` can reduce file size
compared with the default CRF 16, with some additional quality loss. CRF is a quality
target, not a strict file size limit. `--preset fast` speeds up x265 encoding but can
make a larger file than `medium` or `slow` at the same CRF. The separate clips written
with `--split_dir` do not include transitions.

`--output_dir` is the output root and defaults to `output`. The combined result is
written to `<output_dir>/<video basename>/combined_clean.mp4`; if omitted,
`--json_dir` resolves to `<output_dir>/<video basename>/tracks`.

To run the full pipeline for one or more source videos, pass their paths to the batch
wrapper. For every video it runs ONNX ball inference with `--only_csv`, recalculates
the rally JSON, then creates `combined_clean.mp4`. Videos can live outside the
workspace:

```bash
bash scripts/process_rally_videos.sh --output-dir output \
  ~/Downloads/IMG_8873.MOV \
  ~/Downloads/IMG_8875.MOV \
  ~/Downloads/IMG_8876.MOV
```

Or process every supported video directly inside one folder, one after another:

```bash
bash scripts/process_rally_videos.sh --input-dir ~/Downloads --output-dir output
```

`--input-dir` scans that folder's top level for `.mp4`, `.mov`, `.m4v`, `.mkv`,
`.avi` and `.webm` files. It does not scan nested folders.

The default model is `models/VballNetV4c_seq9_grayscale_20260908_213829.onnx` and the
default output root is the project's `output/` directory. Use `--beach` for beach
volleyball tracking, or `--model PATH` to choose another ONNX model. `--padding`,
`--transition`, `--preset` and `--crf` configure the final compilation. Each video
gets its own output subfolder with `ball.csv`, rally JSON files and
`combined_clean.mp4`.

Run the project-local FFmpeg tools through this wrapper. For example, compare the
source and clean output stream properties with ffprobe:

```bash
uv run scripts/ffmpeg_tool.py ffprobe -v error -show_streams -show_format \
  IMG_8873.MOV
uv run scripts/ffmpeg_tool.py ffprobe -v error -show_streams -show_format \
  output/IMG_8873/combined_clean.mp4
```

### `src/show_rally.py`
Interactive review of tracks over the source video:
```bash
uv run src/show_rally.py output/beach-mixt/tracks /path/to/video.mp4 \
  --players_json_path ../uploads/mix/beach-mixt_predictions.json \
  --court_json_path ../uploads/mix/beach-mixt_court.json
```
- `space` play/pause, `a`/`d` step one frame, `w`/`s` jump 15 frames,
  `n`/`p` next/previous track, `v` switches the main view between video and schematic,
  `b` toggles the left box-only panel (court, player boxes and ball),
  `t` ball path, `h` help, `q` quit.
- Player and court JSON files are auto-detected next to `<clip>/tracks` by the
  `<clip>_predict.json` and `<clip>_court.json` names. Legacy `<clip>_coort.json`
  files are also recognized; explicit paths override auto-detection.
- `--track N` - start from a given track, `--snapshot FILE` - render one frame and exit
  (works without a display).

### `src/make_reels.py`
- `--smoothing {none,moving_avg,savitzky_golay,kalman}`
- `--interpolation {hold,linear}`
- `--margin` - lead offset in movement direction.
- `--padding` - seconds added before the start and after the end of each rally (default 0.33).
  The crop never leaves the frame.


## OpenVino runtime
### `uv run src/inference_openvino_seq_gray_v2.py`
- `--model_xml ./ov/VballNetV4c_seq9_grayscale_20260908_213829.xml`
- `--video_path ./examples/gtu_20250316_002.mp4`
- `--only_csv`
- `--output_dir ./demo-result/`

### Players + ball detection: `src/inference_player_ball_openvino.py`
Detects players (with track IDs), the ball and player heads with a RAVEL-VB
OpenVINO release and writes `<video>_predictions.json` (`ravel-vb-predictions-v1`),
the file `src/show_rally.py` and `--players_json_path` read.
```bash
# RAVEL-VB-012: VB7 yolo26n encoder, 640x360 RGB, players + ball + heads (default model)
uv run src/inference_player_ball_openvino.py ./examples/gtu_20250316_002.mp4 \
  --model ./ov/RAVEL-VB-012-9f.xml \
  --output ./demo-result/ \
  --output-video ./demo-result/gtu_20250316_002_players.mp4

# RAVEL-VB-011: v45 dense grid, 1024x576 grayscale, players + ball, ~2.5x faster on CPU
uv run src/inference_player_ball_openvino.py ./examples/gtu_20250316_002.mp4 \
  --model ./ov/RAVEL-VB-011-9f.xml --output ./demo-result/

# RAVEL-VB-013: RAVEL-VB-012 + touch head, 640x360 RGB, players + ball + heads + who touches the ball
uv run src/inference_player_ball_openvino.py ./examples/gtu_20250316_002.mp4 \
  --model ./ov/RAVEL-VB-013-9f.xml --action-threshold 0.5 --output ./demo-result/
```
- `--output` - JSON file or directory (a directory gets `<video>_predictions.json`).
- `--output-video` - annotated video; `--show` - live window (`Esc`/`q` to stop).
- `--score-threshold 0.35` / `--close-threshold 0.20` / `--hysteresis-frames 2` -
  player open/close thresholds and how many frames a lost player is held.
- `--ball-threshold 0.35`, `--head-threshold 0.30` - separate thresholds for the
  ball and head points (heads come only from RAVEL-VB-012).
- `--action-threshold 0.5` - only for a release with `action_logits` (RAVEL-VB-013,
  `action_names` `["Touch", "none"]` in the sidecar): a player whose
  touch probability reaches it gets `action` and `action_score` (in the JSONL they ride
  in the player's extra dict). A touch lasts several frames around the contact, so the
  event is the peak of `action_score` along a track; boxes held by the hysteresis
  (`interpolated`) carry no action. The portal touch check used 0.7.
- `--stride 9` - clip step; `--frame-step 2` feeds every second frame (faster, coarser).
- `--device {CPU,GPU,AUTO}`, `--num-threads N`.
- Input size, channels and clip length are read from the model's sidecar `.json`,
  so any release in `ov/` runs without extra flags. ONNX copies of the same
  releases are in `models/RAVEL-VB-01{1,2,3}-9f.onnx`: one release number is one
  network, whatever the format.

## Available ONNX models
Benchmark setup:
- runner: `scripts/eval_ov_models.py`, which reuses the decode path of `src/inference_openvino_seq_gray_v2.py`
- dataset: `beach-test-raw` - 3 clips, 886 labelled frames, 1280x720 and 1920x1080
- runtime: OpenVINO on CPU (Intel Core i5-10400F, 12 threads)
- a detection counts as a hit when it lands within 9 px of the label at 1920 frame width; the tolerance is scaled to each clip's resolution, so the 720p clips are judged at 6 px
- `Precision`, `Recall` and `F1` are computed over those hits; frames where label and prediction agree the ball is invisible count as true negatives
- `CPU FPS` times the inference call alone, not the end-to-end pipeline. `scripts/bench_inference_fps.py` feeds the model a synthetic random tensor of its own
  input shape (`[1, seq, H, W]`, float32), runs 10 warm-up inferences and then times 60 more. One call decodes `seq` frames at once, so a run scores `seq / median(latency)`.
  The model is reloaded for each of the 3 repeats, because OpenVINO lays the network out across threads differently from load to load, and the table reports the median of
  those repeats. Video decode, the grayscale+resize preprocess and the heatmap/grid postprocess are all excluded.

| Model | F1 | Precision | Recall | CPU FPS |
| --- | ---: | ---: | ---: | ---: |
| `VballNetV4c_seq9_grayscale_20260908_213829.onnx` | 0.902 | 0.900 | 0.904 | 149.6 |
| `VballNetGridV2b_seq9_grayscale_20260909_001145.onnx` | 0.892 | 0.874 | 0.910 | 122.9 |
| `VballNetGridV3_seq9_grayscale_20260908_225156.onnx` | 0.867 | 0.870 | 0.863 | 229.3 |
| `VballNetFastV1_seq9_grayscale_233_h288_w512.onnx` | 0.799 | 0.778 | 0.822 | 1140.0 |

Reproduce the speed column with:
```bash
uv run scripts/bench_inference_fps.py models/*.onnx
```
Expect the result to move by 3-4% between invocations. A full pipeline run is slower than the number above, since inference then shares the
same cores with video decode - roughly 10% off for `VballNetGridV3` on this machine, and more on the lighter models where decode weighs relatively more.

Earlier checkpoints and their OpenVINO IR counterparts live in `old_models/onnx/` and
`old_models/ov/`; they are kept for reference and are not benchmarked here.

## License

This project is licensed under the [MIT License](LICENSE), copyright (c) 2025
Alexander Sigatchov. The same MIT License also applies to the ONNX model weights
in `models/` (`*.onnx`) and the OpenVINO IR models and weights in `ov/`
(`*.xml` and `*.bin`) distributed with this project.

## Notes
- `onnxruntime` can run on CPU if CUDA provider is unavailable.
- All scripts support `--help` and can be launched through `uv run`.
