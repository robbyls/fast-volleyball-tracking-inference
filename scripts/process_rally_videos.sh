#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd -- "$script_dir/.." && pwd)"
invocation_dir="$PWD"
model="$project_dir/models/VballNetV4c_seq9_grayscale_20260908_213829.onnx"
output_dir="$project_dir/output"
padding="0.333"
transition="0"
preset="slow"
crf="16"
beach=0
videos=()

usage() {
  cat >&2 <<EOF
Usage: $0 [OPTIONS] [VIDEO ...]

Runs ball inference, rally calculation, then clean rally video export for each video.
Pass video paths, --input-dir, or both. Videos may be outside the project. Each
output is saved under OUTPUT_DIR/<video name>/.

Options:
  --input-dir PATH     Process supported video files directly in this folder
  --model PATH          ONNX model (default: VballNetV4c)
  --output-dir PATH     Output root (default: project output/)
  --padding SECONDS     Rally padding (default: 0.333)
  --transition SECONDS  Crossfade between rallies (default: 0)
  --preset PRESET       x265 preset when re-encoding (default: slow)
  --crf N               x265 quality target (default: 16)
  --beach               Use beach volleyball parameters for track calculation
  -h, --help            Show this help
EOF
}

while (($#)); do
  case "$1" in
    --model)
      (($# >= 2)) || { usage; exit 2; }
      model="$2"
      shift 2
      ;;
    --input-dir)
      (($# >= 2)) || { usage; exit 2; }
      input_dir="$2"
      if [[ "$input_dir" != /* ]]; then
        input_dir="$invocation_dir/$input_dir"
      fi
      if [[ ! -d "$input_dir" ]]; then
        echo "Input directory not found: $input_dir" >&2
        exit 2
      fi
      while IFS= read -r -d '' video; do
        videos+=("$video")
      done < <(
        find "$input_dir" -maxdepth 1 -type f \
          \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.m4v' \
             -o -iname '*.mkv' -o -iname '*.avi' -o -iname '*.webm' \) \
          -print0
      )
      shift 2
      ;;
    --output-dir)
      (($# >= 2)) || { usage; exit 2; }
      output_dir="$2"
      shift 2
      ;;
    --padding)
      (($# >= 2)) || { usage; exit 2; }
      padding="$2"
      shift 2
      ;;
    --transition)
      (($# >= 2)) || { usage; exit 2; }
      transition="$2"
      shift 2
      ;;
    --preset)
      (($# >= 2)) || { usage; exit 2; }
      preset="$2"
      shift 2
      ;;
    --crf)
      (($# >= 2)) || { usage; exit 2; }
      crf="$2"
      shift 2
      ;;
    --beach)
      beach=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      videos+=("$@")
      break
      ;;
    -* )
      echo "Unknown option: $1" >&2
      usage
      exit 2
      ;;
    *)
      videos+=("$1")
      shift
      ;;
  esac
done

if ((${#videos[@]} == 0)); then
  usage
  exit 2
fi

if [[ "$model" != /* ]]; then
  model="$project_dir/$model"
fi
if [[ "$output_dir" != /* ]]; then
  output_dir="$invocation_dir/$output_dir"
fi
if [[ ! -f "$model" ]]; then
  echo "Model file not found: $model" >&2
  exit 2
fi

cd "$project_dir"

for video in "${videos[@]}"; do
  if [[ "$video" != /* ]]; then
    video="$invocation_dir/$video"
  fi
  if [[ ! -f "$video" ]]; then
    echo "Video file not found: $video" >&2
    exit 2
  fi
  filename="${video##*/}"
  video_name="${filename%.*}"
  csv_path="$output_dir/$video_name/ball.csv"

  echo "Processing: $video"
  uv run --project "$project_dir" --locked \
    "$project_dir/src/inference_onnx_seq_gray_v2.py" \
    --video_path "$video" \
    --model_path "$model" \
    --output_dir "$output_dir" \
    --only_csv

  calculator_args=(
    "$project_dir/src/track_calculator.py"
    --csv_path "$csv_path"
    --output_dir "$output_dir"
  )
  if ((beach)); then
    calculator_args+=(--beach)
  fi
  uv run --project "$project_dir" --locked "${calculator_args[@]}"

  processor_args=(
    "$project_dir/src/track_processor_ffmpeg.py"
    --video_path "$video"
    --output_dir "$output_dir"
    --padding "$padding"
  )
  if [[ "$transition" != 0 ]]; then
    processor_args+=(--transition "$transition" --preset "$preset" --crf "$crf")
  fi
  uv run --project "$project_dir" --locked "${processor_args[@]}"
done
