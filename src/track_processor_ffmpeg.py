#!/usr/bin/env python3
"""Export clean rally footage directly from the source video with FFmpeg.

The default stream-copy mode is lossless and fast, but cuts land on nearby
keyframes. Pass ``--reencode`` for frame-accurate cuts at high quality.
"""

import argparse
import fractions
import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOG = logging.getLogger("track_processor_ffmpeg")
DEFAULT_PADDING_SECONDS = 10 / 30.0


@dataclass(frozen=True)
class Interval:
    start: float
    end: float


def _is_rally(data: dict[str, Any]) -> bool:
    classification = data.get("rally_classification") or {}
    return classification.get("is_rally") is True or classification.get("label") == "rally"


def load_intervals(json_dir: str, padding: float) -> list[Interval]:
    """Load rally frame bounds and combine overlapping (or touching) spans."""
    folder = Path(json_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"JSON directory not found: {json_dir}")

    intervals: list[Interval] = []
    for path in sorted(folder.glob("track_*.json")):
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
        if not _is_rally(data):
            continue
        start = data.get("start_frame")
        end = data.get("last_frame")
        fps = data.get("fps")
        if start is None or end is None or not isinstance(fps, (int, float)) or fps <= 0:
            LOG.warning("Skipping %s: missing frame bounds or valid fps", path.name)
            continue
        if end < start:
            LOG.warning("Skipping %s: last_frame precedes start_frame", path.name)
            continue
        intervals.append(
            Interval(max(0.0, start / fps - padding), end / fps + padding)
        )

    if not intervals:
        raise ValueError(f"No rally intervals found in {json_dir}")

    intervals.sort(key=lambda item: item.start)
    merged = [intervals[0]]
    for interval in intervals[1:]:
        previous = merged[-1]
        if interval.start <= previous.end:
            merged[-1] = Interval(previous.start, max(previous.end, interval.end))
        else:
            merged.append(interval)
    return merged


def _run(command: list[str]) -> None:
    LOG.debug("Running: %s", " ".join(command))
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"FFmpeg command failed with exit code {exc.returncode}") from exc


def _ffmpeg_executable() -> str:
    """Prefer the FFmpeg binary installed in this project's virtualenv."""
    try:
        from portable_ffmpeg import get_ffmpeg

        executable, _ = get_ffmpeg()
        if executable:
            return str(executable)
    except (ImportError, OSError, RuntimeError) as exc:
        LOG.debug("Could not initialize the project-local FFmpeg: %s", exc)

    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    raise FileNotFoundError(
        "Project-local FFmpeg is unavailable. Run `uv sync` to restore it in this "
        "project's virtual environment."
    )


def _ffprobe_executable() -> str:
    try:
        from portable_ffmpeg import get_ffmpeg

        _, executable = get_ffmpeg()
        if executable:
            return str(executable)
    except (ImportError, OSError, RuntimeError) as exc:
        LOG.debug("Could not initialize the project-local ffprobe: %s", exc)
    executable = shutil.which("ffprobe")
    if executable:
        return executable
    raise FileNotFoundError(
        "Project-local ffprobe is unavailable. Run `uv sync` to restore it in this "
        "project's virtual environment."
    )


def _probe_video_fps(ffprobe: str, source: Path) -> float:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        streams = json.loads(result.stdout).get("streams", [])
    except (AttributeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read a valid frame rate from {source}") from exc

    # Some files or FFprobe builds return more than one matching stream even
    # when v:0 is requested. Parse the structured stream entries individually
    # instead of treating the combined output as one fraction.
    for stream in streams:
        for value in (stream.get("r_frame_rate"), stream.get("avg_frame_rate")):
            if not value or value in {"0/0", "N/A"}:
                continue
            try:
                fps = float(fractions.Fraction(value))
            except (ValueError, ZeroDivisionError):
                continue
            if fps > 0:
                return fps
    raise ValueError(f"Could not read a valid frame rate from {source}")


def _extract_copy(ffmpeg: str, source: str, interval: Interval, output: Path) -> None:
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{interval.start:.6f}",
            "-i",
            source,
            "-t",
            f"{interval.end - interval.start:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-map_metadata",
            "0",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(output),
        ]
    )


def _extract_reencoded(
    ffmpeg: str,
    source: str,
    interval: Interval,
    output: Path,
    fps: float,
    preset: str,
    crf: int,
) -> None:
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{interval.start:.6f}",
            "-i",
            source,
            "-t",
            f"{interval.end - interval.start:.6f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-map_metadata",
            "0",
            "-c:v",
            "libx265",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-vf",
            f"fps={fps:.6f}",
            "-c:a",
            "copy",
            "-tag:v",
            "hvc1",
            "-fps_mode",
            "cfr",
            str(output),
        ]
    )


def _concat_copy(ffmpeg: str, segments: list[Path], output: Path) -> None:
    # ffconcat quoting: single quotes within a path are escaped with '\''.
    def quote(path: Path) -> str:
        return str(path.resolve()).replace("'", "'\\''")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".ffconcat", delete=False) as file:
        concat_file = Path(file.name)
        file.write("ffconcat version 1.0\n")
        for segment in segments:
            file.write(f"file '{quote(segment)}'\n")
    try:
        _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output),
            ]
        )
    finally:
        concat_file.unlink(missing_ok=True)


def _concat_crossfade(
    ffmpeg: str,
    source: Path,
    intervals: list[Interval],
    output: Path,
    transition: float,
    has_audio: bool,
    fps: float,
    preset: str,
    crf: int,
) -> None:
    durations = [round((item.end - item.start) * fps) / fps for item in intervals]
    if any(transition >= duration for duration in durations):
        raise ValueError("transition must be shorter than every rally clip")

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for interval in intervals:
        command.extend(
            [
                "-ss",
                f"{interval.start:.6f}",
                "-t",
                f"{interval.end - interval.start:.6f}",
                "-i",
                str(source),
            ]
        )

    filters: list[str] = []
    for index in range(len(intervals)):
        filters.append(
            f"[{index}:v:0]fps={fps:.6f},settb=AVTB,setpts=PTS-STARTPTS,"
            f"format=yuv420p10le[v{index}]"
        )
        if has_audio:
            filters.append(f"[{index}:a:0]asetpts=PTS-STARTPTS[a{index}]")

    timeline_duration = durations[0]
    previous_video = "v0"
    previous_audio = "a0"
    for index in range(1, len(intervals)):
        next_video = f"vx{index}"
        filters.append(
            f"[{previous_video}][v{index}]xfade=transition=fade:"
            f"duration={transition:.6f}:offset={timeline_duration - transition:.6f}"
            f"[{next_video}]"
        )
        previous_video = next_video
        if has_audio:
            next_audio = f"ax{index}"
            filters.append(
                f"[{previous_audio}][a{index}]acrossfade=d={transition:.6f}"
                f":c1=tri:c2=tri[{next_audio}]"
            )
            previous_audio = next_audio
        timeline_duration += durations[index] - transition

    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            f"[{previous_video}]",
        ]
    )
    if has_audio:
        command.extend(["-map", f"[{previous_audio}]"])
    command.extend(
        [
            "-map_metadata",
            "0",
            "-c:v",
            "libx265",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-tag:v",
            "hvc1",
            "-fps_mode",
            "cfr",
        ]
    )
    if has_audio:
        command.extend(["-c:a", "aac", "-b:a", "256k"])
    command.extend(["-movflags", "+faststart", str(output)])
    _run(command)


def export(
    video_path: str,
    json_dir: str,
    output_dir: str,
    padding: float = DEFAULT_PADDING_SECONDS,
    split_dir: str | None = None,
    reencode: bool = False,
    transition: float = 0.0,
    preset: str = "slow",
    crf: int = 16,
) -> Path:
    if padding < 0:
        raise ValueError("padding must be greater than or equal to 0")
    if transition < 0:
        raise ValueError("transition must be greater than or equal to 0")
    if not 0 <= crf <= 51:
        raise ValueError("crf must be between 0 and 51")
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    ffmpeg = _ffmpeg_executable()

    intervals = load_intervals(json_dir, padding)
    ffprobe = _ffprobe_executable()
    fps = _probe_video_fps(ffprobe, source)
    has_audio = bool(
        subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(source),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    crossfade = transition > 0 and len(intervals) > 1
    if crossfade:
        reencode = True
        LOG.info(
            "Applying %.3f-second video%s crossfade with x265 preset %s",
            transition,
            "/audio" if has_audio else "",
            preset,
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    combined = destination / "combined_clean.mp4"

    if split_dir:
        split_folder = Path(split_dir)
        split_folder.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="clean_rallies_") as temp_dir:
        temp = Path(temp_dir)
        segments: list[Path] = []
        for index, interval in enumerate(intervals, start=1):
            if crossfade and not split_dir:
                continue
            segment = temp / f"rally_{index:04d}.mp4"
            if reencode:
                _extract_reencoded(
                    ffmpeg, str(source), interval, segment, fps, preset, crf
                )
            else:
                _extract_copy(ffmpeg, str(source), interval, segment)
            segments.append(segment)
            if split_dir:
                split_output = Path(split_dir) / segment.name
                shutil.copy2(segment, split_output)
                LOG.info("Saved %s", split_output)
        if crossfade:
            _concat_crossfade(
                ffmpeg,
                source,
                intervals,
                combined,
                transition,
                has_audio,
                fps,
                preset,
                crf,
            )
        else:
            _concat_copy(ffmpeg, segments, combined)

    LOG.info("Saved %d merged rally interval(s) to %s", len(intervals), combined)
    return combined


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create clean rally footage from the source video without overlays"
    )
    parser.add_argument("--video_path", required=True, help="Original source video")
    parser.add_argument("--json_dir", help="Directory containing track_*.json files")
    parser.add_argument("--output_dir", help="Output folder; defaults beside the source")
    parser.add_argument("--split_dir", help="Optional folder for individual merged rally clips")
    parser.add_argument(
        "--padding",
        type=float,
        default=DEFAULT_PADDING_SECONDS,
        help="Seconds to retain before and after each rally (default: %(default).3f)",
    )
    parser.add_argument(
        "--reencode",
        action="store_true",
        help="Frame-accurate high-quality HEVC re-encoding (CRF 16); default is stream copy",
    )
    parser.add_argument(
        "--transition",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help=(
            "Crossfade length between rally clips; enables high-quality re-encoding "
            "(default: disabled)"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=(
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
        ),
        default="slow",
        help="x265 speed/compression preset for re-encoding (default: slow)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=16,
        metavar="0-51",
        help="x265 quality/size target; higher values make smaller files (default: 16)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    source = Path(args.video_path)
    output_root = Path(args.output_dir or "output")
    output_dir = output_root / source.stem
    json_dir = args.json_dir or str(output_dir / "tracks")
    try:
        export(
            video_path=args.video_path,
            json_dir=json_dir,
            output_dir=output_dir,
            padding=args.padding,
            split_dir=args.split_dir,
            reencode=args.reencode,
            transition=args.transition,
            preset=args.preset,
            crf=args.crf,
        )
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
