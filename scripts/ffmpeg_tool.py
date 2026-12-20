#!/usr/bin/env python3
"""Run this project's virtualenv-local ffmpeg or ffprobe executable."""

import argparse
import subprocess
import sys

from portable_ffmpeg import get_ffmpeg


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the FFmpeg executable bundled in this project's virtualenv"
    )
    parser.add_argument("tool", choices=("ffmpeg", "ffprobe"))
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the tool")
    parsed = parser.parse_args()

    ffmpeg_path, ffprobe_path = get_ffmpeg()
    executable = ffmpeg_path if parsed.tool == "ffmpeg" else ffprobe_path
    if not executable:
        parser.error(f"The project-local {parsed.tool} executable is unavailable")
    return subprocess.run([str(executable), *parsed.args], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
