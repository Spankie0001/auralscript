#!/usr/bin/env python3
"""AuralScript quick comparison. Requires Python 3 and FFmpeg with ebur128.
Run python auralscript_compare.py A.mp3 B.wav --limit 240
Positive margins are seconds available. The limit is exclusive.
"""
import argparse
from pathlib import Path
import re
import subprocess


def measure(path):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-xerror",
        "-i", str(path.resolve()), "-map", "0:a:0",
        "-af", "asetpts=N/SR/TB,ebur128=peak=true:framelog=verbose",
        "-progress", "pipe:1", "-f", "null", "-"
    ], capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise ValueError(result.stderr.strip()[-300:])

    times = re.findall(r"^out_time_us=(\d+)$", result.stdout, re.M)
    summary = result.stderr.rsplit("Summary:", 1)[-1]
    values = dict(re.findall(r"^\s*(I|LRA|Peak):\s+([-\d.]+|-inf)\s", summary, re.M))
    if not times or int(times[-1]) <= 0 or len(values) != 3:
        raise ValueError("Missing audio timing or EBU R128 summary")
    return int(times[-1]) / 1e6, *(float(values[k]) for k in ("I", "LRA", "Peak"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--limit", type=int, default=240, help="exclusive seconds")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("Use a positive duration")
    print("File\tSeconds\tMargin_s\tUnder_limit\tLUFS\tLRA_LU\tTruePeak_dBTP")
    for path in args.files:
        try:
            seconds, loudness, spread, peak = measure(path)
        except (OSError, ValueError) as error:
            parser.error(f"{path}: {error}")
        status = "YES" if seconds < args.limit else "NO"
        print(f"{path.name}\t{seconds:.3f}\t{args.limit-seconds:+.3f}\t"
              f"{status}\t{loudness}\t{spread}\t{peak}")


if __name__ == "__main__":
    main()
