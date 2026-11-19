"""Run the official starter's practice entry point with the local Windows simulator."""

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from libero_challenge.smoke import configure_libero


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=ROOT / "outputs" / "official-starter")
    parser.add_argument("--package", type=Path, default=ROOT / "outputs" / "agent.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "official-windows")
    parser.add_argument("--time-seconds", type=int, default=1800)
    args = parser.parse_args()
    kit = args.kit.resolve()
    entry = kit / "practice.py"
    scenes = kit / "practice-scenes.json"
    if not (entry.is_file() and scenes.is_file() and args.package.is_file()):
        parser.error("Extract the official starter to --kit and build --package first.")
    configure_libero()
    command = [sys.executable, "-B", str(entry), "--package", str(args.package.resolve()),
               "--scenes", str(scenes), "--output", str(args.output.resolve()),
               "--time-seconds", str(args.time_seconds)]
    with TemporaryDirectory(prefix="wujie-ffmpeg-") as folder:
        env = os.environ.copy()
        if shutil.which("ffmpeg") is None and importlib.util.find_spec("imageio_ffmpeg") is not None:
            from imageio_ffmpeg import get_ffmpeg_exe

            shutil.copyfile(get_ffmpeg_exe(), Path(folder) / "ffmpeg.exe")
            env["PATH"] = folder + os.pathsep + env["PATH"]
        subprocess.run(command, cwd=kit, env=env, check=True)


if __name__ == "__main__":
    main()
