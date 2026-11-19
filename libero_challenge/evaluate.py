"""Evaluate the public JPEG agent or explicitly select the old RGB-D baseline."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .environment import episodes, reset
from .practice_scenes import GROUPS
from .policy import run_policy
from .smoke import ROOT, TASKS
from .vision import Camera


STEP_BUDGETS = {"black-bowl": 230, "alphabet-soup": 290, "soup-and-sauce": 530}


def frame_bgr(env, size):
    rgb = env.sim.render(size, size, camera_name="agentview")
    return np.ascontiguousarray(np.flipud(rgb)[:, :, ::-1])


def evaluate_rgbd(args):
    selected = TASKS if args.task == "all" else (args.task,)
    for task in selected:
        with episodes(task, args.image_size, use_camera_obs=False) as (env, instruction, states):
            if args.start + args.episodes > len(states):
                raise ValueError(f"{task} contains {len(states)} initial states.")

            def capture():
                return env.sim.render(args.image_size, args.image_size, camera_name="agentview", depth=True)

            for index in range(args.start, args.start + args.episodes):
                started = time.perf_counter()
                obs = reset(env, states[index], args.seed)
                camera = Camera.from_simulator(env.sim, "agentview", args.image_size)
                step = env.step
                video = None
                if args.video:
                    directory = ROOT / "outputs" / "videos"
                    directory.mkdir(parents=True, exist_ok=True)
                    path = directory / f"{task}-{index:02d}-seed{args.seed}.mp4"
                    # LIBERO control is 20 Hz, so recording every other step gives 10 fps.
                    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (384, 384))
                    if not video.isOpened():
                        raise RuntimeError(f"Cannot open video writer: {path}")
                    tick = 0

                    def step(action):
                        nonlocal tick
                        result = env.step(action)
                        tick += 1
                        if tick % 2 == 0:
                            video.write(frame_bgr(env, 384))
                        return result

                budget = args.max_steps or STEP_BUDGETS[task]
                try:
                    steps, attempts, error = run_policy(
                        step, obs, capture, camera, task, instruction, budget, args.attempts,
                    )
                finally:
                    if video is not None:
                        video.release()
                yield {"task": task, "instruction": instruction, "init_index": index,
                       "seed": args.seed, "image_size": args.image_size, "max_steps": budget,
                       "success": bool(env.check_success()), "steps": steps, "attempts": attempts,
                       "seconds": round(time.perf_counter() - started, 3), "error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jpeg", "rgbd"), default="jpeg")
    parser.add_argument("--group", choices=tuple(GROUPS), default="public")
    parser.add_argument("--task", choices=("all", *(case.name for group in GROUPS.values() for case in group)),
                        default="all")
    parser.add_argument("--start", type=int)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--image-size", type=int, help="RGB-D baseline only. JPEG input is always 128×128.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int, help="Override the selected backend's step budget.")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--package", type=Path, help="Load the JPEG strategy from a submission ZIP.")
    parser.add_argument("--kit", type=Path, default=ROOT / "outputs" / "official-starter",
                        help="Extracted official starter, required with --package.")
    parser.add_argument("--video", action="store_true", help="Save MP4 rollouts under outputs.")
    args = parser.parse_args()
    if (args.start is not None and args.start < 0 or args.seed is not None and args.seed < 0
            or args.episodes < 1 or args.attempts < 1):
        parser.error("Indices and seed must be nonnegative, and counts must be positive.")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("The step budget must be positive.")
    available = GROUPS[args.group]
    if args.task != "all" and args.task not in {case.name for case in available}:
        parser.error("--task must belong to --group.")
    if args.backend == "rgbd":
        if args.group != "public" or args.package is not None:
            parser.error("The RGB-D baseline only supports the public group in the current source tree.")
        args.start = args.start or 0
        args.seed = args.seed or 0
        args.image_size = args.image_size if args.image_size is not None else 160
        if not 96 <= args.image_size <= 480:
            parser.error("RGB-D supports image sizes from 96 to 480.")
        results = evaluate_rgbd(args)
    else:
        if args.image_size not in (None, 128):
            parser.error("JPEG observations are always 128×128.")
        if args.package is not None and (not args.package.is_file()
                or not (args.kit / "evaluation_adapters" / "minecraft_agent.py").is_file()):
            parser.error("--package needs a ZIP and --kit needs the extracted official starter.")
        from .jpeg_evaluation import evaluate_jpeg
        results = evaluate_jpeg(args)
    summary = {}
    with closing(results):
        for result in results:
            scores = summary.setdefault(result["task"], {"successes": 0, "episodes": 0})
            scores["successes"] += int(result["success"])
            scores["episodes"] += 1
            print(json.dumps(result, allow_nan=False), flush=True)
    print(json.dumps({"summary": summary}))


if __name__ == "__main__":
    main()
