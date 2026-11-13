"""Run and score the three LIBERO policies on official initial states."""

import argparse
import json
import time

import cv2
import numpy as np

from .environment import episodes, reset
from .policy import run_policy
from .smoke import ROOT, TASKS
from .vision import Camera


STEP_BUDGETS = {"black-bowl": 230, "alphabet-soup": 290, "soup-and-sauce": 530}


def frame_bgr(env, size):
    rgb = env.sim.render(size, size, camera_name="agentview")
    return np.ascontiguousarray(np.flipud(rgb)[:, :, ::-1])


def evaluate(args):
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
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="Override the published suite budget, including settling.")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--video", action="store_true", help="Save rollouts as MP4 in outputs/videos.")
    args = parser.parse_args()
    if args.start < 0 or args.seed < 0 or args.episodes < 1 or args.attempts < 1:
        parser.error("Indices and seed must be nonnegative, and counts must be positive.")
    if not 96 <= args.image_size <= 480 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Use image sizes from 96 to 480 and a positive step budget.")
    summary = {}
    for result in evaluate(args):
        scores = summary.setdefault(result["task"], {"successes": 0, "episodes": 0})
        scores["successes"] += int(result["success"])
        scores["episodes"] += 1
        print(json.dumps(result), flush=True)
    print(json.dumps({"summary": summary}))


if __name__ == "__main__":
    main()
