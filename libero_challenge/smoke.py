"""Reset the challenge scenes and verify cameras, robot state and control."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "black-bowl": (
        "libero_spatial",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    ),
    "alphabet-soup": (
        "libero_object",
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    ),
    "soup-and-sauce": (
        "libero_10",
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    ),
}
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
ROBOT_STATE = {"robot0_eef_pos": 3, "robot0_eef_quat": 4, "robot0_gripper_qpos": 2}


def configure_libero():
    spec = importlib.util.find_spec("libero")
    if spec is None:
        raise RuntimeError("LIBERO is missing. Run python scripts/setup.py first.")
    package = Path(next(iter(spec.submodule_search_locations))) / "libero"
    config = ROOT / ".libero"
    datasets = ROOT / "datasets"
    config.mkdir(exist_ok=True)
    datasets.mkdir(exist_ok=True)
    paths = {
        "benchmark_root": package,
        "bddl_files": package / "bddl_files",
        "init_states": package / "init_files",
        "assets": package / "assets",
        "datasets": datasets,
    }
    # JSON is valid YAML. Absolute paths keep LIBERO's config independent of the working directory.
    (config / "config.yaml").write_text(
        json.dumps({key: str(path) for key, path in paths.items()}, indent=2),
        encoding="utf-8",
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")


def check_task(suite_name, task_name, seed, init_index, steps, image_size):
    import numpy as np
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark(suite_name)()
    task_id = suite.get_task_names().index(task_name)
    task = suite.get_task(task_id)
    states = suite.get_task_init_states(task_id)
    if not 0 <= init_index < len(states):
        raise ValueError(f"Initial state index must be in [0, {len(states) - 1}].")

    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(task_id),
        camera_heights=image_size,
        camera_widths=image_size,
    )
    try:
        env.seed(seed)
        env.reset()
        env.set_init_state(states[init_index])
        action = np.zeros(7, dtype=np.float32)
        action[-1] = -1.0  # Keep the gripper open while checking the control loop.
        for _ in range(steps):
            obs, reward, done, _ = env.step(action)
            if done:
                break

        for camera in CAMERAS:
            frame = obs[camera]
            if frame.shape != (image_size, image_size, 3) or frame.dtype != np.uint8:
                raise RuntimeError(f"Unexpected RGB frame from {camera}: {frame.shape}, {frame.dtype}")
            if frame.min() == frame.max():
                raise RuntimeError(f"Camera {camera} returned a uniform frame.")
        for key, size in ROBOT_STATE.items():
            if obs[key].shape != (size,) or not np.isfinite(obs[key]).all():
                raise RuntimeError(f"Invalid robot observation: {key}")

        return {
            "suite": suite_name,
            "task_id": task_id,
            "instruction": task.language,
            "init_index": init_index,
            "cameras": {camera: list(obs[camera].shape) for camera in CAMERAS},
            "robot_state": list(ROBOT_STATE),
            "reward": float(reward),
            "task_success": bool(env.check_success()),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()
    if args.steps < 1 or args.image_size < 1:
        parser.error("--steps and --image-size must be positive.")

    configure_libero()
    selected = TASKS if args.task == "all" else (args.task,)
    for name in selected:
        result = check_task(*TASKS[name], args.seed, args.init_index, args.steps, args.image_size)
        print(json.dumps({"task": name, "environment_check": "passed", **result}))


if __name__ == "__main__":
    main()
