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


def check_agent_contract():
    import base64
    from dataclasses import replace
    from io import BytesIO
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from agent import Agent
    from .instructions import Reference, Skill, parse_instruction
    from .jpeg import CAMERAS as JPEG_CAMERAS
    from .jpeg import decode_views, public_observation, valid_action
    from .model_fallback import ModelFallback, model_plan, model_regions
    from .rgb_geometry import Camera, triangulate
    from .rgb_policy import SERVO_INPUT, SERVO_MEMORY, servo_command
    from .rgb_vision import Detection

    def require(condition, reason):
        if not condition:
            raise RuntimeError(reason)

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config["agent"]["model_fallback"] = False
    agent = Agent()
    agent.configure(config)
    raw = {camera: np.zeros((128, 128, 3), dtype=np.uint8) for camera in CAMERAS}
    for frame in raw.values():
        frame[:64, :, 0] = 240
    raw.update(robot0_eef_pos=[0., 0., 1.175], robot0_eef_quat=[1., 0., 0., 0.],
               robot0_gripper_qpos=[.038, -.038], robot0_joint_pos=[0.] * 7)
    observation = public_observation(raw, 0)
    decoded = decode_views(observation)
    require(len(decoded) == 2 and all(frame[5, 5, 0] < 10 < frame[-5, 5, 0]
                                     and frame.shape == (128, 128, 3) for frame in decoded.values()),
            "Both JPEG images must be upright and 128×128.")
    for payload in observation["images_jpeg_base64"].values():
        with Image.open(BytesIO(base64.b64decode(payload))) as image:
            require(image.format == "JPEG", "Camera transport is not JPEG.")
    agent.reset({"instruction": "An unintelligible task", "max_steps": 3})
    action = agent.act(observation)
    require(valid_action(action) and action[:6] == [0.] * 6 and agent.policy.failed == "unsupported_instruction",
            "Unknown instructions must produce a safe action without an API.")
    agent.reset({"instruction": "Set the dark bowl on the plate", "max_steps": 3})
    require(agent.policy.steps == 0 and not agent.policy.failed and not agent.policy.events,
            "Per-task state survived reset.")
    missing_view = dict(observation, images_jpeg_base64={"agentview": "not a JPEG"})
    for _ in range(3):
        require(valid_action(agent.act(missing_view)), "Malformed JPEG caused an invalid action.")
    require(agent.policy.failed == "missing_jpeg_views", "Malformed JPEG did not trigger recovery.")
    require(valid_action(agent.act(dict(observation, eef_position=[float("nan")] * 3))),
            "Exhausted step budget did not produce a valid neutral action.")

    def timeout(*_args, **_options):
        raise TimeoutError("mock timeout")

    fallback = ModelFallback({"agent": {"model_calls_per_task": 3, "model_calls_per_round": 3}})
    fallback.available = True
    fallback.client = SimpleNamespace(chat=timeout)
    require(fallback.query("test", observation, model_plan) is None and fallback.last_error == "TimeoutError",
            "Model timeout did not degrade to local recovery.")
    fallback.client = SimpleNamespace(chat=lambda *_args, **_options: '{"action":[0,0,0,0,0,0,1]}')
    require(fallback.query("test", observation, model_plan) is None and fallback.episode_calls == 2,
            "Model motor action was not rejected.")
    fallback.client = SimpleNamespace(chat=lambda *_args, **_options: '{"agentview":[8,9,13,15]}')
    require(fallback.query("test", observation, model_regions) == {"agentview": (8., 9., 13., 15.)},
            "Valid model grounding region was not accepted.")
    fallback.reset()
    require(fallback.round_calls == 3 and not fallback.episode_calls
            and fallback.query("test", observation, model_regions) is None,
            "Round budget was not enforced across task reset.")
    fallback = ModelFallback({})
    fallback.available = True
    fallback.client = SimpleNamespace(chat=lambda *_args, **_options: (
        '{"skills":[{"operation":"push","source":{"kind":"plate"},"direction":"front","distance_cm":6}]}'))
    require(fallback.plan("Advance the dish", observation)[0].distance == .06,
            "The official model fallback could not produce a validated skill.")
    between = parse_instruction("Pick the black bowl between the plate and the ramekin and place it on the plate")
    require(len(between) == 1 and between[0].source.between == ("plate", "ramekin"),
            "A landmark was mistaken for a source object.")
    beside = parse_instruction("Pick the akita black bowl next to the plate and place it on the plate")
    require(len(beside) == 1 and beside[0].source.near == "plate" and beside[0].target == Reference("plate"),
            "A nearby landmark must constrain the bowl without becoming a separate source.")
    require(not parse_instruction("Put the bowl next to the bicycle onto the plate"),
            "An unknown reference object must not be silently discarded.")
    sequence = parse_instruction("Put the black bowl on the plate and then shut the top drawer")
    require([skill.operation for skill in sequence] == ["place_on", "close"],
            "Sequential instruction did not retain both skills.")
    for phrase, source in (
            ("Set the black bowl nearest to the plate onto the dish", Reference("bowl", near="plate")),
            ("把盘子旁边的黑碗放到盘子上。", Reference("bowl", near="plate")),
            ("把盘子和小烤碗之间的黑碗放在盘子上。", Reference("bowl", between=("plate", "ramekin")))):
        require(parse_instruction(phrase) == [Skill("place_on", source, Reference("plate"))],
                "The rephrased landmark must select the same bowl.")
    drawers = [Skill("close", Reference("drawer", "bottom")), Skill("open", Reference("drawer", "top"))]
    for phrase in ("After shutting the bottom drawer, pull the top drawer open.",
                   "先关闭底层抽屉，再打开顶层抽屉。"):
        require(parse_instruction(phrase) == drawers, "Both drawer movements must retain their order.")
    for unsupported in ("Do not open the drawer", "Set the bowl next to the plate",
                        "After checking that the bottom drawer is closed, open the top drawer",
                        "Put the red mug and the soup can inside the basket",
                        "Put the soup can in the basket and the tomato sauce in the tray"):
        require(not parse_instruction(unsupported), "Incomplete rule parse must defer to model fallback.")
    first = Camera(np.array([0., 0., .35]), np.eye(3), 60)
    second = Camera(np.array([.16, 0., .43]), np.eye(3), 75)
    point = np.array([.028, -.025, .03])
    estimate = triangulate(first, first.project(point), second, second.project(point))
    require(estimate is not None and np.linalg.norm(estimate - point) < 1e-6,
            "The calibrated rays do not triangulate their common point.")
    span = np.array([.157, .157, .054])
    bowls = [Detection("bowl", np.array(position), np.zeros(2), span, cost)
             for position, cost in (([-.03, .176, .952], .055), ([-.16, .06, .952], .090),
                                    ([.107, .174, .952], .108))]
    stack = Skill("stack", Reference("bowl", "front"), Reference("bowl", "center"))
    agent.policy.camera_matches = lambda *_args, **_options: bowls
    source, support = agent.policy.stack_pair(None, stack)
    require(source is bowls[-1] and support is bowls[0],
            "Stacking must resolve both ordinals against the same bowl inventory.")
    safe = agent.policy.stack_grasp_direction(source, support, .052, 0)
    require(np.linalg.norm(source.position[:2] + .089 * safe - support.position[:2]) >= .085,
            "The open jaw can catch the support bowl while approaching the source rim.")
    bowls.pop()
    require(agent.policy.stack_pair(None, stack) == (None, None),
            "The median bowl cannot be inferred from only two observations.")
    cans = [Detection("soup", np.array([x, 0., .08]), np.zeros(2), np.full(3, .08), cost)
            for x, cost in ((-.15, .082), (.04, .089))]
    agent.policy.camera_matches = lambda *_args, **_options: cans
    candidate = agent.policy.visible(None, Reference("soup"))
    require(candidate is not None and candidate.needs_stereo,
            "An ambiguous can should be treated as a provisional view target.")
    wrist = SimpleNamespace(searches={JPEG_CAMERAS[1]: object()}, wrist=None)
    agent.policy.library.confirm = lambda *_args, **_options: candidate
    require(agent.policy.confirm_wrist(wrist, candidate) is None,
            "A planar match cannot authorize grasping a provisional can.")
    agent.policy.library.confirm = lambda *_args, **_options: replace(candidate, stereo=True)
    confirmed = agent.policy.confirm_wrist(wrist, candidate)
    require(confirmed is not None and confirmed.stereo,
            "A stereo match should confirm a provisional can.")
    error = np.array([.004, -.005, 0.])
    velocity = np.array([-.003, -.008, .009])
    command = servo_command(error, velocity, 1.)
    require(np.allclose(SERVO_MEMORY * velocity + SERVO_INPUT * command, .58 * error),
            "The servo must compensate for motion toward and away from the target.")
    require(np.allclose(servo_command(np.array([.1, -.1, 0.]), np.zeros(3), .6), [.6, -.6, 0.]),
            "The servo must respect the phase speed limit.")
    return {"jpeg_contract": "passed", "safe_recovery": "passed", "model_limits": "passed",
            "stereo_geometry": "passed", "stereo_disambiguation": "passed", "servo_feedback": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--agent-check", action="store_true", help="Check the agent contract without starting LIBERO.")
    args = parser.parse_args()
    if args.steps < 1 or args.image_size < 1:
        parser.error("--steps and --image-size must be positive.")
    if args.agent_check:
        print(json.dumps(check_agent_contract()))
        return

    configure_libero()
    selected = TASKS if args.task == "all" else (args.task,)
    for name in selected:
        result = check_task(*TASKS[name], args.seed, args.init_index, args.steps, args.image_size)
        print(json.dumps({"task": name, "environment_check": "passed", **result}))


if __name__ == "__main__":
    main()
