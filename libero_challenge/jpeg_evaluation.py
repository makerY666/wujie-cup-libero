"""Windows practice: native LIBERO physics and public JPEG observations."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

from .environment import reset, scene
from .jpeg import CAMERAS, IMAGE_SIZE, public_observation, valid_action
from .practice_scenes import GROUPS
from .smoke import ROOT


def cases(args):
    source = GROUPS[args.group]
    for original in source:
        if args.task not in ("all", original.name):
            continue
        start = original.initial if args.start is None else args.start
        for index in range(start, start + args.episodes):
            yield replace(original, initial=index, seed=original.seed if args.seed is None else args.seed,
                          budget=args.max_steps or original.budget)


def disable_effects(sim):
    import mujoco

    renderer = sim._render_context_offscreen
    renderer.gl_ctx.make_current()
    renderer.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    renderer.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    sim.model.vis.quality.offsamples = 0
    renderer.update_offscreen_size(IMAGE_SIZE, IMAGE_SIZE)


def pull_position(env):
    model, data = env.sim.model, env.sim.data
    name = next(name for name in model.body_names if name.startswith("alphabet_soup_") and name.endswith("_main"))
    return data.body_xpos[model.body_name2id(name)].copy()


def metric_finishes(env, case, initial):
    if case.measure_pull:
        delta = pull_position(env) - initial
        return [bool(.045 <= delta[0] <= .075 and abs(delta[1]) < .025 and abs(delta[2]) < .025)]
    core = env.env
    return [bool(core._eval_predicate(goal)) for goal in core.parsed_problem["goal_state"]]


def run_case(agent, env, observation, case, definition, video):
    instruction = case.instruction or definition.language
    agent.reset({"instruction": instruction, "suite": case.suite,
                 "task_name": definition.name, "max_steps": case.budget})
    initial = pull_position(env) if case.measure_pull else None
    invalid = 0
    valid = True
    previous_gripper = -1.
    attainment = [None] * case.targets
    path = None
    writer = None
    if video:
        import cv2

        directory = ROOT / "outputs" / "jpeg-videos"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{case.name}-{case.initial:02d}-seed{case.seed}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 20, (2 * IMAGE_SIZE, IMAGE_SIZE))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Cannot write replay: {path}")
    started = time.monotonic()
    steps = 0
    try:
        for index in range(case.budget):
            raw = public_observation(observation, index, valid)
            action = agent.act(raw)
            valid = valid_action(action)
            invalid += int(not valid)
            if not valid:
                action = [0.] * 6 + [previous_gripper]
            previous_gripper = action[-1]
            observation = env.step(action)[0]
            steps += 1
            if writer is not None:
                views = [observation[camera + "_image"][::-1, :, ::-1] for camera in CAMERAS]
                writer.write(np.ascontiguousarray(np.concatenate(views, axis=1)))
            finished = metric_finishes(env, case, initial)
            if len(finished) != len(attainment):
                raise ValueError("Unexpected number of public targets.")
            for slot, done in enumerate(finished):
                attainment[slot] = (attainment[slot] or steps) if done else None
            if all(finished) and not case.measure_pull:
                break
            if agent.policy.finished and (not case.measure_pull or index >= agent.policy.steps + 14):
                break
    finally:
        if writer is not None:
            writer.release()
    completion = 60 * sum(value is not None for value in attainment) / case.targets
    efficiency = sum(max(0., min(1., 1.5 - value / case.reference)) for value in attainment
                     if value is not None) * 40 / case.targets
    diagnostic = agent.policy
    success = all(attainment)
    error = None if success else diagnostic.failed or ("goal_not_satisfied" if diagnostic.finished else "step_limit")
    result = {"task": case.name, "instruction": instruction, "init_index": case.initial, "seed": case.seed,
              "image_size": IMAGE_SIZE, "backend": "jpeg", "success": success,
              "steps": steps, "invalid_actions": invalid, "attempts": diagnostic.attempts,
              "model_calls": diagnostic.model.episode_calls, "attainment_steps": attainment,
              "completion_score": round(completion, 4), "efficiency_score": round(efficiency, 4),
              "normalized_episode_score": round(completion + efficiency, 4),
              "seconds": round(time.monotonic() - started, 3), "error": error}
    if path is not None:
        result["replay"] = str(path.relative_to(ROOT))
    if initial is not None:
        result["displacement_m"] = (pull_position(env) - initial).tolist()
    if diagnostic.events:
        result["events"] = [{key: value.item() if isinstance(value, np.generic) else value
                             for key, value in event.items()} for event in diagnostic.events]
    return result


def evaluate_jpeg(args):
    if args.package is None:
        from agent import Agent

        config = json.loads(args.config.read_text(encoding="utf-8"))
        agent = Agent()
        agent.configure(config)
        yield from evaluate_cases(agent, args)
        return
    from tempfile import TemporaryDirectory
    import importlib

    with TemporaryDirectory(prefix="wujie-agent-") as temp:
        keys = [name for name in sys.modules
                if name == "libero_challenge" or name.startswith("libero_challenge.") or name == "model_api"]
        cached = {name: sys.modules.pop(name) for name in keys}
        old_path = sys.path[:]
        sys.path.insert(0, str(args.kit.resolve()))
        try:
            adapter = importlib.import_module("evaluation_adapters.minecraft_agent")
            agent = adapter.load_agent(args.package.resolve(), Path(temp) / "agent")
            yield from evaluate_cases(agent, args)
        finally:
            modules = sys.modules
            if modules is not None:
                sys.path[:] = old_path
                for name in list(modules):
                    if name == "libero_challenge" or name.startswith("libero_challenge.") or name == "model_api":
                        modules.pop(name)
                modules.update(cached)


def evaluate_cases(agent, args):
    open_gripper = [0.] * 6 + [-1.]
    for case in cases(args):
        with scene(case.suite, case.task, ignore_done=True, horizon=case.budget + 10) as (env, definition, states):
            if case.initial >= len(states):
                raise ValueError(f"{case.name} contains {len(states)} initial states.")
            observation = reset(env, states[case.initial], case.seed)
            disable_effects(env.sim)
            for _ in range(10):
                observation = env.step(open_gripper)[0]
            yield run_case(agent, env, observation, case, definition, args.video)
