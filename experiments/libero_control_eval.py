"""Real-LIBERO controlled experiment for the technical report.

Why this exists
---------------
The report's offline servo model (fig. 4) only validates the skill layer against a
synthetic first-order plant.  This script runs the *real* LIBERO scenes from the
official dev kit on the real physics engine, reproducing the official reset and
scoring protocol (init states, seeds, 10-step warm-up, native BDDL predicates,
per-target attainment steps, official score formula), but replaces the
vision-language policy with a scripted controller that reads privileged object
poses from the simulator.

That substitution is deliberate and must be reported as such: the numbers measure
the *control layer* (skill expansion, braking strategy, grasp verification,
rim-pinch grasp synthesis), not the submitted agent's perception or language
understanding.  No model API is called here, so the run is independent of the
evaluation gateway.

Task definitions come from kit_ra/evaluation_adapters/libero_tasks.py:
  T1 libero_spatial / task 2 / 600 steps
  T2 libero_object  / task 0 / 600 steps
  T3 libero_10      / task 0 / 1000 steps
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # .../wujie
LIBERO_ROOT = Path(os.environ.get("LIBERO_ROOT", ROOT / "third_party" / "LIBERO"))
KIT = ROOT / "kit_ra"
CONFIG = Path(os.environ.get("LIBERO_CONFIG_PATH", ROOT / ".envtools" / "libero-config"))

os.environ.setdefault("MUJOCO_GL", "wgl")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(CONFIG))
os.environ.setdefault("TEMP", str(ROOT / ".envtools" / "tmp"))
os.environ.setdefault("TMP", str(ROOT / ".envtools" / "tmp"))
for entry in (str(LIBERO_ROOT), str(KIT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import mujoco  # noqa: E402
from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

CAMERA = 128
WARMUP = 10
TOLERANCE = 0.006
TASKS = [
    dict(key="T1", suite="libero_spatial", task_id=2, max_steps=600, reference=300),
    dict(key="T2", suite="libero_object", task_id=0, max_steps=600, reference=300),
    dict(key="T3", suite="libero_10", task_id=0, max_steps=1000, reference=600),
]
# gain-compensated modes: u = clip(delta / (alpha_eff * 0.05)), i.e. divide the
# proportional command by the measuread servo gain so that one step removes the
# whole error (deadbeat) once the command is unsaturated.
GAINS = {"gc0275": 1.0 / 0.275, "gc030": 1.0 / 0.30, "gc035": 1.0 / 0.35}
MODES = {
    "gc0275": lambda error: 1.0,
    "gc030": lambda error: 1.0,
    "gc035": lambda error: 1.0,
    "fixed03": lambda error: 0.3,
    "fixed10": lambda error: 1.0,
    "adaptive2": lambda error: max(0.05, min(1.0, error / (0.05 * 2))),
    "adaptive1": lambda error: max(0.05, min(1.0, error / (0.05 * 1))),
    "fixed06": lambda error: 0.6,
}


def create_env(task, max_steps):
    suite = benchmark.get_benchmark_dict()[task["suite"]](task_order_index=0)
    task_obj = suite.get_task(task["task_id"])
    bddl = suite.get_task_bddl_file_path(task["task_id"])
    env = OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=CAMERA, camera_widths=CAMERA,
        horizon=max_steps + 10, ignore_done=True, control_freq=20,
    )
    env.seed(42)
    env.reset()
    renderer = env.sim._render_context_offscreen
    renderer.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    renderer.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    env.sim.model.vis.quality.offsamples = 0
    renderer.update_offscreen_size(CAMERA, CAMERA)
    states = torch.load(
        Path(get_libero_path("init_states")) / task_obj.problem_folder / task_obj.init_states_file,
        map_location="cpu", weights_only=False,
    )
    return env, states, task_obj


def native_targets(env):
    core = env.env
    return [bool(core._eval_predicate(goal)) for goal in core.parsed_problem["goal_state"]]


def goal_pairs(env):
    return [(obj, target, predicate)
            for predicate, obj, target in env.env.parsed_problem["goal_state"]]


class ScriptedController:
    """Skill layer under test: privileged object poses + 7-D OSC actions."""

    def __init__(self, env, mode, max_steps, reference):
        self.env = env
        self.mode = mode
        self.cap = MODES[mode]
        self.gain = GAINS.get(mode, 1.0)
        self.max_steps = max_steps
        self.reference = reference
        self.steps = 0
        self.success = False
        self.targets = None
        self.target_steps = [None] * len(env.env.parsed_problem["goal_state"])
        self.target_trace = []
        self.obs = None
        self.retries = 0
        self.actions = 0
        self.carried_height = 0.06
        self.place_offset = np.zeros(2)

    # ---- primitives -------------------------------------------------
    def refresh(self, obs):
        self.obs = obs
        self.actions += 1
        self.env.sim.forward()
        states = native_targets(self.env)
        # Official rule: a goal that stops holding loses its credit, and a goal
        # that is restored is timed from the start of its final uninterrupted run.
        for index, state in enumerate(states):
            if not state:
                self.target_steps[index] = None
            elif self.target_steps[index] is None:
                self.target_steps[index] = self.actions
        self.target_trace.append([bool(state) for state in states])
        self.success = bool(self.env.check_success())
        self.targets = states
        return self.success

    def send(self, vec, gripper):
        error = float(np.linalg.norm(np.asarray(vec, dtype=float)))
        cap = self.cap(error)
        action = list(np.clip(np.asarray(vec, dtype=float) * self.gain / 0.05, -cap, cap))
        obs, _, _, _ = self.env.step([*action, 0.0, 0.0, 0.0, float(gripper)])
        return self.refresh(obs)

    def move_to(self, target, gripper, budget=180, tolerance=TOLERANCE):
        for _ in range(budget):
            if self.actions >= self.max_steps:
                return False
            delta = np.asarray(target, dtype=float) - np.asarray(self.obs["robot0_eef_pos"])
            if float(np.linalg.norm(delta)) < tolerance:
                return True
            if self.send(delta, gripper):
                return True
        return False

    def hold_gripper(self, value, steps):
        for _ in range(steps):
            if self.actions >= self.max_steps:
                return
            if self.send([0.0, 0.0, 0.0], value):
                return

    def aabb(self, name):
        model, data = self.env.sim.model, self.env.sim.data
        body = name + "_main" if (name + "_main") in model.body_names else name
        if body not in model.body_names:
            candidates = [b for b in model.body_names
                          if b.startswith(name) and not b.endswith("_to_robot0_eef")]
            if not candidates:
                raise KeyError(f"no body for {name}")
            body = candidates[0]
        bid = model.body_name2id(body)
        lows, highs = [], []
        for gi in range(model.ngeom):
            if model.geom_bodyid[gi] != bid:
                continue
            box = model.geom_aabb[gi]
            xmat = data.geom_xmat[gi].reshape(3, 3)
            center = data.geom_xpos[gi] + xmat @ box[0:3]
            extent = np.abs(xmat) @ box[3:6]
            lows.append(center - extent)
            highs.append(center + extent)
        if not lows:
            raise RuntimeError(f"no geoms for body {body}")
        return np.min(lows, axis=0), np.max(highs, axis=0)

    # ---- task routines ----------------------------------------------
    def grasp(self, obj):
        low, high = self.aabb(obj)
        self.carried_height = float(high[2] - low[2])
        center = (low + high) / 2
        top = float(high[2])
        radius = float(max(high[0] - low[0], high[1] - low[1]) / 2)
        wide = radius > 0.045          # wider than the 77 mm gripper opening
        offset = (radius - 0.018) if wide else 0.0
        target_z = top if wide else top - 0.004
        approach = [center[0], center[1] + offset, top + 0.12]
        if not self.move_to(approach, -1.0):
            return False
        for attempt in range(3):
            if self.move_to([center[0], center[1] + offset, target_z - 0.004 * attempt],
                            -1.0, budget=70):
                pass
            self.hold_gripper(1.0, 20)
            before = self.aabb(obj)[0][2]
            self.move_to([center[0], center[1] + offset, target_z + 0.14], 1.0, budget=80)
            after = self.aabb(obj)[0][2]
            if self.success:
                return True
            if after - before > 0.025:
                held_low, held_high = self.aabb(obj)
                held_center = (held_low + held_high) / 2
                eef = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
                self.place_offset = eef[:2] - held_center[:2]
                return True
            self.retries += 1
            self.hold_gripper(-1.0, 10)
            self.move_to([center[0], center[1] + offset, top + 0.12], -1.0, budget=60)
        return False

    @staticmethod
    def target_body(name):
        for suffix in ("_contain_region", "_region"):
            if name.endswith(suffix):
                return name[:-len(suffix)]
        return name

    def place(self, obj, target, predicate):
        low, high = self.aabb(self.target_body(target))
        center = (low + high) / 2
        top = float(high[2])
        clearance = 0.030 if predicate == "in" else 0.006
        release_z = top + self.carried_height + clearance
        release_xy = np.asarray(center[:2], dtype=float) + self.place_offset
        above = [release_xy[0], release_xy[1], release_z + 0.12]
        if not self.move_to(above, 1.0):
            return False
        self.move_to([release_xy[0], release_xy[1], release_z], 1.0, budget=90)
        self.hold_gripper(-1.0, 18)
        self.hold_gripper(-1.0, 6)          # let the object settle
        self.move_to([release_xy[0], release_xy[1], release_z + 0.14], -1.0, budget=60)
        return self.success

    def run(self):
        for obj, target, predicate in goal_pairs(self.env):
            if self.success:
                break
            if not self.grasp(obj):
                return self.report("grasp_failed")
            if not self.place(obj, target, predicate):
                self.retries += 1
                if self.actions >= self.max_steps:
                    break
        return self.report("ok" if self.success else "place_failed")

    def report(self, reason):
        completed = [step is not None for step in self.target_steps]
        count = len(self.target_steps)
        completion = 60.0 * sum(completed) / count
        efficiency = 0.0
        for step, done in zip(self.target_steps, completed):
            if done:
                efficiency += 40.0 / count * max(0.0, min(1.0, 1.5 - step / self.reference))
        return {
            "success": bool(self.success),
            "steps": self.actions,
            "reason": reason,
            "target_steps": self.target_steps,
            "completion_score": round(completion, 2),
            "efficiency_score": round(efficiency, 2),
            "automatic_score": round(completion + efficiency, 2),
            "retries": self.retries,
        }


def prime(controller, obs):
    """Load the settled observation and align scoring with control step 1."""
    controller.refresh(obs)
    controller.actions = 0
    controller.target_steps = [None] * len(controller.target_steps)
    controller.target_trace = []
    return controller


def run_episode(task, mode, init_state, max_steps):
    env, states, task_obj = create_env(task, max_steps)
    try:
        if init_state >= len(states):
            raise ValueError("init state unavailable")
        obs = env.set_init_state(states[init_state])
        for _ in range(WARMUP):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if env.check_success():
            raise ValueError("initial state already successful")
        controller = ScriptedController(env, mode, max_steps, task["reference"])
        prime(controller, obs)
        started = time.monotonic()
        result = controller.run()
        result.update(task=task["key"], mode=mode, init_state=init_state,
                      wall_seconds=round(time.monotonic() - started, 1),
                      reference_steps=[task["reference"]] * len(controller.target_steps),
                      target_trace=controller.target_trace,
                      instruction=task_obj.language)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="T1,T2,T3")
    parser.add_argument("--modes", default="fixed03,adaptive")
    parser.add_argument("--init-states", default="0,1,2")
    parser.add_argument("--out", default=str(ROOT / "report" / "analysis" / "libero_real.json"))
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    wanted = [task for task in TASKS if task["key"] in args.tasks.split(",")]
    modes = args.modes.split(",")
    init_states = [int(v) for v in args.init_states.split(",")]
    records = []
    output = Path(args.out)
    if args.append and output.is_file():
        records = json.loads(output.read_text(encoding="utf-8")).get("episodes", [])

    for task in wanted:
        for mode in modes:
            for init_state in init_states:
                print(f"== {task['key']} {mode} init={init_state}", flush=True)
                try:
                    result = run_episode(task, mode, init_state, task["max_steps"])
                except BaseException as error:  # keep the batch alive
                    result = {"task": task["key"], "mode": mode, "init_state": init_state,
                              "success": False, "steps": 0,
                              "reason": f"error: {type(error).__name__}: {error}"}
                print(json.dumps(result, ensure_ascii=False), flush=True)
                records.append(result)
                output.write_text(json.dumps({"episodes": records}, ensure_ascii=False, indent=2),
                                  encoding="utf-8")

    print("saved", output)


if __name__ == "__main__":
    main()
