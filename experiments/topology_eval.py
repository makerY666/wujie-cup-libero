"""Second-wave optimisation: direct path topology + kinematics-aware feedforward.

Two variants on top of the gain-compensated controller:

* direct : remove the intermediate "above" waypoints (approach the grasp/release
           pose in one straight move) and stop paying a ramp+tail per waypoint;
* axis   : replace the uniform gain compensation 1/0.30 with per-axis gains from
           the step-response calibration (x 0.234, y 0.258, z 0.27), so every axis
           is deadbeat at the same time;
* both   : the two combined.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import libero_control_eval as lce  # noqa: E402
import optimized_eval as opt  # noqa: E402

AXIS_ALPHA = (0.234, 0.258, 0.27)


class DirectController(opt.OptimizedController):
    def __init__(self, *args, direct=False, axis_gain=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.direct = direct
        self.axis_gain = axis_gain
        if axis_gain:
            self.gain = np.array([1.0 / a for a in AXIS_ALPHA], dtype=float)
        self.probes = []

    def grasp(self, obj):
        low, high = self.aabb(obj)
        centre = (low + high) / 2
        top = float(high[2])
        radius = float(max(high[0] - low[0], high[1] - low[1]) / 2)
        wide = radius > 0.045
        offset = (radius - 0.018) if wide else 0.0
        target_z = top if wide else top - 0.004
        self.carried_height = float(high[2] - low[2])
        for attempt in range(3):
            target = [centre[0], centre[1] + offset, target_z - 0.004 * attempt]
            if self.direct and wide:
                ok = self.move_to(target, -1.0, budget=110)
            else:
                self.move_to([centre[0], centre[1] + offset, top + opt.APPROACH], -1.0, budget=60)
                ok = self.move_to(target, -1.0, budget=60)
            if not ok:
                if self.success:
                    return True
            self.hold_gripper(1.0, self.close_steps)
            before = self.aabb(obj)[0][2]
            self.move_to([centre[0], centre[1] + offset, target_z + opt.LIFT], 1.0, budget=55)
            after = self.aabb(obj)[0][2]
            if self.success:
                return True
            if after - before > 0.02:
                held_low, held_high = self.aabb(obj)
                held_centre = (held_low + held_high) / 2
                eef = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
                self.place_offset = eef[:2] - held_centre[:2]
                return True
            self.retries += 1
            self.hold_gripper(-1.0, 8)
            self.move_to([centre[0], centre[1] + offset, top + 0.06], -1.0, budget=40)
            if self.direct and attempt == 0:
                # fall back to the conservative above-then-descend approach
                self.move_to([centre[0], centre[1] + offset, top + opt.APPROACH], -1.0, budget=40)
        return False

    def place(self, obj, target, predicate):
        low, high = self.aabb(self.target_body(target))
        centre = (low + high) / 2
        top = float(high[2])
        release_z = top + self.carried_height + (0.02 if predicate == "in" else 0.004)
        release_xy = np.asarray(centre[:2], dtype=float) + self.place_offset
        above = release_z + (opt.BASKET_CLEARANCE if predicate == "in" else opt.APPROACH)
        if self.direct and predicate != "in":
            if not self.move_to([release_xy[0], release_xy[1], release_z], 1.0, budget=100):
                if self.success:
                    return True
        else:
            if not self.move_to([release_xy[0], release_xy[1], above], 1.0, budget=90):
                if self.success:
                    return True
            self.move_to([release_xy[0], release_xy[1], release_z], 1.0, budget=50)
        self.hold_gripper(-1.0, self.open_steps)
        if self.success:
            return True
        self.move_to([release_xy[0], release_xy[1], release_z + 0.05], -1.0, budget=25)
        return self.success


def run_episode(task, mode, init_state, direct, axis_gain,
                close_steps=opt.CLOSE_STEPS, open_steps=opt.OPEN_STEPS):
    env, states, task_obj = lce.create_env(task, task["max_steps"])
    try:
        obs = env.set_init_state(states[init_state])
        for _ in range(lce.WARMUP):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if env.check_success():
            raise ValueError("initial state already successful")
        controller = DirectController(env, mode, task["max_steps"], task["reference"],
                                      direct=direct, axis_gain=axis_gain,
                                      close_steps=close_steps, open_steps=open_steps)
        lce.prime(controller, obs)
        started = time.monotonic()
        result = controller.run()
        result.update(task=task["key"], mode=mode, init_state=init_state,
                      stalls=getattr(controller, "stalls", 0),
                      path=round(controller.path, 4),
                      segments=controller.segments,
                      close_steps=close_steps, open_steps=open_steps,
                      reference_steps=[task["reference"]] * len(controller.target_steps),
                      target_trace=controller.target_trace,
                      wall_seconds=round(time.monotonic() - started, 1))
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="T1,T2,T3")
    parser.add_argument("--variants", default="direct,axis,both")
    parser.add_argument("--init-states", default="0,1,2")
    parser.add_argument("--out", default=str(ROOT / "report" / "analysis" / "libero_topology.json"))
    parser.add_argument("--close-steps", type=int, default=opt.CLOSE_STEPS)
    parser.add_argument("--open-steps", type=int, default=opt.OPEN_STEPS)
    args = parser.parse_args()
    variants = {
        "direct": dict(direct=True, axis_gain=False),
        "axis": dict(direct=False, axis_gain=True),
        "both": dict(direct=True, axis_gain=True),
    }
    records = []
    output = Path(args.out)
    for task in [t for t in lce.TASKS if t["key"] in args.tasks.split(",")]:
        for name in args.variants.split(","):
            for init_state in [int(v) for v in args.init_states.split(",")]:
                print(f"== {task['key']} {name} init={init_state}", flush=True)
                try:
                    result = run_episode(task, "gc030", init_state,
                                         close_steps=args.close_steps, open_steps=args.open_steps,
                                         **variants[name])
                    result["variant"] = name
                except BaseException as error:
                    result = {"task": task["key"], "mode": "gc030", "init_state": init_state,
                              "variant": name, "success": False, "steps": 0,
                              "reason": f"error: {type(error).__name__}: {error}"}
                print(json.dumps({k: result[k] for k in ("task", "variant", "init_state",
                                                         "success", "steps", "automatic_score")
                                  if k in result}, ensure_ascii=False), flush=True)
                records.append(result)
                output.write_text(json.dumps({"episodes": records}, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    print("saved", output)


if __name__ == "__main__":
    main()
