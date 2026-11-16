"""Model-driven optimisation: stall detection + shortened waypoints, then re-measure.

Two changes follow directly from the step-count model
    N(D, k) ~= D / (alpha * 0.05 * sqrt(k)) + tau_tail
and from the trajectory audit:
  1. stall detection: a blocked descent burns the whole move budget at full
     command (76 wasted steps on T1/init1), so abort when no progress is made;
  2. shorter waypoints: approach/lift/transport clearances are cut and the final
     retreat is removed, because the success predicate is satisfied by the drop
     itself.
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

STALL_WINDOW = 8
STALL_DISTANCE = 0.0015      # metres over the window
APPROACH = 0.05              # waypoint clearance above grasp / release point
LIFT = 0.085                 # lift height after closing
BASKET_CLEARANCE = 0.06
CLOSE_STEPS = 12             # measured: 8 steps slips, 10 stable, 12 settled
OPEN_STEPS = 12


class OptimizedController(lce.ScriptedController):
    def __init__(self, *args, close_steps=CLOSE_STEPS, open_steps=OPEN_STEPS, **kwargs):
        super().__init__(*args, **kwargs)
        self.close_steps = close_steps
        self.open_steps = open_steps
        self.path = 0.0
        self.segments = []

    def send(self, vec, gripper):
        before = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
        done = super().send(vec, gripper)
        after = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
        self.path += float(np.linalg.norm(after - before))
        return done

    def move_to(self, target, gripper, budget=160, tolerance=lce.TOLERANCE):
        start = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
        steps0, path0 = self.actions, self.path
        ok = self._move_to(target, gripper, budget, tolerance)
        target = np.asarray(target, dtype=float)
        self.segments.append({"kind": "move", "delta": [round(float(v), 4) for v in target - start],
                              "steps": self.actions - steps0,
                              "path": round(self.path - path0, 4), "ok": bool(ok)})
        return ok

    def hold_gripper(self, value, steps):
        steps0 = self.actions
        super().hold_gripper(value, steps)
        self.segments.append({"kind": "gripper", "value": float(value),
                              "steps": self.actions - steps0})

    def _move_to(self, target, gripper, budget=160, tolerance=lce.TOLERANCE):
        window = []
        for _ in range(budget):
            if self.actions >= self.max_steps:
                return False
            position = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
            delta = np.asarray(target, dtype=float) - position
            if float(np.linalg.norm(delta)) < tolerance:
                return True
            window.append(position)
            if len(window) > STALL_WINDOW:
                window.pop(0)
                if float(np.linalg.norm(window[-1] - window[0])) < STALL_DISTANCE:
                    self.stalls = getattr(self, "stalls", 0) + 1
                    return False
            if self.send(delta, gripper):
                return True
        return False

    def grasp(self, obj):
        low, high = self.aabb(obj)
        centre = (low + high) / 2
        top = float(high[2])
        radius = float(max(high[0] - low[0], high[1] - low[1]) / 2)
        wide = radius > 0.045
        offset = (radius - 0.018) if wide else 0.0
        target_z = top if wide else top - 0.004
        self.carried_height = float(high[2] - low[2])
        if not self.move_to([centre[0], centre[1] + offset, top + APPROACH], -1.0, budget=90):
            if self.success:
                return True
        for attempt in range(3):
            self.move_to([centre[0], centre[1] + offset, target_z - 0.004 * attempt],
                         -1.0, budget=45)
            self.hold_gripper(1.0, self.close_steps)
            before = self.aabb(obj)[0][2]
            self.move_to([centre[0], centre[1] + offset, target_z + LIFT], 1.0, budget=55)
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
            self.move_to([centre[0], centre[1] + offset, top + APPROACH], -1.0, budget=35)
        return False

    def place(self, obj, target, predicate):
        low, high = self.aabb(self.target_body(target))
        centre = (low + high) / 2
        top = float(high[2])
        release_z = top + self.carried_height + (0.02 if predicate == "in" else 0.004)
        release_xy = np.asarray(centre[:2], dtype=float) + self.place_offset
        above = release_z + (BASKET_CLEARANCE if predicate == "in" else APPROACH)
        if not self.move_to([release_xy[0], release_xy[1], above], 1.0, budget=90):
            if self.success:
                return True
        self.move_to([release_xy[0], release_xy[1], release_z], 1.0, budget=50)
        self.hold_gripper(-1.0, self.open_steps)
        if self.success:
            return True
        self.move_to([release_xy[0], release_xy[1], release_z + 0.05], -1.0, budget=25)
        return self.success


def run_episode(task, mode, init_state, close_steps=CLOSE_STEPS, open_steps=OPEN_STEPS):
    env, states, task_obj = lce.create_env(task, task["max_steps"])
    try:
        obs = env.set_init_state(states[init_state])
        for _ in range(lce.WARMUP):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if env.check_success():
            raise ValueError("initial state already successful")
        controller = OptimizedController(env, mode, task["max_steps"], task["reference"],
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
    parser.add_argument("--modes", default="adaptive1")
    parser.add_argument("--init-states", default="0,1,2")
    parser.add_argument("--out", default=str(ROOT / "report" / "analysis" / "libero_optimized.json"))
    parser.add_argument("--close-steps", type=int, default=CLOSE_STEPS,
                        help="Steps the gripper stays closed; 20 before the timing study, 12 after.")
    parser.add_argument("--open-steps", type=int, default=OPEN_STEPS,
                        help="Steps the gripper stays open on release; 18 before the timing study.")
    args = parser.parse_args()
    wanted = [task for task in lce.TASKS if task["key"] in args.tasks.split(",")]
    records = []
    output = Path(args.out)
    for task in wanted:
        for mode in args.modes.split(","):
            for init_state in [int(v) for v in args.init_states.split(",")]:
                print(f"== {task['key']} {mode} init={init_state}", flush=True)
                try:
                    result = run_episode(task, mode, init_state, args.close_steps, args.open_steps)
                except BaseException as error:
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
