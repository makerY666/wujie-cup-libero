"""Audit a scripted episode: per-segment straight distance, travelled path and steps.

Used to validate the step-count model
    N(D) ~= (D - ramp) / (alpha * 0.05) + tail
against real LIBERO physics, and to quantify how much path shortening can save.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import libero_control_eval as lce  # noqa: E402


class AuditController(lce.ScriptedController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = 0.0
        self.records = []
        self._last = None

    def send(self, vec, gripper):
        before = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
        done = super().send(vec, gripper)
        after = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
        self.path += float(np.linalg.norm(after - before))
        return done

    def _wrap(self, name, func):
        def inner(*args, **kwargs):
            steps0, path0 = self.actions, self.path
            start = np.asarray(self.obs["robot0_eef_pos"], dtype=float)
            target = np.asarray(args[0], dtype=float)
            ok = func(*args, **kwargs)
            self.records.append({
                "phase": name,
                "delta": [round(float(v), 4) for v in target - start],
                "straight": round(float(np.linalg.norm(target - start)), 4),
                "path": round(self.path - path0, 4),
                "steps": self.actions - steps0,
                "ok": bool(ok),
            })
            return ok
        return inner

    def run(self):
        self.move_to = self._wrap("move", self.move_to)
        self.hold_gripper = self._wrap("gripper", self.hold_gripper)
        return super().run()


def main():
    output = []
    for init_state in (0, 1, 2):
        env, states, _ = lce.create_env(lce.TASKS[0], 600)
        try:
            obs = env.set_init_state(states[init_state])
            for _ in range(lce.WARMUP):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            controller = AuditController(env, "adaptive1", 600, lce.TASKS[0]["reference"])
            controller.refresh(obs)
            controller.actions = 0
            result = controller.run()
            straight = sum(r["straight"] for r in controller.records)
            path = sum(r["path"] for r in controller.records)
            print(json.dumps({
                "init_state": init_state,
                "success": result["success"],
                "steps": result["steps"],
                "segments": len(controller.records),
                "straight_sum": round(straight, 3),
                "path_sum": round(path, 3),
                "records": controller.records,
            }, ensure_ascii=False), flush=True)
            output.append({"init_state": init_state, "success": result["success"],
                           "steps": result["steps"], "straight_sum": straight,
                           "path_sum": path, "records": controller.records})
        finally:
            env.close()
    (ROOT / "report" / "analysis" / "trajectory_audit.json").write_text(
        json.dumps({"task": "T1", "mode": "adaptive1", "episodes": output},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
