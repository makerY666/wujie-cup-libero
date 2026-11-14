"""Measure the step gain / latency of LIBERO's OSC controller in real physics.

Model hypothesis: a unit action commands a 0.05 m end-effector offset, and the
controller realises only a fraction alpha of it per control step (first-order
tracking).  We drive the arm with constant actions and log the realised
displacement per step, then fit alpha.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import libero_control_eval as lce  # noqa: E402

TASK = lce.TASKS[0]
OUT = ROOT / "report" / "analysis" / "servo_response.json"


def run_probe(axis, magnitude, steps=30, init_state=0):
    env, states, _ = lce.create_env(TASK, 600)
    try:
        obs = env.set_init_state(states[init_state])
        for _ in range(lce.WARMUP):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        start = np.asarray(obs["robot0_eef_pos"], dtype=float)
        action = [0.0] * 6 + [-1.0]
        action[axis] = magnitude
        trace = [start.copy()]
        for _ in range(steps):
            obs, _, _, _ = env.step(action)
            trace.append(np.asarray(obs["robot0_eef_pos"], dtype=float).copy())
        trace = np.array(trace)
        deltas = np.linalg.norm(np.diff(trace[:, :3], axis=0), axis=1)
        total = np.linalg.norm(trace[-1, :3] - trace[0, :3])
        return {
            "axis": axis,
            "magnitude": magnitude,
            "steps": steps,
            "total_travel": float(total),
            "mean_step": float(deltas.mean()),
            "first_step": float(deltas[0]),
            "steady_step": float(deltas[5:].mean()),
            "deltas": [round(float(v), 5) for v in deltas],
            "trace": [[round(float(v), 4) for v in point] for point in trace[:, :3]],
        }
    finally:
        env.close()


def main():
    results = []
    for axis, magnitude in ((0, 1.0), (0, 0.5), (2, -1.0), (1, 1.0)):
        result = run_probe(axis, magnitude)
        alpha = result["steady_step"] / (0.05 * magnitude)
        result["alpha_estimate"] = round(alpha, 4)
        print(json.dumps({k: v for k, v in result.items() if k not in ("deltas", "trace")},
                         ensure_ascii=False), flush=True)
        print("  deltas:", result["deltas"][:12], flush=True)
        results.append(result)
    payload = {"task": TASK["key"], "probes": results}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
