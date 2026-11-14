"""Measure the gripper servo time constant and the minimum close/hold time.

The controller currently holds the gripper closed for 20 steps and open for 18.
For T1 that is 23 of 71 steps; for T3 two grasps cost about 46.  This script
logs the finger qpos while closing on a real object, finds when the grasp has
settled, and then verifies that a shorter hold still yields a grasp that lifts.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import libero_control_eval as lce  # noqa: E402

OUT = ROOT / "report" / "analysis" / "gripper_timing.json"
GAIN = 1.0 / 0.30


def move(env, obs, target, gripper, budget=160, tolerance=0.006):
    for _ in range(budget):
        delta = np.asarray(target, dtype=float) - np.asarray(obs["robot0_eef_pos"], dtype=float)
        if float(np.linalg.norm(delta)) < tolerance:
            return obs, True
        action = list(np.clip(np.asarray(delta) * GAIN / 0.05, -1.0, 1.0)) + [0, 0, 0, gripper]
        obs, _, _, _ = env.step(action)
    return obs, False


def setup(env, states):
    env.seed(42)
    env.reset()
    obs = env.set_init_state(states[0])
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    return obs


def body_aabb(env, body):
    model, data = env.sim.model, env.sim.data
    bid = model.body_name2id(body)
    lows, highs = [], []
    for gi in range(model.ngeom):
        if model.geom_bodyid[gi] != bid:
            continue
        box = model.geom_aabb[gi]
        xmat = data.geom_xmat[gi].reshape(3, 3)
        centre = data.geom_xpos[gi] + xmat @ box[0:3]
        extent = np.abs(xmat) @ box[3:6]
        lows.append(centre - extent)
        highs.append(centre + extent)
    return np.min(lows, axis=0), np.max(highs, axis=0)


def prepare_grasp(env, states):
    obs = setup(env, states)
    low, high = body_aabb(env, "akita_black_bowl_1_main")
    centre = (low + high) / 2
    top = float(high[2])
    radius = float(max(high[0] - low[0], high[1] - low[1]) / 2)
    offset = radius - 0.018
    obs, _ = move(env, obs, [centre[0], centre[1] + offset, top + 0.05], -1.0)
    obs, _ = move(env, obs, [centre[0], centre[1] + offset, top], -1.0)
    return obs, centre, top, offset


def main():
    task = lce.TASKS[0]
    env, states, _ = lce.create_env(task, 600)
    try:
        obs, centre, top, offset = prepare_grasp(env, states)
        trace = []
        qpos0 = [float(v) for v in obs["robot0_gripper_qpos"]]
        for _ in range(25):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, 1])
            trace.append([round(float(v), 5) for v in obs["robot0_gripper_qpos"]])
        print("qpos before close:", qpos0)
        widths = [abs(pair[0]) for pair in trace]
        print("width per step:", [round(w, 4) for w in widths])
        settled = None
        for index in range(3, len(widths)):
            if abs(widths[index] - widths[index - 1]) < 2e-4:
                settled = index + 1
                break
        print("settled at step:", settled)

        # verify a short hold still lifts the bowl
        attempts = []
        for close_steps in (8, 10, 12, 15, 20):
            obs, centre, top, offset = prepare_grasp(env, states)
            before = float(body_aabb(env, "akita_black_bowl_1_main")[0][2])
            for _ in range(close_steps):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, 1])
            obs, ok = move(env, obs, [centre[0], centre[1] + offset, top + 0.09], 1.0, budget=40)
            after = float(body_aabb(env, "akita_black_bowl_1_main")[0][2])
            attempts.append({"close_steps": close_steps,
                             "lift_mm": round((after - before) * 1000, 1),
                             "qpos": [round(float(v), 4) for v in obs["robot0_gripper_qpos"]],
                             "success": bool(env.check_success())})
            print(json.dumps(attempts[-1], ensure_ascii=False), flush=True)
        payload = {"qpos_before": qpos0, "width_per_step": [round(w, 4) for w in widths],
                   "settle_step": settled, "attempts": attempts}
        OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", OUT)
    finally:
        env.close()


if __name__ == "__main__":
    main()
