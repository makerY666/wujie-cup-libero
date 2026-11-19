"""Fit a one-step, axis-wise servo model from public practice trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np


def fit(trajectories):
    rows = [[], [], []]
    for path in trajectories:
        trace = json.loads(path.read_text(encoding="utf-8"))["steps"]
        command = np.asarray([step["action"][:3] for step in trace], dtype=float)
        travel = np.asarray([np.subtract(step["eef_position"], step["eef_position_before"])
                             for step in trace], dtype=float)
        moving = np.linalg.norm(command, axis=1) > .28
        for axis, points in enumerate(rows):
            eligible = moving[:-1] & moving[1:] & (abs(command[1:, axis]) > .32)
            samples = np.column_stack((travel[:-1, axis], command[1:, axis], travel[1:, axis]))
            points.extend(samples[eligible & np.isfinite(samples).all(axis=1)])
    for label, points in zip("xyz", rows):
        if len(points) < 3:
            raise ValueError(f"Not enough motion samples for axis {label}.")
        samples = np.asarray(points)
        design, observed = samples[:, :2], samples[:, 2]
        memory, response = np.linalg.lstsq(design, observed, rcond=None)[0]
        residual = observed - design @ [memory, response]
        yield {"axis": label, "count": len(points), "memory": round(float(memory), 5),
               "response_mm": round(float(response * 1000), 2),
               "steady_mm": round(float(response * 1000 / (1 - memory)), 2),
               "mae_mm": round(float(abs(residual).mean() * 1000), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(list(fit(args.trajectories)), indent=2))


if __name__ == "__main__":
    main()
