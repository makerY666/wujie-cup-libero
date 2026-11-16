"""Check the recorded control experiments against the official scoring rule.

The controlled runs log every control step of every goal predicate.  This script
replays those traces twice, once through the official evaluation adapter that
ships with the competition development kit and once through the arithmetic used
by the experiment scripts, and fails when the two disagree.

    KIT_RA=<dev-kit-dir> python experiments/verify_scoring.py report/analysis/libero_topology.json

The old first-attainment-only rule is reported alongside, so the size of the
correction stays visible per episode.
"""

import argparse
import json
import os
import sys
from pathlib import Path

KIT = Path(os.environ.get("KIT_RA", Path(__file__).resolve().parents[1] / "kit_ra"))


def official_scores(reference_steps, trace):
    from evaluation_adapters.libero.scoring import GoalScore

    scorer = GoalScore(reference_steps)
    for step, states in enumerate(trace, start=1):
        scorer.update(step, [bool(state) for state in states])
    return scorer.result(), scorer.targets()


def credit_scores(reference_steps, trace, reset_on_loss):
    """Score one trace; reset_on_loss=False reproduces the pre-fix rule."""
    steps = [None] * len(reference_steps)
    for step, states in enumerate(trace, start=1):
        for index, state in enumerate(states):
            if not state and reset_on_loss:
                steps[index] = None
            elif state and steps[index] is None:
                steps[index] = step
    count = len(steps)
    completion = 60.0 * sum(step is not None for step in steps) / count
    efficiency = sum(
        40.0 / count * max(0.0, min(1.0, 1.5 - step / reference))
        for step, reference in zip(steps, reference_steps)
        if step is not None
    )
    return {"completion_score": completion, "efficiency_score": efficiency,
            "automatic_score": completion + efficiency}, steps


def replay(paths, tol=1e-9):
    failures, episodes, corrected = [], 0, 0
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for episode in payload["episodes"]:
            trace = episode.get("target_trace")
            label = f"{Path(path).name} {episode.get('task')} init {episode.get('init_state')}"
            if not trace:
                failures.append(f"{label}: no target_trace")
                continue
            episodes += 1
            reference = episode["reference_steps"]
            official, targets = official_scores(reference, trace)
            scripted, steps = credit_scores(reference, trace, reset_on_loss=True)
            legacy, first = credit_scores(reference, trace, reset_on_loss=False)
            official_steps = [target["attainment_step"] for target in targets]
            for key in ("completion_score", "efficiency_score", "automatic_score"):
                if abs(official[key] - scripted[key]) > tol:
                    failures.append(f"{label}: {key} official {official[key]:.6f} "
                                    f"!= script {scripted[key]:.6f}")
            if official_steps != steps:
                failures.append(f"{label}: attainment {official_steps} != {steps}")
            if official_steps != first:
                corrected += 1
                print(f"corrected {label}: steps {first} -> {official_steps}, "
                      f"automatic {legacy['automatic_score']:.1f} -> "
                      f"{official['automatic_score']:.1f}")
    return failures, episodes, corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Recorded experiment JSON files.")
    args = parser.parse_args()
    if not (KIT / "evaluation_adapters").is_dir():
        parser.error(f"official adapter not found under {KIT}; set KIT_RA")
    sys.path.insert(0, str(KIT))
    failures, episodes, corrected = replay(args.paths)
    for failure in failures:
        print("MISMATCH", failure)
    print(f"checked {episodes} episodes, {corrected} where the old rule gave early credit")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
