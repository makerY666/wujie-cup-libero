"""Target attainment and scoring for the public JPEG evaluation.

A target only receives credit for its final uninterrupted successful interval.
If it becomes false, previous credit is cleared immediately; if it becomes true
again, the new interval start is used.
"""


def update_attainment(attainment, step, finished):
    """Update per-target attainment steps in place and return the new list."""
    if len(attainment) != len(finished):
        raise ValueError("Target count changed during an episode.")
    for index, done in enumerate(finished):
        if type(done) is not bool:
            raise TypeError("Target states must be boolean.")
        if not done:
            attainment[index] = None
        elif attainment[index] is None:
            attainment[index] = step
    return attainment


def score_targets(attainment, reference_steps):
    """Return completion, efficiency and total score on the 0-100 scale."""
    if len(attainment) != len(reference_steps):
        raise ValueError("Every target needs a reference step count.")
    if not attainment:
        raise ValueError("At least one target is required.")
    count = len(attainment)
    completed = sum(step is not None for step in attainment)
    completion = 60.0 * completed / count
    efficiency = 0.0
    for step, reference in zip(attainment, reference_steps):
        if step is None:
            continue
        if type(reference) is not int or reference <= 0:
            raise ValueError("Reference steps must be positive integers.")
        efficiency += 40.0 / count * max(0.0, min(1.0, 1.5 - step / reference))
    return {
        "completion_score": completion,
        "efficiency_score": efficiency,
        "automatic_score": completion + efficiency,
    }
