"""Calibrate the two-parameter step model on all recorded real segments.

Model (per move, delta vector d in metres):
    N(d) = max_i ceil( max(0, |d_i| - 0.05) / (alpha * 0.05) ) + tail
The 0.05 m term is the saturation threshold of a single OSC step; alpha is the
realised fraction of the commanded offset per control step; tail collects the
terminal proportional-convergence steps.  alpha and tail are fitted by grid
search against the 60+ real segments logged in the audit and optimised runs.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "report" / "analysis"


def load_segments():
    segments = []
    audit = json.loads((AN / "trajectory_audit.json").read_text(encoding="utf-8"))
    for episode in audit["episodes"]:
        for record in episode["records"]:
            if record["phase"] == "move" and record.get("delta"):
                segments.append({"delta": record["delta"], "steps": record["steps"],
                                 "source": f"audit-T1-{episode['init_state']}"})
    optimized = json.loads((AN / "libero_optimized.json").read_text(encoding="utf-8"))["episodes"]
    for episode in optimized:
        for segment in episode["segments"]:
            if segment["kind"] == "move" and len(segment["delta"]) == 3:
                segments.append({"delta": segment["delta"], "steps": segment["steps"],
                                 "source": f"opt-{episode['task']}-{episode['init_state']}"})
    return segments


ALPHA = 0.275          # fitted realised fraction of the 0.05 m command per step


def predict(delta, alpha, tail):
    far = max(0.0, max(abs(v) for v in delta) - 0.05)
    return math.ceil(far / (alpha * 0.05)) + tail


def main():
    segments = load_segments()
    print("segments:", len(segments))
    best = None
    for alpha_step in range(200, 341, 5):
        alpha = alpha_step / 1000
        for tail in range(0, 13):
            errors = [abs(predict(seg["delta"], alpha, tail) - seg["steps"]) for seg in segments]
            mae = sum(errors) / len(errors)
            if best is None or mae < best[0]:
                best = (mae, alpha, tail, errors)
    mae, alpha, tail, errors = best
    within = sum(1 for error in errors if error <= 2) / len(errors)
    print(f"alpha={alpha:.3f} tail={tail} MAE={mae:.2f} steps within2={within*100:.0f}%")

    # per-episode validation under the fitted model
    audit = json.loads((AN / "trajectory_audit.json").read_text(encoding="utf-8"))
    validation = []
    for episode in audit["episodes"]:
        predicted = sum(predict(record["delta"], alpha, tail)
                        for record in episode["records"]
                        if record["phase"] == "move" and record.get("delta"))
        predicted += sum(record["steps"] for record in episode["records"]
                         if record["phase"] == "gripper")
        validation.append({"init_state": episode["init_state"], "measured": episode["steps"],
                           "predicted": predicted, "error": episode["steps"] - predicted})

    optimized = json.loads((AN / "libero_optimized.json").read_text(encoding="utf-8"))["episodes"]
    optimized_rows = []
    for episode in optimized:
        moves = [s for s in episode["segments"] if s["kind"] == "move" and len(s["delta"]) == 3]
        predicted = sum(predict(s["delta"], alpha, tail) for s in moves)
        predicted += sum(s["steps"] for s in episode["segments"] if s["kind"] != "move")
        floor = sum(max(1, math.ceil(max(abs(v) for v in s["delta"]) / (alpha * 0.05)))
                    for s in moves)
        floor += sum(s["steps"] for s in episode["segments"] if s["kind"] != "move")
        optimized_rows.append({"task": episode["task"], "init_state": episode["init_state"],
                               "measured": episode["steps"], "predicted": predicted,
                               "floor": floor, "success": episode["success"],
                               "score": episode["automatic_score"]})

    gaincomp = json.loads((AN / "libero_gaincomp.json").read_text(encoding="utf-8"))["episodes"]
    final = json.loads((AN / "libero_final.json").read_text(encoding="utf-8"))["episodes"]
    topology = json.loads((AN / "libero_topology.json").read_text(encoding="utf-8"))["episodes"]
    baseline = json.loads((AN / "libero_real.json").read_text(encoding="utf-8"))["episodes"]
    summary = []
    for task in ("T1", "T2", "T3"):
        before = [e["steps"] for e in baseline if e["task"] == task and e["mode"] == "adaptive1"]
        gain_rows = [e for e in gaincomp if e["task"] == task and e["mode"] == "gc030"]
        final_rows = [e for e in final if e["task"] == task and e["mode"] == "gc030"]
        topo_rows = [e for e in topology if e["task"] == task]
        after = [row for row in optimized_rows if row["task"] == task]
        summary.append({
            "task": task,
            "reference": 300 if task != "T3" else 600,
            "before": before,
            "after": [row["measured"] for row in after],
            "after_mean": round(sum(row["measured"] for row in after) / len(after), 1),
            "predicted_mean": round(sum(row["predicted"] for row in after) / len(after), 1),
            "floor_mean": round(sum(row["floor"] for row in after) / len(after), 1),
            "score": [row["score"] for row in after],
            "gaincomp": [e["steps"] for e in gain_rows],
            "gaincomp_mean": round(sum(e["steps"] for e in gain_rows) / len(gain_rows), 1),
            "gaincomp_success": [e["success"] for e in gain_rows],
            "final": [e["steps"] for e in final_rows],
            "final_mean": round(sum(e["steps"] for e in final_rows) / len(final_rows), 1),
            "final_floor": round(sum(
                sum(max(1, math.ceil(max(abs(v) for v in seg["delta"]) / (alpha * 0.05)))
                    for seg in e["segments"] if seg["kind"] == "move")
                + sum(seg["steps"] for seg in e["segments"] if seg["kind"] != "move")
                for e in final_rows) / len(final_rows), 1),
            "final_success": [e["success"] for e in final_rows],
            "topo": [e["steps"] for e in topo_rows],
            "topo_mean": round(sum(e["steps"] for e in topo_rows) / len(topo_rows), 1),
            "topo_floor": round(sum(
                sum(max(1, math.ceil(max(abs(v) for v in seg["delta"]) / (alpha * 0.05)))
                    for seg in e["segments"] if seg["kind"] == "move")
                + sum(seg["steps"] for seg in e["segments"] if seg["kind"] != "move")
                for e in topo_rows) / len(topo_rows), 1),
            "topo_success": [e["success"] for e in topo_rows],
        })

    payload = {
        "alpha": alpha,
        "v_step_mm": round(alpha * 50, 1),
        "tail": tail,
        "mae_steps": round(mae, 2),
        "within_2_steps_pct": round(within * 100, 1),
        "segments": len(segments),
        "validation_baseline_T1": validation,
        "optimized": optimized_rows,
        "summary": summary,
        "probes": json.loads((AN / "servo_response.json").read_text(encoding="utf-8"))["probes"],
    }
    (AN / "theory.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print(json.dumps({"validation": validation, "optimized": optimized_rows,
                      "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
