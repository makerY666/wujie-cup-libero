"""Verify the frozen v3 release against its source tree and recorded evidence.

Checks performed without LIBERO, PyTorch or a model API:
  * ZIP path safety, allowlist, size limits and blank model credentials;
  * every packaged file is byte-identical to the current source;
  * published SHA-256 matches the release manifest;
  * report hashes and all headline validation counts match the manifest;
  * official practice, regression, holdout and language logs are internally
    consistent (success count, invalid actions, model calls and step records).

Usage:
    python scripts/verify_release.py
    python scripts/verify_release.py --write-manifest
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_agent import FILES, source_bytes  # noqa: E402
PACKAGE = ROOT / "outputs" / "agent-generalization-v3.zip"
MANIFEST = ROOT / "docs" / "submission" / "release-manifest.json"
REPORTS = {
    "technical_report_pdf": ROOT / "docs" / "submission" / "wujie-v3-technical-report.pdf",
    "technical_report_docx": ROOT / "docs" / "submission" / "wujie-v3-technical-report.docx",
    "defense_guide_pdf": ROOT / "docs" / "submission" / "wujie-v3-defense-guide.pdf",
    "defense_guide_docx": ROOT / "docs" / "submission" / "wujie-v3-defense-guide.docx",
}
LOGS = {
    "official_practice": ROOT / "outputs" / "gen-v3-final-official" / "result.json",
    "regression_generalization": ROOT / "outputs" / "gen-v3-final-regression-generalization.jsonl",
    "regression_robustness": ROOT / "outputs" / "gen-v3-final-regression-robustness.jsonl",
    "holdout_generalization": ROOT / "outputs" / "gen-v3-final-holdout-generalization.jsonl",
    "holdout_robustness": ROOT / "outputs" / "gen-v3-final-holdout-robustness.jsonl",
    "holdout_language": ROOT / "outputs" / "gen-v3-final-language.jsonl",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "success" in value:
            rows.append(value)
    return rows


def summarize(rows):
    if not rows:
        raise ValueError("No episode records found.")
    steps = [int(row["steps"]) for row in rows]
    return {
        "episodes": len(rows),
        "successes": sum(bool(row["success"]) for row in rows),
        "steps_min": min(steps),
        "steps_median": statistics.median(steps),
        "steps_max": max(steps),
        "invalid_actions": sum(int(row.get("invalid_actions", 0)) for row in rows),
        "model_calls": sum(int(row.get("model_calls", 0)) for row in rows),
    }


def official_summary(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload["episodes"]
    metrics = [episode["metrics"] for episode in episodes]
    return {
        "episodes": len(episodes),
        "successes": sum(int(metric["task_success"]) == 100 for metric in metrics),
        "steps": [int(metric["action_count"]) for metric in metrics],
        "invalid_actions": sum(int(metric["invalid_actions"]) for metric in metrics),
        "automatic_scores": [float(metric["automatic_score"]) for metric in metrics],
    }


def collect_manifest():
    return {
        "schema": 1,
        "package": {
            "path": str(PACKAGE.relative_to(ROOT)).replace("\\", "/"),
            "bytes": PACKAGE.stat().st_size,
            "sha256": sha256(PACKAGE),
            "files": list(FILES),
        },
        "reports": {name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                    for name, path in REPORTS.items()},
        "evidence": {
            "official_practice": official_summary(LOGS["official_practice"]),
            **{name: summarize(read_jsonl(path)) for name, path in LOGS.items()
               if name != "official_practice"},
        },
    }


def verify_package(manifest):
    expected = manifest["package"]
    if sha256(PACKAGE) != expected["sha256"]:
        raise AssertionError("Published package SHA-256 does not match the manifest.")
    if PACKAGE.stat().st_size != expected["bytes"]:
        raise AssertionError("Published package size does not match the manifest.")
    if PACKAGE.stat().st_size > 20 * 1024**2:
        raise AssertionError("Package exceeds the 20 MiB limit.")
    with zipfile.ZipFile(PACKAGE) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(entries) > 256 or sum(entry.file_size for entry in entries) > 64 * 1024**2:
            raise AssertionError("Package exceeds file-count or extracted-size limits.")
        if len(names) != len(set(names)):
            raise AssertionError("Package contains duplicate paths.")
        if set(names) != set(FILES) or names != list(FILES):
            raise AssertionError("Package allowlist or ordering differs from scripts/package_agent.py.")
        for entry in entries:
            path = Path(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise AssertionError(f"Unsafe package path: {entry.filename}")
            if archive.read(entry.filename) != source_bytes(entry.filename):
                raise AssertionError(f"Packaged file differs from source: {entry.filename}")
        config = json.loads(archive.read("config.json"))
        if set(config) != {"model", "agent"} or set(config["model"]) != {"name", "api_url", "api_key"}:
            raise AssertionError("Submission config schema is invalid.")
        if any(config["model"].values()):
            raise AssertionError("Submission config contains model credentials.")


def verify_reports(manifest):
    for name, path in REPORTS.items():
        expected = manifest["reports"][name]
        if not path.is_file():
            raise AssertionError(f"Missing report: {path}")
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise AssertionError(f"Report differs from the manifest: {path}")


def verify_evidence(manifest):
    actual = collect_manifest()["evidence"]
    if actual != manifest["evidence"]:
        raise AssertionError("Recorded evidence differs from the release manifest.")
    for name, summary in actual.items():
        if summary["successes"] != summary["episodes"]:
            raise AssertionError(f"{name} contains unsuccessful episodes.")
        if summary["invalid_actions"]:
            raise AssertionError(f"{name} contains invalid actions.")
        if summary.get("model_calls", 0):
            raise AssertionError(f"{name} unexpectedly consumed model calls.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true",
                        help="Regenerate the manifest from the current frozen artifacts.")
    args = parser.parse_args()
    if args.write_manifest:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(collect_manifest(), ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        print(f"wrote {MANIFEST}")
    if not MANIFEST.is_file():
        raise SystemExit(f"missing {MANIFEST}; run with --write-manifest")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verify_package(manifest)
    verify_reports(manifest)
    verify_evidence(manifest)
    print(f"verified package {manifest['package']['sha256']} ({manifest['package']['bytes']} bytes)")
    for name, summary in manifest["evidence"].items():
        print(f"verified {name}: {summary['successes']}/{summary['episodes']} successful")


if __name__ == "__main__":
    main()
