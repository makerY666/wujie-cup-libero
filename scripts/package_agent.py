"""Build the submission ZIP from an explicit allowlist; never include secrets."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".yaml", ".yml"}
FILES = ("agent.py", "config.json", "model_api.py",
         "libero_challenge/__init__.py", "libero_challenge/instructions.py",
         "libero_challenge/jpeg.py", "libero_challenge/model_fallback.py",
         "libero_challenge/rgb_geometry.py", "libero_challenge/rgb_policy.py",
         "libero_challenge/rgb_vision.py", "libero_challenge/rgb_templates.npz")


def source_bytes(name):
    """Read source deterministically across Windows and Linux checkouts."""
    data = (ROOT / name).read_bytes()
    if Path(name).suffix.lower() not in TEXT_SUFFIXES:
        return data
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def build(output):
    files = {name: source_bytes(name) for name in FILES}
    config = json.loads(files["config.json"])
    if (set(config) != {"model", "agent"} or set(config["model"]) != {"name", "api_url", "api_key"}
            or not isinstance(config["agent"], dict) or any(config["model"].values())):
        raise ValueError("Submission config requires a blank model object and an agent object.")
    if len(files) > 256 or sum(map(len, files.values())) > 64 * 1024**2:
        raise ValueError("Submission exceeds the file count or extracted size limit.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            for name, content in files.items():
                entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        if temporary.stat().st_size > 20 * 1024**2:
            raise ValueError("Submission ZIP exceeds the 20 MiB limit.")
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "agent.zip")
    args = parser.parse_args()
    digest = build(args.output)
    print(f"{args.output.resolve()} ({args.output.stat().st_size} bytes, SHA-256 {digest})")


if __name__ == "__main__":
    main()
