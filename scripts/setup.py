"""Install the pinned LIBERO simulation in this project's virtual environment."""

import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".libero-upstream"
REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
URL = "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def install(*args):
    run(PYTHON, "-m", "pip", "--disable-pip-version-check", "install", *args)


def patch(path, original, replacement):
    contents = path.read_text(encoding="utf-8")
    if replacement in contents:
        return
    if contents.count(original) != 1:
        raise RuntimeError(f"Unexpected robosuite source in {path}")
    path.write_text(contents.replace(original, replacement), encoding="utf-8")


def configure_installed_packages():
    site_packages = Path(sysconfig.get_path("purelib"))
    # The upstream tree uses a namespace package and loads assets alongside its source.
    (site_packages / "libero_challenge_upstream.pth").write_text(
        f"import sys; sys.path.extend({ascii([str(ROOT), str(UPSTREAM)])})\n", encoding="ascii"
    )
    if os.name == "nt":
        fix_windows_robosuite()


def fix_windows_robosuite():
    # Look up the installed locations without importing robosuite before patching it.
    robosuite = Path(importlib.util.find_spec("robosuite").origin).parent
    mujoco = Path(importlib.util.find_spec("mujoco").origin).parent
    utils = robosuite / "utils"
    shutil.copy2(mujoco / "mujoco.dll", utils / "mujoco.dll")
    patch(
        utils / "binding_utils.py",
        '    else:\n        os.environ["MUJOCO_GL"] = "egl"',
        '    elif _SYSTEM == "Windows":\n        os.environ["MUJOCO_GL"] = "wgl"\n'
        '    else:\n        os.environ["MUJOCO_GL"] = "egl"',
    )
    bindings = utils / "binding_utils.py"
    original = "        model = mujoco.MjModel.from_xml_string(xml)"
    legacy = ("        from libero_challenge.windows_assets import load_model\n"
              "        model = load_model(xml)")
    loader = "        from scripts.windows_assets import load_model\n        model = load_model(xml)"
    patch(bindings, legacy if legacy in bindings.read_text(encoding="utf-8") else original, loader)
    patch(
        utils / "log_utils.py",
        "import logging\n",
        "import logging\nfrom pathlib import Path\nfrom tempfile import gettempdir\n",
    )
    patch(
        utils / "log_utils.py",
        'logging.FileHandler("/tmp/robosuite.log")',
        'logging.FileHandler(Path(gettempdir()) / "robosuite.log")',
    )


def main():
    if sys.version_info[:2] != (3, 8) or sys.maxsize <= 2**32:
        raise SystemExit("Run this script with 64-bit Python 3.8.")
    if not PYTHON.is_file():
        run(sys.executable, "-m", "venv", PYTHON.parents[1])

    if not (UPSTREAM / ".git").exists():
        run("git", "clone", "--no-checkout", "--filter=blob:none", URL, UPSTREAM)
    run("git", "-C", UPSTREAM, "checkout", "--detach", REVISION)

    install("pip==24.3.1", "setuptools==69.5.1", "wheel==0.45.1")
    install("-r", ROOT / "requirements.txt")
    install("--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.4.1+cpu")
    run(PYTHON, __file__, "--configure-installed-packages")
    run(PYTHON, "-m", "pip", "check")


if __name__ == "__main__":
    if sys.argv[1:] == ["--configure-installed-packages"] and Path(sys.prefix) == PYTHON.parents[1]:
        configure_installed_packages()
    else:
        main()
