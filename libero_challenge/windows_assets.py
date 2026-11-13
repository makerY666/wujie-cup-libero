"""Read Windows asset paths through Python before passing them to MuJoCo 3.2."""

from pathlib import Path
from xml.etree import ElementTree

import mujoco


def load_model(xml):
    if xml.isascii():
        return mujoco.MjModel.from_xml_string(xml)

    root = ElementTree.fromstring(xml)
    assets = {}
    names = {}
    for element in root.iter():
        filename = element.get("file")
        if not filename or filename.isascii():
            continue
        path = Path(filename)
        if not path.is_absolute():
            continue
        if path not in names:
            name = f"libero_asset_{len(assets)}{path.suffix}"
            assets[name] = path.read_bytes()
            names[path] = name
        element.set("file", names[path])

    return mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding="unicode"), assets)
