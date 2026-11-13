"""Query DeepSeek V4.1 Flash with a LIBERO camera image."""

import argparse
import base64
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .smoke import ROOT, TASKS


MODEL = "deepseek-flash"
ENDPOINT = "https://api.deepseek.com/chat/completions"


def read_key():
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:]
            name, _, value = line.partition("=")
            if name.strip() == "DEEPSEEK_API_KEY" and value.strip():
                return value.strip().strip("'\"")
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    raise RuntimeError("Set DEEPSEEK_API_KEY in the environment or the project .env file.")


def locate(image_png, prompt):
    encoded = base64.b64encode(image_png).decode("ascii")
    data = {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "max_tokens": 320,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        ]}],
    }
    request = Request(ENDPOINT, json.dumps(data).encode("utf-8"), {
        "Authorization": "Bearer " + read_key(), "Content-Type": "application/json",
    })
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=45) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"DeepSeek returned HTTP {error.code}.") from None
    except URLError as error:
        raise RuntimeError(f"DeepSeek connection failed: {error.reason}") from None
    return {
        "model": result["model"],
        "seconds": round(time.perf_counter() - started, 3),
        "usage": result.get("usage", {}),
        "grounding": json.loads(result["choices"][0]["message"]["content"]),
    }


def main():
    import cv2
    import numpy as np

    from .environment import episodes, reset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--init-index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=384)
    args = parser.parse_args()
    if args.init_index < 0 or not 128 <= args.image_size <= 512:
        parser.error("Use a nonnegative initial state index and an image size from 128 to 512.")
    selected = TASKS if args.task == "all" else (args.task,)
    for task in selected:
        size = args.image_size
        with episodes(task, size, use_camera_obs=False) as (env, instruction, states):
            if args.init_index >= len(states):
                parser.error(f"{task} has {len(states)} initial states.")
            reset(env, states[args.init_index], 0)
            rgb = np.flipud(env.sim.render(size, size, camera_name="agentview"))
            _, png = cv2.imencode(".png", rgb[:, :, ::-1])
        prompt = (
            f"Robot instruction: {instruction}. The PNG is {size} by {size} pixels. "
            'Return JSON only in this schema: {"sources":[{"name":"object", "center":[x,y]}], '
            '"destination":{"name":"container", "center":[x,y]}}. Coordinates are integers '
            "from the top-left. Identify objects by texture, shape and task wording. The alphabet "
            "soup is the blue-labelled cylinder. The tomato sauce is the green-and-red labelled "
            "cylinder, distinct from the ketchup bottle. Select the central bowl if there are two. "
            "For a basket give the center of its opening. Use null for an uncertain center."
        )
        print(json.dumps({"task": task, "init_index": args.init_index, "image_size": size,
                          **locate(png.tobytes(), prompt)}), flush=True)


if __name__ == "__main__":
    main()
