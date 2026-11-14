"""Capture real LIBERO scene screenshots (both cameras) for the report."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import libero_control_eval as lce  # noqa: E402

ASSETS = ROOT / "report" / "assets"
ASSETS.mkdir(exist_ok=True)
FONT = "C:/Windows/Fonts/msyh.ttc"


def capture(task):
    env, states, task_obj = lce.create_env(task, task["max_steps"])
    try:
        obs = env.set_init_state(states[0])
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        views = {
            "agentview": obs["agentview_image"][::-1],
            "wrist": obs["robot0_eye_in_hand_image"][::-1],
        }
        return views, task_obj.language
    finally:
        env.close()


def main():
    scale = 3
    side = 128 * scale
    captured = []
    for task in lce.TASKS:
        views, _ = capture(task)
        captured.append((task["key"], views))

    gap = 18
    width = 40 + 3 * side + 2 * gap + 40
    height = 120 + 2 * (side + 46)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(FONT, 26)
    small_font = ImageFont.truetype(FONT, 17)
    draw.text((width // 2, 18), "真实 LIBERO 环境：上排外部相机，下排腕部相机（128×128）",
              font=title_font, fill=(31, 56, 100), anchor="ma")
    for column, (key, views) in enumerate(captured):
        for row, camera in enumerate(("agentview", "wrist")):
            x = 40 + column * (side + gap)
            y = 70 + row * (side + 46)
            image = Image.fromarray(views[camera].astype(np.uint8)).resize(
                (side, side), Image.LANCZOS)
            canvas.paste(image, (x, y))
            draw.rectangle([x, y, x + side, y + side], outline=(191, 191, 191), width=2)
            label = f"{key} · {'外部相机' if row == 0 else '腕部相机'}"
            draw.text((x + side // 2, y + side + 6), label, font=small_font,
                      fill=(89, 89, 89), anchor="ma")
    out = ASSETS / "fig4_libero_scenes.png"
    canvas.save(out, dpi=(150, 150))
    print("saved", out, canvas.size)


if __name__ == "__main__":
    main()
