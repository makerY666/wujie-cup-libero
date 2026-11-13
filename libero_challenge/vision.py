"""Calibrated RGB-D observations for the three LIBERO scenes."""

from dataclasses import dataclass

import cv2
import numpy as np


# Loose workspace bounds in metres for the fixed camera layouts. Object centers
# and heights inside these bounds are measured anew from the image.
LAYOUTS = {
    "black-bowl": (0.90, {
        "bowl": (-0.15, 0.015, -0.09, 0.10),
        "plate": (-0.012, 0.15, 0.125, 0.265),
    }),
    "alphabet-soup": (0.0, {
        "soup": (-0.19, -0.035, -0.32, -0.16),
        "basket": (-0.12, 0.13, 0.145, 0.365),
    }),
    "soup-and-sauce": (0.427, {
        "soup": (-0.17, -0.022, -0.225, -0.075),
        "sauce": (-0.17, -0.022, -0.027, 0.125),
        "basket": (-0.12, 0.13, 0.145, 0.365),
    }),
}


class DetectionError(RuntimeError):
    pass


@dataclass
class Camera:
    position: np.ndarray
    rotation: np.ndarray
    focal: float
    near: float
    far: float

    @classmethod
    def from_simulator(cls, sim, name, height):
        camera = sim.model.camera_name2id(name)
        extent = sim.model.stat.extent
        return cls(
            sim.data.cam_xpos[camera].copy(),
            sim.data.cam_xmat[camera].reshape(3, 3).copy(),
            height / (2 * np.tan(np.deg2rad(sim.model.cam_fovy[camera]) / 2)),
            extent * sim.model.vis.map.znear,
            extent * sim.model.vis.map.zfar,
        )

    def unproject(self, raw_depth):
        depth = np.flipud(raw_depth).astype(np.float64)
        depth = self.near / (1 - depth * (1 - self.near / self.far))
        height, width = depth.shape
        y, x = np.indices(depth.shape, dtype=float)
        rays = np.stack(((x - width / 2) / self.focal,
                         (height / 2 - y) / self.focal, -np.ones_like(x)), axis=-1)
        return (rays * depth[..., None]) @ self.rotation.T + self.position


def measure(task, name, cloud, rgb):
    table, bounds = LAYOUTS[task]
    x0, x1, y0, y1 = bounds[name]
    x, y, z = np.moveaxis(cloud, -1, 0)
    mask = (x > x0) & (x < x1) & (y > y0) & (y < y1)
    if name == "plate":
        # The red rim differentiates the low-profile plate from the wood.
        red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
        mask &= (z < table + .026) & (red - green > 17) & (red - blue > 13)
    else:
        lo, hi = {
            "bowl": (.037, .067), "soup": (.042, .095),
            "sauce": (.064, .113), "basket": (.13, .23),
        }[name]
        mask &= (z > table + lo) & (z < table + hi)
    if name in ("soup", "sauce"):
        # A nearby carton can cross the workspace boundary at the same height.
        # Keep the contiguous can surface instead of taking extrema over both.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if len(stats) > 1:
            mask = labels == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    points = cloud[mask]
    if len(points) < 12:
        raise DetectionError(f"Too few visible points for {name}: {len(points)}")

    top = np.percentile(points[:, 2], 95)
    if name in ("bowl", "soup", "sauce"):
        points = points[points[:, 2] > top - (.011 if name == "bowl" else .008)]
    limits = np.percentile(points[:, :2], [1, 99], axis=0)
    center = limits.mean(axis=0)
    if name == "basket":
        # The living-room camera crops the right side of the basket opening.
        center[1] = limits[0, 1] + .075 if task == "soup-and-sauce" else center[1]
    return np.r_[center, top]
