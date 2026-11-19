"""Appearance matching and calibrated localization from the two public JPEGs."""

from dataclasses import dataclass, replace
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageFilter

from .jpeg import CAMERAS
from .rgb_geometry import Camera, triangulate


PAD = 16
LIMITS = {"bowl": .165, "plate": .142, "soup": .167, "sauce": .16, "basket": .118,
          "drawer_top": .18, "drawer_middle": .18, "drawer_bottom": .18, "white_cabinet": .14}


def features(pixels):
    rgb = np.asarray(pixels, dtype=np.float32) / 255
    red, green, blue = np.moveaxis(rgb, -1, 0)
    return np.stack(((red + 2 * green + blue) * .23, (red - green) * .82, (blue - green) * .82))


class SearchImage:
    def __init__(self, pixels):
        self.pixels = Image.fromarray(pixels)
        self.shape = (pixels.shape[0] + 2 * PAD, pixels.shape[1] + 2 * PAD)
        self.spectral = {}

    def scores(self, image, blur=0.):
        if blur not in self.spectral:
            pixels = self.pixels.filter(ImageFilter.GaussianBlur(blur)) if blur else self.pixels
            rgb = np.pad(features(pixels), ((0, 0), (PAD, PAD), (PAD, PAD)), mode="edge")
            self.spectral[blur] = np.fft.rfft2(np.concatenate((rgb, (rgb**2).sum(axis=0, keepdims=True))))
        patch = Image.fromarray(image[..., :3])
        color = features(patch.filter(ImageFilter.GaussianBlur(blur)) if blur else patch)
        weight = image[..., 3].astype(np.float32) / 255
        total = float(weight.sum())
        if total < 7:
            return None
        energy = (color**2 * weight).sum()
        kernels = np.concatenate((-2 * color * weight, weight[None]))
        spectral = np.fft.rfft2(kernels, s=self.shape)
        cost = np.fft.irfft2((self.spectral[blur] * spectral.conj()).sum(axis=0), s=self.shape)
        height, width = image.shape[:2]
        return np.sqrt(np.maximum(0, (cost[:self.shape[0] - height + 1, :self.shape[1] - width + 1]
                                     + energy) / total))


@dataclass
class Detection:
    label: str
    position: np.ndarray
    pixel: np.ndarray
    span: np.ndarray
    cost: float
    stereo: bool = False
    axis: np.ndarray = None
    needs_stereo: bool = False


@dataclass
class Template:
    label: str
    profile: str
    view: str
    depth: float
    anchor: np.ndarray
    level: float
    span: np.ndarray
    image: np.ndarray
    axis: np.ndarray = None

    def scaled(self, scale):
        height, width = self.image.shape[:2]
        new_width, new_height = max(4, round(width * scale)), max(4, round(height * scale))
        if (width, height) == (new_width, new_height):
            return self.image, self.anchor
        image = Image.fromarray(self.image[..., :3]).resize((new_width, new_height), Image.Resampling.BILINEAR)
        mask = Image.fromarray(self.image[..., 3]).resize((new_width, new_height), Image.Resampling.BILINEAR)
        factors = np.array([new_width / width, new_height / height])
        return np.dstack((np.asarray(image), np.asarray(mask))), (self.anchor + .5) * factors - .5


def match(search, camera, template, height, scale, predicted=None, count=4, rail=None):
    image, anchor = template.scaled(scale)
    if template.label in ("basket", "tray") and template.view == CAMERAS[1]:
        image = image.copy()
        cutoff = int(anchor[1] + (.035 if template.label == "basket" else .15) * image.shape[0])
        image[cutoff:, :, 3] = 0
        if template.label == "basket":
            half_width = int(image.shape[1] * .23)
            center_col = int(anchor[0])
            image[int(image.shape[0] * .18):cutoff, max(0, center_col - half_width):center_col + half_width, 3] = 0
    blur = 1.25 if template.label == "basket" else .72 if template.label == "tray" and template.view == CAMERAS[1] else 0.
    costs = search.scores(image, blur)
    if costs is None:
        return []
    rows, cols = np.indices(costs.shape, dtype=float)
    pixels = np.stack((cols + anchor[0] - PAD, rows + anchor[1] - PAD), axis=-1)
    edge = 6 if template.label in ("basket", "tray", "cabinet", "white_cabinet") else 1
    visible = ((pixels[..., 0] >= -edge) & (pixels[..., 0] < 128 + edge)
               & (pixels[..., 1] >= 9) & (pixels[..., 1] < 128))
    positions = camera.plane(pixels, height)
    visible &= ((positions[..., 0] >= -.44) & (positions[..., 0] <= .43)
                & (abs(positions[..., 1]) <= .49))
    if predicted is not None:
        expected = camera.project(predicted)
        distance = np.linalg.norm(pixels - expected, axis=-1)
        visible &= distance < 26
    if rail is not None:
        origin, axis, interval = rail
        displacement = positions[..., :2] - origin[:2]
        along = displacement @ axis
        across = displacement @ np.array([-axis[1], axis[0]])
        visible &= (np.abs(across) < .034) & (along >= interval[0]) & (along <= interval[1])
    costs[~visible] = np.inf
    raw_costs = costs.copy()
    if predicted is not None:
        costs += distance * .0022
    radius = max(5, round(.29 * min(image.shape[:2])))
    result = []
    limit = .169 if template.label == "basket" and template.view == CAMERAS[1] else LIMITS.get(template.label, .168)
    for _ in range(count):
        row, col = np.unravel_index(costs.argmin(), costs.shape)
        score = float(raw_costs[row, col])
        if not np.isfinite(costs[row, col]) or score > limit:
            break
        costs[max(0, row - radius):row + radius + 1, max(0, col - radius):col + radius + 1] = np.inf
        pixel = pixels[row, col]
        position = positions[row, col]
        if np.isfinite(position).all() and -.64 < position[0] < .50 and abs(position[1]) < .74:
            result.append(Detection(template.label, position, pixel, template.span, score,
                                    axis=template.axis))
    return result


class Library:
    def __init__(self, path=None):
        path = path if path is not None else Path(__file__).with_name("rgb_templates.npz")
        self.cameras = {}
        self.surfaces = {}
        self.heights = {}
        self.templates = []
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            for label, profile in metadata["profiles"].items():
                self.cameras[label] = Camera(np.asarray(profile["position"]),
                                             np.asarray(profile["rotation"]), profile["fovy"])
                self.surfaces[label] = profile["surface"]
                self.heights[label] = profile["ready_height"]
            for index, entry in enumerate(metadata["entries"]):
                self.templates.append(Template(entry["label"], entry["profile"], entry["view"],
                                               entry["depth"], np.asarray(entry["anchor"]),
                                               entry["level"], np.asarray(entry["span"]),
                                               archive[f"patch_{index}"],
                                               np.asarray(entry["axis"]) if "axis" in entry else None))

    def profile(self, position):
        label = min(self.heights, key=lambda name: abs(position[2] - self.heights[name]))
        return label if abs(position[2] - self.heights[label]) < .22 else None

    def options(self, label, profile, view):
        result = [item for item in self.templates if item.label == label and item.view == view]
        nominal = [item for item in result if item.profile == profile]
        return nominal or result

    def known_geometry(self, label, profile):
        options = self.options(label, profile, CAMERAS[0])
        if not options:
            return None
        return (self.surfaces[profile] + float(np.median([item.level for item in options])),
                np.median([item.span for item in options], axis=0))

    def external(self, search, label, profile, predicted=None, rail=None, multiple=False):
        camera = self.cameras[profile]
        surface = self.surfaces[profile]
        found = []
        options = self.options(label, profile, CAMERAS[0])
        for item in options:
            scale = 1. if item.profile == profile else .95
            height = surface + item.level if predicted is None else predicted[2]
            if label == "basket":
                factors = (.91, 1., 1.09)
            elif rail or multiple:
                factors = (1., .95, 1.05)
            else:
                factors = (1.,)
            for factor in factors:
                found.extend(match(search, camera, item, height, scale * factor, predicted,
                                   count=6 if multiple else 4, rail=rail))
        if not found and predicted is None:
            for item in options[::2]:
                for scale in (.85, 1.15):
                    found.extend(match(search, camera, item, surface + item.level, scale, rail=rail))
        kept = []
        for found_item in sorted(found, key=lambda detection: detection.cost):
            radius = max(.025, (.44 if multiple else .36) * float(min(found_item.span[:2])))
            if all(np.linalg.norm(found_item.position[:2] - other.position[:2]) > radius for other in kept):
                kept.append(found_item)
        if not kept:
            return []
        if multiple:
            cutoff = min(.138, kept[0].cost + .072)
        else:
            cutoff = kept[0].cost + (.045 if label == "bowl" else .055)
        return [item for item in kept if item.cost <= cutoff][:7]

    def confirm(self, search, candidate, profile, wrist, reference_pixel=None, measure_height=False):
        center = candidate.position
        local = (center - wrist.position) @ wrist.rotation
        if local[2] > -.085 or local[2] < -.57:
            return None
        options = self.options(candidate.label, profile, CAMERAS[1])
        depth = np.linalg.norm(center - wrist.position)
        found = []
        for item in sorted(options, key=lambda entry: abs(entry.depth - depth))[:10]:
            scale = np.clip(item.depth / depth, .67, 1.45)
            found.extend(match(search, wrist, item, center[2], scale, center, count=2))
        found = [item for item in found if np.linalg.norm(item.position[:2] - center[:2]) < .073]
        if not found:
            return None
        best = min(found, key=lambda detection: detection.cost + 1.05
                   * np.linalg.norm(detection.position[:2] - center[:2]))
        external = self.cameras[profile]
        first_pixel = reference_pixel if reference_pixel is not None else candidate.pixel
        fused = triangulate(external, first_pixel, wrist, best.pixel)
        if (fused is not None and abs(fused[2] - center[2]) < .027
                and np.linalg.norm(fused[:2] - center[:2]) < .058):
            if measure_height:
                return replace(candidate, position=fused, cost=best.cost, stereo=True)
            position = .65 * best.position + .35 * fused
            position[2] = np.clip(position[2], center[2] - .010, center[2] + .010)
            return replace(candidate, position=position, cost=best.cost, stereo=True)
        return None if measure_height else replace(candidate, position=best.position, cost=best.cost)

    def region_detection(self, label, regions, profile, wrist, prediction=None):
        external = self.cameras[profile]
        external_region = regions.get(CAMERAS[0])
        wrist_region = regions.get(CAMERAS[1])
        if external_region is None:
            return None
        ext = np.asarray(external_region).reshape(2, 2).mean(axis=0)
        geometry = self.known_geometry(label, profile)
        if wrist_region is not None:
            wrist_center = np.asarray(wrist_region).reshape(2, 2).mean(axis=0)
            estimate = triangulate(external, ext, wrist, wrist_center)
            if (estimate is not None
                    and self.surfaces[profile] - .008 <= estimate[2] <= self.surfaces[profile] + .4
                    and -.62 <= estimate[0] <= .38 and abs(estimate[1]) <= .62
                    and (prediction is None or np.linalg.norm(estimate - prediction) < .095)):
                if geometry:
                    span = geometry[1]
                else:
                    low, high = np.asarray(wrist_region).reshape(2, 2)
                    width = np.linalg.norm(wrist.plane(low, estimate[2])[:2]
                                           - wrist.plane(high, estimate[2])[:2])
                    if not .018 <= width <= .12:
                        return None
                    span = np.array([width / 1.4, width / 1.4, estimate[2] - self.surfaces[profile]])
                return Detection(label, estimate, ext, span, .16, stereo=True)
        if geometry is None and prediction is not None:
            return None
        height, span = geometry or (self.surfaces[profile] + .07, np.array([.045, .045, .05]))
        point = external.plane(ext, height)
        if np.isfinite(point).all():
            return Detection(label, point, ext, span, .17)
        return None


def select(candidates, reference, landmarks=(), excluded=()):
    choices = [item for item in candidates if all(np.linalg.norm(item.position[:2] - point[:2]) > .055
                                                  for point in excluded)]
    if not choices:
        return None
    if len(reference.between) == len(landmarks) == 2:
        middle = (landmarks[0].position + landmarks[1].position) / 2
        return min(choices, key=lambda item: np.linalg.norm(item.position[:2] - middle[:2]) + .22 * item.cost)
    if reference.near:
        if len(landmarks) != 1:
            return None
        anchor = landmarks[0]
        ranked = []
        for item in choices:
            distance = np.linalg.norm(item.position[:2] - anchor.position[:2])
            if .046 < distance <= 2 * max(anchor.span[:2]):
                ranked.append((distance + .22 * item.cost, item))
        ranked.sort(key=lambda pair: pair[0])
        if not ranked or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .012):
            return None
        return ranked[0][1]
    where = reference.location
    if where in ("left", "right", "front", "back"):
        axis, sign = {"left": (1, 1), "right": (1, -1), "front": (0, -1), "back": (0, 1)}[where]
        return min(choices, key=lambda item: sign * item.position[axis] + .23 * item.cost)
    if where == "center" and len(choices) >= 3:
        middle = np.median([item.position[0] for item in choices])
        return min(choices, key=lambda item: abs(item.position[0] - middle) + .25 * item.cost)
    if where == "center" and len(choices) > 1:
        return min(choices, key=lambda item: np.linalg.norm(item.position[:2]) + .22 * item.cost)
    if len(choices) > 1 and abs(choices[1].cost - choices[0].cost) < .008:
        return None
    return choices[0]
