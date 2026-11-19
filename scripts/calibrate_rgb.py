"""Build compact appearance templates from public LIBERO training renders only."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageFilter

from libero_challenge.environment import reset, scene
from libero_challenge.jpeg import IMAGE_SIZE
from libero_challenge.jpeg_evaluation import disable_effects
from libero_challenge.practice_scenes import GENERALIZATION, PUBLIC
from libero_challenge.rgb_geometry import Camera, downward, wrist_camera


LABELS = {
    "akita_black_bowl": "bowl", "plate": "plate", "alphabet_soup": "soup",
    "tomato_sauce": "sauce", "basket": "basket", "glazed_rim_porcelain_ramekin": "ramekin",
    "butter": "butter", "cream_cheese": "cream_cheese", "chocolate_pudding": "chocolate",
    "milk": "milk", "ketchup": "ketchup", "mustard": "mustard",
    "salad_dressing": "salad", "orange_juice": "orange_juice", "moka_pot": "moka",
    "wooden_tray": "tray", "flat_stove": "stove", "wooden_cabinet": "cabinet",
    "short_cabinet": "cabinet", "white_cabinet": "white_cabinet",
}
TRAIN_INDICES = (9, 13)
TRAIN_SCENES = tuple(dict.fromkeys((case.suite, case.task) for case in PUBLIC + GENERALIZATION))
WHITE_CABINET_SCENES = (("libero_90", 24),)
OPEN = [0., 0., 0., 0., 0., 0., -1.]


def camera_at(sim, name):
    index = sim.model.camera_name2id(name)
    return Camera(sim.data.cam_xpos[index].copy(), sim.data.cam_xmat[index].reshape(3, 3).copy(),
                  float(sim.model.cam_fovy[index]))


def visual_groups(model):
    result = {}
    for geom, body in enumerate(model.geom_bodyid):
        if model.geom_group[geom] != 1:
            continue
        name = model.body_id2name(int(body)) or ""
        match = re.match(r"(\w+?)_(\d+)(?:_|$)", name)
        if not match or match[1] not in LABELS:
            continue
        kind = LABELS[match[1]]
        instance = match[0].rstrip("_")
        if kind in ("cabinet", "white_cabinet"):
            mesh_id = int(model.geom_dataid[geom])
            mesh = model.mesh_id2name(mesh_id) if mesh_id >= 0 else ""
            part = re.search(r"(?:cabinet|drawer)_(top|middle|bottom)", name)
            if part:
                if mesh and ("handle" in mesh or match[1] == "short_cabinet"):
                    prefix = "white_" if kind == "white_cabinet" else ""
                    result.setdefault((f"{prefix}drawer_{part[1]}", instance), []).append(geom)
                continue
        result.setdefault((kind, instance), []).append(geom)
    return result


def world_bounds(sim, ids):
    boxes = sim.model.geom_aabb[ids]
    rotations = sim.data.geom_xmat[ids].reshape(-1, 3, 3)
    center = sim.data.geom_xpos[ids] + (rotations @ boxes[:, :3, None])[:, :, 0]
    extent = (np.abs(rotations) @ boxes[:, 3:6, None])[:, :, 0]
    return np.min(center - extent, axis=0), np.max(center + extent, axis=0)


def cabinet_axis(sim, cabinet):
    for index, name in enumerate(sim.model.joint_names):
        if name.startswith(cabinet + "_") and "middle_level" in name:
            lower, upper = sim.model.jnt_range[index]
            axis = sim.data.xaxis[index, :2] * (-1 if abs(lower) > abs(upper) else 1)
            if np.linalg.norm(axis) > .9:
                return (axis / np.linalg.norm(axis)).tolist()
    return None


def frame(sim):
    sim._render_context_offscreen.gl_ctx.make_current()
    raw = sim.render(IMAGE_SIZE, IMAGE_SIZE, camera_name="agentview")
    buffer = BytesIO()
    Image.fromarray(np.asarray(raw)[::-1]).save(buffer, "JPEG", quality=90)
    segmentation = sim.render(IMAGE_SIZE, IMAGE_SIZE, camera_name="agentview", segmentation=True)
    with Image.open(BytesIO(buffer.getvalue())) as image:
        return np.array(image.convert("RGB")), np.asarray(segmentation)[::-1, :, 1].copy()


def template(pixels, ids, geometry, camera, low, high, label, profile, view, surface):
    mask = np.isin(ids, geometry)
    rows, columns = np.where(mask)
    is_handle = "drawer_" in label
    if len(rows) < (7 if is_handle else 25):
        return None
    low_x, high_x = max(0, columns.min() - 2), min(128, columns.max() + 3)
    low_y, high_y = max(0, rows.min() - 2), min(128, rows.max() + 3)
    if min(high_x - low_x, high_y - low_y) < 4 or max(high_x - low_x, high_y - low_y) > 100:
        return None
    center = (low + high) / 2
    if label not in ("cabinet", "white_cabinet") and not is_handle:
        center[2] = high[2]
    anchor = camera.project(center) - [low_x, low_y]
    if not np.isfinite(anchor).all():
        return None
    crop = pixels[low_y:high_y, low_x:high_x]
    mask = Image.fromarray(mask[low_y:high_y, low_x:high_x].astype(np.uint8) * 255)
    around = np.asarray(mask.filter(ImageFilter.MaxFilter(3)))
    weights = np.where(np.asarray(mask) > 0, 255, np.where(around > 0, 105, 0)).astype(np.uint8)
    entry = {"label": label, "profile": profile, "view": view, "depth": float(np.linalg.norm(center - camera.position)),
             "anchor": anchor.tolist(), "level": float(center[2] - surface),
             "span": (high - low).tolist()}
    return entry, np.dstack((crop, weights))


def sample(sim, position, fovy, rotation):
    camera_id = sim.model.camera_name2id("agentview")
    sim.data.cam_xpos[camera_id] = position
    sim.data.cam_xmat[camera_id] = rotation.ravel()
    sim.model.cam_fovy[camera_id] = fovy
    return frame(sim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "libero_challenge" / "rgb_templates.npz")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--append-white-cabinet", action="store_true",
                        help="Refresh only the white cabinet and its handles in an existing archive.")
    args = parser.parse_args()
    profiles, entries, images = {}, [], {}
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)

    if args.append_white_cabinet:
        if not args.output.is_file():
            parser.error("--append-white-cabinet needs an existing archive at --output.")
        with np.load(args.output, allow_pickle=False) as previous:
            manifest = json.loads(str(previous["metadata"]))
            profiles = manifest["profiles"]
            for index, entry in enumerate(manifest["entries"]):
                if not entry["label"].startswith("white_"):
                    images[f"patch_{len(entries)}"] = previous[f"patch_{index}"]
                    entries.append(entry)

    def add(patch, axis=None):
        if patch is not None:
            data, image = patch
            if axis is not None:
                data["axis"] = axis
            images[f"patch_{len(entries)}"] = image
            entries.append(data)

    scenes = WHITE_CABINET_SCENES if args.append_white_cabinet else TRAIN_SCENES + WHITE_CABINET_SCENES
    for suite, task_id in scenes:
        with scene(suite, task_id, use_camera_obs=False) as (env, _, states):
            sim = env.sim
            disable_effects(sim)
            groups = visual_groups(sim.model)
            if (suite, task_id) in WHITE_CABINET_SCENES:
                groups = {key: ids for key, ids in groups.items() if key[0].startswith("white_")}
            for index in TRAIN_INDICES:
                observation = reset(env, states[index], 101 + index)
                for _ in range(10):
                    observation = env.step(OPEN)[0]
                external = camera_at(sim, "agentview")
                name = ",".join(f"{value:.3f}" for value in external.position)
                surface = max(0., float(env.env.workspace_offset[2]))
                profile = profiles.setdefault(name, {
                    "position": external.position.tolist(), "rotation": external.rotation.tolist(),
                    "fovy": external.fovy, "surface": surface, "ready_height": [],
                })
                if isinstance(profile["ready_height"], list):
                    profile["ready_height"].append(float(observation["robot0_eef_pos"][2]))
                rgb, seg = frame(sim)
                if not rgb.any() or (seg < 0).all():
                    raise RuntimeError(f"No calibration pixels for {suite}/{task_id} state {index}.")
                if args.preview:
                    Image.fromarray(rgb).save(args.preview / f"{suite}-{task_id}-{index}.png")
                for (label, instance), geom_ids in groups.items():
                    low, high = world_bounds(sim, geom_ids)
                    axis = cabinet_axis(sim, instance) if label in ("cabinet", "white_cabinet") else None
                    add(template(rgb, seg, geom_ids, external, low, high, label, name, "agentview", surface), axis)
                    center = (low + high) / 2
                    for distance in (.225, .285, .36):
                        wrist = wrist_camera(center + [-.05, 0., distance - .097], downward())
                        wrist_rgb, wrist_seg = sample(sim, wrist.position, wrist.fovy, wrist.rotation)
                        add(template(wrist_rgb, wrist_seg, geom_ids, wrist, low, high, label, name,
                                     "robot0_eye_in_hand", surface))
                camera_id = sim.model.camera_name2id("agentview")
                sim.model.cam_fovy[camera_id] = external.fovy
                if (suite, task_id) in WHITE_CABINET_SCENES:
                    bottom = next(joint for joint in sim.model.joint_names
                                  if joint.startswith("white_cabinet_") and joint.endswith("bottom_level"))
                    sim.data.qpos[sim.model.get_joint_qpos_addr(bottom)] = 0.
                    sim.forward()
                    rgb, seg = frame(sim)
                    closed = next(ids for (label, _), ids in groups.items() if label == "white_drawer_bottom")
                    low, high = world_bounds(sim, closed)
                    add(template(rgb, seg, closed, external, low, high, "white_drawer_bottom", name,
                                 "agentview", surface))
            print(suite, task_id, name, surface, len(groups), len(entries), flush=True)
    for profile in profiles.values():
        if isinstance(profile["ready_height"], list):
            profile["ready_height"] = float(np.median(profile["ready_height"]))
    manifest = {"profiles": profiles, "entries": entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, metadata=json.dumps(manifest, separators=(",", ":")), **images)
    temporary.replace(args.output)
    print(f"Saved {len(entries)} RGB templates to {args.output}", flush=True)


if __name__ == "__main__":
    main()
