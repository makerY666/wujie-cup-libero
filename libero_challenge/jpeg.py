"""The public LIBERO observation contract, shared by local tools and the agent."""

import base64
import binascii
from io import BytesIO

import numpy as np
from PIL import Image


CAMERAS = ("agentview", "robot0_eye_in_hand")
IMAGE_SIZE = 128
CONTROL = {"format": "libero-osc-pose-7", "frequency_hz": 20,
           "gripper_close": 1, "gripper_open": -1}
STATE_FIELDS = {"eef_position": ("robot0_eef_pos", 3),
                "eef_quaternion": ("robot0_eef_quat", 4),
                "gripper_position": ("robot0_gripper_qpos", 2),
                "joint_position": ("robot0_joint_pos", 7)}


def public_observation(raw, step, last_action_valid=True):
    images = {}
    for camera in CAMERAS:
        pixels = np.asarray(raw[camera + "_image"], dtype=np.uint8)[::-1]
        if pixels.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError("Expected 128×128 RGB camera buffers.")
        buffer = BytesIO()
        Image.fromarray(pixels).save(buffer, "JPEG", quality=90)
        images[camera] = base64.b64encode(buffer.getvalue()).decode("ascii")
    state = {name: [float(value) for value in raw[source]]
             for name, (source, _) in STATE_FIELDS.items()}
    return dict(state, images_jpeg_base64=images, step=step,
                last_action_valid=last_action_valid, control=CONTROL.copy())


def decode_views(observation):
    views = {}
    for camera in CAMERAS:
        try:
            encoded = observation["images_jpeg_base64"][camera]
            if not isinstance(encoded, str) or len(encoded) > 128 * 1024:
                continue
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as image:
                if image.format == "JPEG" and image.size == (IMAGE_SIZE, IMAGE_SIZE):
                    views[camera] = np.asarray(image.convert("RGB"))
        except (KeyError, TypeError, ValueError, OSError, binascii.Error, Image.DecompressionBombError):
            continue
    return views


def read_pose(observation):
    position = np.asarray(observation["eef_position"], dtype=float)
    quaternion = np.asarray(observation["eef_quaternion"], dtype=float)
    gripper = np.asarray(observation["gripper_position"], dtype=float)
    if (position.shape != (3,) or quaternion.shape != (4,) or gripper.shape != (2,)
            or not all(np.isfinite(vector).all() for vector in (position, quaternion, gripper))):
        raise ValueError("Invalid robot state.")
    norm = np.linalg.norm(quaternion)
    if not .5 < norm < 1.5:
        raise ValueError("Invalid end-effector quaternion.")
    return position, quaternion / norm, float(np.ptp(gripper))


def valid_action(action):
    return (isinstance(action, list) and len(action) == 7
            and all(type(value) in (float, int) and np.isfinite(value)
                    and -1 <= value <= 1 for value in action))
