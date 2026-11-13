"""Feedback-controlled pick and place for the LIBERO challenge."""

import numpy as np
from scipy.spatial.transform import Rotation

from .vision import DetectionError, measure


DOWN = Rotation.from_rotvec([np.pi, 0, 0])


def plan_from_instruction(instruction):
    words = instruction.lower()
    if "black bowl" in words and "plate" in words and "center" in words:
        return (("bowl", "plate"),)
    if "alphabet soup" in words and "basket" in words:
        soup = (("soup", "basket"),)
        return soup + (("sauce", "basket"),) if "tomato sauce" in words else soup
    raise ValueError(f"Unsupported LIBERO challenge instruction: {instruction}")


class Controller:
    def __init__(self, step, obs, capture, camera, max_steps):
        self.step = step
        self.obs = obs
        self.capture = capture
        self.camera = camera
        self.max_steps = max_steps
        self.steps = 0
        self.success = False
        self.attempts = 0

    @property
    def position(self):
        return self.obs["robot0_eef_pos"]

    def observe(self, task, name):
        rgb, depth = self.capture()
        return measure(task, name, self.camera.unproject(depth), np.flipud(rgb))

    def move(self, position, grip, yaw=0., limit=40, settle=1, tolerance=.005):
        target_rotation = Rotation.from_rotvec([0, 0, yaw]) * DOWN
        stable = 0
        for _ in range(limit):
            if self.steps >= self.max_steps:
                return False
            error = position - self.position
            current = Rotation.from_quat(self.obs["robot0_eef_quat"])
            rotation_error = (target_rotation * current.inv()).as_rotvec()
            action = np.r_[np.clip(error * 32, -1., 1.),
                           np.clip(rotation_error * 1.8, -.6, .6), grip]
            self.obs, _, self.success, _ = self.step(action)
            self.steps += 1
            if np.linalg.norm(error) < tolerance and np.linalg.norm(rotation_error) < .055:
                stable += 1
                if stable >= settle:
                    return True
            else:
                stable = 0
        return False


def pick_place(controller, task, item, target, slot, attempts):
    destination = controller.observe(task, target)
    for attempt in range(attempts):
        if controller.steps >= controller.max_steps:
            return False
        source = controller.observe(task, item)
        controller.attempts += 1
        grasp = source.copy()
        yaw = 0.
        if item == "bowl":
            # Pinch one wall, since the full bowl diameter exceeds the jaw span.
            grasp[1] += (-.048, .048, -.043)[attempt % 3]
            grasp[2] -= .014
        else:
            grasp[2] -= (.026, .018, .035)[attempt % 3] if item == "soup" else (.028, .020, .039)[attempt % 3]
            yaw = (0., .45, -.4)[attempt % 3]
        carry = max(source[2], destination[2]) + .12
        above = np.r_[grasp[:2], carry]
        if controller.position[2] < carry - .01:
            controller.move(np.r_[controller.position[:2], carry], -1, yaw)
        controller.move(above, -1, yaw)
        controller.move(grasp, -1, yaw, tolerance=.003)
        controller.move(grasp, 1, yaw, limit=18, settle=12, tolerance=.009)
        controller.move(above, 1, yaw)
        aperture = np.ptp(controller.obs["robot0_gripper_qpos"])
        if aperture < .0025:
            controller.move(above, -1, yaw, limit=12, settle=8)
            continue

        release = destination.copy()
        if target == "plate":
            release[:2] += grasp[:2] - source[:2]
            release[2] += .044
        else:
            release[:2] += slot
            release[2] += .025 if item == "sauce" else .020
        controller.move(np.r_[release[:2], carry], 1, yaw)
        controller.move(release, 1, yaw, tolerance=.006)
        controller.move(release, -1, yaw, limit=19, settle=14, tolerance=.012)
        controller.move(np.r_[release[:2], carry], -1, yaw)
        return True
    return False


def run_policy(step, obs, capture, camera, task, instruction, max_steps=600, attempts=3):
    controller = Controller(step, obs, capture, camera, max_steps)
    plan = plan_from_instruction(instruction)
    # Let bodies settle after loading the benchmark state.
    for _ in range(min(max_steps, 10)):
        controller.obs, _, controller.success, _ = step([0.] * 6 + [-1.])
        controller.steps += 1
    try:
        for index, (item, target) in enumerate(plan):
            if controller.steps >= max_steps or controller.success:
                break
            slot = ((-.030, -.024), (.029, .026))[index] if len(plan) == 2 else (0., 0.)
            if not pick_place(controller, task, item, target, slot, attempts):
                break
    except DetectionError as error:
        return controller.steps, controller.attempts, str(error)
    return controller.steps, controller.attempts, None
