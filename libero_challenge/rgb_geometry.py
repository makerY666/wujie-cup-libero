"""Pinhole cameras and rigid transforms using only NumPy."""

from dataclasses import dataclass

import numpy as np


def quaternion_product(first, second):
    first_xyz, first_w = first[:3], first[3]
    second_xyz, second_w = second[:3], second[3]
    return np.r_[first_w * second_xyz + second_w * first_xyz + np.cross(first_xyz, second_xyz),
                 first_w * second_w - first_xyz @ second_xyz]


def quaternion_matrix(quaternion):
    xyz = quaternion[:3]
    norm = quaternion @ quaternion
    skew = np.cross(np.eye(3), xyz)
    return np.eye(3) + (2 / norm) * (quaternion[3] * skew + skew @ skew)


def downward(yaw=0.):
    return np.array([np.cos(yaw / 2), np.sin(yaw / 2), 0., 0.])


def rotation_error(target, current):
    relative = quaternion_product(target, current * [-1, -1, -1, 1])
    if relative[3] < 0:
        relative = -relative
    magnitude = np.linalg.norm(relative[:3])
    return relative[:3] * (2 * np.arctan2(magnitude, relative[3]) / max(magnitude, 1e-9))


@dataclass
class Camera:
    position: np.ndarray
    rotation: np.ndarray
    fovy: float
    size: int = 128

    @property
    def focal(self):
        return .5 * self.size / np.tan(np.deg2rad(self.fovy) / 2)

    def project(self, world):
        local = (np.asarray(world) - self.position) @ self.rotation
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = local[..., :2] * [1, -1] / -local[..., 2:3]
        return np.where(local[..., 2:3] < 0, (self.size - 1) / 2 + self.focal * pixels, np.nan)

    def rays(self, pixel):
        local = (np.asarray(pixel, dtype=float) - (self.size - 1) / 2) / self.focal
        local = np.stack((local[..., 0], -local[..., 1], -np.ones(local.shape[:-1])), axis=-1)
        world = local @ self.rotation.T
        return world / np.linalg.norm(world, axis=-1, keepdims=True)

    def plane(self, pixel, height):
        ray = self.rays(pixel)
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = (height - self.position[2]) / ray[..., 2]
        distance = np.where((distance > 0) & np.isfinite(distance), distance, np.nan)
        return self.position + ray * np.expand_dims(distance, axis=-1)


def wrist_camera(position, quaternion):
    hand = quaternion_matrix(quaternion)
    camera_to_hand = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    return Camera(position + hand @ [.05, 0., -.097], hand @ camera_to_hand, 75.)


def triangulate(first, first_pixel, second, second_pixel):
    first_ray = first.rays(first_pixel)
    second_ray = second.rays(second_pixel)
    cosine = first_ray @ second_ray
    if abs(cosine) >= .99:
        return None
    separation = second.position - first.position
    first_dot, second_dot = first_ray @ separation, second_ray @ separation
    first_depth = (first_dot - cosine * second_dot) / (1 - cosine**2)
    second_depth = (cosine * first_dot - second_dot) / (1 - cosine**2)
    if first_depth <= 0 or second_depth <= 0:
        return None
    first_point = first.position + first_depth * first_ray
    second_point = second.position + second_depth * second_ray
    if np.linalg.norm(first_point - second_point) > .022:
        return None
    return (first_point + second_point) / 2
