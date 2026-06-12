"""Smooth orbit camera around the black hole at the origin.

The accretion disk lies in the y = 0 plane, so pitch is the camera's
elevation above the disk. All motion is critically damped toward target
values for a cinematic feel.
"""
import math

import numpy as np


class OrbitCamera:
    def __init__(self):
        self.yaw = math.radians(-90.0)
        self.pitch = math.radians(8.0)
        self.dist = 16.0
        self.t_yaw = self.yaw
        self.t_pitch = self.pitch
        self.t_dist = self.dist
        self.fov = math.radians(60.0)

    # -- input -------------------------------------------------------------
    def rotate(self, dx_px, dy_px):
        self.t_yaw += dx_px * 0.005
        self.t_pitch = max(math.radians(-88.0),
                           min(math.radians(88.0), self.t_pitch + dy_px * 0.005))

    def zoom(self, steps):
        self.t_dist = max(1.6, min(40.0, self.t_dist * (0.9 ** steps)))

    def auto_orbit(self, dt, speed=0.03):
        self.t_yaw += dt * speed

    # -- update ------------------------------------------------------------
    def update(self, dt):
        k = 1.0 - math.exp(-dt * 8.0)   # framerate-independent smoothing
        self.yaw += (self.t_yaw - self.yaw) * k
        self.pitch += (self.t_pitch - self.pitch) * k
        self.dist += (self.t_dist - self.dist) * k

    # -- output ------------------------------------------------------------
    def position(self):
        cp = math.cos(self.pitch)
        return np.array([
            self.dist * cp * math.cos(self.yaw),
            self.dist * math.sin(self.pitch),
            self.dist * cp * math.sin(self.yaw),
        ], dtype='f4')

    def basis(self):
        """Returns (pos, mat3 bytes) — columns are right, up, forward."""
        pos = self.position()
        fwd = -pos / np.linalg.norm(pos)            # look at the origin
        world_up = np.array([0.0, 1.0, 0.0], dtype='f4')
        right = np.cross(fwd, world_up)
        n = np.linalg.norm(right)
        if n < 1e-6:                                # looking straight down/up
            right = np.array([1.0, 0.0, 0.0], dtype='f4')
        else:
            right /= n
        up = np.cross(right, fwd)
        # C-order rows become GLSL columns: basis * v = right*x + up*y + fwd*z
        m = np.array([right, up, fwd], dtype='f4')
        return pos, m.tobytes()

    def tan_half_fov(self):
        return math.tan(self.fov * 0.5)
