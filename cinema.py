"""Cinematic mode: an automatic shot sequence around the black hole.

A Director steps through a fixed list of Shots. Each shot animates the
orbit-camera parameters (yaw, pitch, distance, fov) between two keyframes
with an eased curve, so every shot contains camera motion: dollies, pans,
crane moves and pull-backs. Cuts between shots dip briefly to black.
"""
import math


def _smootherstep(u):
    u = max(0.0, min(1.0, u))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _lerp(a, b, u):
    return a + (b - a) * u


class Shot:
    """Camera move between two keyframes. Angles in degrees."""

    def __init__(self, dur, yaw, pitch, dist, fov=(58, 58)):
        self.dur = dur
        self.yaw = yaw
        self.pitch = pitch
        self.dist = dist
        self.fov = fov

    def eval(self, t):
        u = _smootherstep(t / self.dur)
        return (math.radians(_lerp(*self.yaw, u)),
                math.radians(_lerp(*self.pitch, u)),
                _lerp(*self.dist, u),
                math.radians(_lerp(*self.fov, u)))


# The sequence: approach -> graze the disk -> sweep the bright side ->
# crane up over the spirals -> photon-ring close-up -> pull-back reveal.
SHOTS = [
    # 1. distant approach: long telephoto dolly-in, the hole grows slowly
    Shot(11.0, yaw=(-128, -98), pitch=(11, 7),    dist=(34, 16),  fov=(36, 52)),
    # 2. disk skim: wide lens grazing the volumetric disk surface
    Shot(9.0,  yaw=(140, 198),  pitch=(3.2, 4.5), dist=(8.6, 7.2), fov=(72, 66)),
    # 3. doppler sweep: pan across the beamed, brightened approaching side
    Shot(9.0,  yaw=(-42, 38),   pitch=(9, 12),    dist=(12.5, 11), fov=(55, 55)),
    # 4. polar crane: rise from the plane to look down on the spiral arms
    Shot(10.0, yaw=(60, 115),   pitch=(16, 74),   dist=(21, 14.5), fov=(60, 50)),
    # 5. photon-ring close-up: slow drift past the shadow's edge
    Shot(8.0,  yaw=(178, 208),  pitch=(5, 8.5),   dist=(4.8, 4.2), fov=(50, 44)),
    # 6. pull-back reveal: retreat into the starfield, hole shrinks away
    Shot(12.0, yaw=(-92, -58),  pitch=(5, 17),    dist=(6.5, 32),  fov=(62, 46)),
]

FADE = 0.45   # seconds of dip-to-black on each side of a cut


class Director:
    def __init__(self):
        self.active = False
        self._i = 0
        self._t = 0.0

    def start(self):
        self.active = True
        self._i = 0
        self._t = 0.0

    def stop(self):
        self.active = False

    def update(self, dt):
        """Advance; returns (yaw, pitch, dist, fov, fade) — fade in [0,1],
        1 = fully black (during a cut)."""
        shot = SHOTS[self._i]
        self._t += dt
        if self._t >= shot.dur:
            self._t -= shot.dur
            self._i = (self._i + 1) % len(SHOTS)
            shot = SHOTS[self._i]

        yaw, pitch, dist, fov = shot.eval(self._t)
        edge = min(self._t, shot.dur - self._t)
        fade = 1.0 - _smootherstep(edge / FADE)
        return yaw, pitch, dist, fov, fade
