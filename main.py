"""GestureFX Laptop. A mirrored webcam with 12 hand effects.
Run python GestureFX_Laptop.py in the same environment as GestureFX Lite.
Camera 0 opens at startup. No video is saved until V is pressed.
V starts or finishes a silent, local clip. Q saves an active clip and exits.
I opens the gesture guide. F switches between normal and Eco processing.
"""

import argparse
from pathlib import Path
from datetime import datetime
import threading
import sys
import time
import random
import math
from collections import deque
from dataclasses import dataclass, field
from math import pi, sin, cos, hypot, tau, atan2, exp
from typing import Optional, List, Tuple

try:
    import cv2
    import numpy as np
except ImportError as err:
    raise SystemExit(
        f"Cannot import {err.name}. Use the .venv from your GestureFX project."
    ) from err
cv = cv2
# Landmarks stay in virtual 720p coordinates. W and H are the actual drawing size.
W, H = 1280, 720
ECO = False


def set_profile(eco):
    global ECO
    ECO = bool(eco)


def screen(p):
    return round(p[0] * H / 720), round(p[1] * H / 720)


@dataclass
class Config:
    show_hud: bool = True
    power_size: float = 1.0
    power_charge_pulse_speed: float = 8.0
    gesture_fade_speed: float = 8.0
    repulsor_beam_length: int = 950
    repulsor_pulse_speed: float = 2.2
    blast_charge_speed: float = 1.5
    blast_max_radius: int = 70
    energy_ball_max_radius: int = 90

    hold_seconds: float = 0.46
    release_window: float = 1.50

    colors: dict = field(
        default_factory=lambda: {
            "repulsor_beam": (255, 210, 110),
        }
    )


def _palm_center(landmarks: List[Tuple[int, int]]) -> Tuple[int, int]:
    """Average of palm-base landmarks — used as a stable anchor point."""
    idxs = [0, 5, 9, 13, 17]
    x = int(sum(landmarks[i][0] for i in idxs) / len(idxs))
    y = int(sum(landmarks[i][1] for i in idxs) / len(idxs))
    return (x, y)


def glow_line(
    overlay: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float = 1.0,
    base_thickness: int = 2,
    layers: int = 5,
):
    """Shared multi-pass neon line helper used by the gesture VFX effects."""
    for i in range(layers, 0, -1):
        thickness = base_thickness + (i - 1) * 2
        a = alpha * (0.9 if i == 1 else 0.12 * (1.0 - (i - 1) / layers))
        a = max(0.0, min(1.0, a))
        c = tuple(int(ch * a) for ch in color)
        cv2.line(overlay, pt1, pt2, c, thickness, cv2.LINE_AA)


def glow_dot(
    overlay: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
    alpha: float = 1.0,
    layers: int = 4,
):
    """Shared multi-pass neon dot/orb helper used by the gesture VFX effects."""
    if radius <= 0 or alpha <= 0:
        return
    for i in range(layers, 0, -1):
        r = max(1, int(radius * (0.4 + 0.6 * i / layers)))
        a = alpha * (0.95 if i == 1 else (0.15 * (1.0 - (i - 1) / layers) + 0.05))
        a = max(0.0, min(1.0, a))
        c = tuple(int(ch * a) for ch in color)
        cv2.circle(overlay, center, r, c, -1, cv2.LINE_AA)


# ============================================================================
# NEON RENDERING
# ============================================================================

# A square light map keeps the cost of the two detailed effects bounded.
# Only the visible section of the camera frame is composited.
_FX_C = 288
_FX_R = 200
_FX_SIDE = 2 * _FX_C
_FX_AA = cv2.LINE_AA


def _colour_ramp(stops):
    xs, colors = zip(*stops)
    channels = [np.interp(np.arange(256), xs, col) for col in zip(*colors)]
    return np.stack(channels, axis=-1).astype(np.uint8).reshape(256, 1, 3)


_GOLD = _colour_ramp(
    [
        (0, (0, 0, 0)),
        (29, (0, 10, 43)),
        (70, (0, 39, 118)),
        (132, (0, 109, 237)),
        (197, (28, 185, 255)),
        (235, (98, 228, 255)),
        (255, (205, 252, 255)),
    ]
)
_FIRE = _colour_ramp(
    [
        (0, (0, 0, 0)),
        (22, (4, 0, 39)),
        (67, (12, 9, 145)),
        (122, (6, 49, 241)),
        (175, (5, 119, 255)),
        (217, (56, 201, 255)),
        (255, (205, 251, 255)),
    ]
)


def _light_profiles():
    yy, xx = np.ogrid[-_FX_C:_FX_C, -_FX_C:_FX_C]
    d = np.hypot(xx, yy) / _FX_R
    # Soft contrast falloff behind the luminous details, even in bright rooms.
    shield = 0.18 * np.maximum(0, 1 - (d / 1.19) ** 4) + 0.34 * np.exp(-(((d - 0.88) / 0.19) ** 2))
    charge = 0.35 * np.exp(-(((d - 0.68) / 0.36) ** 2)) + 0.13 * np.exp(-((d / 0.9) ** 2))
    glow = 150 * np.exp(-((d / 0.22) ** 2)) + 40 * np.exp(-(((d - 0.61) / 0.14) ** 2))
    return tuple((v * 255).astype(np.uint8) for v in (shield, charge)) + (glow.astype(np.uint8),)


_SHIELD_SHADE, _CHARGE_SHADE, _CORE_GLOW = _light_profiles()


def _point(angle, radius, center=(_FX_C, _FX_C)):
    return (
        int(round(center[0] + radius * math.cos(angle))),
        int(round(center[1] + radius * math.sin(angle))),
    )


def _poly(img, points, value, width=1, closed=False):
    cv2.polylines(img, [np.asarray(points, np.int32)], closed, int(value), width, _FX_AA)


def _star(img, pt, r, value=245):
    x, y = pt
    cv2.line(img, (x - r, y), (x + r, y), int(value * 0.8), 1, _FX_AA)
    cv2.line(img, (x, y - r), (x, y + r), int(value * 0.8), 1, _FX_AA)
    cv2.circle(img, pt, max(1, r // 4), int(value), -1, _FX_AA)


def _composite_light(frame, mask, shade, palette, center, radius, alpha):
    """Bloom and tone-map in a local patch. Never darken the rest of the image."""
    if alpha <= 0.01:
        return frame
    half = max(2, round(radius * _FX_C / _FX_R))
    x = round(center[0]) - half
    y = round(center[1]) - half
    h, w = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + 2 * half), min(h, y + 2 * half)
    if x0 >= x1 or y0 >= y1:
        return frame

    # Use smaller images for the two bloom radii.
    for size, sigma, gain in ((144, 1.6, 2.05),) if ECO else ((192, 1.25, 1.10), (96, 2.1, 1.18)):
        small = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
        glow = cv2.GaussianBlur(small, (0, 0), sigma)
        cv2.addWeighted(mask, 1.0, cv2.resize(glow, (_FX_SIDE, _FX_SIDE)), gain, 0, dst=mask)
    area = np.s_[y0 - y : y1 - y, x0 - x : x1 - x]
    output_size = (2 * half, 2 * half)
    opacity = cv2.addWeighted(shade, 1.0, mask, 0.55, 0)
    opacity = cv2.resize(opacity, output_size)[area]
    light = cv2.resize(mask, output_size)[area]
    color = cv2.applyColorMap(light, palette)
    fade = cv2.convertScaleAbs(opacity, alpha=-alpha, beta=255)
    region = frame[y0:y1, x0:x1]
    cv2.multiply(region, cv2.cvtColor(fade, cv2.COLOR_GRAY2BGR), dst=region, scale=1.0 / 255)
    cv2.addWeighted(region, 1.0, color, alpha, 0.0, dst=region)
    return frame


class _PalmAnchor:
    """Track palm width and position, smoothing small jitter without trailing fast motion."""

    def __init__(self):
        self.center = None
        self.size = 0.0
        self.absent = 1.0

    def track(self, landmarks, dt):
        if not landmarks:
            self.absent += dt
            return
        p = _palm_center(landmarks)
        size = max(math.dist(landmarks[5], landmarks[17]), math.dist(landmarks[0], landmarks[9]))
        if self.center is None or self.absent > 0.18 or math.dist(self.center, p) > max(70, size):
            self.center, self.size = p, size
        else:
            k = 1.0 - math.exp(-max(0.001, dt) * 46)
            self.center = tuple(a + (b - a) * k for a, b in zip(self.center, p))
            self.size += (size - self.size) * (1.0 - math.exp(-max(0.001, dt) * 12))
        self.absent = 0.0

    def radius(self, frame, minimum, maximum, ratio, scale):
        short = min(frame.shape[:2])
        nominal = max(short * minimum, min(short * maximum, self.size * ratio))
        return min(short * 0.50, nominal * scale)


class RepulsorBeamEffect:
    """⚡ Repulsor Beam — an energy beam shoots forward from a pointing fingertip."""

    def __init__(self, config: Config):
        self.config = config
        self.alpha = 0.0
        self.time = 0.0
        self.tip: Optional[Tuple[int, int]] = None
        self.direction: Optional[Tuple[float, float]] = None

    def update(self, dt: float, landmarks: Optional[List[Tuple[int, int]]]):
        self.time += dt
        target = 1.0 if landmarks is not None else 0.0
        self.alpha += (target - self.alpha) * dt * self.config.gesture_fade_speed
        self.alpha = max(0.0, min(1.0, self.alpha))

        if landmarks is not None and len(landmarks) > 8:
            pip = landmarks[6]
            tip = landmarks[8]
            vx, vy = tip[0] - pip[0], tip[1] - pip[1]
            norm = math.hypot(vx, vy)
            if norm > 1e-3:
                self.direction = (vx / norm, vy / norm)
            self.tip = (int(tip[0]), int(tip[1]))

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if self.alpha <= 0.01 or self.tip is None or self.direction is None:
            return frame
        h, w = frame.shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        color = self.config.colors["repulsor_beam"]
        tip = screen(self.tip)
        length = self.config.repulsor_beam_length * h / 720
        end = (
            int(tip[0] + self.direction[0] * length),
            int(tip[1] + self.direction[1] * length),
        )

        glow_line(overlay, tip, end, color, alpha=self.alpha, base_thickness=2, layers=4)

        # Traveling energy pulses racing along the beam
        for i in range(3):
            t = ((self.time * self.config.repulsor_pulse_speed) + i / 3.0) % 1.0
            px = int(tip[0] + self.direction[0] * length * t)
            py = int(tip[1] + self.direction[1] * length * t)
            glow_dot(overlay, (px, py), 8, (255, 255, 255), alpha=(1.0 - t) * self.alpha, layers=3)

        # Glowing emitter at the fingertip
        pulse = 1.0 + 0.2 * math.sin(self.time * 10.0)
        glow_dot(overlay, tip, int(11 * pulse), color, alpha=self.alpha, layers=4)
        glow_dot(overlay, tip, 4, (255, 255, 255), alpha=self.alpha, layers=2)

        cv2.add(frame, overlay, dst=frame)
        m = blank()
        line(m, tip, end, 165)
        field(m, tip, 42 * h / 720, 71)
        sparkle(m, tip, 23 * h / 720, 239)
        light(frame, m, BOLT, self.alpha, 0.65)
        return frame


class EnergyBlastEffect:
    """💥 Energy Blast — a small orb forms at a pinch point and expands as it's charged."""

    def __init__(self, config: Config):
        self.config = config
        self.alpha = 0.0
        self.time = 0.0
        self.center: Optional[Tuple[int, int]] = None
        self.charge = 0.0
        self.was_active = False
        self.bursts: List[dict] = []

    def update(self, dt: float, landmarks: Optional[List[Tuple[int, int]]]):
        self.time += dt
        active = landmarks is not None
        target = 1.0 if active else 0.0
        self.alpha += (target - self.alpha) * dt * self.config.gesture_fade_speed
        self.alpha = max(0.0, min(1.0, self.alpha))

        if active and len(landmarks) > 8:
            x = int((landmarks[4][0] + landmarks[8][0]) / 2)
            y = int((landmarks[4][1] + landmarks[8][1]) / 2)
            self.center = (x, y)
            self.charge = min(1.0, self.charge + dt * self.config.blast_charge_speed)
        else:
            if self.was_active and self.center is not None:
                self.bursts.append(
                    {"radius": 10.0 + 40.0 * self.charge, "alpha": 1.0, "center": self.center}
                )
            self.charge = max(0.0, self.charge - dt * self.config.blast_charge_speed * 2)

        self.was_active = active

        alive = []
        for b in self.bursts:
            b["radius"] += 220 * dt
            b["alpha"] -= dt * 2.5
            if b["alpha"] > 0:
                alive.append(b)
        self.bursts = alive

    def draw(self, frame):
        m = blank()
        scale = frame.shape[0] / 720
        if self.alpha > 0.01 and self.center is not None:
            c = screen(self.center)
            r = (
                (10 + self.config.blast_max_radius * self.charge)
                * scale
                * (1 + 0.04 * sin(self.time * 14))
            )
            orb(m, c, r, self.time)
            field(m, c, 0.60 * r, 140)
        for b in self.bursts:
            c = screen(b["center"])
            r = b["radius"] * scale
            ring(m, c, r, int(173 * b["alpha"]), 2)
            ring(m, c, r * 0.83, int(119 * b["alpha"]))
            field(m, c, r, 104 * b["alpha"])
        light(
            frame, m, FIRE, max(self.alpha, max((b["alpha"] for b in self.bursts), default=0)), 0.72
        )
        return frame


class PowerChargeEffect:
    """A rolling fire corona, arcs and rising embers around a closed fist."""

    def __init__(self, config: Config):
        self.config = config
        self.alpha = self.time = self.charge = 0.0
        self.anchor = _PalmAnchor()

    def update(self, dt, landmarks):
        dt = min(0.12, max(0.0, dt))
        self.time += dt
        self.anchor.track(landmarks, dt)
        active = landmarks is not None
        self.alpha += (float(active) - self.alpha) * (1 - math.exp(-dt * (11 if active else 14)))
        self.charge = (
            min(1.0, self.charge + 0.8 * dt) if active else max(0.0, self.charge - 1.6 * dt)
        )

    @staticmethod
    def _arc(img, start, end, seed, value):
        """Divide a bolt into jagged segments and split off two tapered forks."""
        rnd = random.Random(seed)
        pts = [start, end]
        for _ in range(4):
            nxt = []
            for p, q in zip(pts, pts[1:]):
                dx, dy = q[0] - p[0], q[1] - p[1]
                offset = rnd.uniform(-0.23, 0.23)
                mid = (
                    round((p[0] + q[0]) * 0.5 - dy * offset),
                    round((p[1] + q[1]) * 0.5 + dx * offset),
                )
                nxt.extend((p, mid))
            pts = nxt + [end]
        _poly(img, pts, value, 1)
        for idx in (5, 10):
            p = pts[idx]
            ang = math.atan2(end[1] - p[1], end[0] - p[0]) + rnd.choice([-1.0, 1.0]) * 0.91
            branch = [p]
            for j in range(5):
                branch.append(_point(ang + rnd.uniform(-0.84, 0.84), 8 - j, branch[-1]))
            _poly(img, branch, value * 0.56)

    def draw(self, frame):
        if self.alpha <= 0.01 or self.anchor.center is None:
            return frame
        t, q = self.time, self.charge
        pulse = math.sin(t * self.config.power_charge_pulse_speed)
        radius = self.anchor.radius(
            frame, 0.245, 0.355, 1.49 * frame.shape[0] / 720, self.config.power_size
        )
        radius *= (0.63 + 0.37 * q) * (1 + 0.025 * pulse)
        mask = np.zeros((_FX_SIDE, _FX_SIDE), np.uint8)
        c, tau = (_FX_C, _FX_C), math.tau
        # A shock wave travels beyond the fist as energy builds.
        for i in range(2):
            u = (t * 0.86 + i * 0.5) % 1
            r = int(104 + 136 * u)
            cv2.circle(mask, c, r, int((1 - u) ** 1.6 * (67 + 40 * q)), 1, _FX_AA)

        # Tapered, curved tongues of flame around a rippling shell.
        for i in range(32 if ECO else 56):
            angle = i * 2.39996 + t * 0.74
            u = (i * 0.618034 + t * (0.72 + 0.083 * (i % 6))) % 1
            fade = math.sin(math.pi * u) ** 0.65
            src_r = 119 + 10 * math.sin(5 * angle - 4 * t) + 7 * math.cos(9 * angle + 6 * t)
            length = (20 + 52 * fade) * (0.5 + 0.5 * q) * (0.58 + (i % 9) * 0.071)
            turn = 0.14 + (i % 6) * 0.037
            pts = []
            for j in range(9):
                v = j / 8
                k = angle + turn * v + 0.045 * math.sin(v * 7 + i + t * 8) * v
                x, y = _point(k, src_r + length * v)
                pts.append((x, y - int((v**2) * length * 0.32)))
            value = int((68 + 70 * q) * fade)
            _poly(mask, pts[:5], value * 0.46, 4)
            _poly(mask, pts[:7], value * 0.78, 2)
            _poly(mask, pts, value)
        # Moving streamers around a hot centre. Different paths advance independently.
        for i in range(9):
            phase = tau * i / 9 + t * 1.64
            wave = 3.7 * t + i * 1.75
            trail = []
            for j in range(38):
                u = j / 37
                ang = phase + u * 1.64
                rr = (
                    123
                    - 63 * u * u
                    + 7 * math.sin(5 * ang - wave)
                    + 6 * math.sin(10 * ang + wave * 0.65)
                )
                trail.append(_point(ang, rr))
            _poly(mask, trail, 69, 2)
            _poly(mask, trail[:23], 142, 1)
        # Multi-frequency contours give a coherent rolling texture without frame noise.
        theta = np.linspace(0.0, tau, 270, endpoint=False)
        for i in range(4):
            r = (
                117
                + 5 * i
                + (8 + 1.3 * i) * np.sin(5 * theta - t * 3.1)
                + 5 * np.sin(9 * theta + t * 4.7 + i)
                + 4 * np.cos(16 * theta - 7 * t + i)
                + 2 * np.sin(35 * theta + 11 * t + i)
            )
            pts = np.column_stack((_FX_C + r * np.cos(theta), _FX_C + r * np.sin(theta)))
            _poly(mask, pts, [110, 184, 105, 71][i], 1, True)
        for i in range(6):
            angle = i * tau / 6 + t * 0.84 + 0.17 * math.sin(5 * t + i)
            start = _point(angle, 45 + 7 * math.sin(t * 8 + i))
            end = _point(
                angle + 0.74 + 0.26 * math.sin(t * 6 + i),
                154 + 22 * math.cos(i * 3 + t * 5) + 21 * q,
            )
            energy = 0.5 + 0.5 * math.sin(12 * t + i * 7)
            self._arc(mask, start, end, int(11 * t + i * 0.4) * 157 + i, 114 + 106 * energy * q)
            _star(mask, end, 3 + round(3 * energy), 140 + 90 * energy)
        # Hot core, charged particles and a fine solar flare across the middle.
        for i in range(5):
            a = t * 2.75 + i * tau / 5
            pts = [
                _point(a + j * 0.104, 13 + j * 2.15 + 4 * math.sin(j * 0.33 + t * 5 + i))
                for j in range(27)
            ]
            _poly(mask, pts, 118, 2)
            _poly(mask, pts[:15], 185)
        cv2.circle(mask, c, round(13 + q * 10 + 2 * pulse), 210, -1, _FX_AA)
        for i in range(45 if ECO else 80):
            u = (i * 0.618034 + t * (0.73 + 0.111 * (i % 5))) % 1
            angle = i * 2.39996 + t * 0.25
            start = 108 + 17 * math.sin(i * 5)
            reach = 64 + (i * 31) % 73

            def spark(p):
                x, y = _point(angle + 0.17 * p, start + p * reach)
                return x, y - int(28 * p * p)

            strength = int((1 - u) ** 0.8 * (125 + 100 * q))
            cv2.line(
                mask,
                spark(u),
                spark(max(0.0, u - 0.028 - 0.012 * (i % 6))),
                strength,
                1 + (i % 13 == 0),
                _FX_AA,
            )
        cv2.addWeighted(mask, 1.0, _CORE_GLOW, 0.25 + 0.45 * q + 0.06 * pulse, 0, dst=mask)
        return _composite_light(
            frame, mask, _CHARGE_SHADE, _FIRE, screen(self.anchor.center), radius, self.alpha
        )


class EnergyBallEffect:
    """🔵 Energy Ball — a glowing sphere grows in the space between two cupped palms."""

    def __init__(self, config: Config):
        self.config = config
        self.alpha = 0.0
        self.time = 0.0
        self.center: Optional[Tuple[int, int]] = None
        self.charge = 0.0

    def update(self, dt: float, active: bool, center: Optional[Tuple[int, int]] = None):
        self.time += dt
        target = 1.0 if active else 0.0
        self.alpha += (target - self.alpha) * dt * self.config.gesture_fade_speed
        self.alpha = max(0.0, min(1.0, self.alpha))
        if active:
            self.charge = min(1.0, self.charge + dt * 0.6)
            if center is not None:
                self.center = center
        else:
            self.charge = max(0.0, self.charge - dt * 1.2)

    def draw(self, frame):
        if self.alpha <= 0.01 or self.center is None:
            return frame
        m = blank()
        c = screen(self.center)
        t = self.time
        r = (
            (18 + self.config.energy_ball_max_radius * self.charge)
            * frame.shape[0]
            / 720
            * (1 + 0.055 * sin(t * 8))
        )
        orb(m, c, r, t)
        for i in range(3):
            tilt = t * 0.45 + pi * i / 3
            a = 2.4 * i + t * 3.45
            arc(m, c, r * 1.31, a - 1.92, a, 130, 1, tilt, 0.41)
            x, y = r * 1.31 * cos(a), r * 1.31 * 0.41 * sin(a)
            p = mv(c, x * cos(tilt) - y * sin(tilt), x * sin(tilt) + y * cos(tilt))
            sparkle(m, p, r * 0.115, 211)
        field(m, c, r * 0.66, 127)
        light(frame, m, BOLT, self.alpha, 0.87)
        return frame


aa = cv.LINE_AA


def sat(x):
    return min(1.0, max(0.0, x))


def sm(x):
    x = sat(x)
    return x * x * (3 - 2 * x)


def step(t, a, b):
    return sm((t - a) / (b - a))


def lerp(a, b, t):
    return a + (b - a) * t


def mix(A, B, t):
    return A[0] + (B[0] - A[0]) * t, A[1] + (B[1] - A[1]) * t


def xy(p):
    return (round(p[0]), round(p[1]))


def pol(c, r, a, k=1.0):
    return (c[0] + cos(a) * r, c[1] + sin(a) * r * k)


def mv(c, x, y):
    return (c[0] + x, c[1] + y)


def rgb(h):
    return tuple(bytes.fromhex(h.lstrip("#"))[::-1])


def dim(c, k):
    return tuple(max(0, min(255, int(k * x))) for x in c)


def line(im, a, b, v, w=1):
    cv.line(im, xy(a), xy(b), v if type(v) == tuple else int(v), max(1, int(w)), aa)


def poly(im, points, v, w=1, closed=False):
    if len(points) >= 2:
        cv.polylines(
            im,
            [np.rint(points).astype(np.int32)],
            closed,
            v if type(v) == tuple else int(v),
            max(1, int(w)),
            aa,
        )


def dot(im, p, r, v):
    if r > 0:
        cv.circle(im, xy(p), max(1, round(r)), v if type(v) == tuple else int(v), -1, aa)


def ring(im, p, r, v, w=1):
    if r > 1:
        cv.circle(im, xy(p), round(r), v if type(v) == tuple else int(v), w, aa)


def sparkle(m, p, r, v):
    line(m, mv(p, -r, 0), mv(p, r, 0), v * 0.68)
    line(m, mv(p, 0, -r * 0.78), mv(p, 0, r * 0.78), v * 0.74)
    dot(m, p, r * 0.22, v)


def arc(m, p, r, a, b, v, w=1, tilt=0, ratio=1):
    if r > 1:
        cv.ellipse(
            m,
            xy(p),
            (round(r), max(1, round(r * ratio))),
            math.degrees(tilt),
            math.degrees(a),
            math.degrees(b),
            int(v),
            w,
            aa,
        )


def blank():
    return np.zeros((H, W), np.uint8)


def field(m, p, r, v):
    if r < 1 or v < 1:
        return
    rad = round(r)
    x, y = xy(p)
    a, b = max(0, x - rad), max(0, y - rad)
    d, e = min(x + rad, W), min(y + rad, H)
    if a >= d or b >= e:
        return
    mini = cv.resize(SPOT, (rad * 2, rad * 2))
    roi = m[b:e, a:d]
    cv.addWeighted(
        roi, 1, mini[b - y + rad : e - y + rad, a - x + rad : d - x + rad], v / 255, 0, dst=roi
    )


def palette(*colors):
    xs = [0, 20, 66, 119, 183, 231, 255]
    cc = [(0, 0, 0)] + [rgb(h) for h in colors] + [(255, 255, 255)]
    return (
        np.stack([np.interp(np.arange(256), xs, L) for L in zip(*cc)], -1)
        .astype("uint8")
        .reshape(256, 1, 3)
    )


FIRE = palette("250004", "900901", "f44403", "ff9e0b", "ffe25a")
BOLT = palette("020e3b", "0938cc", "007dff", "22cbff", "b1f6ff")
GOLD = palette("250804", "8b3000", "ea7102", "ffbc23", "ffe197")
BLAST = palette("230016", "a40236", "fa2044", "ff692b", "ffdf78")


VIOLET = palette("150635", "520fc3", "8326ff", "bb54ff", "f1a9ff")
SILK = palette("080e14", "224561", "76acca", "cadeef", "f1fffd")
JADE = palette("001d0c", "006c29", "00c13c", "36ff77", "abffbb")

yy, xx = np.ogrid[-1:1:128j, -1:1:128j]
SPOT = np.rint(255 * np.maximum(0, 1 - xx * xx - yy * yy) ** 3).astype(np.uint8)


def light(img, m, pal, k=1.0, bloom=1.0):
    """Apply bloom only to pixels near the active effect, with one or two small blurs."""
    if k <= 0:
        return
    x, y, w, h = cv.boundingRect(m)
    if w == 0 or h == 0:
        return
    pad = 28 if ECO else 54
    box = np.s_[max(0, y - pad) : min(H, y + h + pad), max(0, x - pad) : min(W, x + w + pad)]
    src = m[box]
    dst = img[box]
    h, w = src.shape
    mm = src
    for step_size, sigma, gain in ECO_BLUR if ECO else LITE_BLUR:
        small = cv.resize(
            src, (max(1, w // step_size), max(1, h // step_size)), interpolation=cv.INTER_AREA
        )
        small = cv.GaussianBlur(small, (0, 0), sigma)
        mm = cv.addWeighted(mm, 1, cv.resize(small, (w, h)), gain * bloom, 0)
    tint = cv.applyColorMap(mm, pal)
    # Reduce washout on bright backgrounds, preserving the camera outside this patch.
    fade = cv.convertScaleAbs(mm, alpha=-0.86 * k, beta=255)
    cv.multiply(dst, cv.cvtColor(fade, cv.COLOR_GRAY2BGR), scale=1 / 255, dst=dst)
    cv.addWeighted(dst, 1, tint, k, 0, dst=dst)


ECO_BLUR = ((3, 1.65, 1.88),)
LITE_BLUR = ((2, 1.35, 1.05), (8, 2.05, 1.22))


def noise2d():
    rng = np.random.default_rng(357)
    canvas = np.zeros((680, 440), np.float32)
    for size, k in ((11, 0.54), (21, 0.30), (44, 0.18), (96, 0.10), (191, 0.04)):
        canvas += (
            cv.resize(
                rng.normal(size=(size, int(size * 0.7))).astype("float32"),
                (440, 680),
                interpolation=cv.INTER_CUBIC,
            )
            * k
        )
    return canvas


NOISE = noise2d()
_SMALL_FLAME = np.indices((206, 112), dtype="float32")
_LARGE_FLAME = np.indices((304, 168), dtype="float32")


def plasma(m, p, t, k, idx):
    if k < 0.01:
        return
    x, y = xy(p)
    fy, fx = _LARGE_FLAME if H > 500 else _SMALL_FLAME
    top = 262 if H > 500 else 178
    y0 = y - top
    x0 = x - fx.shape[1] // 2
    h = (top - fy) / (k * (171 + 23 * sin(8 * t + idx) + 20 * cos(5 * t + 1.8 * idx)))
    wind = 12 * sin(t * 3.33 + idx) * np.clip(h, 0, 1) + 8 * np.sin(h * 7 - t * 5)
    noise = cv.remap(
        NOISE,
        fx + 60 * idx + 8 * cos(t * 2),
        fy + t * 199,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_WRAP,
    )
    n2 = cv.remap(
        NOISE, (fx + 110 * idx) * 1.73, fy + t * 350, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP
    )
    w = fx - fx.shape[1] // 2 - wind + (5 + np.clip(h, 0, 1) * 17) * noise + 3 * n2
    v = (
        1.25
        - np.abs(w) / (35 * k + 4)
        - np.maximum(0.0, h) * 1.10
        - np.maximum(0.0, -h) * 7
        + noise * 0.21
        + n2 * 0.07
    )
    flame = np.clip(123 * v, 0, 255).astype("uint8")
    h0, w0 = flame.shape
    if y0 >= H or y0 + h0 <= 0 or x0 >= W or x0 + w0 <= 0:
        return
    crop = np.s_[max(0, -y0) : min(h0, H - y0), max(0, -x0) : min(w0, W - x0)]
    o = m[max(0, y0) : min(H, y0 + h0), max(0, x0) : min(W, x0 + w0)]
    cv.max(o, flame[crop], dst=o)
    dot(m, p, 9 * k, 236)
    for i in range(22 if ECO else 36):
        u = (i * 0.618 + (0.43 + 0.1 * (i % 7)) * t) % 1
        x1 = x + (sin(2.739 * i + u * 3) * (17 + u * 26) + 15 * sin(u * 6 - t * 3.8 + idx)) * k
        y1 = y - u * k * (130 + 113 * (i % 11) / 10)
        line(m, (x1, y1), (x1 + 3 * sin(3 * u + i), y1 + 3 + i % 7), int((1 - u**1.7) * 165), 1)


def fire(im, p, t):
    m = blank()
    k = (
        min(1.10, max(0.49, palm_size(p) * 720 / (133 * H)))
        * (0.24 + 0.76 * step(t, 0, 0.3))
        * H
        / 720
    )
    for i, n in enumerate((8, 12, 16)):
        plasma(m, p[n], t, k, i)
    light(im, m, FIRE, 1, 0.38)


def branch(A, B, s, rough=0.22, depth=6):
    ps = [A, B]
    rng = random.Random(int(s))
    for _ in range(depth):
        ns = []
        for a, b in zip(ps, ps[1:]):
            f = rng.uniform(-rough, rough)
            q = mix(a, b, rng.uniform(0.43, 0.57))
            ns.extend([a, mv(q, (b[1] - a[1]) * f, (a[0] - b[0]) * f)])
        ps = ns + [B]
    return ps


def bolt(m, A, B, time, seed, scale=1.0, power=1.0):
    c = int(time * 10)
    for e in range(3):
        pts = branch(A, B, c * 857 + seed + e * 901, 0.13 + e * 0.045, 6)
        val = (243, 84, 51)[e] * power
        poly(m, pts, val, 2 if e == 0 else 1)
        rng = random.Random(c * 198 + seed + e)
        for _ in range(([4, 2, 1] if ECO else [7, 3, 2])[e]):
            k = rng.randint(2, len(pts) - 4)
            p = pts[k]
            ang = atan2(B[1] - A[1], B[0] - A[0]) + rng.choice([-1, 1]) * rng.uniform(0.54, 1.58)
            end = pol(p, scale * rng.uniform(20, 126), ang)
            s = branch(p, end, rng.randint(0, 40000), 0.24, 5)
            _v = val * rng.uniform(0.41, 0.78)
            poly(m, s, _v * 0.65, 1)
            poly(m, s[:12], _v, 1)
            poly(
                m,
                branch(
                    s[12], pol(s[12], scale * rng.uniform(24, 55), ang + 0.86), seed + 12, 0.22, 4
                ),
                _v * 0.56,
            )


def lightning(im, a, b, t):
    m = blank()
    bolt(m, a, b, t, 577, H / 720)
    for i, p in enumerate((a, b)):
        field(m, p, 82, 26)
        field(m, p, 37, 83)
        sparkle(m, p, 23, 237)
        for n in range(48):
            u = (n * 0.618 + t * (0.95 + 0.2 * (n % 5))) % 1.0
            ang = n * 2.37 + sin(t)
            line(
                m,
                pol(p, 9 + u * (20 + n % 6 * 17), ang),
                pol(p, 20 + u * (20 + n % 6 * 17), ang + 0.02),
                167 * (1 - u),
            )
    light(im, m, BOLT, 1.0, 1.25)


# Portals use polar coordinates for gas flowing around the aperture.
v0, u0 = np.mgrid[-1.39:1.39:184j, -1.39:1.39:184j].astype(np.float32)
polar_r = np.hypot(u0, v0)
theta = np.arctan2(v0, u0)
# Fixed texture maps are shared across all portal frames.
FOG_X = theta * 440 / tau + 69 * np.log(polar_r + 0.013)
FOG_Y = polar_r * 302
FOG_PHASE = 5 * theta + polar_r * 7
SPIRAL_PHASE = 6 * theta + 9 * np.log(polar_r + 0.06)
INNER_MIST = np.exp(-(((polar_r - 0.59) / 0.33) ** 2))
OUTER_MIST = np.exp(-(((polar_r - 0.98) / 0.126) ** 2))
SPIRAL_Z = np.linspace(0.12, 0.97, 74)
SPIRAL_CURVE = 3.3 * np.log(SPIRAL_Z)


def portal(im, c, r, t, magic):
    if (
        r < 4
        or c[0] + r * 1.39 <= 1
        or c[0] - r * 1.39 >= W - 1
        or c[1] + r * 1.39 <= 1
        or c[1] - r * 1.39 >= H - 1
    ):
        return
    m = blank()
    if not magic:
        fog = cv.remap(
            NOISE,
            FOG_X - t * 64,
            FOG_Y - t * 31 + 17 * np.sin(FOG_PHASE - t * 5),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_WRAP,
        )
        spiral = (0.5 + 0.5 * np.cos(SPIRAL_PHASE - 6 * t + 2.1 * fog)) ** 2.6
        mist = (2 + 30 * spiral) * INNER_MIST + OUTER_MIST * (42 + 23 * fog)

        mist = np.clip(mist, 0, 180).astype("uint8")
        size = round(2 * 1.39 * r)
        x, y = round(c[0] - size / 2), round(c[1] - size / 2)
        piece = cv.resize(mist, (size, size))
        m[max(0, y) : min(H, y + size), max(0, x) : min(W, x + size)] = piece[
            max(0, -y) : min(size, H - y), max(0, -x) : min(size, W - x)
        ]
        for arm in range(5):
            for j in range(4):
                z = SPIRAL_Z
                ang = (
                    arm * tau / 5
                    + t * 1.94
                    + j * 0.065
                    + SPIRAL_CURVE
                    + 0.048 * np.sin(z * 25 - t * 2 + arm + j * 9)
                )
                pts = np.stack((c[0] + r * z * np.cos(ang), c[1] + r * z * np.sin(ang)), 1)
                poly(m, pts, 31 + j * 8)
        for i in range(80 if ECO else 160):
            u = (i * 0.61803 - t * 0.29) % 1
            a = i * 2.3999 + t * 1.05 + 2.45 * math.log(u + 0.14)
            pos = pol(c, u * r, a)
            val = (0.25 + 0.75 * sin(i + 2 * t) ** 2) * u**0.33 * 188
            if i % 31 == 0:
                sparkle(m, pos, 5, val)
            else:
                dot(m, pos, 1, val)
        for i in range(3):
            ring(m, c, r * (0.92 + 0.04 * i), 104 + i * 18)
    else:
        ring(m, c, r * 0.94, 95)
        ring(m, c, r, 148, 2)
        for i in range(10):
            a = t * 0.36 + tau * i / 10
            arc(m, c, r * 0.86, a, a + 0.42, 127, 1)
            _a = a + 0.53
            poly(
                m,
                [
                    pol(c, r * k, _a + b)
                    for k, b in [(0.8, 0), (0.87, -0.039), (0.93, 0), (0.87, 0.039)]
                ],
                128,
                1,
                True,
            )
        for i in range(30):
            a = i * 0.628318 - t * 0.73 + float(i // 10) * 0.09
            rr = 0.73 + 0.025 * (i // 10)
            arc(m, c, r * rr, a, a + 0.23, 51 - i // 10 * 9)
        for i in range(70 if ECO else 126):
            u = (i * 0.81537 - t * 0.22) % 1
            pos = pol(c, r * 0.77 * u, i * 2.23 + 0.51 * t)
            star = 184 * (0.17 + 0.83 * sin(3 * t + i) ** 2)
            if i % 39 == 0:
                sparkle(m, pos, 5, star)
            else:
                dot(m, pos, 1, star * 0.64)
    for i in range(9):
        a = np.linspace(0, tau, 220)
        rr = r * (
            1
            + 0.026 * np.sin(a * 5 + i * 10 + t * 4)
            + 0.014 * np.sin(13 * a + i + t * 7)
            + 0.0075 * np.sin(39 * a - t * 5 + i)
        )
        poly(m, np.stack([c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)], 1), 86 + i * 6, 1, True)
    for i in range((112 if magic else 74) if ECO else (230 if magic else 148)):
        phase = (i * 0.61803 + t * (0.36 + 0.13 * (i % 7))) % 1
        ang = i * 2.3999 + phase * 0.45 + t * 0.37
        rad = r * (1 + phase**1.8 * (0.07 + 0.29 * (i % 37) / 36))
        val = (1 - phase**1.3) * (84 + i % 157)
        p = pol(c, rad, ang)
        line(
            m,
            p,
            pol(c, rad - r * (0.01 + 0.025 * phase), ang - 0.02 - 0.04 * (i % 8) / 8),
            val,
            1 + (i % 16 == 0),
        )

    if not magic:
        m2 = m
        for i in range(9):
            a = i * tau / 9 + t * 0.56
            seg = branch(
                pol(c, r * 0.98, a), pol(c, r * 1.09, a + 0.56), int(t * 9) * 34 + i, 0.22, 5
            )
            poly(m2, seg, 99)
    light(im, m, GOLD if magic else VIOLET, 1, 0.71 if magic else 0.66)


def orb(m, c, r, t):
    if r < 1:
        return
    field(m, c, 1.96 * r, 23)
    field(m, c, r, 45)
    field(m, c, r * 0.57, 74)
    dot(m, c, 0.21 * r, 225)
    for i in range(8):
        ang = i * 2.4 + t * 1.46
        arc(
            m,
            c,
            r * (0.89 + 0.075 * sin(i + t * 6)),
            i * 1.7 + t * 3,
            i * 1.7 + t * 3 + 3.1,
            82 + i * 5,
            1,
            ang,
            0.62 + 0.33 * sin(i + t * 3),
        )
    for i in range(3):
        ar = np.linspace(0, tau, 110)
        rr = (
            0.9 + 0.049 * np.sin(ar * 6 + t * 6 + i * 2) + 0.086 * np.sin(ar * 3 - t * 7 + i * 4)
        ) * r
        poly(m, np.column_stack((c[0] + rr * np.cos(ar), c[1] + rr * np.sin(ar))), 105, 1, True)
    for i in range(38 if ECO else 77):
        u = (i * 0.618 - t * 0.8) % 1
        a = i * 2.39996 - u * 1.23
        line(m, pol(c, (0.64 + u) * r, a), pol(c, (0.69 + u) * r, a - 0.04), 142 * (1 - u))


def blast(im, p, t):
    dt = t * 1.15
    m = blank()
    if dt < 0.10:
        rad = 114 * H / 720
        orb(m, p, rad, t)
        for i in range(95):
            ang = i * 2.399 + 1.9 * t
            d = (0.618 * i - t * (0.64 + 0.05 * (i % 7))) % 1.0
            r = rad + 164 * d
            line(m, pol(p, r, ang), pol(p, r + 13, ang + 0.062), 147 * (1 - d))
        light(im, m, BLAST, 1 - step(dt, 0.01, 0.1), 0.56)
    if dt >= 0:
        b = blank()
        for i in range(3):
            q = dt - 0.36 * i
            if q <= 0:
                continue
            rad = (32 + q * 377 / (1 + q * 0.22)) * H / 720
            f = sat(1.0 - q / 1.67) * (1 - i * 0.23)
            a = np.linspace(0, tau, 240)
            for j in range(3):
                rr = rad * (
                    1
                    + 0.033 * np.sin(9 * a + dt * 5 + i)
                    + 0.024 * np.sin(19 * a - 8 * dt)
                    + 0.012 * np.sin(67 * a + i * 5 + j * 9)
                    + 0.015 * j
                )
                poly(
                    b,
                    np.column_stack((p[0] + rr * np.cos(a), p[1] + rr * np.sin(a) * 0.82)),
                    (162 - 13 * j) * f,
                    1,
                    True,
                )
            if f > 0:
                arc(b, p, rad * 0.917, 0, tau, 114 * f, 2, 0, 0.82)
        rng = random.Random(909)
        for i in range(69 if ECO else 147):
            a = rng.random() * tau
            v = rng.uniform(135, 900)
            a1 = max(0.0, dt - rng.random() * 0.28)
            strength = min(1.0, max(0.0, 1.0 - a1 / (1.0 + rng.random() * 1.75)))
            brightness = rng.random()
            if strength == 0 or a1 == 0:
                continue
            r = (33 + v * (1 - exp(-a1 * 1.4))) * H / 720
            x = mv(pol(p, r, a, 0.87), 0, 69 * a1**2 * H / 720)
            line(
                b,
                x,
                pol(x, (4 + v * 0.096) * strength, a + pi),
                int((0.4 + 0.6 * brightness) * 220 * strength),
                1 + int(i % 11 == 0),
            )
            if i % 9 == 2:
                sparkle(b, x, 5, 211 * strength)
        field(b, p, (90 + 120 * dt) * H / 720, 110 * exp(-dt * 3.7))
        if dt < 1.1:
            orb(b, p, 64 * exp(-dt * 4.0), t)
        light(im, b, BLAST, 1.0, 0.94)


def silk(m, center, r, t, seed):
    if r < 2:
        return
    # A tensioned radial web with concave silk bridges and small dew highlights.
    rng = random.Random(505 + seed)
    N = 10 if ECO else 13
    angles = [i * tau / N + rng.uniform(-0.068, 0.068) + 0.21 * seed for i in range(N)]
    lengths = [r * rng.uniform(0.88, 1.13) for i in range(N)]

    def anchor(i, u):
        a = angles[i] + 0.014 * sin(t * 6 + 3 * i) * u
        return pol(center, lengths[i] * u, a, 0.907)

    for i in range(N):
        line(m, center, anchor(i, 1.18), 134 if i % 2 else 183, 1 + int(i % 3 == 2))
        for n in range(6):
            line(
                m,
                anchor(i, 1.18 + n * 0.063),
                anchor(i, 1.18 + (n + 1) * 0.063),
                (124 if i % 2 else 169) * (1.0 - n / 6),
            )
        if i % 4 == 2:
            a = anchor(i, 0.67)
            line(m, a, pol(center, r * 1.17, angles[i] + 0.16), 72)
    # Rings are irregular arcs drawn as bowed quadratic Bezier sections.
    for l in (
        (0.12, 0.27, 0.48, 0.7, 0.94, 1.17) if ECO else (0.09, 0.2, 0.34, 0.49, 0.65, 0.82, 1, 1.17)
    ):
        pts = [anchor(i, l * rng.uniform(0.964, 1.036)) for i in range(N)]
        for i in range(N):
            a = pts[i]
            b = pts[(i + 1) % N]
            mid = mix(mix(a, b, 0.5), center, 0.13 + 0.02 * sin(i + 3 * t) + rng.random() * 0.064)
            p = [mix(mix(a, mid, j / 7), mix(mid, b, j / 7), j / 7) for j in range(8)]
            k = rng.randrange(5)
            if l > 1 and k == 1:
                continue
            poly(m, p, 140 if k == 1 else 131 + 0.18 * rng.randrange(75))
            if k % 2 == 0:
                dot(m, p[k + 2], 1.52, 193)
            if k == 0 and l > 0.4:
                sparkle(m, p[1], 3 + 2 * sin(i + 7 * t), 146 + 70 * sin(t * 4 + i))
    field(m, center, r * 0.12, 54)
    for i in range(26):
        a = rng.uniform(0, tau)
        line(m, center, pol(center, r * rng.uniform(0.06, 0.19), a), 113)


def webs(im, hands, t):
    m = blank()
    for i, k in enumerate((-1, 1)):
        dt = t - 0.12 - 0.065 * i
        c = hands[i]
        hub = (W * (0.5 + 0.217 * k), H * 0.445 + i * 14)
        field(m, c, 52, 46 + 19 * sin(8 * t))
        if dt < 0:
            continue
        reach = step(dt, 0, 0.36)
        tip = mix(c, hub, reach)
        if dt < 1.95:
            for j in range(5):
                pts = []
                for n in range(37):
                    u = n / 36
                    a = mix(c, tip, u)
                    bend = sin(u * pi) * (
                        sin(17 * u - 6 * t + j * 1.61) * 12 + 14 * cos(t + j * 3.1)
                    )
                    pts.append(mv(a, bend * 0.56, bend * 0.95))
                poly(m, pts, (162 - j * 17) * (1 - step(dt, 1.36, 1.95)))
        if dt < 0.62:
            sparkle(m, tip, 10, 232)
            field(m, tip, 34, 71)
        if dt > 0.34:
            q = dt - 0.34
            size = (
                (W * 0.229 + 26 * step(q, 0.9, 3.5))
                * step(q, 0, 0.78)
                * (1 + 0.18 * exp(-1.5 * q) * sin(q * 12))
            )
            silk(m, hub, size, t, i)
            for n in range(25 if ECO else 45):
                u = (n * 0.618 + 0.73 * q) % 1
                a = n * 2.3999
                dot(m, pol(hub, (0.84 + u * 0.45) * size, a, 0.92), 1.28, (1 - u) * 160)
    light(im, m, SILK, 1.0 - step(t, 2.18, 2.88), 0.41)


def emerald(im, hands, t, scale):
    span = math.dist(*hands) * 0.5
    g = sat((span * 720 / H - 67) / 352)
    axis = atan2(hands[1][1] - hands[0][1], hands[1][0] - hands[0][0])
    m = blank()
    c = mix(*hands, 0.5)
    r = (
        min(span * 0.98, (50 + 206 * g) * scale * H / 720)
        * (0.99 + 0.01 * cos(4 * t))
        * step(t, 0, 0.35)
    )
    if r < 4:
        field(m, c, 48, 37)
        light(im, m, JADE)
        return im
    # Project a honeycomb mesh onto an energy dome.
    for i in range(-6, 7):
        for j in range(-6, 7):
            x = i * 0.178
            y = (j + 0.5 * (i % 2)) * 0.2055
            rho = hypot(x, y)
            if rho > 0.951:
                continue

            def project(u, v):
                s = 1.19 - 0.22 * (u * u + v * v)
                return (c[0] + u * r * s, c[1] + v * r * s)

            a0 = atan2(y, x)
            pulse = max(0, cos(7 * rho - t * 4.2 + 0.35 * sin(t * 2 + a0))) ** 4
            shine = ((sin(a0 * 3.0 + 2 * t + rho * 4.5) + 1) / 2) ** 8
            pts = [
                project(x + 0.112 * cos(n * tau / 6), y + 0.112 * sin(n * tau / 6))
                for n in range(6)
            ]
            pts = np.rint(pts).astype("int32")
            v = 5 + 11 * pulse + 12 * shine + 5 * rho
            cv.fillConvexPoly(m, pts, round(v), aa)
            poly(m, pts, 32 + 31 * pulse + 18 * shine, 1, True)
    for i in range(2):
        u = (t * 0.65 + i * 0.5) % 1
        ring(m, c, r * u, 69 * (1 - u), 1)
    ring(m, c, r * 0.937, 109, 2)
    ring(m, c, r * 0.979, 145, 2)
    ring(m, c, r, 181, 2)
    for i in range(12):
        a = i * tau / 12 + 0.32 * t
        arc(m, c, r * 1.058, a, a + 0.39, 145, 3)
        arc(m, c, r * 1.09, -a, -a + 0.12, 105)
        dot(m, pol(c, r * 1.058, a), 2, 190)
    for i in range(60):
        a = i * tau / 60 - 0.22 * t
        line(m, pol(c, r * 1.008, a), pol(c, r * (1.046 if i % 5 == 0 else 1.029), a), 149)
    for k, pt in zip((-1, 1), hands):
        angle = axis + pi if k < 0 else axis
        rim = pol(c, r, angle)
        knuckle = pol(pt, -min(46, span * 0.44), angle)
        if span - r > 55:
            for n in range(2):
                b = branch(knuckle, rim, 137 * n + int(t * 9), 0.20 + 0.08 * n, 5)
                poly(m, b, 138 if n == 0 else 72)
        field(m, knuckle, 48, 58)
        field(m, rim, 52, 54)
        sparkle(m, rim, 10, 222)
    # Six-sided aperture with a bright inner reactor and small orbiting fragments.
    for k in (1, 0.71):
        poly(m, [pol(c, r * 0.36 * k, i * tau / 6 + pi / 2) for i in range(6)], 136, 2, True)
    for i in range(6):
        a = i * tau / 6 + pi / 2
        line(m, pol(c, r * 0.26, a), pol(c, r * 0.36, a), 155, 2)
    ring(m, c, r * 0.163, 156)
    field(m, c, r * 0.20, 98)
    sparkle(m, c, r * 0.116, 220)
    for i in range(61 if ECO else 111):
        u = (i * 0.61803 + 0.91 * t) % 1
        a = i * 2.3999 + t * 0.71 + u * 0.17
        if i % 23:
            s = 1
        else:
            s = 2
        line(
            m, pol(c, r * (1.34 - 0.3 * u), a), pol(c, r * (1.32 - 0.3 * u), a + 0.016), 168 * u, s
        )
    light(im, m, JADE, 1.0, 0.65)
    return im


# The reference-inspired shield is made from moving filaments, not a pasted image.
def _filament(mask, path, t, seed, brightness, closed=True):
    """Perturb a polyline with a smoothly advected high-frequency noise field."""
    pts = np.asarray(path, np.float32)
    u = np.arange(len(pts), dtype=np.float32)
    a = seed * 17.32 + t * 6
    d = np.stack(
        (
            np.sin(u * 0.8 + a) + 0.61 * np.sin(u * 3.82 - a * 1.46),
            np.cos(u * 0.61 - a) + 0.86 * np.cos(u * 4.3 + a * 1.5),
        ),
        1,
    )
    _poly(mask, pts + 0.57 * d, brightness, 1, closed)
    _poly(mask, pts + 1.5 * d, brightness * 0.48, 1, closed)


def _orbit(mask, c, r, t, seed, value, ratio=1, tilt=0):
    # Native ellipses keep the moving seals light on the CPU.
    axes = (max(1, round(r)), max(1, round(r * ratio)))
    cv.ellipse(mask, xy(c), axes, math.degrees(tilt), 0, 360, int(value), 1, cv.LINE_AA)


def _weave(mask, points, t, seed, v):
    pts = np.asarray(points, np.float32)
    path = np.linspace(pts, np.roll(pts, -1, axis=0), 40, endpoint=False, axis=1).reshape(-1, 2)
    _filament(mask, path, t, seed, v)


class GoldShield:
    """Two revolving squares, seven spinning seals and a woven centre."""

    def __init__(self, cfg):
        self.anchor = _PalmAnchor()
        self.config = cfg

    def draw(self, im, lm, t, dt):
        if t < 0.09 or getattr(self, "last_height", 0) != H:
            self.anchor = _PalmAnchor()
            self.last_height = H
        self.anchor.track(lm, dt)
        rad = self.anchor.radius(im, 0.29, 0.39, 1.76, self.config.power_size)
        rad *= (0.64 + 0.36 * step(t, 0, 0.34)) * (1 + 0.009 * sin(t * 3))
        mask = np.zeros((_FX_SIDE, _FX_SIDE), np.uint8)
        c = (_FX_C, _FX_C)
        # The squares retain their separation throughout the rotation.
        for k in range(2):
            a = (
                pi * (0.5 if k == 0 else 0.25)
                + 0.052
                + 0.115 * t
                + (0.036 if k == 0 else -0.036) * sin(1.9 * t)
            )
            pts = [_point(a + i * pi * 0.5, 210 - 4 * k) for i in range(4)]
            _weave(mask, pts, t, k + 90, 188)
            for i, p in enumerate(pts):
                q = pts[(i + 1) % 4]
                _star(mask, p, 6, 238)
                for j in range(8 if ECO else 16):
                    phase = (j * 0.61803 + t * (0.35 + 0.07 * (j % 8))) % 1
                    u = (j * 0.38197 + i * 0.13 + phase * 0.082) % 1
                    src = mix(p, q, u)
                    d = a + i * pi * 0.5 + pi * 0.25 + 1.4 * sin(j * 57.1)
                    dst = pol(src, (2 + 24 * (j % 6) / 5) * phase * phase, d)
                    line(
                        mask,
                        dst,
                        pol(dst, 2.6 + 3.1 * (j % 5 == 0), d + 0.2),
                        150 * (1 - phase) ** 0.85,
                    )
        for i, (r, val) in enumerate([(48, 107), (61, 157), (81, 95), (105, 175), (113, 83)]):
            _orbit(mask, c, r, t, 14 + i, val)
        for n in range(8):
            a = n * tau / 8 - t * 0.53
            arc(mask, c, 89, a, a + 0.55, 143, 2)
            arc(mask, c, 85, -a, -a + 0.46, 112)
            _star(mask, _point(a, 89), 4, 194)
        for i in range(7):
            a = i * tau / 7 + t * 0.274 - 0.18
            center = _point(a, 139)
            _orbit(mask, center, 33, t, i * 6, 149)
            for j in range(3):
                _orbit(
                    mask,
                    center,
                    29 - j * 2,
                    t + j,
                    i * 4 + j,
                    104 + j * 14,
                    0.49 + 0.27 * sin(t * 2.4 + i + 2 * j),
                    a + j * pi / 3 + t * 0.86,
                )
            _star(mask, center, 5, 212)
            for n in range(6 if ECO else 12):
                u = (n * 0.618 + 0.56 * t) % 1.0
                p = _point(n * 2.399 + t * 1.4, 29 + u**2 * 20, center)
                dot(mask, p, 1, 138 * (1 - u))
        for k in range(2):
            _weave(
                mask,
                [
                    _point(t * (0.77 if k else -0.52) + i * tau * 2 / 5, 55 + 10 * k)
                    for i in range(5)
                ],
                t,
                26 + k,
                155,
            )
        _orbit(mask, c, 23, t, 15, 170)
        _star(mask, c, 15, 240)
        for i in range(48 if ECO else 108):
            u = (i * 0.7548777 + t * (0.45 + 0.06 * (i % 7))) % 1
            a = i * 2.39996 + 0.15 * t + 0.25 * u
            p = mv(_point(a, 136 + u * (35 + i % 98)), 0, -26 * u * u)
            line(mask, p, pol(p, 2 + i % 6, a + 0.71), 161 * (1 - u) ** 0.72)
        return _composite_light(
            im, mask, _SHIELD_SHADE, _GOLD, self.anchor.center, rad, min(0.99, 0.46 + 4 * t)
        )


# --------- Landmark recognition and motion history ---------

LABELS = {
    "fire": "Fingertip Fire",
    "link": "Lightning Link",
    "circle": "Circle Portal",
    "blast": "Charged Blast",
    "violet": "Violet Portal",
    "webs": "Twin Webs",
    "emerald": "Emerald Shield",
    "palm": "Golden Magic Shield",
    "fist": "Power Charge",
    "point": "Draw Circle",
    "beam": "Repulsor Beam",
    "pinch": "Energy Blast",
    "ball": "Energy Ball",
    "idle": "Ready",
}
PAIR = {"link", "webs", "emerald", "violet", "ball"}
FINGER_JOINTS = (8, 12, 16, 20)


def palm_size(p):
    """Mean two palm diagonals and the palm width to reduce size changes on rotation."""
    return max(
        8.0,
        (
            math.dist(p[0], p[5])
            + math.dist(p[0], p[17])
            + math.dist(p[5], p[17])
            + math.dist(p[0], p[9])
        )
        * 0.25,
    )


def classify(p):
    if not p or len(p) != 21:
        return "idle"
    size = palm_size(p)
    dist = math.dist

    def extended(i):
        # Both the distance from the wrist and the finger's own length must increase.
        return dist(p[i], p[0]) > dist(p[i - 2], p[0]) + size * 0.065 and dist(
            p[i], p[i - 3]
        ) > 1.21 * dist(p[i - 2], p[i - 3])

    fingers = tuple(extended(i) for i in FINGER_JOINTS)
    a, b, c, d = fingers
    thumb_gap = dist(p[4], p[8])
    # A clear OK sign can have three other fingers extended.
    if (
        thumb_gap < (0.56 if not a else 0.36) * size
        and sum((b, c, d)) >= 2
        and dist(p[8], _palm_center(p)) > 0.56 * size
        and dist(p[8], p[0]) < dist(p[12], p[0]) * 0.93
    ):
        return "pinch"
    if all(fingers):
        return "palm"
    if a and b and c and not d:
        return "fire"
    if a and d and not b and not c:
        return "web"
    # A tucked thumb can touch the index finger in a fist. For a pinch
    # the contact must be away from the palm or beyond the bent knuckles.
    if (
        not b
        and not c
        and thumb_gap < 0.38 * size
        and (dist(p[8], _palm_center(p)) > 0.67 * size or dist(p[8], p[0]) > 1.06 * size)
    ):
        return "pinch"
    if a and b and not (c or d):
        return "beam"
    if a and not (b or c or d):
        return "point"
    if not any(fingers):
        dy = p[2][1] - p[4][1]
        dx = p[4][0] - p[2][0]
        if (
            abs(dy) > 0.40 * size
            and abs(dy) > 0.77 * abs(dx)
            and dist(p[4], p[0]) > 1.11 * dist(p[2], p[0])
            and thumb_gap > 0.46 * size
        ):
            # An extended thumb alone is neutral. Do not start a fist charge.
            return "idle"
        return "fist"
    return "idle"


def circle_match(samples):
    """Test both directions. Normalize axes so a tilted, oval loop still works."""
    if len(samples) < 8 or samples[-1][0] - samples[0][0] < 0.33:
        return None
    path = np.array([s[1] for s in samples], np.float32)
    # Suffix bounds let the user approach the starting point from outside.
    lows = np.minimum.accumulate(path[::-1], axis=0)[::-1]
    highs = np.maximum.accumulate(path[::-1], axis=0)[::-1]
    widths = highs - lows
    centers = (highs + lows) * 0.5
    short = widths.min(axis=1)
    long = widths.max(axis=1)
    closed = np.linalg.norm((path - path[-1]) / np.maximum(widths * 0.5, 1.0), axis=1)
    candidates = np.flatnonzero((short >= 78) & (short >= 0.46 * long) & (closed < 1.06))
    for k in candidates:
        if len(samples) - k < 8 or samples[-1][0] - samples[k][0] < 0.33:
            break
        radius = float(sum(widths[k])) * 0.25
        v = (path[k:] - centers[k]) / (0.5 * widths[k])
        distances = np.linalg.norm(v, axis=1)
        if np.std(distances) > 0.285 or distances.min() < 0.32:
            continue
        angles = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        increments = np.diff(angles)
        sweep = abs(float(angles[-1] - angles[0]))
        if (
            5.18 < sweep < 7.50
            and sweep > 0.66 * np.abs(increments).sum()
            and np.max(abs(increments)) < 1.85
        ):
            return xy(centers[k]), min(290, max(103, radius))
    return None


def draw_cursor(img, path, tip, t):
    # A short, unlit guide marks the current stroke. The luminous rim comes
    # in only once the recognizer sees real curvature.
    if len(path) > 1:
        points = np.array([q for _, q in path], np.int32)
        cv.polylines(img, [points], False, (13, 69, 157), 3, cv.LINE_AA)
        cv.polylines(img, [points], False, (111, 210, 255), 1, cv.LINE_AA)
    r = 13 + 2 * sin(t * 4)
    ring(img, tip, r, (34, 160, 255), 2)
    dot(img, tip, 5, (176, 240, 255))


def circle_hint(samples, now):
    """Fit a preview rim to a strongly curved motion. It cannot trigger a portal."""
    if len(samples) < 7 or now - samples[-1][0] > 0.20:
        return None
    path = np.asarray([p for t, p in samples if now - t < 4.8], np.float32)
    if len(path) < 7:
        return None
    # Ignore small movements and jitter, fit in local coordinates.
    if np.ptp(path, axis=0).max() < 104:
        return None
    origin = path.mean(axis=0)
    x, y = (path - origin).T
    data = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    u, v, z = np.linalg.lstsq(data, x * x + y * y, rcond=None)[0]
    radius = math.sqrt(max(0.0, z + u * u + v * v))
    if not 40 < radius < 355:
        return None
    if np.std(np.hypot(x - u, y - v)) > 0.135 * radius:
        return None
    a = np.unwrap(np.arctan2(y - v, x - u))
    sweep = float(a[-1] - a[0])
    if not (1.06 < abs(sweep) < 6.85 and abs(sweep) > 0.79 * abs(np.diff(a)).sum()):
        return None
    return xy(origin + (u, v)), radius, float(a[0]), sweep


def forming_portal(im, hint, tip, t):
    center, r, start, sweep = hint
    center = screen(center)
    r *= H / 720
    mask = blank()
    direction = 1 if sweep > 0 else -1
    end = start + sweep
    arc(mask, center, r, min(start, end), max(start, end), 153, 2)
    for n in range(40):
        a = n * tau / 40
        if a > abs(sweep):
            break
        a = start + direction * a
        p = pol(center, r + 7, a)
        line(mask, p, pol(center, r + (17 if n % 5 == 0 else 11), a), 164)
        for i in range(3):
            f = (0.52 * t + 0.233 * n + 0.378 * i) % 1.0
            dot(
                mask,
                pol(center, r + (f * f * 26) * sin(n * 47 + i * 4), a + 0.07 * f),
                1,
                168 * (1 - f),
            )
    field(mask, tip, 32, 139)
    dot(mask, tip, 5, 250)
    light(im, mask, GOLD, 1, 0.68)


class ChargeLatch:
    """Accumulate observed fist time independently of the displayed power."""

    def __init__(self):
        self.progress = 0.0
        self.last_fist = -100.0
        self.anchor = None
        self.ready = False
        self.last_sample_fist = False

    def observe(self, pose, p, now, cfg):
        # Once ready, remember the release through a short occlusion or an
        # intermediate finger pose. Missing frames cannot earn charge time.
        gap = now - self.last_fist
        if gap > (cfg.release_window if self.ready else 0.34):
            self.__init__()
        if pose == "fist" and p is not None:
            center = _palm_center(p)
            if self.anchor and math.dist(self.anchor, center) > max(275, 2.8 * palm_size(p)):
                self.__init__()
            if self.last_sample_fist:
                self.progress = min(1.0, self.progress + min(gap, 0.18) / cfg.hold_seconds)
            self.ready = self.progress >= 1.0
            self.last_fist = now
            self.anchor = center
            self.last_sample_fist = True
        else:
            self.last_sample_fist = False

    def release(self, p):
        if not self.ready:
            return None
        center = _palm_center(p)
        near = math.dist(self.anchor, center) <= max(320, 3.15 * palm_size(p))
        self.__init__()
        if near:
            return "blast", (center,), 2.04
        return None


class Motion:
    """Track the index fingertip for a circular motion."""

    def __init__(self):
        self.path = deque(maxlen=220)

        self.hint = None
        self.last_point = -100.0
        self.last_circle_check = -100.0
        self.last_move = -100.0

    def clear(self):
        self.__init__()

    def interrupt(self, now):
        # Tolerate a missing index finger without joining two separate drawings.
        if now - self.last_point > 0.50:
            self.path.clear()

        self.hint = None

    def inspect_point(self, p, now):
        tip = p[8]
        if (
            now - self.last_point > 0.50
            or now - self.last_move > 0.77
            or (self.path and math.dist(tip, self.path[-1][1]) > max(305, 2.9 * palm_size(p)))
        ):
            self.path.clear()
        self.last_point = now

        while self.path and self.path[0][0] < now - 4.8:
            self.path.popleft()
        if not self.path or math.dist(self.path[-1][1], tip) >= 6:
            self.path.append((now, tip))
            self.last_move = now
        elif len(self.path) == 1:
            self.path[-1] = (now, tip)
        if len(self.path) >= 8 and now - self.last_circle_check > 0.035:
            self.last_circle_check = now
            match = circle_match(list(self.path))
            if match:
                return "circle", match, 3.24
        self.hint = circle_hint(self.path, now)
        return None


class GestureEngine:
    """Own one dominant visual at a time. Paired poses take precedence over single hands."""

    def __init__(self, config=None):
        self.cfg = config or Config()
        self.shield_enabled = True
        self.effects_enabled = True
        self.draw_guides = False
        self.debug = False
        self.fps = 0
        self.aura = True
        self.reset()

    def reset(self):
        self.motion = Motion()
        self.latch = ChargeLatch()
        self.raw = "idle"
        self.mode = "idle"
        self.first = self.since = -1.0
        self.previous_time = None
        self.prev = []
        self.hands = []
        self.event = None
        self.block_until = 0.0
        self.last_web = None
        self.web_ready = True
        self.shield = GoldShield(self.cfg)
        self.charge = PowerChargeEffect(self.cfg)
        self.ball = EnergyBallEffect(self.cfg)
        self.beam = RepulsorBeamEffect(self.cfg)
        self.pinch = EnergyBlastEffect(self.cfg)

        self.tail_end = 0.0
        self.active = "idle"
        self.held = 0.0
        self.effect_age = 0.0
        self.params = ()
        self.hint = None
        self.palm_gap = self.switch_distance = 0.0

    def _resolve(self, hands):
        poses = [classify(lm) for lm in hands]

        if len(poses) == 2 and poses[0] == poses[1]:
            if poses[0] == "palm":
                dist = math.dist(*[_palm_center(lm) for lm in hands])
                cutoff = max(305.0, min(448.0, sum(palm_size(lm) for lm in hands) * 1.78))
                cutoff += -17 if self.mode == "violet" else (17 if self.mode == "ball" else 0)
                self.palm_gap = dist
                self.switch_distance = cutoff
                return "violet" if dist >= cutoff else "ball"
            return {"point": "link", "fist": "emerald", "web": "webs"}.get(poses[0], "idle")
        if len(poses) == 1:
            return "idle" if poses[0] == "web" else poses[0]
        # Mixing poses is neutral, so a stray second hand cannot trigger a release.
        return "idle"

    def _smooth(self, hands, dt):
        clean = []
        for p in hands or []:
            if len(p) != 21:
                continue
            clean.append([xy(q) for q in p])
        clean = sorted(clean, key=lambda p: _palm_center(p)[0])[:2]
        if len(self.prev) == len(clean):
            for i, (p, prev) in enumerate(zip(clean, self.prev)):
                if math.dist(_palm_center(p), _palm_center(prev)) > 165 or classify(p) != classify(
                    prev
                ):
                    continue
                amount = 1 - exp(-dt * 34.0)
                clean[i] = [xy(mix(a, b, amount)) for a, b in zip(prev, p)]
        self.prev = clean
        return clean

    def _transition(self, mode, now):
        if mode in PAIR:
            self.event = None
        if mode == "webs" and self.web_ready:
            self.last_web = (now, tuple(_palm_center(p) for p in self.hands))
            self.web_ready = False
        if mode != "webs":
            self.web_ready = True
        if mode == "fist":
            self.charge = PowerChargeEffect(self.cfg)

        if mode == "palm":
            self.shield = GoldShield(self.cfg)
        if mode == "beam":
            self.beam = RepulsorBeamEffect(self.cfg)
        if mode == "pinch":
            self.pinch = EnergyBlastEffect(self.cfg)
        if self.mode == "pinch" and mode not in PAIR:
            self.tail_end = now + 0.39
        if mode == "ball":
            self.ball = EnergyBallEffect(self.cfg)

        self.mode = mode
        self.since = now

    def update(self, landmarks, now):
        """Take pixel landmarks and monotonic seconds. Motion events beat static poses."""
        prev = self.previous_time
        if prev is not None and (now < prev or now - prev > self.cfg.release_window):
            self.reset()
            prev = None
        dt = min(0.13, max(0.001, now - prev if prev is not None else 0.033))
        self.previous_time = now
        self.dt = dt
        clean = self._smooth(landmarks, dt)
        candidate = self._resolve(clean)
        if candidate != self.raw:
            self.raw = candidate
            self.first = now
        delay = 0.108 if candidate == "idle" else 0.056

        if candidate == self.mode or now - self.first >= delay:
            self.hands = clean
            if candidate != self.mode:
                self._transition(candidate, now)
        self.held = max(0.0, now - self.since)
        p = self.hands[0] if self.hands else None
        mode = self.mode

        # Paired poses take precedence over pending one-hand actions.
        locked = mode in PAIR or not self.effects_enabled
        if locked:
            self.event = None
            self.tail_end = 0.0
            if mode != "webs":
                self.last_web = None
            self.latch = ChargeLatch()
            self.motion.clear()
        if self.event and now - self.event[2] >= self.event[3]:
            self.event = None
            self.block_until = now + 0.12
            self.motion.clear()
        single = len(clean) == 1 and candidate == mode
        result = None
        if not locked:
            if len(clean) > 1 and now - self.first > 0.10:
                self.latch = ChargeLatch()
                self.motion.clear()
            self.latch.observe(candidate, clean[0] if len(clean) == 1 else None, now, self.cfg)
            # Consume the latch before letting a plain open palm start a shield.
            if single and mode == "palm" and self.latch.ready:
                result = self.latch.release(p)
            if result is None and not self.event and now >= self.block_until:
                if single and mode == "point" and not self.latch.ready:
                    result = self.motion.inspect_point(p, now)

                else:
                    self.motion.interrupt(now)
            if result:
                name, params, duration = result
                self.event = (name, params, now, duration)
                self.tail_end = 0.0
                self.motion.clear()
                self.latch = ChargeLatch()

        if self.last_web and now - self.last_web[0] >= 2.88:
            self.last_web = None
        if mode != "webs" and (mode != "idle" or (self.last_web and now - self.last_web[0] > 1.6)):
            self.last_web = None
        self.charge.update(dt, p if mode == "fist" else None)
        self.beam.update(dt, p if mode == "beam" else None)
        self.pinch.update(dt, p if mode == "pinch" else None)

        self.ball.update(
            dt,
            mode == "ball",
            xy(mix(*[_palm_center(h) for h in self.hands], 0.5)) if mode == "ball" else None,
        )
        self.active = mode
        self.params = ()
        self.effect_age = self.held
        if self.event:
            self.active, self.params, start, _ = self.event
            self.effect_age = now - start
        elif self.last_web:
            self.active = "webs"
            self.params = (self.last_web[1],)
            self.effect_age = now - self.last_web[0]
        elif mode == "webs":
            self.active = "idle"
        elif now < self.tail_end and mode != "pinch":
            self.active = "pinch"
        if (self.active == "palm" and not self.shield_enabled) or (
            self.active != "palm" and not self.effects_enabled
        ):
            self.active = "idle"
        self.hint = self.motion.hint if self.active == "point" else None
        return self.active

    def render(self, img):
        """Blend only the active visual onto a BGR frame."""
        global W, H
        H, W = img.shape[:2]
        key = self.active
        t = self.effect_age
        scale = H / 720.0
        hands = [[screen(q) for q in lm] for lm in self.hands] if scale != 1 else self.hands
        c = [_palm_center(p) for p in hands]
        p = hands[0] if hands else None

        if self.aura and key in ("beam", "fire", "link", "ball", "pinch"):
            for center in c:
                for j in range(3):
                    ring(img, center, (25 + 6 * j + 3 * sin(3 * t)) * scale, (113, 97, 47), 1)
        if key == "palm":
            self.shield.draw(img, p, t, self.dt)
        elif key == "fist":
            self.charge.draw(img)
        elif key == "point":
            if self.hint:
                forming_portal(img, self.hint, p[8], t)
            else:
                draw_cursor(img, [(ts, screen(q)) for ts, q in self.motion.path], p[8], t)
        elif key == "beam":
            self.beam.draw(img)
        elif key == "pinch":
            self.pinch.draw(img)

        elif key == "ball":
            self.ball.draw(img)
        elif key == "fire":
            fire(img, p, t)
        elif key == "link":
            lightning(img, hands[0][8], hands[1][8], t)
        elif key == "emerald":
            emerald(img, c, t, self.cfg.power_size)
        elif key == "webs":
            webs(img, [screen(q) for q in self.params[0]], t)
        elif key == "violet":
            r = min(0.33 * H, 0.313 * math.dist(*c)) * (0.33 + 0.67 * step(t, 0, 0.47))
            portal(img, mix(*c, 0.5), r, t, False)
        elif key == "circle":
            center, r = self.params
            center = screen(center)
            r *= scale
            r *= (0.94 + 0.06 * step(t, 0, 0.24)) * (1 - step(t, 2.8, 3.24))
            portal(img, center, r, t, True)
        elif key == "blast":
            blast(img, screen(self.params[0]), t)

        return img


# ------- Optional demo inputs. These use the very same recognizer and render path. -------
GUIDE = [
    ("blast", "Hold a fist until OPEN NOW, then open your palm"),
    ("circle", "Index only. Draw a full circle in either direction"),
    ("beam", "Hold up index and middle fingers in a V"),
    ("pinch", "Touch thumb and index tips to make an OK sign"),
    ("ball", "Two open palms close together"),
    ("palm", "Show one open palm"),
    ("fire", "Index, middle and ring fingers up"),
    ("link", "Point both index fingers at each other"),
    ("violet", "Hold two open palms apart"),
    ("webs", "Both hands: thumb, index and pinky up"),
    ("emerald", "Two fists together, then pull them apart"),
    ("fist", "Keep one fist closed"),
]


def draw_skeleton(img, lm):
    for a, b in [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)] + [
        (i, i + 1) for i in range(1, 21) if i % 4
    ]:
        line(img, lm[a], lm[b], (187, 164, 95), 2)
    for v in lm:
        dot(img, v, 3, (242, 232, 190))


def shape(pose):
    finger = {
        "open_palm": "1234",
        "point": "1",
        "beam": "12",
        "pinch": "234",
        "three": "123",
        "web": "14",
    }.get(pose, "")
    thumb = [(-45, 42), (-64, 14), (-36, -2), (8, 1)]
    if pose in ("open_palm", "web"):
        thumb = [(-48, 41), (-74, 11), (-96, -13), (-117, -39)]

    if pose == "pinch":
        thumb = [(-50, 38), (-76, 2), (-89, -36), (-82, -68)]
    pts = [(0, 60)] + thumb
    for i, (x, y, length) in enumerate(
        [(-45, -37, 108), (-14, -45, 120), (17, -40, 108), (45, -24, 82)]
    ):
        dx = ([-21, -6, 14, 34] if pose != "three" else [-33, -1, 32, 42])[i]
        if pose == "point":
            dx = 0
        if pose == "beam":
            dx = [-25, 29, 0, 0][i]
        if pose in ("web",):
            dx = [-25, 8, 10, 37][i]
        if str(i + 1) in finger:
            pts.extend(
                [
                    (x, y),
                    (x + 0.38 * dx, y - length * 0.46),
                    (x + 0.76 * dx, y - length * 0.75),
                    (x + dx, y - length),
                ]
            )
        elif pose == "pinch" and not i:
            pts.extend([(-43, -39), (-45, -85), (-68, -95), (-82, -72)])
        else:
            pts.extend([(x, y), (x - 1, y - 21), (x * 0.93 - 2, y + 7), (x * 0.84 - 4, y + 32)])
    return np.asarray(pts, dtype=float)


def hand(pose, c, s=1, a=0, mirror=False, start=None, f=1.0, tip=None):
    pts = shape(pose)
    if start:
        pts = shape(start) * (1 - f) + pts * f

    if mirror:
        pts[:, 0] *= -1
    pts = pts @ np.array([[cos(a), sin(a)], [-sin(a), cos(a)]]) * s
    pivot = pts[tip] if tip is not None else np.mean(pts[[0, 5, 9, 13, 17]], 0)
    return [tuple(map(int, p)) for p in np.rint(pts + c - pivot)]


def guide(img, P, d=1.0):
    H, W = img.shape[:2]
    # Render joint guides with tapered fingers, articulated knuckles and a translucent palm.
    size = min(2.0, max(0.28, math.dist(P[5], P[17]) / 91))
    x0 = max(0, min(p[0] for p in P) - round(size * 50))
    y0 = max(0, min(p[1] for p in P) - round(size * 50))
    x1 = min(W, max(p[0] for p in P) + round(size * 50))
    y1 = min(H, max(p[1] for p in P) + round(size * 50))
    if x1 <= x0 or y1 <= y0:
        return
    reg = img[y0:y1, x0:x1]
    lm = [mv(p, -x0, -y0) for p in P]
    m = np.zeros(reg.shape[:2], np.uint8)
    axis = np.subtract(lm[5], lm[17]) * 0.31
    left, right = xy(lm[0] + axis), xy(lm[0] - axis)
    hull = cv.convexHull(np.array([left, right] + [lm[i] for i in (1, 5, 9, 13, 17)], np.int32))
    cv.fillConvexPoly(m, hull, 255, aa)
    for i in [1, 5, 9, 13, 17]:
        thick = (14, 12.1, 12.4, 11.9, 10.3)[(i - 1) // 4]
        for k in range(3):
            r = (1 - 0.10 * k) * size * thick
            line(m, lm[i + k], lm[i + k + 1], 255, round(2 * r))
            dot(m, lm[i + k], r, 255)
            dot(m, lm[i + k + 1], r * 0.9, 255)
    stroke = cv.morphologyEx(m, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    surface = np.zeros_like(reg)
    surface[:, :, 0] = cv.addWeighted(m, 0.22, stroke, 0.34, 0)
    surface[:, :, 1] = cv.addWeighted(m, 0.14, stroke, 0.25, 0)
    surface[:, :, 2] = cv.addWeighted(m, 0.06, stroke, 0.13, 0)
    for a, b in [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)] + [
        (a, a + 1) for a in range(1, 21) if a % 4
    ]:
        line(surface, lm[a], lm[b], (199, 145, 82), max(1, round(1.6 * size)))
    for i, p in enumerate(lm):
        dot(surface, p, 3.8 * size, (226, 212, 156))
        dot(surface, p, 1.9 * size, (246, 252, 240))
    cv.addWeighted(reg, 1.0, surface, d, 0, dst=reg)


def demo_hands(key, t):
    """Each sequence supplies landmarks only. There is no direct effect activation."""
    c = (640, 340)
    if key == "fire":
        return [
            hand(
                "three",
                (640 + 110 * sin(1.6 * t), 489 + 12 * cos(t * 3)),
                1.44,
                0.14 * sin(t * 1.9),
            )
        ]
    if key == "link":
        return [
            hand(
                "point",
                mv(c, k * (260 + 55 * cos(t * 2)), 68 * k * sin(1.56 * t)),
                1.34,
                -k * (pi / 2 - 0.13),
                mirror=k == 1,
                tip=8,
            )
            for k in (-1, 1)
        ]
    if key == "circle":
        a = -pi / 2 + tau * step(t, 0.17, 2.14)
        tip = mix(pol(c, 191, a), (1000, 393), step(t, 2.31, 2.95))
        return [hand("point", tip, 0.93, -0.6 + 0.36 * cos(a), tip=8)]
    if key == "blast":
        return [hand("open_palm", c, 1.64, start="fist", f=step(t, 1.41, 1.67))]

    if key == "violet":
        return [
            hand(
                "open_palm",
                mv(c, k * (172 + 174 * step(t, 0.25, 1.15) + 25 * sin(t * 3)), 12 * sin(t * 3 + k)),
                1.18,
                0.08 * k,
                mirror=k == 1,
            )
            for k in (-1, 1)
        ]
    if key == "webs":
        return [hand("web", mv(c, k * 432, 41), 1.23, -k * 0.28, mirror=k == -1) for k in (-1, 1)]
    if key == "emerald":
        gap = 89 + 335 * step(t, 0.45, 2.65) - 91 * step(t, 3.04, 3.94)
        return [
            hand("fist", mv(c, k * gap, 12 * k * sin(t * 2.1)), 1.34, -k * pi / 2, mirror=k == 1)
            for k in (-1, 1)
        ]
    if key == "ball":
        return [
            hand("open_palm", mv(c, k * (92 + 6 * sin(2 * t)), 0), 0.78, mirror=k == 1)
            for k in (-1, 1)
        ]
    if key == "beam":
        return [hand("beam", (265, 393), 1.47, pi / 2 + 0.19 + 0.17 * sin(t * 2))]

    if key == "pinch" and 1.85 < t < 2.40:
        return []
    return [
        hand(
            "open_palm" if key == "palm" else key,
            mv(c, 53 * sin(t * 1.5), 6 * cos(t * 2)),
            1.46 if key == "palm" else 1.68,
            0.16 * sin(t * 2),
        )
    ]


# --------- Window, camera and keyboard ---------
TITLE = "GestureFX Laptop"
INK = (244, 239, 233)
TEAL = (199, 240, 110)


def text(im, txt, x, y, scale=0.61, color=INK, width=1):
    cv.putText(im, txt, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, width, cv.LINE_AA)


def panel(im, x, y, w, h, opacity=0.78):
    r = im[y : y + h, x : x + w]
    if r.size:
        cv.addWeighted(r, 1 - opacity, np.full_like(r, (26, 17, 12)), opacity, 0, dst=r)


def draw_ui(im, e, show_help, demo_i=None):
    h, w = im.shape[:2]
    if show_help:
        panel(im, 0, 0, w, h, 0.91)
        text(im, "GestureFX Laptop", 39, 61, 1.0, TEAL, 2)
        text(im, f"GESTURE GUIDE    /    {len(GUIDE)} EFFECTS", 39, 102, 0.63)
        two = w > 1130
        for i, (key, how) in enumerate(GUIDE):
            rows = (len(GUIDE) + 1) // 2
            x, y = 40 + (w // 2 - 10) * (i // rows), 159 + (i % rows) * 71
            if not two:
                x, y = 30, 142 + i * 38
            col = TEAL if e.active == key else INK
            text(
                im,
                f"{i + 1:02d}   {LABELS[key]}",
                x,
                y,
                0.65 if two else 0.56,
                col,
                2 if e.active == key else 1,
            )
            text(
                im,
                how,
                x if two else x + 282,
                y + 22 if two else y,
                0.48 if two else 0.46,
                (215, 196, 177),
            )
        text(
            im,
            "H  hide text     K  hand lines     A  aura     S  gold shield     G  other effects",
            35,
            615,
            0.54,
        )
        text(
            im,
            "+ / -  shield and charge size       0  reset size       R  clear     D  tracking info",
            35,
            649,
            0.54,
        )
        text(
            im,
            "F  Live/Eco    I  close guide    Q  quit"
            + (
                "      [ / ]  previous / next pose"
                if demo_i is not None
                else "     V  record / stop"
            ),
            35,
            686,
            0.54,
            TEAL,
        )
        return
    if not e.cfg.show_hud:
        return
    name = "Forming Portal" if e.hint else LABELS[e.active]
    if e.latch.ready and not e.event:
        name = "Power Charge   /   OPEN NOW"
    elif e.active == "fist":
        name += f"   {min(99, round(100 * e.latch.progress))}%"

    if not e.effects_enabled:
        name += "  /  G OFF"
    if not e.shield_enabled:
        name += "  /  S OFF"
    panel(
        im,
        18,
        16,
        min(w - 36, max(300, 26 + cv.getTextSize(name, cv.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0])),
        77,
    )
    line(im, (18, 17), (18, 92), TEAL, 3)
    text(
        im,
        f"{'ECO' if ECO else 'LIVE'}   /   {e.fps} FPS   /   {round(100 * e.cfg.power_size)}%",
        35,
        43,
        0.48,
        TEAL,
    )
    text(im, name, 34, 76, 0.70, INK, 2)
    shortcut = "V Video   "
    panel(im, w - 418, 16, 400, 41)
    text(
        im,
        shortcut + f"F {'Live' if ECO else 'Eco'}   I Guide   H Hide   Q Quit",
        w - 405,
        43,
        0.49,
    )
    if e.debug:
        y = h - (161 if demo_i is not None else 74)
        panel(im, 18, y, 615, 58, 0.9)
        poses = " + ".join(classify(p) for p in e.prev) or "no hands"
        detail = f"Input   {poses}      Mode   {e.mode}      Output   {e.active}"
        if e.raw in ("ball", "violet"):
            status = f"Palms   {e.palm_gap:.0f}px   /   switch at {e.switch_distance:.0f}px"
        elif e.latch.ready:
            left = e.cfg.release_window - (e.previous_time - e.latch.last_fist)
            status = f"Blast ready   /   Open palm within {max(0, left):.1f} s"
        elif e.raw == "point" and e.prev:
            status = f"Circle samples   {len(e.motion.path)}     Trace a loop with one index finger"

        else:
            status = "K   show joints     R   clear gestures     D   hide tracking info"
        text(im, detail, 31, y + 22, 0.50, TEAL)
        text(im, status, 31, y + 45, 0.48)
    if demo_i is not None:
        key, how = GUIDE[demo_i]
        panel(im, 0, h - 87, w, 87, 0.90)
        text(
            im,
            f"DEMO   {demo_i + 1:02d} / {len(GUIDE)}     {LABELS[key]}",
            34,
            h - 51,
            0.69,
            TEAL,
            2,
        )
        text(im, how, 34, h - 19, 0.55)
        text(im, "[ / ]   Change pose", w - 223, h - 33, 0.53)


def keypress(e, key):
    if key == "f":
        set_profile(not ECO)
        return
    if key in "+-=_0":
        e.cfg.power_size = (
            1.0
            if key == "0"
            else min(1.4, max(0.6, round(e.cfg.power_size + (0.1 if key in "+=" else -0.1), 2)))
        )
    elif key == "h":
        e.cfg.show_hud = not e.cfg.show_hud
    elif key == "a":
        e.aura = not e.aura
    elif key == "k":
        e.draw_guides = not e.draw_guides
    elif key == "d":
        e.debug = not e.debug
    elif key == "s":
        e.shield_enabled = not e.shield_enabled
    elif key == "g":
        e.effects_enabled = not e.effects_enabled
        e.reset()
    elif key == "r":
        e.reset()


def valid_bgr(frame):
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.dtype != np.uint8:
        return None
    if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
        return cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv.cvtColor(frame, cv.COLOR_BGRA2BGR)
    if frame.ndim == 3 and frame.shape[2] == 3:
        return frame
    return None


# No device scanning. Only open the selected index (normally the laptop camera).
def open_laptop(index, stop):
    if sys.platform == "win32":
        choices = ((cv.CAP_DSHOW, True), (cv.CAP_MSMF, False), (cv.CAP_DSHOW, False))
    else:
        choices = ((cv.CAP_ANY, True), (cv.CAP_ANY, False))
    for attempt, (backend, hd) in enumerate(choices):
        if stop.is_set():
            return None
        cap = None
        accepted = False
        try:
            cap = cv.VideoCapture(index, backend)
            if not cap.isOpened():
                continue
            if hd:
                cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
            # Let the camera choose its own frame rate. Check for a moving stream,
            # instead of trusting the first buffer returned by the driver.
            times = []
            for _ in range(10):
                if stop.is_set():
                    return None
                ok, raw = cap.read()
                if ok and valid_bgr(raw) is not None:
                    times.append(time.monotonic())
                    if len(times) >= 3:
                        if times[-1] - times[0] > 0.8 and attempt < len(choices) - 1:
                            break
                        print(f"Camera {index}  {raw.shape[1]} x {raw.shape[0]}", flush=True)
                        accepted = True
                        return cap
                else:
                    stop.wait(0.035)
        except cv.error as exc:
            print("Trying another setting on the same camera.", exc, flush=True)
        finally:
            if cap is not None and not accepted:
                cap.release()
    raise RuntimeError(
        f"Cannot read camera {index}. Close Camera, Meet or Zoom and check camera access."
    )


class Latest:
    """At most one pending image per stage. Older frames never pile up."""

    def __init__(self):
        self.cv = threading.Condition()
        self.value = None

    def send(self, value):
        with self.cv:
            self.value = value
            self.cv.notify()

    def take(self, timeout=0.012):
        with self.cv:
            if self.value is None:
                self.cv.wait(timeout)
            data, self.value = self.value, None
            return data


class Laptop:
    """Capture and track in parallel with the display. A result always travels
    with its own image so the effect stays on that hand even on a slow CPU."""

    def __init__(self, index, accurate):
        self.stop = threading.Event()
        self.error = None
        self.captured = Latest()
        self.output = Latest()
        self.source = threading.Thread(target=self.capture, args=(index,), daemon=True)
        self.tracking = threading.Thread(target=self.track, args=(accurate,), daemon=True)
        self.source.start()
        self.tracking.start()

    def capture(self, index):
        cap = None
        try:
            cap = open_laptop(index, self.stop)
            if cap is None:
                return
            missing = 0
            while not self.stop.is_set():
                ok, raw = cap.read()
                frame = valid_bgr(raw) if ok else None
                if frame is None:
                    missing += 1
                    if missing >= 30:
                        raise RuntimeError("Camera stopped sending video.")
                    self.stop.wait(0.04)
                    continue
                missing = 0
                self.captured.send((time.monotonic(), frame))
        except Exception as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def track(self, accurate):
        tracker = None
        try:
            tracker = CameraHands(accurate)
            due = 0
            while not self.stop.is_set():
                if self.stop.wait(max(0, due - time.monotonic())):
                    return
                data = self.captured.take(0.04)
                if data is None:
                    continue
                stamp, raw = data
                due = time.monotonic() + 1 / (20 if ECO else 30)
                image = prepare(raw)
                points = tracker.detect(image)
                self.output.send((stamp, image, points))
        except (Exception, SystemExit) as exc:
            self.error = str(exc)
        finally:
            if tracker is not None:
                tracker.close()

    def take(self):
        if self.error is not None:
            raise RuntimeError(self.error)
        return self.output.take()

    def close(self):
        self.stop.set()
        self.tracking.join(timeout=2)
        self.source.join(timeout=1)


# A mild, fixed shadow lift keeps colors stable while the hand moves in front
# of the lens. Use the full received image without stretching it or adding bars.
_TONE = (
    np.interp(np.arange(256), [0, 19, 52, 110, 180, 237, 255], [0, 20, 57, 116, 183, 237, 255])
    .round()
    .astype("uint8")
)


def prepare(frame):
    h, w = frame.shape[:2]
    scale = min(1.0, (480 if ECO else 720) / h, (854 if ECO else 1280) / w)
    tw, th = max(2, 2 * round(w * scale / 2)), max(2, 2 * round(h * scale / 2))
    if (tw, th) != (w, h):
        frame = cv.resize(frame, (tw, th), interpolation=cv.INTER_AREA)
    image = cv.flip(frame, 1)
    cv.LUT(image, _TONE, dst=image)
    return image


# Video is opt-in. The writer only sees frames with effects. All guides, FPS
# labels, keyboard hints and the recording timer are added to a preview copy.
OUTPUT = Path(__file__).resolve().parent / "Recordings"


class Movie:
    """Time-stamp frames and use a bounded queue. This keeps clips at real speed
    when tracking produces less than 30 frames per second. No audio is captured."""

    rate = 30

    def __init__(self, frame, folder=OUTPUT):
        folder.mkdir(exist_ok=True, parents=True)
        self.size = (frame.shape[1], frame.shape[0])
        self.cv = threading.Condition()
        self.pending = deque(maxlen=6)
        self.end = None
        self.error = None
        self.count = 0
        self.writer = None
        prefix = "GestureFX_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        for suffix, codec in ((".mp4", "mp4v"), (".avi", "MJPG")):
            self.path = folder / (prefix + suffix)
            if self.path.exists():
                continue
            try:
                candidate = cv.VideoWriter(
                    str(self.path), cv.VideoWriter_fourcc(*codec), self.rate, self.size
                )
                if candidate.isOpened():
                    self.writer = candidate
                    break
                candidate.release()
            except cv.error:
                continue
        if self.writer is None:
            raise RuntimeError("No recording codec available.")
        self.started = time.monotonic()
        self.pending.append((0, frame))
        self.worker = threading.Thread(target=self.write, name="clip")
        self.worker.start()
        print("Recording", self.path, flush=True)

    def offer(self, frame):
        slot = round((time.monotonic() - self.started) * self.rate)
        with self.cv:
            if self.end is None:
                self.pending.append((slot, frame))
                self.cv.notify()

    def fill(self, last, until):
        # A suspended laptop must not create hours of still frames on resume.
        if until - self.count > self.rate * 8:
            raise RuntimeError("Long pause. Check the saved clip.")
        while self.count < until:
            self.writer.write(last)
            self.count += 1

    def write(self):
        last = None
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.pending or self.end is not None)
                    if not self.pending:
                        break
                    slot, frame = self.pending.popleft()
                if last is not None:
                    self.fill(last, slot)
                if (frame.shape[1], frame.shape[0]) != self.size:
                    frame = cv.resize(frame, self.size, interpolation=cv.INTER_LINEAR)
                last = frame
            if last is not None:
                self.fill(last, max(1, self.end))
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                self.writer.release()
            except Exception as exc:
                self.error = str(exc)

    def finish(self):
        with self.cv:
            if self.end is None:
                self.end = round((time.monotonic() - self.started) * self.rate)
                self.cv.notify()
        self.worker.join()
        try:
            if self.error:
                raise RuntimeError(self.error)
            if not self.count or self.path.stat().st_size < 100:
                raise RuntimeError("Empty clip")
            # Confirm that a video stream was actually written before reporting success.
            probe = cv.VideoCapture(str(self.path))
            try:
                ok, first = probe.read()
                if not ok or first is None:
                    raise RuntimeError("Could not verify the video.")
            finally:
                probe.release()
        except Exception as exc:
            print("Recording warning", self.path, exc, flush=True)
            return "Check recording - see terminal"
        print("Saved", self.path, flush=True)
        return "Saved in Recordings  /  " + self.path.name


class CameraHands:
    def __init__(self, accurate=False):
        try:
            import mediapipe as mp

            hands_api = mp.solutions.hands
        except (ImportError, AttributeError) as err:
            raise SystemExit(
                "Use Python 3.12 and mediapipe==0.10.21 in your project .venv."
            ) from err
        self.accurate = accurate
        self.model = hands_api.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=int(accurate),
            min_detection_confidence=0.53,
            min_tracking_confidence=0.50,
        )

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        # Use a smaller image for inference, but return coordinates on the same
        # virtual plane at every quality setting, including after a live switch.
        bound = 640 if self.accurate else (384 if ECO else 512)
        small = (
            bgr
            if w <= bound
            else cv.resize(bgr, (bound, round(h * bound / w)), interpolation=cv.INTER_LINEAR)
        )
        rgb_frame = cv.cvtColor(small, cv.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        result = self.model.process(rgb_frame)
        vw = w * 720 / h
        return [
            [(round(q.x * vw), round(q.y * 720)) for q in group.landmark]
            for group in result.multi_hand_landmarks or ()
        ]

    def close(self):
        self.model.close()


def demo_background():
    y, x = np.ogrid[:720, :1280]
    glow = np.exp(-(((y - 330) / 376) ** 2) - ((x - 640) / 620) ** 2)
    base = np.rint(np.array([12, 7, 5]) + glow[:, :, None] * np.array([24, 13, 6])).astype("uint8")
    for sy in range(18, 720, 36):
        for sx in range(12, 1280, 36):
            dot(base, (sx, sy), 1, (38, 25, 14))
    return base


def check_transitions():
    """Exercise interruptions and conflicting gestures in addition to the demo poses."""
    center = (570, 350)
    fist = [hand("fist", center)]
    palm = [hand("open_palm", center)]

    def run(frames, fps=24):
        e = GestureEngine()
        return [e.update(h, i / fps) for i, h in enumerate(frames)]

    for middle in ([[]] * 15, [[]] * 6 + [fist] * 3, [[hand("three", center)]] * 4):
        track = run([fist] * 22 + middle + [palm] * 75)
        if "blast" not in track or track.index("blast") > track.index("palm"):
            raise RuntimeError("Fist release lost to shield")
        if sum(a != "blast" and b == "blast" for a, b in zip(track, track[1:])) != 1:
            raise RuntimeError("Repeated blast")
    for data in (
        [fist] * 5 + [palm] * 18,
        [fist] * 22 + [[]] * 45 + [palm] * 18,
        [fist] * 22 + [demo_hands("emerald", 1.0)] * 12 + [palm] * 18,
    ):
        if "blast" in run(data):
            raise RuntimeError("Unintentional blast")
    for direction in (-1, 1):
        frames = []
        for n in range(85):
            a = direction * tau * sat((n - 18) / 51)
            tip = pol(center, 133, a, 0.81)
            p = hand("point", tip, 0.94 + 0.29 * step(n, 15, 24), tip=8)
            frames.append([] if 33 <= n <= 35 else [p])
        track = run(frames)
        if "circle" not in track or not set(track) <= {"idle", "point", "circle"}:
            raise RuntimeError("Circle interrupted")
    move = [[hand("open_palm", center, 0.7 + step(i, 8, 18))] for i in range(48)]
    if set(run(move)) != {"idle", "palm"}:
        raise RuntimeError("Shield interrupted")
    point = [
        [hand("point", (310 + i * 8, 310), 1.0 + 0.45 * step(i, 8, 22), pi / 2)] for i in range(45)
    ]
    if set(run(point)) != {"idle", "point"}:
        raise RuntimeError("Unexpected effect while pointing")
    print("OK   Charge release, timeouts, both circle directions and stable shield")


def self_test():
    for key, _ in GUIDE:
        e = GestureEngine()
        seen = False
        for n in range(106):
            ts = n / 24
            if e.update(demo_hands(key, ts), ts) == key and not seen:
                frame = np.zeros((480, 854, 3) if ECO else (720, 1280, 3), np.uint8)
                e.render(frame)
                preview(frame, e, False, None)
                seen = True
        if not seen:
            raise RuntimeError("Recognition check failed: " + key)
        print("OK", LABELS[key])
    check_transitions()
    print(f"All {len(GUIDE)} landmark sequences passed. The webcam was not used.")


def preview(image, e, guide_open, movie, notice="", demo_i=None):
    # Never mutate a frame that the recording thread may still be encoding.
    h, w = image.shape[:2]
    width = round(w * 720 / h)
    if width < 910:
        temp = cv.resize(image, (width, 720))
        margin = (910 - width) // 2
        out = cv.copyMakeBorder(
            temp, 0, 0, margin, 910 - width - margin, cv.BORDER_CONSTANT, value=(20, 14, 9)
        )
    else:
        margin = 0
        out = image.copy() if h == 720 else cv.resize(image, (width, 720))
    if e.draw_guides and not guide_open:
        for hand_points in e.hands:
            draw_skeleton(out, [(x + margin, y) for x, y in hand_points])
    draw_ui(out, e, guide_open, demo_i)
    if movie:
        elapsed = int(time.monotonic() - movie.started)
        left = out.shape[1] - 240
        top = 14 if guide_open or not e.cfg.show_hud else 68
        panel(out, left, top, 222, 42, 0.91)
        dot(out, (left + 18, top + 21), 6, (75, 73, 255))
        text(
            out, f"REC  {elapsed // 60:02d}:{elapsed % 60:02d}   V Stop", left + 34, top + 27, 0.49
        )
    if notice:
        width = min(
            out.shape[1] - 28, cv.getTextSize(notice, cv.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 36
        )
        x = (out.shape[1] - width) // 2
        panel(out, x, 525, width, 44, 0.94)
        text(out, notice, x + 18, 553, 0.55, TEAL)
    return out


def main():
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--camera", type=int, default=0, help="Laptop camera index. Default 0.")
    parser.add_argument(
        "--eco", action="store_true", help="Reduce processing load. F toggles this."
    )
    parser.add_argument(
        "--accurate", action="store_true", help="Use the larger hand model on a faster CPU"
    )
    parser.add_argument("--demo", action="store_true", help="Show examples without the webcam")
    parser.add_argument(
        "--check", action="store_true", help="Test the twelve gestures without a camera"
    )
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("Use a nonnegative camera index.")
    cv.setNumThreads(2)
    set_profile(args.eco)
    if args.check:
        self_test()
        return
    e = GestureEngine()
    camera = movie = clean = None
    opened = show_help = False
    demo_i = 0
    message = ""
    expiry = 0
    last_press = -10
    shape = None
    print(
        "GestureFX Laptop    V record/stop    H hide    I guide    F quality    Q quit", flush=True
    )
    print("Recordings are silent. Video folder", OUTPUT, flush=True)
    try:
        cv.namedWindow(TITLE, cv.WINDOW_NORMAL)
        opened = True
        cv.resizeWindow(TITLE, 896, 504)
        wait = np.full((504, 896, 3), (22, 16, 12), np.uint8)
        text(wait, "GestureFX", 55, 212, 1.22, TEAL, 2)
        text(
            wait, "Opening laptop camera..." if not args.demo else "Opening demo...", 55, 264, 0.75
        )
        text(wait, "Q   Quit", 55, 425, 0.58)
        cv.imshow(TITLE, wait)
        if args.demo:
            base = demo_background()
        else:
            camera = Laptop(args.camera, args.accurate)
        start = clock = last = due = time.monotonic()
        count = 0
        while True:
            now = time.monotonic()
            sample = None
            if camera is not None:
                sample = camera.take()
                if sample is None and now - last > (5 if clean is not None else 24):
                    raise RuntimeError("No new frames. Close other camera apps and try again.")
            elif now >= due:
                if now - start >= 4.5:
                    start = now
                    demo_i = (demo_i + 1) % len(GUIDE)
                    e.reset()
                points = demo_hands(GUIDE[demo_i][0], now - start)
                image = base.copy()
                for lm in points:
                    guide(image, lm, 0.92)
                if ECO:
                    image = cv.resize(image, (854, 480))
                sample = now, image, points
                due = now + 1 / (20 if ECO else 30)
            if sample is not None:
                stamp, image, points = sample
                last = time.monotonic()
                if shape != image.shape:
                    if shape is None:
                        clock = last
                        width = max(637, round(504 * image.shape[1] / image.shape[0]))
                        cv.resizeWindow(TITLE, width, 504)
                    shape = image.shape
                e.update(points, stamp)
                clean = e.render(image)
                if movie:
                    if movie.error:
                        message = movie.finish()
                        movie = None
                        expiry = time.monotonic() + 5
                    else:
                        movie.offer(clean)
                count += 1
                if last - clock >= 0.8:
                    e.fps = round(count / (last - clock))
                    count = 0
                    clock = last
                out = preview(
                    clean,
                    e,
                    show_help,
                    movie,
                    message if last < expiry else "",
                    demo_i if args.demo else None,
                )
                cv.imshow(TITLE, out)
            code = cv.pollKey() & 255
            if (
                code in (27, ord("q"), ord("Q"))
                or cv.getWindowProperty(TITLE, cv.WND_PROP_VISIBLE) < 1
            ):
                break
            if code == 255:
                if args.demo:
                    time.sleep(max(0, min(0.012, due - time.monotonic())))
                continue
            key = chr(code).lower()
            if key == "v":
                pressed = time.monotonic()
                if pressed - last_press < 0.30:
                    continue
                last_press = pressed
                if movie:
                    message = movie.finish()
                    movie = None
                    expiry = time.monotonic() + 3.5
                elif clean is not None:
                    try:
                        movie = Movie(clean)
                        show_help = False
                        expiry = 0
                    except (OSError, cv.error, RuntimeError) as exc:
                        print("Cannot start recording", exc, flush=True)
                        message = "Cannot record - see terminal"
                        expiry = time.monotonic() + 4
                if clean is not None:
                    cv.imshow(
                        TITLE,
                        preview(
                            clean,
                            e,
                            show_help,
                            movie,
                            message if time.monotonic() < expiry else "",
                            demo_i if args.demo else None,
                        ),
                    )
            elif key == "i":
                show_help = not show_help
            elif key == "h" and show_help:
                show_help = False
            elif args.demo and key in "[]":
                demo_i = (demo_i + (1 if key == "]" else -1)) % len(GUIDE)
                start = time.monotonic()
                e.reset()
            else:
                keypress(e, key)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    finally:
        if movie is not None:
            movie.finish()
        if camera is not None:
            camera.close()
        if opened:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
