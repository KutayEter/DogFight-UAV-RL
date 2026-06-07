"""
UAV Dogfight Simulator - World V4 Ultra Stable
Drop-in replacement for world.py

Goal: eliminate PyBullet GUI flicker/whole-scene blinking.
Design rules:
- no transparent materials
- no coplanar overlays
- no massive far meshes
- no debug rings/grid by default
- no alpha clouds/water
- runway markings are raised clearly above surfaces
"""

import math
import random
from typing import Sequence

import numpy as np
import pybullet as p

Color = Sequence[float]

C = {
    "sand": [0.43, 0.37, 0.24, 1],
    "sand2": [0.48, 0.42, 0.28, 1],
    "sand3": [0.34, 0.30, 0.20, 1],
    "asphalt": [0.055, 0.058, 0.060, 1],
    "taxi": [0.105, 0.108, 0.105, 1],
    "concrete": [0.18, 0.18, 0.165, 1],
    "white": [0.92, 0.92, 0.86, 1],
    "yellow": [1.0, 0.72, 0.06, 1],
    "hangar": [0.17, 0.19, 0.21, 1],
    "hangar_dark": [0.06, 0.07, 0.08, 1],
    "tower": [0.24, 0.24, 0.26, 1],
    "glass": [0.30, 0.58, 0.78, 1],
    "metal": [0.42, 0.43, 0.42, 1],
    "fuel": [0.72, 0.71, 0.64, 1],
    "mountain": [0.24, 0.20, 0.16, 1],
    "mountain2": [0.18, 0.15, 0.12, 1],
    "green": [0.18, 0.28, 0.12, 1],
    "red": [0.85, 0.05, 0.03, 1],
    "blue": [0.12, 0.32, 0.9, 1],
    "black": [0.02, 0.02, 0.02, 1],
}


def _q(yaw=0.0):
    return p.getQuaternionFromEuler([0, 0, yaw])


def box(pos, half, color: Color, yaw=0.0):
    v = p.createVisualShape(p.GEOM_BOX, halfExtents=list(half), rgbaColor=list(color))
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=v,
                             basePosition=list(pos), baseOrientation=_q(yaw))


def cyl(pos, radius, length, color: Color, yaw=0.0, roll=0.0, pitch=0.0):
    v = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=length, rgbaColor=list(color))
    orn = p.getQuaternionFromEuler([roll, pitch, yaw])
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=v,
                             basePosition=list(pos), baseOrientation=orn)


def sph(pos, radius, color: Color):
    v = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=list(color))
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=v,
                             basePosition=list(pos))


def label(text, pos, size=2.0, color=C["white"]):
    p.addUserDebugText(text, list(pos), textColorRGB=list(color[:3]), textSize=size, lifeTime=0)


def runway_mark(x, y, sx, sy, color=C["white"]):
    # Runway top is z=0.12. Markings bottom is z=0.17, so no z-fighting.
    box([x, y, 0.18], [sx, sy, 0.010], color)


def line_box(a, b, width, color, z=0.18):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx)
    box([(ax + bx) / 2, (ay + by) / 2, z], [length / 2, width / 2, 0.010], color, yaw=yaw)


def _mini_uav(x, y, yaw, color):
    # decorative parked UAV silhouette, no mesh/alpha
    body_z = 0.72
    box([x, y, body_z], [3.8, 0.28, 0.20], color, yaw)
    box([x - math.sin(yaw) * 0.0, y + math.cos(yaw) * 0.0, body_z], [0.34, 3.2, 0.07], color, yaw)
    box([x - math.cos(yaw) * 3.5, y - math.sin(yaw) * 3.5, body_z + 0.07], [0.45, 1.3, 0.06], color, yaw)


def _ground(detail):
    # Single stable ground; not huge enough to hurt depth precision.
    box([0, 0, -0.10], [650, 650, 0.10], C["sand"])

    # Very small number of non-overlapping color patches. Raised enough; opaque.
    patch_count = {"low": 0, "medium": 18, "high": 35}.get(detail, 18)
    random.seed(42)
    for _ in range(patch_count):
        x = random.uniform(-520, 520)
        y = random.uniform(-520, 520)
        # Avoid the main airport rectangle to prevent layered surfaces near runway.
        if -80 < x < 260 and -240 < y < 240:
            continue
        box([x, y, 0.012], [random.uniform(18, 42), random.uniform(10, 30), 0.010],
            random.choice([C["sand2"], C["sand3"]]), yaw=random.uniform(-math.pi, math.pi))


def _airport():
    rw_w, rw_l = 34, 420

    # Runway and shoulders: distinct heights, no coplanar overlap.
    box([0, 0, 0.060], [rw_w / 2 + 8, rw_l / 2 + 8, 0.060], [0.080, 0.080, 0.075, 1])
    box([0, 0, 0.090], [rw_w / 2, rw_l / 2, 0.030], C["asphalt"])

    # Center dashed markings.
    for y in range(-165, 180, 32):
        runway_mark(0, y, 0.62, 9.0)

    # Threshold piano keys.
    for y in [-190, 190]:
        for x in np.linspace(-12, 12, 7):
            runway_mark(float(x), y, 0.62, 7.0)

    # Runway numbers, stable debug text only.
    label("18", [-5, -176, 0.45], size=3.2)
    label("36", [-5, 162, 0.45], size=3.2)

    # Taxiways/apron separated; no surface directly under runway.
    box([60, 145, 0.075], [12, 60, 0.045], C["taxi"])
    box([60, -145, 0.075], [12, 60, 0.045], C["taxi"])
    box([100, 0, 0.075], [45, 12, 0.045], C["taxi"])
    box([165, 0, 0.075], [70, 120, 0.045], C["concrete"])

    # Taxi centerlines.
    line_box([60, 95], [60, 195], 0.45, C["yellow"], z=0.155)
    line_box([60, -95], [60, -195], 0.45, C["yellow"], z=0.155)
    line_box([65, 0], [135, 0], 0.45, C["yellow"], z=0.155)

    # Parking stand markings on apron.
    for y in [-75, -35, 5, 45, 85]:
        line_box([120, y], [210, y], 0.32, C["yellow"], z=0.155)
        line_box([210, y], [222, y + 8], 0.32, C["yellow"], z=0.155)

    # Helipad.
    box([185, -105, 0.155], [13, 13, 0.008], [0.13, 0.13, 0.12, 1])
    line_box([176, -105], [194, -105], 0.6, C["white"], z=0.19)
    line_box([185, -114], [185, -96], 0.6, C["white"], z=0.19)
    label("H", [181.5, -109, 0.45], size=2.2)


def _buildings():
    # Hangars
    for x, y, w in [(230, -70, 26), (232, 0, 30), (230, 72, 26)]:
        box([x, y, 9.0], [w, 22, 9], C["hangar"])
        box([x - 0.5, y - 22.5, 8.0], [w * 0.78, 0.75, 6.2], C["hangar_dark"])
        box([x, y, 18.5], [w + 1.5, 24, 1.1], [0.11, 0.12, 0.13, 1])

    # Control tower compound
    box([130, -150, 5.0], [17, 14, 5], C["tower"])
    box([130, -150, 20.5], [5.5, 5.5, 15.5], C["tower"])
    box([130, -150, 34.0], [7.5, 7.5, 3.0], C["glass"])
    cyl([130, -150, 39.0], 0.18, 6.0, C["metal"])
    sph([130, -150, 42.4], 0.7, C["red"])

    # Radar dome and fuel farm
    cyl([285, 135, 5.0], 2.0, 10.0, C["metal"])
    sph([285, 135, 12.0], 5.5, [0.82, 0.82, 0.78, 1])
    for x in [255, 275, 295]:
        cyl([x, -145, 5.0], 5.5, 10.0, C["fuel"])
        box([x, -145, 10.3], [5.6, 5.6, 0.25], C["metal"])

    # Service vehicles / cargo
    for x, y in [(155, 100), (180, 105), (205, -100), (145, -20)]:
        box([x, y, 1.0], [4.5, 2.0, 1.0], [0.70, 0.62, 0.22, 1], yaw=0.2)
        sph([x - 2.8, y - 1.9, 0.55], 0.45, C["black"])
        sph([x + 2.8, y - 1.9, 0.55], 0.45, C["black"])
        sph([x - 2.8, y + 1.9, 0.55], 0.45, C["black"])
        sph([x + 2.8, y + 1.9, 0.55], 0.45, C["black"])

    for y in [-82, -42, 0, 42, 82]:
        _mini_uav(165, y, math.pi / 2, C["blue"])


def _lights_and_beacons(detail):
    # Runway edge lights; not emissive/transparent, just stable spheres.
    for y in range(-205, 206, 42):
        for x in [-24, 24]:
            cyl([x, y, 1.4], 0.14, 2.8, C["metal"])
            sph([x, y, 2.95], 0.38, [0.95, 0.90, 0.55, 1])

    # Arena boundary visualized by small posts, not debug rings.
    if detail in ["medium", "high"]:
        radius = 220
        count = 36 if detail == "medium" else 56
        for i in range(count):
            a = 2 * math.pi * i / count
            x, y = math.cos(a) * radius, math.sin(a) * radius
            cyl([x, y, 1.0], 0.16, 2.0, C["metal"])
            sph([x, y, 2.3], 0.35, C["red"] if i % 2 == 0 else C["blue"])


def _background(detail):
    # Stable stylized mesas/mountains: boxes only, no huge mesh.
    ranges = [(-420, -360), (-470, 270), (440, -250), (475, 320), (-80, 520), (310, 500)]
    for i, (x, y) in enumerate(ranges):
        base_h = 32 + (i % 3) * 8
        box([x, y, base_h / 2], [55 + 10 * (i % 2), 38, base_h / 2], C["mountain"], yaw=0.2 * i)
        box([x + 12, y - 5, base_h + 8], [32, 25, 8], C["mountain2"], yaw=0.2 * i)

    if detail == "high":
        # Solid clouds: no alpha transparency.
        random.seed(7)
        for _ in range(14):
            x, y, z = random.uniform(-420, 420), random.uniform(-420, 420), random.uniform(95, 145)
            for dx, dy, r in [(-7, 0, 6), (0, 2, 8), (8, -1, 5)]:
                sph([x + dx, y + dy, z], r, [0.86, 0.84, 0.77, 1])


def _optional_debug(show_arena_rings, show_grid):
    # These can still flicker less than old version, but off by default.
    if show_arena_rings:
        for r in [100, 160, 220]:
            pts = []
            for i in range(96):
                a = 2 * math.pi * i / 96
                pts.append([math.cos(a) * r, math.sin(a) * r, 1.0])
            for i in range(len(pts)):
                p.addUserDebugLine(pts[i], pts[(i + 1) % len(pts)], [0.25, 0.55, 0.25], 1, 0)
    if show_grid:
        for x in range(-400, 401, 100):
            p.addUserDebugLine([x, -400, 0.8], [x, 400, 0.8], [0.25, 0.25, 0.25], 1, 0)
        for y in range(-400, 401, 100):
            p.addUserDebugLine([-400, y, 0.8], [400, y, 0.8], [0.25, 0.25, 0.25], 1, 0)


def create_world(detail: str = "medium", show_arena_rings: bool = False, show_grid: bool = False, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    # The main test file also disables shadows; keep this here too.
    try:
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)
    except Exception:
        pass

    _ground(detail)
    _airport()
    _buildings()
    _lights_and_beacons(detail)
    _background(detail)
    _optional_debug(show_arena_rings, show_grid)
