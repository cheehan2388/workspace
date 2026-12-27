#!/usr/bin/env python3
"""Random training rooms + camera poses for the YOLO dataset.

The real home layout is never used here: it is kept as the held-out test scene
(see capture_dataset.py), so test scores are not memorised.
"""
import math

from make_home_world import CLASSES, FURNITURE, WALLS, world_sdf  # noqa: F401

# model, label, half extents (x, y) at yaw 0, centre offset (x, y)
KIT = {
    'bed': ('OpenRobotics/models/Bed', 'bed', (1.24, 1.17), (0.04, 0.12)),
    'sofa': ('OpenRobotics/models/Sofa', 'couch', (0.90, 0.52), (0.0, 0.0)),
    'table': ('OpenRobotics/models/Table', 'dining table', (0.75, 0.40), (0.0, 0.0)),
    'coffee_table': ('OpenRobotics/models/CoffeeTable', 'dining table', (0.37, 0.37), (0.0, 0.0)),
    'fridge': ('OpenRobotics/models/Refrigerator', 'refrigerator', (0.40, 0.40), (0.0, 0.0)),
    'toilet': ('OpenRobotics/models/Toilet', 'toilet', (0.43, 0.29), (0.0, 0.0)),
    'tv_stand': ('OpenRobotics/models/TVStand', '', (0.80, 0.23), (0.0, 0.0)),
    'bookshelf': ('OpenRobotics/models/Bookshelf', '', (0.46, 0.21), (0.0, 0.0)),
    'dining_chair': ('OpenRobotics/models/Dining Chair', '', (0.25, 0.27), (0.0, 0.0)),
    'office_chair': ('OpenRobotics/models/OfficeChairBlack', '', (0.37, 0.38), (0.0, 0.0)),
    'wood_chair': ('OpenRobotics/models/Chair', '', (0.29, 0.30), (0.0, 0.0)),
}
VASES = ['vase_white', 'vase_blue_white', 'vase_terracotta', 'vase_blue', 'vase_white_flowers', 'vase_blue_flowers']


def rect(cx, cy, hx, hy, yaw):
    """Axis-aligned bounds of a rotated footprint."""
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    ex, ey = hx * c + hy * s, hx * s + hy * c
    return (cx - ex, cy - ey, cx + ex, cy + ey)


def overlaps(a, b, gap):
    return a[0] - gap < b[2] and b[0] - gap < a[2] and a[1] - gap < b[3] and b[1] - gap < a[3]


def random_scene(rng):
    """-> (sdf kwargs, walls, furniture, footprints, targets)"""
    W, H = rng.uniform(6.0, 10.0), rng.uniform(5.0, 8.0)
    x0, x1, y0, y1 = -W / 2, W / 2, -H / 2, H / 2
    walls = [('s', x0, y0, x1, y0), ('n', x0, y1, x1, y1), ('w', x0, y0, x0, y1), ('e', x1, y0, x1, y1)]
    rects, furn, targets = [], [], []
    if rng.random() < 0.6:  # partition stub, gives doorway-like occlusion
        px, top = rng.uniform(x0 * 0.4, x1 * 0.4), rng.random() < 0.5
        ln = H * rng.uniform(0.25, 0.5)
        ya, yb = (y1 - ln, y1) if top else (y0, y0 + ln)
        walls.append(('p', px, ya, px, yb))
        rects.append((px - 0.05, ya, px + 0.05, yb))

    def place(kind, tries=60):
        model, label, (hx, hy), (ox, oy) = KIT[kind]
        for _ in range(tries):
            yaw = rng.choice([0, 0.5, 1, 1.5]) * math.pi + (rng.uniform(-0.3, 0.3) if rng.random() < 0.4 else 0)
            b = rect(0, 0, hx, hy, yaw)
            side = rng.choice('nsewf')  # against a wall, or free-standing
            m = 0.08
            cx, cy = rng.uniform(x0 + b[2] + m, x1 - b[2] - m), rng.uniform(y0 + b[3] + m, y1 - b[3] - m)
            cx = {'w': x0 + b[2] + m, 'e': x1 - b[2] - m}.get(side, cx)
            cy = {'s': y0 + b[3] + m, 'n': y1 - b[3] - m}.get(side, cy)
            r = rect(cx, cy, hx, hy, yaw)
            if any(overlaps(r, q, 0.12) for q in rects):
                continue
            rects.append(r)
            x = cx - (ox * math.cos(yaw) - oy * math.sin(yaw))
            y = cy - (ox * math.sin(yaw) + oy * math.cos(yaw))
            name = f'{kind}_{len(furn)}'
            furn.append((name, model, label, x, y, 0.0, yaw))
            if label:
                targets.append((cx, cy, label))
            if kind == 'tv_stand':
                # the TV is a box, thin along x; the stand is long along x -> turn 90 deg
                t = yaw + math.pi / 2 + (math.pi if rng.random() < 0.5 else 0)
                furn.append((f'tv_{len(furn)}', 'makerspet/models/tv_65in', 'tv', cx, cy, 0.87, t))
                targets.append((cx, cy, 'tv'))
            return

    kinds = [k for k in ('bed', 'sofa', 'table', 'coffee_table', 'fridge', 'toilet', 'tv_stand') if rng.random() < 0.72]
    kinds += [k for k in ('bookshelf', 'dining_chair', 'dining_chair', 'office_chair', 'wood_chair') if rng.random() < 0.5]
    for k in kinds:
        place(k)
    for _ in range(rng.randint(2, 4)):  # vases, usually right beside something
        for _try in range(60):
            if rects and rng.random() < 0.7:
                q = rng.choice(rects)
                cx, cy = rng.uniform(q[0] - 0.5, q[2] + 0.5), rng.uniform(q[1] - 0.5, q[3] + 0.5)
            else:
                cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
            r = rect(cx, cy, 0.17, 0.17, 0)
            if r[0] < x0 + 0.08 or r[2] > x1 - 0.08 or r[1] < y0 + 0.08 or r[3] > y1 - 0.08:
                continue
            if any(overlaps(r, q, 0.04) for q in rects):
                continue
            rects.append(r)
            furn.append((f'vase_{len(furn)}', 'model://' + rng.choice(VASES), 'vase', cx, cy, 0.0, rng.uniform(0, 6.28)))
            targets.append((cx, cy, 'vase'))
            break

    def colour(lo, hi, tint):
        g = rng.uniform(lo, hi)
        return tuple(min(1.0, max(0.05, g + rng.uniform(-tint, tint))) for _ in range(3))
    look = dict(wall_rgb=colour(0.45, 0.95, 0.12), floor_rgb=colour(0.25, 0.75, 0.14),
                ambient=rng.uniform(0.35, 0.85), sun=rng.uniform(0.5, 1.1),
                sun_dir=(rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), -0.9))
    return look, walls, furn, rects, targets, (x0, y0, x1, y1)


def home_scene():
    """The real home (held-out test)."""
    half = {'tv': (0.1, 0.73), 'vase': (0.17, 0.17)}
    rects, targets = [], []
    for name, model, label, x, y, _z, yaw in FURNITURE:
        k = next((v for v in KIT.values() if v[0] == model), None)
        hx, hy = k[2] if k else half.get(label, (0.2, 0.2))
        ox, oy = k[3] if k else (0.0, 0.0)
        cx, cy = x + ox * math.cos(yaw) - oy * math.sin(yaw), y + ox * math.sin(yaw) + oy * math.cos(yaw)
        rects.append(rect(cx, cy, hx, hy, yaw))
        if label:
            targets.append((cx, cy, label))
    for _n, x1, y1, x2, y2 in WALLS:
        rects.append((min(x1, x2) - 0.05, min(y1, y2) - 0.05, max(x1, x2) + 0.05, max(y1, y2) + 0.05))
    return {}, WALLS, FURNITURE, rects, targets, (-6, -4.5, 6, 4.5)


def blocked(x, y, tx, ty, walls):
    """Is the straight line camera -> target cut by a wall?"""
    for _n, ax, ay, bx, by in walls:
        w = (min(ax, bx) - 0.05, min(ay, by) - 0.05, max(ax, bx) + 0.05, max(ay, by) + 0.05)
        if any(w[0] < x + (tx - x) * k / 60 < w[2] and w[1] < y + (ty - y) * k / 60 < w[3] for k in range(58)):
            return True
    return False


def camera_poses(rng, n, rects, targets, bounds, walls, robot_like=False):
    """Camera (x, y, z, pitch, yaw) standing in free space, mostly looking at some object."""
    x0, y0, x1, y1 = bounds
    out = []
    by_label = sorted({t[2] for t in targets})
    while len(out) < n:
        if targets and rng.random() < 0.85:  # class first, so rare classes get equal time
            lab = rng.choice(by_label)
            tx, ty, _l = rng.choice([t for t in targets if t[2] == lab])
            d, a = rng.uniform(0.9, 5.0), rng.uniform(-math.pi, math.pi)
            x, y = tx + d * math.cos(a), ty + d * math.sin(a)
            if blocked(x, y, tx, ty, walls):
                continue
            yaw = math.atan2(ty - y, tx - x) + rng.uniform(-0.45, 0.45)
        else:
            x, y, yaw = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-math.pi, math.pi)
        if not (x0 + 0.3 < x < x1 - 0.3 and y0 + 0.3 < y < y1 - 0.3):
            continue
        if any(overlaps((x, y, x, y), r, 0.2) for r in rects):
            continue
        z, pitch = (0.56, 0.15) if robot_like else (rng.uniform(0.42, 0.70), rng.uniform(0.03, 0.27))
        out.append((x, y, z, pitch, yaw))
    return out
