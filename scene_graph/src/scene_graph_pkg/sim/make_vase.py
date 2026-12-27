#!/usr/bin/env python3
"""Generate floor-vase models (lathe mesh + optional flowers) for the home world.

  python3 make_vase.py <models_dir>      # writes <models_dir>/vase_<style>/

Origin = centre of the base on the floor. Body ~0.5 m tall, so the 2D LiDAR
(z = 0.11 m) hits it too.
"""
import math
import os
import sys

# (height, radius) control points, bottom -> top
CLASSIC = [(0.0, 0.075), (0.02, 0.08), (0.10, 0.125), (0.20, 0.155), (0.28, 0.150), (0.36, 0.105),
           (0.42, 0.062), (0.46, 0.055), (0.49, 0.068), (0.51, 0.085)]

STYLES = {
    # name: (body colour, band colour, flowers?)
    'white': ((0.93, 0.93, 0.90), None, False),
    'blue_white': ((0.93, 0.94, 0.96), (0.10, 0.20, 0.62), False),
    'terracotta': ((0.72, 0.33, 0.18), None, False),
    'blue': ((0.08, 0.22, 0.60), None, False),
    'white_flowers': ((0.93, 0.93, 0.90), None, True),
    'blue_flowers': ((0.08, 0.22, 0.60), None, True),
}


def smooth(profile, n=48):
    """Catmull-Rom resampling of the profile."""
    out, m = [], len(profile) - 1
    for k in range(n + 1):
        s = k / n * m
        i = min(int(s), m - 1)
        t = s - i
        p = [profile[max(0, min(m, i + o))] for o in (-1, 0, 1, 2)]
        out.append(tuple(0.5 * (2 * p[1][c] + (p[2][c] - p[0][c]) * t
                                + (2 * p[0][c] - 5 * p[1][c] + 4 * p[2][c] - p[3][c]) * t * t
                                + (3 * p[1][c] - p[0][c] - 3 * p[2][c] + p[3][c]) * t ** 3) for c in (0, 1)))
    return out


class Mesh:
    def __init__(self):
        self.v, self.n, self.f = [], [], []  # f: (material, (i, j, k))

    def grid(self, pts, nrm, rows, cols, mat):
        """rows x cols vertex grid; mat(row) -> material name."""
        base = len(self.v)
        self.v += pts
        self.n += nrm
        for r in range(rows - 1):
            for c in range(cols - 1):
                a = base + r * cols + c
                b, d, e = a + 1, a + cols, a + cols + 1
                self.f += [(mat(r), (a, b, e)), (mat(r), (a, e, d))]

    def lathe(self, prof, mat, seg=48, inward=False):
        pts, nrm = [], []
        for i, (z, r) in enumerate(prof):
            z0, r0 = prof[max(0, i - 1)]
            z1, r1 = prof[min(len(prof) - 1, i + 1)]
            ln = math.hypot(z1 - z0, r1 - r0) or 1.0
            nr, nz = (z1 - z0) / ln, -(r1 - r0) / ln
            if inward:
                nr, nz = -nr, -nz
            for s in range(seg + 1):
                a = 2 * math.pi * s / seg * (-1 if inward else 1)
                pts.append((r * math.cos(a), r * math.sin(a), z))
                nrm.append((nr * math.cos(a), nr * math.sin(a), nz))
        self.grid(pts, nrm, len(prof), seg + 1, mat)

    def sphere(self, c, rad, mat, squash=1.0, n=8):
        pts, nrm = [], []
        for i in range(n + 1):
            p = -math.pi / 2 + math.pi * i / n
            for j in range(2 * n + 1):
                a = math.pi * j / n
                d = (math.cos(p) * math.cos(a), math.cos(p) * math.sin(a), math.sin(p))
                pts.append((c[0] + rad * d[0], c[1] + rad * d[1], c[2] + rad * squash * d[2]))
                nrm.append(d)
        self.grid(pts, nrm, n + 1, 2 * n + 1, lambda _r: mat)

    def tube(self, p0, p1, rad, mat, seg=6):
        d = [p1[i] - p0[i] for i in range(3)]
        ln = math.sqrt(sum(x * x for x in d))
        d = [x / ln for x in d]
        u = (1.0, 0.0, 0.0) if abs(d[0]) < 0.9 else (0.0, 1.0, 0.0)
        a = (d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0])
        la = math.sqrt(sum(x * x for x in a))
        a = [x / la for x in a]
        b = (d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0])
        pts, nrm = [], []
        for p in (p0, p1):
            for s in range(seg + 1):
                t = 2 * math.pi * s / seg
                nn = [a[i] * math.cos(t) + b[i] * math.sin(t) for i in range(3)]
                pts.append(tuple(p[i] + rad * nn[i] for i in range(3)))
                nrm.append(tuple(nn))
        self.grid(pts, nrm, 2, seg + 1, lambda _r: mat)

    def flowers(self):
        blooms = ['pink', 'red', 'yellow', 'pink', 'red', 'yellow', 'pink', 'red', 'pink']
        for k, mat in enumerate(blooms):
            a = k * 2.399963  # golden angle
            spread = 0.17 * math.sqrt((k + 0.5) / len(blooms))
            top = (spread * math.cos(a), spread * math.sin(a), 0.80 - 0.9 * spread)
            self.tube((0.2 * top[0], 0.2 * top[1], 0.45), top, 0.004, 'green')
            for q in range(6):
                b = q * math.pi / 3
                self.sphere((top[0] + 0.027 * math.cos(b), top[1] + 0.027 * math.sin(b), top[2]), 0.022, mat, 0.6, 5)
            self.sphere((top[0], top[1], top[2] + 0.010), 0.016, 'gold', 0.8, 5)
            self.sphere((0.75 * top[0] + 0.03 * math.cos(a + 1), 0.75 * top[1] + 0.03 * math.sin(a + 1), 0.60),
                        0.035, 'green', 0.35, 5)

    def write(self, folder, name, mats):
        with open(os.path.join(folder, name + '.mtl'), 'w') as f:
            for m, (r, g, b) in mats.items():
                f.write(f'newmtl {m}\nKa {r} {g} {b}\nKd {r} {g} {b}\nKs 0.25 0.25 0.25\nNs 60\nd 1\nillum 2\n\n')
        with open(os.path.join(folder, name + '.obj'), 'w') as f:
            f.write(f'mtllib {name}.mtl\n')
            f.writelines(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in self.v)
            f.writelines(f'vn {x:.4f} {y:.4f} {z:.4f}\n' for x, y, z in self.n)
            for m in mats:
                tris = [t for mm, t in self.f if mm == m]
                if tris:
                    f.write(f'usemtl {m}\n')
                    f.writelines('f ' + ' '.join(f'{i + 1}//{i + 1}' for i in t) + '\n' for t in tris)


def make(models_dir, style):
    body, band, flowers = STYLES[style]
    prof = smooth(CLASSIC)
    mesh = Mesh()

    def mat(row):
        z = prof[row][0]
        on_band = band and (0.03 < z < 0.06 or 0.14 < z < 0.17 or 0.22 < z < 0.25 or 0.37 < z < 0.40)
        return 'band' if on_band else 'body'
    mesh.lathe(prof, mat)
    mesh.lathe([(z, max(r - 0.006, 0.01)) for z, r in prof if z > 0.30], lambda _r: 'inside', inward=True)
    if flowers:
        mesh.flowers()
    mats = {'body': body, 'band': band or body, 'inside': tuple(0.45 * c for c in body),
            'green': (0.16, 0.42, 0.14), 'pink': (0.93, 0.45, 0.62), 'red': (0.80, 0.10, 0.12),
            'yellow': (0.96, 0.80, 0.15), 'gold': (0.75, 0.50, 0.08)}
    name = f'vase_{style}'
    d = os.path.join(models_dir, name)
    os.makedirs(os.path.join(d, 'meshes'), exist_ok=True)
    mesh.write(os.path.join(d, 'meshes'), 'vase', mats)
    with open(os.path.join(d, 'model.config'), 'w') as f:
        f.write(f'<?xml version="1.0"?>\n<model>\n  <name>{name}</name>\n  <version>1.0</version>\n'
                '  <sdf version="1.8">model.sdf</sdf>\n  <description>made by sim/make_vase.py</description>\n</model>\n')
    with open(os.path.join(d, 'model.sdf'), 'w') as f:
        f.write(f'''<?xml version="1.0"?>
<sdf version="1.8">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="c"><pose>0 0 0.255 0 0 0</pose>
        <geometry><cylinder><radius>0.15</radius><length>0.51</length></cylinder></geometry></collision>
      <visual name="v"><geometry><mesh><uri>model://{name}/meshes/vase.obj</uri></mesh></geometry></visual>
    </link>
  </model>
</sdf>
''')


if __name__ == '__main__':
    out = sys.argv[1]
    for s in (sys.argv[2:] or STYLES):
        make(out, s)
        print('wrote', os.path.join(out, f'vase_{s}'))
