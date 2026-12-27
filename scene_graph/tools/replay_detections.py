#!/usr/bin/env python3
"""Rebuild a scene graph offline from a detection log, with any parameters.

Every detection the live scene_graph_node receives is appended to
data/detections.jsonl. Replaying that log through the same core.py logic lets
you tune the merge / confirmation rules in seconds instead of re-driving the
robot for 10 minutes.

  python3 tools/replay_detections.py                         # defaults
  python3 tools/replay_detections.py --min-views 4 --min-view-angle 40
  python3 tools/replay_detections.py --min-views 1 --min-hits 3   # old rule (hits only)
  python3 tools/replay_detections.py --sweep                 # grid over min_views x angle
  python3 tools/replay_detections.py --radius chair=0.8 --plot out.png

Prints the evaluation against the world's ground truth (same as mapping.sh eval).
"""
import argparse
import json
import math
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, 'src', 'scene_graph_pkg'))
from scene_graph_pkg.core import Params, SceneGraphCore  # noqa: E402

GT = os.path.join(WS, 'src', 'scene_graph_pkg', 'sim', 'worlds', 'home_objects.json')
MATCH_DIST = 1.5


def load_log(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def build(dets, params, ignore=()):
    core = SceneGraphCore(params)
    for d in dets:
        if d['label'] not in ignore:
            core.integrate(d)
    return core


def evaluate(objs, gt):
    """objs: list of dicts with label/position. Greedy match per label <= 1.5 m."""
    pairs = sorted((math.hypot(o['position'][0] - g['x'], o['position'][1] - g['y']), i, j)
                   for i, o in enumerate(objs) for j, g in enumerate(gt) if o['label'] == g['label'])
    uo, ug, m = set(), set(), []
    for d, i, j in pairs:
        if d <= MATCH_DIST and i not in uo and j not in ug:
            uo.add(i)
            ug.add(j)
            m.append((j, i, d))
    return m, [o for i, o in enumerate(objs) if i not in uo]


def report(core, gt, verbose=True):
    objs = [core.object_dict(o) for o in core.confirmed()]
    m, extra = evaluate(objs, gt)
    errs = [d for _, _, d in m]
    if verbose:
        print(f'{"ground truth":<16}{"label":<14}{"err m":>6}{"views":>7}{"hits":>6}')
        for j, g in enumerate(gt):
            hit = next((x for x in m if x[0] == j), None)
            if hit:
                o = objs[hit[1]]
                print(f'{g["name"]:<16}{g["label"]:<14}{hit[2]:>6.2f}{o["views"]:>7}{o["hits"]:>6}')
            else:
                print(f'{g["name"]:<16}{g["label"]:<14}{"missed":>6}')
        for o in extra:
            print(f'{"(extra)":<16}{o["label"]:<14}{"":>6}{o["views"]:>7}{o["hits"]:>6}  at ({o["position"][0]:.2f},{o["position"][1]:.2f})')
    mean = sum(errs) / len(errs) if errs else float('nan')
    return len(m), len(extra), mean, len(core.objects)


def draw_walls(ax):
    """Wall segments from sim/make_home_world.py, for orientation."""
    sys.path.insert(0, os.path.join(WS, 'src', 'scene_graph_pkg', 'sim'))
    from make_home_world import WALLS
    for _n, x1, y1, x2, y2 in WALLS:
        ax.plot([x1, x2], [y1, y2], color='0.35', lw=4, solid_capstyle='butt', zorder=1)


def plot(dets, core, gt, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(15, 9))
    draw_walls(ax)
    labels = sorted({d['label'] for d in dets})
    cmap = plt.get_cmap('tab20')  # 20 distinct colours (tab10 repeated after 10 labels)
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    col = {lab: cmap(order[i % 20]) for i, lab in enumerate(labels)}
    for lab in labels:
        pts = [(d['x'], d['y']) for d in dets if d['label'] == lab]
        ax.scatter(*zip(*pts), s=9, alpha=0.45, color=col[lab], linewidths=0, zorder=2)
    for o in core.objects.values():
        x, y = o.position[:2]
        if core.is_confirmed(o):
            for v in o.views:  # ticks point towards where the camera was
                ax.plot([x, x + 0.45 * math.cos(v)], [y, y + 0.45 * math.sin(v)], color='k', lw=1.3, zorder=4)
            ax.scatter(x, y, s=170, marker='o', color=[col[o.label]], edgecolors='k', linewidths=1.3, zorder=5)
            ax.annotate(f'{o.label} {o.n_views}v/{o.hits}h', (x, y), fontsize=8, weight='bold',
                        xytext=(9, 7), textcoords='offset points', zorder=7)
        else:
            ax.scatter(x, y, s=60, marker='x', color=[col[o.label]], linewidths=2, zorder=4)
            if o.hits >= 10:  # big clusters that still failed: show why
                ax.annotate(f'{o.n_views}v/{o.hits}h', (x, y), fontsize=8, color='0.25',
                            xytext=(7, 7), textcoords='offset points', zorder=7)
    for g in gt:
        ax.scatter(g['x'], g['y'], marker='*', s=230, color='gold', edgecolors='k', zorder=6)
        ax.annotate(g['name'], (g['x'], g['y']), fontsize=8, color='saddlebrown',
                    xytext=(-12, -17), textcoords='offset points', zorder=7)
    ax.set_xlim(-6.6, 6.6)
    ax.set_ylim(-5.1, 5.1)
    ax.set_aspect('equal')
    ax.grid(alpha=0.25)
    ax.set_xlabel('map x (m)')
    ax.set_ylabel('map y (m)')
    ax.set_title(f'Nv/Mh = N viewpoints / M hits      confirm rule: views >= {core.p.min_views} '
                 f'(>= {core.p.min_view_angle_deg:g} deg apart) and hits >= {core.p.min_hits}', fontsize=10)
    shapes = [Line2D([], [], marker='.', ls='', color='0.4', label='raw detection'),
              Line2D([], [], marker='x', ls='', color='0.2', mew=2, label='candidate (NOT confirmed)'),
              Line2D([], [], marker='o', ls='', color='0.6', mec='k', ms=11, label='confirmed object'),
              Line2D([], [], color='k', lw=1.3, label='direction it was seen from'),
              Line2D([], [], marker='*', ls='', color='gold', mec='k', ms=14, label='true position')]
    first = ax.legend(handles=shapes, fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=col[k], label=k) for k in labels],
              fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 0.78), title='colour = label')
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches='tight', bbox_extra_artists=[first])
    print('plot ->', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log', nargs='?', default=os.path.join(WS, 'data', 'detections.jsonl'))
    ap.add_argument('--min-views', type=int, default=3)
    ap.add_argument('--min-view-angle', type=float, default=30.0)
    ap.add_argument('--min-hits', type=int, default=30)
    ap.add_argument('--merge-radius', type=float, default=0.6)
    ap.add_argument('--radius', action='append', default=[], help='label=metres, e.g. chair=0.8')
    ap.add_argument('--ignore', default='', help='comma separated labels to drop')
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--plot', default='')
    ap.add_argument('--out', default='', help='save the rebuilt scene graph json here')
    a = ap.parse_args()

    dets = load_log(a.log)
    gt = json.load(open(GT, encoding='utf-8'))
    ignore = {s.strip() for s in a.ignore.split(',') if s.strip()}
    print(f'{len(dets)} detections from {a.log}')

    def params(mv, ang):
        p = Params(merge_radius=a.merge_radius, min_hits=a.min_hits, min_views=mv, min_view_angle_deg=ang)
        for kv in a.radius:
            k, v = kv.split('=')
            p.merge_radius_by_label[k] = float(v)
        return p

    if a.sweep:
        print(f'\n{"min_views":>9}{"angle":>7}{"found":>8}{"extra":>7}{"mean err":>10}')
        for mv in (1, 2, 3, 4, 5):
            for ang in (15, 30, 45, 60):
                f, e, err, _ = report(build(dets, params(mv, ang), ignore), gt, verbose=False)
                print(f'{mv:>9}{ang:>7}{f:>5}/{len(gt)}{e:>7}{err:>10.2f}')
        return

    core = build(dets, params(a.min_views, a.min_view_angle), ignore)
    f, e, err, cand = report(core, gt)
    print(f'\nfound {f}/{len(gt)}, {e} extra, mean error {err:.2f} m   ({cand} candidates, '
          f'{len(core.confirmed())} confirmed)')
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as fh:
            json.dump(core.to_dict(), fh, ensure_ascii=False, indent=2)
    if a.plot:
        plot(dets, core, gt, a.plot)


if __name__ == '__main__':
    main()
