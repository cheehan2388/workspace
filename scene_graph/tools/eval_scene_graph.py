#!/usr/bin/env python3
"""Compare a saved scene graph with the world's ground-truth furniture.

usage: eval_scene_graph.py data/scene_graph.json .../sim/worlds/home_objects.json
Greedy nearest match per label within 1.5 m.
"""
import json
import math
import sys

MATCH_DIST = 1.5


def main():
    sg = json.load(open(sys.argv[1], encoding='utf-8'))['objects']
    gt = json.load(open(sys.argv[2], encoding='utf-8'))
    pairs = sorted(
        ((math.hypot(o['position'][0] - g['x'], o['position'][1] - g['y']), i, j)
         for i, o in enumerate(sg) for j, g in enumerate(gt) if o['label'] == g['label']),
    )
    used_o, used_g, matches = set(), set(), []
    for d, i, j in pairs:
        if d <= MATCH_DIST and i not in used_o and j not in used_g:
            used_o.add(i)
            used_g.add(j)
            matches.append((gt[j], sg[i], d))

    print(f'{"ground truth":<16}{"label":<14}{"true (x,y)":<16}{"found (x,y)":<16}{"err m":>6}  hits')
    for g in gt:
        m = next((m for m in matches if m[0] is g), None)
        true = f'({g["x"]:.2f},{g["y"]:.2f})'
        if m:
            o = m[1]
            print(f'{g["name"]:<16}{g["label"]:<14}{true:<16}({o["position"][0]:.2f},{o["position"][1]:.2f})'
                  f'{"":<3}{m[2]:>6.2f}  {o["hits"]}')
        else:
            print(f'{g["name"]:<16}{g["label"]:<14}{true:<16}{"-- missed --":<16}')
    extra = [o for i, o in enumerate(sg) if i not in used_o]
    for o in extra:
        print(f'{"(extra)":<16}{o["label"]:<14}{"":<16}({o["position"][0]:.2f},{o["position"][1]:.2f})'
              f'{"":<9}{o["hits"]}')
    errs = [m[2] for m in matches]
    print(f'\nfound {len(matches)}/{len(gt)} objects, {len(extra)} extra (false/duplicate), '
          f'mean error {sum(errs) / len(errs):.2f} m' if errs else '\nnothing matched')


if __name__ == '__main__':
    main()
