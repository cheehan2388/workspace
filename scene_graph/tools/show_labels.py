#!/usr/bin/env python3
"""Contact sheet of dataset images with their labels drawn, to check them by eye.
  python3 tools/show_labels.py datasets/home_seg train out.jpg [--n 12] [--seed 0] [--cls vase]"""
import argparse
import glob
import os
import random

import cv2
import numpy as np

NAMES = ['bed', 'couch', 'dining table', 'refrigerator', 'toilet', 'tv', 'vase']
COL = [(60, 140, 255), (200, 80, 200), (60, 90, 160), (40, 200, 200), (250, 180, 60), (80, 220, 80), (60, 60, 240)]
ap = argparse.ArgumentParser()
ap.add_argument('root')
ap.add_argument('split')
ap.add_argument('out')
ap.add_argument('--n', type=int, default=12)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--cls', default='', help='only photos containing this class')
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.root, 'images', a.split, '*.jpg')))
if a.cls:
    want = str(NAMES.index(a.cls))
    files = [f for f in files if any(r.split()[0] == want for r in open(f.replace('/images/', '/labels/')[:-4] + '.txt'))]
random.Random(a.seed).shuffle(files)
tiles = []
for f in sorted(files[:a.n]):
    im = cv2.imread(f)
    h, w = im.shape[:2]
    over = im.copy()
    lab = f.replace('/images/', '/labels/')[:-4] + '.txt'
    rows = [r.split() for r in open(lab)] if os.path.exists(lab) else []
    for r in rows:
        p = (np.array(r[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(over, [p], COL[int(r[0])])
    im = cv2.addWeighted(over, 0.45, im, 0.55, 0)
    for r in rows:
        p = (np.array(r[1:], float).reshape(-1, 2) * [w, h]).astype(int)
        cv2.putText(im, NAMES[int(r[0])], (max(0, p[:, 0].min()), max(18, p[:, 1].min() - 4)), 0, 0.7, COL[int(r[0])], 2)
    cv2.putText(im, os.path.basename(f), (5, h - 8), 0, 0.5, (0, 0, 0), 1)
    tiles.append(cv2.resize(im, (480, 360)))
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(a.out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
