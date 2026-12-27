#!/usr/bin/env python3
"""Fine-tune YOLO on the Gazebo dataset (CPU), or score a model on the real home.

  source tools/ds_env.sh
  python tools/train_yolo.py bench                 # seconds per epoch on this machine
  python tools/train_yolo.py train --epochs 30
  python tools/train_yolo.py train --resume        # continue after an interruption
  python tools/train_yolo.py test                  # ours on the held-out home
  python tools/train_yolo.py test --coco           # + the stock yolo11s-seg, same photos

Starts from COCO weights (yolo11n-seg), so it only has to adapt, not learn to see.
"""
import argparse
import os
import time

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WS, 'datasets', 'home_seg', 'data.yaml')
RUNS = os.path.join(WS, 'runs')
BEST = os.path.join(RUNS, 'home_seg', 'weights', 'best.pt')


def train_args(a):
    return dict(data=DATA, imgsz=a.imgsz, batch=a.batch, device='cpu', workers=2, project=RUNS,
                freeze=a.freeze, exist_ok=True, seed=0, plots=True, cache='ram',
                # the robot camera is level and the scene is synthetic: mild geometry, stronger colour
                degrees=3.0, translate=0.1, scale=0.4, fliplr=0.5, mosaic=0.5, close_mosaic=5,
                hsv_h=0.02, hsv_s=0.5, hsv_v=0.4)


def score(path, conf, imgsz):
    """Per-class precision / recall at IoU 0.5 and the confidence the robot uses."""
    import glob

    import cv2
    import numpy as np
    import yaml
    from ultralytics import YOLO
    cfg = yaml.safe_load(open(DATA))
    names = cfg['names']
    model = YOLO(path)
    to_ours = {k: next((i for i, n in names.items() if n == v), None) for k, v in model.names.items()}
    tp, fp, fn = (np.zeros(len(names), int) for _ in range(3))
    other, t = 0, 0.0
    files = sorted(glob.glob(os.path.join(cfg['path'], 'images', 'test', '*.jpg')))
    for f in files:
        img = cv2.imread(f)
        h, w = img.shape[:2]
        gt = []
        for row in open(f.replace('/images/', '/labels/')[:-4] + '.txt'):
            v = row.split()
            p = np.array(v[1:], float).reshape(-1, 2) * [w, h]
            gt.append((int(v[0]), [*p.min(0), *p.max(0)]))
        t0 = time.time()
        r = model.predict(img, conf=conf, imgsz=imgsz, device='cpu', verbose=False)[0]
        t += time.time() - t0
        used = set()
        for b in sorted(r.boxes, key=lambda b: -float(b.conf)):
            c = to_ours[int(b.cls)]
            if c is None:
                other += 1
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            best, bi = 0.5, None
            for i, (gc, g) in enumerate(gt):
                if gc != c or i in used:
                    continue
                iw, ih = min(x2, g[2]) - max(x1, g[0]), min(y2, g[3]) - max(y1, g[1])
                inter = max(0, iw) * max(0, ih)
                iou = inter / ((x2 - x1) * (y2 - y1) + (g[2] - g[0]) * (g[3] - g[1]) - inter)
                if iou >= best:
                    best, bi = iou, i
            if bi is None:
                fp[c] += 1
            else:
                used.add(bi)
                tp[c] += 1
        for i, (gc, _g) in enumerate(gt):
            fn[gc] += i not in used
    print(f'\n{os.path.basename(path)}  on {len(files)} home photos, conf {conf}, {1000 * t / len(files):.0f} ms/photo')
    print(f'{"class":<14}{"in photos":>10}{"found":>7}{"recall":>8}{"wrong":>7}{"precision":>11}')
    for i, n in names.items():
        tot = tp[i] + fn[i]
        print(f'{n:<14}{tot:>10}{tp[i]:>7}{tp[i] / max(1, tot):>8.0%}{fp[i]:>7}{tp[i] / max(1, tp[i] + fp[i]):>11.0%}')
    T, F, N = tp.sum(), fp.sum(), fn.sum()
    print(f'{"ALL":<14}{T + N:>10}{T:>7}{T / max(1, T + N):>8.0%}{F:>7}{T / max(1, T + F):>11.0%}'
          f'   (+{other} detections of classes we do not use)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['bench', 'train', 'test'])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=480)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--freeze', type=int, default=0, help='freeze the first N layers (10 = backbone)')
    ap.add_argument('--base', default='yolo11n-seg.pt', help='starting weights (ultralytics downloads them)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--weights', default=BEST)
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--coco', action='store_true')
    a = ap.parse_args()
    if a.mode == 'test':
        score(a.weights, a.conf, a.imgsz)
        if a.coco:
            score('yolo11s-seg.pt', 0.4, 640)  # what the robot ran before
        return
    from ultralytics import YOLO
    if a.resume:
        YOLO(os.path.join(RUNS, 'home_seg', 'weights', 'last.pt')).train(resume=True)
    elif a.mode == 'bench':
        args = train_args(a)
        args.update(epochs=1, fraction=0.12, name='bench', plots=False, val=False)
        t0 = time.time()
        YOLO(a.base).train(**args)
        print(f'BENCH total {time.time() - t0:.0f} s for 12% of one epoch (includes start-up)')
    else:
        YOLO(a.base).train(**train_args(a), epochs=a.epochs, name='home_seg')


if __name__ == '__main__':
    main()
