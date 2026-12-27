#!/usr/bin/env python3
"""Photograph Gazebo rooms and write a YOLO-seg dataset. Labels are automatic:
an instance-segmentation camera sits exactly on the RGB camera, so every pixel's
object is known (occlusion included).

  python3 tools/capture_dataset.py --split train --worlds 30 --per-world 35
  python3 tools/capture_dataset.py --split val   --worlds 6  --per-world 30
  python3 tools/capture_dataset.py --split test  --per-world 200     # the real home, never trained on

train / val = random rooms with different seeds; test = the actual home layout.
"""
import argparse
import multiprocessing as mp
import os
import random
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(WS, 'src', 'scene_graph_pkg', 'sim')
sys.path.insert(0, SIM)
from dataset_scenes import CLASSES, camera_poses, home_scene, random_scene, world_sdf  # noqa: E402

W, H = 640, 480
SEED0 = {'train': 1000, 'val': 5000, 'test': 9000}
CAM = f'<horizontal_fov>1.2</horizontal_fov><image><width>{W}</width><height>{H}</height></image>' \
      '<clip><near>0.1</near><far>20</far></clip>'
RIG = f'''
    <model name="rig">
      <pose>0 0 0.55 0 0 0</pose>
      <static>true</static>
      <link name="link">
        <sensor name="rgb" type="camera"><topic>ds/rgb</topic><update_rate>10</update_rate>
          <always_on>true</always_on><camera>{CAM}</camera></sensor>
        <sensor name="seg" type="segmentation_camera"><topic>ds/seg</topic><update_rate>10</update_rate>
          <always_on>true</always_on>
          <camera><segmentation_type>instance</segmentation_type>{CAM}</camera></sensor>
      </link>
    </model>'''
# sensors only need time to advance: big steps, as fast as rendering allows
PHYSICS = '<max_step_size>0.01</max_step_size><real_time_factor>0</real_time_factor>'


def stamp(m):
    return round(m.header.stamp.sec + m.header.stamp.nsec * 1e-9, 4)


class Rig:
    """Keeps recent frames by sim time; returns an RGB/seg pair rendered after a move."""

    def __init__(self):
        self.cv = threading.Condition()
        self.rgb, self.seg = {}, {}
        self.node = Node()
        assert self.node.subscribe(Image, '/ds/rgb', lambda m: self.put(self.rgb, m))
        assert self.node.subscribe(Image, '/ds/seg/labels_map', lambda m: self.put(self.seg, m))

    def put(self, store, m):
        with self.cv:
            store[stamp(m)] = m
            for k in sorted(store)[:-12]:
                del store[k]
            self.cv.notify_all()

    def latest(self):
        with self.cv:
            return max([*self.rgb, *self.seg], default=-1.0)

    def pair_after(self, t, timeout):
        end = time.time() + timeout
        with self.cv:
            while time.time() < end:
                both = [k for k in self.rgb if k in self.seg and k > t]
                if both:
                    k = min(both)
                    return self.rgb[k], self.seg[k]
                self.cv.wait(0.2)
        return None


def mover(conn):
    """Child process that only sends set_pose requests.

    A blocking request in the process that also receives images can deadlock in the
    gz Python bindings (request waits on a callback thread, which waits on the GIL)."""
    node = Node()
    while True:
        job = conn.recv()
        if job is None:
            return
        world, (x, y, z, pitch, yaw) = job
        p = Pose()
        p.name = 'rig'
        p.position.x, p.position.y, p.position.z = x, y, z
        cp, sp, cy, sy = np.cos(pitch / 2), np.sin(pitch / 2), np.cos(yaw / 2), np.sin(yaw / 2)
        p.orientation.w, p.orientation.x = cp * cy, -sp * sy
        p.orientation.y, p.orientation.z = sp * cy, cp * sy
        done = False
        for _ in range(5):
            ok, rep = node.request(f'/world/{world}/set_pose', p, Pose, Boolean, 3000)
            if ok and rep.data:
                done = True
                break
        conn.send(done)


def move(conn, world, pose):
    conn.send((world, pose))
    return conn.poll(20) and conn.recv()


def decode(rgb, seg):
    a = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
    b = np.frombuffer(seg.data, np.uint8).reshape(seg.height, seg.width, 3)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR), b


def labels_from_seg(seg, min_px=180, min_side=9):
    """Instance label map -> [(class id, polygon Nx2 normalised)].

    One object may be split by an occluder; Ultralytics wants one polygon, so the
    pieces are bridged with its own merge helper."""
    from ultralytics.data.converter import merge_multi_segment
    ids = seg.astype(np.int64)
    key = ids[..., 0] * 65536 + ids[..., 1] * 256 + ids[..., 2]
    out = []
    for k in np.unique(key):
        # one of the channels is the class label, the other two count instances
        ch = (int(k) // 65536, (int(k) // 256) % 256, int(k) % 256)
        label = ch[LABEL_CHANNEL]
        if not 1 <= label <= len(CLASSES):
            continue
        mask = (key == k).astype(np.uint8)
        if mask.sum() < min_px:
            continue
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [c.reshape(-1, 2) for c in cs if len(c) >= 3 and cv2.contourArea(c) >= max(20, 0.03 * mask.sum())]
        if not cs:
            continue
        pts = np.concatenate(cs)
        if min(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) < min_side:
            continue
        poly = cs[0] if len(cs) == 1 else np.concatenate(merge_multi_segment([c.reshape(-1).tolist() for c in cs]))
        out.append((label - 1, poly.astype(float) / [seg.shape[1], seg.shape[0]]))
    return out


LABEL_CHANNEL = 2


def start_world(path):
    env = dict(os.environ, GZ_SIM_RESOURCE_PATH=os.path.join(SIM, 'models'))
    log = open(path + '.log', 'w')
    return subprocess.Popen(['gz', 'sim', '-r', '-s', '--headless-rendering', path], env=env,
                            stdout=log, stderr=log, start_new_session=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=SEED0, required=True)
    ap.add_argument('--worlds', type=int, default=1)
    ap.add_argument('--first', type=int, default=0, help='index of the first world (to extend a split)')
    ap.add_argument('--per-world', type=int, default=35)
    ap.add_argument('--out', default=os.path.join(WS, 'datasets', 'home_seg'))
    ap.add_argument('--raw', action='store_true', help='also dump raw label maps (debug)')
    a = ap.parse_args()
    os.environ['GZ_PARTITION'] = f'dataset_{a.split}'  # never talks to a running home sim
    img_dir, lab_dir = (os.path.join(a.out, d, a.split) for d in ('images', 'labels'))
    tmp = os.path.join(a.out, 'worlds')
    for d in (img_dir, lab_dir, tmp):
        os.makedirs(d, exist_ok=True)
    with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
        f.write(f'path: {a.out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n')
        f.writelines(f'  {i}: {c}\n' for i, c in enumerate(CLASSES))

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so `finally` stops Gazebo
    total, counts, t0 = 0, dict.fromkeys(CLASSES, 0), time.time()
    for wi in range(a.first, a.first + (1 if a.split == 'test' else a.worlds)):
        rng = random.Random(SEED0[a.split] + wi)
        scene = home_scene() if a.split == 'test' else random_scene(rng)
        look, walls, furn, rects, targets, bounds = scene
        name = f'ds_{a.split}_{wi}'
        path = os.path.join(tmp, name + '.sdf')
        with open(path, 'w') as f:
            f.write(world_sdf(walls, furn, RIG, name=name, physics=PHYSICS, **look))
        proc = start_world(path)
        rig = Rig()
        conn, child = mp.get_context('spawn').Pipe()
        helper = mp.get_context('spawn').Process(target=mover, args=(child,), daemon=True)
        helper.start()
        try:
            if rig.pair_after(0.0, 90) is None:
                print(f'{name}: no images, see {path}.log', flush=True)
                continue
            last = None
            for i, pose in enumerate(camera_poses(rng, a.per_world, rects, targets, bounds, walls, a.split == 'test')):
                if not move(conn, name, pose):
                    print(f'{name}: set_pose failed', flush=True)
                    continue
                # Wait until the picture has really changed, then take the following pair,
                # so no photo is a repeat of the previous pose.
                img, t_end = None, time.time() + 10
                while time.time() < t_end:
                    pair = rig.pair_after(rig.latest(), 5)
                    if pair is None:
                        break
                    if last is None or np.abs(decode(*pair)[0].astype(np.int16) - last).mean() > 0.5:
                        pair = rig.pair_after(rig.latest(), 5)
                        if pair is not None:
                            img, seg = decode(*pair)
                        break
                if img is None:
                    print(f'{name}: photo {i} skipped (view did not change)', flush=True)
                    continue
                last = img.astype(np.int16)
                labs = labels_from_seg(seg)
                stem = f'{a.split}_{wi:03d}_{i:03d}'
                cv2.imwrite(os.path.join(img_dir, stem + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
                if a.raw:
                    cv2.imwrite(os.path.join(tmp, stem + '_seg.png'), seg)
                with open(os.path.join(lab_dir, stem + '.txt'), 'w') as f:
                    for c, poly in labs:
                        f.write(f'{c} ' + ' '.join(f'{v:.5f}' for v in poly.reshape(-1)) + '\n')
                        counts[CLASSES[c]] += 1
                total += 1
        finally:
            helper.kill()
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        print(f'{name}: total {total} images, {time.time() - t0:.0f} s, {counts}', flush=True)


if __name__ == '__main__':
    main()
