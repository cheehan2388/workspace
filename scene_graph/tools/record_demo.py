#!/usr/bin/env python3
"""Run the relation queries on a running demo and record them, with English captions.

  ./tools/mapping.sh demo                          # terminal 1, wait until it is up
  python3 tools/record_demo.py out.mp4             # terminal 2 (about 8 minutes)

Left: map + scene graph.  Right: robot camera and YOLO.  Every arrival is checked against
the simulator: true distance to the right object, and YOLO seeing it where it really is.
The commands are sent in Chinese (what query.py understands) and captioned in English.
"""
import argparse
import json
import math
import os
import re
import subprocess
import time

import cv2
import numpy as np
import rclpy
import tf2_ros
from nav_msgs.msg import OccupancyGrid, Path
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = {g['name']: (g['x'], g['y']) for g in json.load(open(os.path.join(
    WS, 'src', 'scene_graph_pkg', 'sim', 'worlds', 'home_objects.json'), encoding='utf-8'))}

# (sentence sent to the robot, English caption, ground-truth object; None = must be refused)
CASES = [
    ('電視機左邊的花瓶', 'the vase to the left of the TV', 'vase_tv_left'),
    ('桌子上面的花瓶', 'the vase on the table', 'vase_table'),
    ('電視機右邊的花瓶', 'the vase to the right of the TV', 'vase_tv_right'),
    ('床上的花瓶', 'the vase on the bed', None),
    ('餐桌右邊的花瓶', 'the vase to the right of the dining table', None),
    ('床旁邊的花瓶', 'the vase next to the bed', 'vase_bed'),
    ('電視前面的花瓶', 'the vase in front of the TV', 'vase_table'),
]
NAMES = {'dining table': 'table', 'refrigerator': 'fridge', 'tv': 'TV'}
SPEED, FPS = 4, 10                       # playback speed while driving, video frame rate
W, H, MW, TOP = 1280, 870, 760, 90       # frame, map width, header height
S = MW / 12.2                            # map pixels per metre
FONT = next(p for p in ('/mnt/c/Windows/Fonts/segoeui.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
            if os.path.exists(p))
F = {s: ImageFont.truetype(FONT, s) for s in (15, 18, 23, 30)}


def name(label):
    return NAMES.get(label, label)


def px(x, y):
    return int((x + 6.1) * S), int(TOP + (4.6 - y) * S)


def refusal(answer):
    """The robot's Chinese refusal in English (unknown ones stay as they are)."""
    want, err = answer['parsed'], answer['error']
    if '沒有固定的正面' in err:
        return [f"The {name(want['reference'])} is visible from all sides, so it has no", 'fixed front: I cannot tell its left from its right.']
    if '上面沒有' in err:
        return [f"There is no {name(want['target'])} on the {name(want['reference'])}."]
    return [err]


def true_robot_xy():
    out = subprocess.run(['gz', 'topic', '-e', '-n', '1', '-t', '/world/home/dynamic_pose/info'],
                         capture_output=True, text=True, timeout=30).stdout
    block = re.search(r'name: "sg_robot".*?position \{(.*?)\}', out, re.S).group(1)
    val = {k: float(v) for k, v in re.findall(r'(\w): (\S+)', block)}
    return val.get('x', 0.0), val.get('y', 0.0)


class Recorder(Node):
    def __init__(self, path):
        super().__init__('demo_recorder')
        self.out, self.writer, self.n = path, None, 0
        self.map = self.raw = self.yolo = self.graph = self.pose = self.ans = self.target = None
        self.title, self.lines, self.path, self.trail, self.nav, self.live = '', [], [], [], [], []
        self.t = 0.0
        self.next_t = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        sub = self.create_subscription
        sub(OccupancyGrid, '/map', self.on_map, latched)
        sub(Path, '/plan', self.on_plan, latched)
        sub(Image, '/camera/image', self.on_image, qos_profile_sensor_data)
        sub(CompressedImage, '/scene_graph/debug_image/compressed', self.on_yolo, qos_profile_sensor_data)
        sub(String, '/scene_graph/json', lambda m: setattr(self, 'graph', json.loads(m.data)), 10)
        sub(String, '/scene_graph/query_result', lambda m: setattr(self, 'ans', json.loads(m.data)), 10)
        sub(String, '/scene_graph/nav_status', lambda m: self.nav.append(json.loads(m.data)), 10)
        sub(String, '/scene_graph/live_detections', lambda m: self.live.extend(json.loads(m.data)), 10)
        self.pub = self.create_publisher(String, '/scene_graph/query', 10)
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf, self)

    def on_map(self, m):
        g = np.array(m.data, np.int16).reshape(m.info.height, m.info.width)
        im = np.full((*g.shape, 3), 205, np.uint8)
        im[g == 0], im[g >= 50] = 250, 40
        self.map = im[::-1].copy(), m.info

    def on_plan(self, m):
        self.path = [(p.pose.position.x, p.pose.position.y) for p in m.poses]

    def on_yolo(self, m):
        self.yolo = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)

    def on_image(self, m):
        self.t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        step = SPEED / FPS                                  # simulated seconds per video frame
        if self.next_t is None:
            self.next_t = self.t
        if self.t < self.next_t:
            return
        raw = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        self.raw = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if m.encoding == 'rgb8' else raw
        frame = self.draw()
        while self.next_t <= self.t:                        # repeat when frames came late: constant speed
            self.write(frame)
            self.next_t += step

    def write(self, frame):
        if self.writer is None:
            for cc in ('avc1', 'mp4v'):
                self.writer = cv2.VideoWriter(self.out, cv2.VideoWriter_fourcc(*cc), FPS, (W, H))
                if self.writer.isOpened():
                    break
        self.writer.write(frame)
        self.n += 1

    def hold(self, sec):
        """Freeze the picture so the text can be read."""
        frame = self.draw()
        for _ in range(int(sec * FPS)):
            self.write(frame)

    def spin(self, sec):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def draw(self):
        try:
            t = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform
            q = t.rotation
            self.pose = (t.translation.x, t.translation.y,
                         math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        except Exception:  # noqa: BLE001
            pass
        f = np.full((H, W, 3), 28, np.uint8)
        if self.map:
            im, i = self.map
            x0, y0 = px(i.origin.position.x, i.origin.position.y + i.height * i.resolution)
            k = cv2.resize(im, (int(i.width * i.resolution * S), int(i.height * i.resolution * S)),
                           interpolation=cv2.INTER_NEAREST)[:H - y0, :MW - x0]
            f[y0:y0 + k.shape[0], x0:x0 + k.shape[1]] = k

        def line(pts, colour, width):
            if len(pts) > 1:
                cv2.polylines(f, [np.array([px(*p) for p in pts], np.int32)], False, colour, width, cv2.LINE_AA)
        if self.pose and (not self.trail or math.dist(self.trail[-1], self.pose[:2]) > 0.03):
            self.trail.append(self.pose[:2])
        line(self.path, (230, 140, 30), 3)
        line(self.trail, (60, 170, 60), 2)
        objs = (self.graph or {}).get('objects', [])
        for o in objs:
            p, hit = px(*o['position'][:2]), o['id'] == self.target
            cv2.circle(f, p, 11 if hit else 7, (40, 40, 230) if hit else (200, 120, 40), -1, cv2.LINE_AA)
            if hit:
                cv2.circle(f, p, 18, (40, 40, 230), 2, cv2.LINE_AA)
        if self.pose:
            x, y, a = self.pose
            cv2.circle(f, px(x, y), 10, (0, 150, 0), -1, cv2.LINE_AA)
            cv2.arrowedLine(f, px(x, y), px(x + 0.5 * math.cos(a), y + 0.5 * math.sin(a)), (0, 150, 0), 3,
                            cv2.LINE_AA, tipLength=0.4)
        for img, y in ((self.raw, TOP), (self.yolo, TOP + 390)):
            if img is not None:
                f[y:y + 390, MW:W] = cv2.resize(img, (W - MW, 390))

        pic = PILImage.fromarray(f[:, :, ::-1])
        d = ImageDraw.Draw(pic)
        d.text((16, 6), self.title, font=F[30], fill=(255, 220, 90))
        d.text((16, 54), 'Map + scene graph:  red = target,  blue = planned path,  green = robot and driven path',
               font=F[18], fill=(190, 190, 190))
        d.text((W - 16, 54), f'{SPEED}x speed   sim time {self.t:.0f} s', font=F[18], fill=(190, 190, 190), anchor='ra')
        on = {r['subject'] for r in (self.graph or {}).get('relations', []) if r['relation'] == 'on'}
        for o in objs:
            x, y = px(*o['position'][:2])
            text = f"#{o['id']} {name(o['label'])}"
            right = x + 14 + d.textlength(text, font=F[15]) > MW - 6
            d.text((x - 12 if right else x + 13, y - 24 if o['id'] in on else y + 3), text, font=F[15],
                   anchor='ra' if right else 'la', stroke_width=2, stroke_fill=(255, 255, 255),
                   fill=(190, 20, 20) if o['id'] == self.target else (20, 40, 120))
        size, gap = (23, 33) if len(self.lines) <= 5 else (18, 25)
        for k, text in enumerate(self.lines):
            d.text((16, 662 + k * gap), text, font=F[size], fill=(240, 240, 240))
        d.text((16, H - 26), 'Commands were sent in Chinese; the captions are translations.', font=F[15], fill=(150, 150, 150))
        for y, text in ((TOP, 'Robot camera'), (TOP + 390, 'YOLO detections (updates every few seconds)')):
            d.rectangle((MW, y, MW + 16 + d.textlength(text, font=F[18]), y + 28), fill=(0, 0, 0))
            d.text((MW + 8, y + 1), text, font=F[18], fill=(255, 255, 255))
        return np.array(pic)[:, :, ::-1].copy()


def run_case(n, i, sentence, caption, want):
    n.ans, n.nav, n.live, n.path, n.trail, n.target, n.lines = None, [], [], [], [], None, []
    n.title = f'Test {i}/{len(CASES)}:  "{caption}"'
    n.hold(2.0)
    n.pub.publish(String(data=sentence))
    t0, s0 = time.time(), n.t
    while n.ans is None and time.time() - t0 < 30:
        n.spin(0.1)
    r = {'query': sentence, 'caption': caption, 'want': want, 'ok': False}
    if n.ans is None:
        n.lines = ['Robot: (no answer)']
        n.hold(2.0)
        return {**r, 'error': 'no answer'}
    if 'error' in n.ans:
        text = refusal(n.ans)
        n.lines = ['Robot: ' + text[0], *text[1:]]
        n.spin(12)                                          # long enough to notice if it drives off anyway
        moved = bool(n.nav)
        ok = want is None and not moved
        n.lines.append('Check: ' + ('correctly refused, the robot did not move' if ok else 'WRONG'))
        n.hold(4.0)
        return {**r, 'error': n.ans['error'], 'moved': moved, 'ok': ok}
    n.target, p = n.ans['target']['id'], n.ans['target_position']
    n.lines = [f"Robot: found {name(n.ans['target']['label'])} #{n.target} at ({p[0]:.2f}, {p[1]:.2f})"]
    n.hold(1.5)
    state = {}
    while time.time() - t0 < 400:
        n.spin(0.1)
        go = next((s for s in n.nav if s['state'] == 'driving'), None)
        if go and len(n.lines) == 1:
            n.lines.append(f"Robot: on my way, {go['path_m']} m to drive")
        state = next((s for s in n.nav if s['state'] in ('arrived', 'failed', 'stopped')), {})
        if state:
            break
    r.update(state=state.get('state', 'timeout'), sim_s=round(n.t - s0), wall_s=round(time.time() - t0))
    if r['state'] != 'arrived':
        n.lines.append(f"Check: did not arrive ({r['state']})")
        n.hold(3.0)
        return r
    n.lines.append(f"Robot: arrived after {r['sim_s']} s (sim time)")
    n.live = []
    n.spin(14)                                              # let YOLO look at it
    robot, gt = true_robot_xy(), GT.get(want, (99.0, 99.0))
    seen = [d for d in n.live if d['label'] == n.ans['target']['label'] and math.dist((d['x'], d['y']), gt) < 0.5]
    r.update(graph_err=round(math.dist(p[:2], gt), 2), true_dist=round(math.dist(robot, gt), 2),
             amcl_err=round(math.dist(robot, n.pose[:2]), 3), seen=len(seen))
    r['ok'] = r['graph_err'] < 0.5 and r['true_dist'] < 1.6 and bool(seen)
    n.lines.append(f"Check: {'correct' if r['graph_err'] < 0.5 else 'WRONG'} vase, {r['true_dist']} m away, "
                   f"{'seen' if seen else 'NOT seen'} by YOLO")
    n.hold(3.5)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    a = ap.parse_args()
    rclpy.init()
    n = Recorder(a.out)
    n.title = 'Scene graph navigation: finding objects by spatial relation'
    t0 = time.time()
    while not (n.map and n.raw is not None and n.yolo is not None and n.graph and n.pose):
        n.spin(0.5)
        if time.time() - t0 > 60:
            raise SystemExit('demo is not running: start ./tools/mapping.sh demo first')
    n.hold(2.5)
    results = []
    for i, case in enumerate(CASES, 1):
        results.append(run_case(n, i, *case))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    good = sum(r['ok'] for r in results)
    n.title, n.target, n.path, n.trail = f'Result: {good}/{len(results)} passed', None, [], []
    n.lines = [f"{'PASS' if r['ok'] else 'FAIL'}   {r['caption']}:  "
               + (f"arrived, {r['true_dist']} m away" if 'true_dist' in r else 'refused' if 'error' in r else r['state'])
               for r in results]
    n.hold(5.0)
    n.writer.release()
    print(f'{good}/{len(results)} passed, {n.n} frames -> {a.out}', flush=True)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
