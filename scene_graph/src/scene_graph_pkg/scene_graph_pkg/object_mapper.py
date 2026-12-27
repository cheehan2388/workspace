#!/usr/bin/env python3
"""Object Mapper - YOLO detections -> object positions in the map frame.

Per camera frame (throttled to `rate_hz`):
  1. YOLO on the RGB image
  2. depth mode  (depth_topic set):
       - seg model: back-project every pixel inside the (eroded) mask with its
         depth and take the median 3D point  -> background never leaks in
       - detect model: near part (depth_percentile) of the depth inside the
         box, back-project the box-centre ray with the camera intrinsics (camera_info,
     or `hfov_deg`) into `camera_frame` (x forward, y left, z up — Gazebo link
     convention), then TF -> map.
     lidar mode (no depth): bbox centre column -> bearing, median LiDAR range in
     that direction, in `laser_frame`, then TF -> map.
  3. push the point `center_offset` further along the horizontal ray so it lands
     near the object's centre rather than its front surface.

Publishes:
  /scene_graph/detections              std_msgs/String  JSON list
  /scene_graph/debug_image/compressed  sensor_msgs/CompressedImage
"""

import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from scene_graph_pkg.paths import workspace

DEFAULT_MODEL = os.path.join(workspace(), 'models', 'home_seg.pt')  # trained by tools/train_yolo.py


def _quat_to_rot(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def image_to_bgr(msg):
    buf = np.frombuffer(bytes(msg.data), np.uint8)
    if msg.encoding in ('rgb8', 'bgr8'):
        img = buf.reshape(msg.height, msg.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else img.copy()
    if msg.encoding in ('rgba8', 'bgra8'):
        img = buf.reshape(msg.height, msg.width, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if msg.encoding == 'rgba8' else cv2.COLOR_BGRA2BGR)
    return None


def depth_to_array(msg, scale):
    if msg.encoding == '32FC1':
        return np.frombuffer(bytes(msg.data), np.float32).reshape(msg.height, msg.width).astype(float)
    if msg.encoding == '16UC1':
        return np.frombuffer(bytes(msg.data), np.uint16).reshape(msg.height, msg.width).astype(float) * scale
    return None


class ObjectMapper(Node):
    def __init__(self):
        super().__init__('object_mapper')
        p = self.declare_parameter
        p('image_topic', '/camera/image')
        p('image_compressed', False)
        p('depth_topic', '/camera/depth_image')  # '' -> range from LiDAR
        p('camera_info_topic', '/camera/camera_info')
        p('depth_scale', 0.001)                  # 16UC1 units -> metres
        p('scan_topic', '/scan')
        p('map_frame', 'map')
        p('odom_frame', 'odom')
        p('camera_frame', 'camera_link')
        p('laser_frame', 'lidar_link')
        p('model', DEFAULT_MODEL)
        p('conf', 0.5)
        p('classes', [''])                       # [''] -> all classes
        p('ignore_classes', ['person', 'traffic light', 'chair'])
        p('hfov_deg', 68.75)                     # used until camera_info arrives
        p('max_range', 6.0)
        p('min_range', 0.15)
        p('center_offset', 0.15)
        p('depth_percentile', 25.0)             # box mode only
        p('mask_erode_px', 3)                   # shrink masks: edge pixels see background
        p('rate_hz', 3.0)
        p('tf_timeout', 0.5)                    # wait this long for TF at the image time
        p('tf_fallback_latest', False)          # True = use newest TF if stamp lookup fails (WRONG while turning)
        p('device', 'cpu')

        g = lambda n: self.get_parameter(n).value
        self.map_frame = g('map_frame')
        self.odom_frame = g('odom_frame')
        self.camera_frame = g('camera_frame')
        self.laser_frame = g('laser_frame')
        self.conf = g('conf')
        self.classes = {c for c in g('classes') if c}
        self.ignore = {c for c in g('ignore_classes') if c}
        self.hfov = math.radians(g('hfov_deg'))
        self.max_range = g('max_range')
        self.min_range = g('min_range')
        self.center_offset = g('center_offset')
        self.depth_pct = g('depth_percentile')
        self.mask_erode = int(g('mask_erode_px'))
        self.period = 1.0 / g('rate_hz')
        self.tf_timeout = g('tf_timeout')
        self.tf_fallback = g('tf_fallback_latest')
        self.tf_drops = 0
        self.depth_scale = g('depth_scale')
        self.device = g('device')
        self.use_depth = bool(g('depth_topic'))

        from ultralytics import YOLO  # slow import: keep it out of module load
        self.model = YOLO(g('model'))
        self.get_logger().info(f'YOLO loaded: {g("model")} ({self.model.task}, {len(self.model.names)} classes)')

        # TF gets its own node + thread: YOLO blocks this node's executor for ~2 s per
        # frame on CPU, and a listener sharing that thread falls tens of seconds behind.
        self.tf_buf = Buffer(cache_time=Duration(seconds=30.0))
        self.tf_node = rclpy.create_node(
            'object_mapper_tf',
            parameter_overrides=[Parameter('use_sim_time', value=self.get_parameter('use_sim_time').value)])
        self.tf_listener = TransformListener(self.tf_buf, self.tf_node, spin_thread=True)

        self.scan = None
        self.depth = None
        self.K = None  # fx, fy, cx, cy
        self.last_run = 0.0
        self.frames = 0

        if g('image_compressed'):
            self.create_subscription(CompressedImage, g('image_topic'), self.on_compressed,
                                     qos_profile_sensor_data)
        else:
            self.create_subscription(Image, g('image_topic'), self.on_raw, qos_profile_sensor_data)
        self.create_subscription(LaserScan, g('scan_topic'), lambda m: setattr(self, 'scan', m),
                                 qos_profile_sensor_data)
        if self.use_depth:
            self.create_subscription(Image, g('depth_topic'), lambda m: setattr(self, 'depth', m),
                                     qos_profile_sensor_data)
        if g('camera_info_topic'):
            self.create_subscription(CameraInfo, g('camera_info_topic'), self.on_info, qos_profile_sensor_data)

        self.det_pub = self.create_publisher(String, '/scene_graph/detections', 10)
        self.dbg_pub = self.create_publisher(CompressedImage, '/scene_graph/debug_image/compressed', 2)
        self.get_logger().info(f'object_mapper ready: image={g("image_topic")} '
                               f'range from {"depth" if self.use_depth else "LiDAR"}')

    # ---------------- inputs ----------------
    def on_info(self, msg):
        if msg.k[0] > 0:
            self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_compressed(self, msg):
        if self._due():
            img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self.process(img, msg.header)

    def on_raw(self, msg):
        if self._due():
            img = image_to_bgr(msg)
            if img is None:
                self.get_logger().warn(f'unsupported encoding {msg.encoding}', throttle_duration_sec=5.0)
                return
            self.process(np.ascontiguousarray(img), msg.header)

    def _due(self):
        now = time.monotonic()
        if now - self.last_run < self.period:
            return False
        self.last_run = now
        return True

    # ---------------- geometry ----------------
    def _intrinsics(self, w, h):
        if self.K is not None:
            return self.K
        f = (w / 2) / math.tan(self.hfov / 2)
        return f, f, w / 2, h / 2

    def _lookup(self, parent, child, when, timeout):
        tr = self.tf_buf.lookup_transform(parent, child, when, timeout=timeout)
        t = tr.transform.translation
        return _quat_to_rot(tr.transform.rotation), np.array([t.x, t.y, t.z])

    def _tf(self, frame, stamp):
        """(R, t) of `frame` in map for the image taken at `stamp`.

        Split into two lookups:
          odom -> frame  at the image stamp  (fast-changing: the robot may turn 90 deg
                                              while YOLO spends ~2 s on CPU)
          map  -> odom   latest              (SLAM drift correction, slow-changing;
                                              slam_toolbox stops re-stamping it when
                                              the robot stands still, so an exact-time
                                              lookup would fail)
        If odom -> frame at the stamp is unavailable the detection is dropped."""
        try:
            Rmo, tmo = self._lookup(self.map_frame, self.odom_frame, Time(), Duration(seconds=0.0))
        except Exception as e:  # noqa: BLE001
            self.tf_drops += 1
            self.get_logger().warn(f'TF {self.map_frame}->{self.odom_frame} unavailable: {e}',
                                   throttle_duration_sec=5.0)
            return None
        tries = [(Time.from_msg(stamp), Duration(seconds=self.tf_timeout))]
        if self.tf_fallback:
            tries.append((Time(), Duration(seconds=0.0)))
        err = None
        for when, timeout in tries:
            try:
                Rof, tof = self._lookup(self.odom_frame, frame, when, timeout)
                return Rmo @ Rof, Rmo @ tof + tmo
            except Exception as e:  # noqa: BLE001
                err = e
        self.tf_drops += 1
        self.get_logger().warn(f'TF {self.odom_frame}->{frame} at image time unavailable, dropping '
                               f'(total {self.tf_drops}): {err}', throttle_duration_sec=5.0)
        return None

    def _point_from_depth(self, depth, box, K, img_w, img_h):
        """Return a 3D point in camera_link (x fwd, y left, z up) or None."""
        x1, y1, x2, y2 = box
        sx, sy = depth.shape[1] / img_w, depth.shape[0] / img_h
        # inner region of the box (avoid background at the edges)
        bx1, bx2 = x1 + 0.2 * (x2 - x1), x2 - 0.2 * (x2 - x1)
        by1, by2 = y1 + 0.15 * (y2 - y1), y2 - 0.15 * (y2 - y1)
        patch = depth[int(by1 * sy):int(by2 * sy) + 1, int(bx1 * sx):int(bx2 * sx) + 1]
        v = patch[np.isfinite(patch) & (patch > self.min_range) & (patch < self.max_range)]
        if v.size < 5:
            return None
        d = float(np.percentile(v, self.depth_pct))  # near surface, not what's seen through it
        fx, fy, cx, cy = K
        u, vv = (x1 + x2) / 2, (y1 + y2) / 2
        return np.array([d, -(u - cx) / fx * d, -(vv - cy) / fy * d])

    def _point_from_mask(self, depth, polygon, K, img_w, img_h):
        """Median 3D point (camera_link) of all mask pixels, or None."""
        if polygon is None or len(polygon) < 3:
            return None
        dh, dw = depth.shape
        mask = np.zeros((dh, dw), np.uint8)
        poly = np.asarray(polygon, np.float32) * [dw / img_w, dh / img_h]
        cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
        if self.mask_erode > 0:
            k = np.ones((2 * self.mask_erode + 1,) * 2, np.uint8)
            eroded = cv2.erode(mask, k)
            if eroded.sum() >= 20:  # thin objects: keep the original mask
                mask = eroded
        vs, us = np.nonzero(mask)
        d = depth[vs, us]
        ok = np.isfinite(d) & (d > self.min_range) & (d < self.max_range)
        if ok.sum() < 10:
            return None
        us, vs, d = us[ok], vs[ok], d[ok]
        if d.size > 4000:
            idx = np.random.default_rng(0).choice(d.size, 4000, replace=False)
            us, vs, d = us[idx], vs[idx], d[idx]
        fx, fy, cx, cy = K
        # K is for the RGB image; rescale pixel coords if depth has another size
        u = us * (img_w / dw)
        v = vs * (img_h / dh)
        pts = np.stack([d, -(u - cx) / fx * d, -(v - cy) / fy * d], axis=1)
        return np.median(pts, axis=0)

    def _point_from_scan(self, box, K):
        """Return a 3D point in laser frame or None (camera assumed co-located with the laser)."""
        s = self.scan
        if s is None:
            return None
        fx, _fy, cx, _cy = K
        x1, _y1, x2, _y2 = box
        b_c = -math.atan2((x1 + x2) / 2 - cx, fx)
        half = abs(math.atan2(x2 - x1, 2 * fx)) * 0.5
        n = len(s.ranges)
        vals = []
        for a in np.arange(b_c - half, b_c + half + 1e-9, abs(s.angle_increment) or 0.01):
            i = int(round(((a - s.angle_min) % (2 * math.pi)) / s.angle_increment))
            if 0 <= i < n:
                r = s.ranges[i]
                if math.isfinite(r) and max(self.min_range, s.range_min) < r < min(self.max_range, s.range_max):
                    vals.append(r)
        if not vals:
            return None
        vals.sort()
        near = [r for r in vals if r < vals[0] + 0.3]
        rng = float(np.median(near))
        return np.array([rng * math.cos(b_c), rng * math.sin(b_c), 0.0])

    # ---------------- main ----------------
    def process(self, img, header):
        h, w = img.shape[:2]
        K = self._intrinsics(w, h)
        depth = depth_to_array(self.depth, self.depth_scale) if (self.use_depth and self.depth) else None
        res = self.model.predict(img, conf=self.conf, device=self.device, verbose=False)[0]
        dets = []
        polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
        for box, poly in zip(res.boxes, polys):
            label = self.model.names[int(box.cls)]
            if (self.classes and label not in self.classes) or label in self.ignore:
                continue
            bb = tuple(float(v) for v in box.xyxy[0])
            conf = float(box.conf)
            if depth is not None and poly is not None:
                pt, frame, src = self._point_from_mask(depth, poly, K, w, h), self.camera_frame, 'mask'
            elif depth is not None:
                pt, frame, src = self._point_from_depth(depth, bb, K, w, h), self.camera_frame, 'depth'
            else:
                pt, frame, src = self._point_from_scan(bb, K), self.laser_frame, 'lidar'
            colour, rng = (0, 0, 255), None
            if pt is not None:
                tf = self._tf(frame, header.stamp)
                if tf is not None:
                    R, t = tf
                    p_map = R @ pt + t
                    origin = t
                    ray = p_map[:2] - origin[:2]
                    rng = float(np.linalg.norm(ray))
                    if rng > 1e-3:
                        p_map[:2] += ray / rng * self.center_offset
                    dets.append({'label': label, 'conf': round(conf, 3),
                                 'x': round(float(p_map[0]), 3), 'y': round(float(p_map[1]), 3),
                                 'z': round(float(p_map[2]), 3), 'range': round(rng, 3), 'range_src': src,
                                 'sensor_xy': [round(float(origin[0]), 3), round(float(origin[1]), 3)],
                                 'stamp': header.stamp.sec + header.stamp.nanosec * 1e-9})
                    colour = (0, 220, 0)
            x1, y1, x2, y2 = (int(v) for v in bb)
            if poly is not None and len(poly) >= 3:
                overlay = img.copy()
                cv2.fillPoly(overlay, [np.asarray(poly, np.int32)], colour)
                cv2.addWeighted(overlay, 0.35, img, 0.65, 0, dst=img)
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
            txt = f'{label} {conf:.2f}' + (f' {rng:.2f}m' if rng is not None else ' no-range')
            cv2.putText(img, txt, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

        if dets:
            self.det_pub.publish(String(data=json.dumps(dets, ensure_ascii=False)))
        ok, enc = cv2.imencode('.jpg', img)
        if ok:
            m = CompressedImage()
            m.header = header
            m.format = 'jpeg'
            m.data = enc.tobytes()
            self.dbg_pub.publish(m)
        self.frames += 1
        if self.frames % 30 == 1:
            self.get_logger().info(f'frame {self.frames}: {len(res.boxes)} boxes, {len(dets)} mapped')


def main(args=None):
    rclpy.init(args=args)
    node = ObjectMapper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.tf_listener.executor.shutdown()
        node.tf_node.destroy_node()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
