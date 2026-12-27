#!/usr/bin/env python3
"""Record what the robot sees: [ raw camera | YOLO view ] side by side + pose overlay.

  python3 tools/record_camera.py out.mp4          # Ctrl+C to stop
  python3 tools/record_camera.py out.mp4 --max-s 600

One video frame per camera frame; plays at `--fps` (default 10, the camera's
nominal rate — if the sim runs slower than real time the video looks faster).
"""
import argparse
import math

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


class Recorder(Node):
    def __init__(self, path, fps):
        super().__init__('camera_recorder')
        self.path, self.fps = path, fps
        self.writer = None
        self.yolo = None
        self.pose = None
        self.n = 0
        self.create_subscription(Image, '/camera/image', self.on_image, qos_profile_sensor_data)
        self.create_subscription(CompressedImage, '/scene_graph/debug_image/compressed', self.on_yolo,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, math.degrees(yaw))

    def on_yolo(self, m):
        self.yolo = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)

    def on_image(self, m):
        raw = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        raw = cv2.cvtColor(raw, cv2.COLOR_RGB2BGR) if m.encoding == 'rgb8' else raw.copy()
        yolo = self.yolo if self.yolo is not None else np.zeros_like(raw)
        if yolo.shape != raw.shape:
            yolo = cv2.resize(yolo, (raw.shape[1], raw.shape[0]))
        frame = np.hstack([raw, yolo])
        bar = np.full((36, frame.shape[1], 3), 30, np.uint8)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        txt = f'sim t={t:7.1f}s'
        if self.pose:
            txt += f'   robot x={self.pose[0]:+.2f} y={self.pose[1]:+.2f} yaw={self.pose[2]:+4.0f} deg'
        cv2.putText(bar, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(bar, 'camera', (raw.shape[1] - 90, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
        cv2.putText(bar, 'YOLO (latest)', (frame.shape[1] - 150, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (180, 180, 180), 1)
        frame = np.vstack([bar, frame])
        if self.writer is None:
            h, w = frame.shape[:2]
            for cc in ('avc1', 'mp4v'):  # H.264 if this OpenCV build has it (plays everywhere)
                self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*cc), self.fps, (w, h))
                if self.writer.isOpened():
                    break
            self.get_logger().info(f'recording {w}x{h} ({cc}) -> {self.path}')
        self.writer.write(frame)
        self.n += 1

    def close(self):
        if self.writer:
            self.writer.release()
        self.get_logger().info(f'saved {self.n} frames -> {self.path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--max-s', type=float, default=0.0, help='stop after N wall seconds (0 = Ctrl+C)')
    a = ap.parse_args()
    rclpy.init()
    r = Recorder(a.out, a.fps)
    try:
        if a.max_s > 0:
            import time
            end = time.time() + a.max_s
            while time.time() < end:
                rclpy.spin_once(r, timeout_sec=0.05)
        else:
            rclpy.spin(r)
    except KeyboardInterrupt:
        pass
    finally:
        r.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
