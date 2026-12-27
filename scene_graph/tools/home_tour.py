#!/usr/bin/env python3
"""Drive sg_robot through the home world (waypoints in map frame = world frame)
and do a slow 360 deg look-around at each stop. Stops if the LiDAR sees
something closer than 0.22 m in front.

  python3 tools/home_tour.py                    # one lap
  python3 tools/home_tour.py --loops 3          # three laps
  python3 tools/home_tour.py --loops 0          # forever (Ctrl+C)
  python3 tools/home_tour.py --no-spin          # just drive

From lap 2 on, every waypoint is shifted by up to --jitter metres (random) so the
camera sees the furniture from new directions instead of repeating lap 1.
"""
import argparse
import math
import random
import time

import rclpy
import rclpy.time
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

# (x, y, look_around). Furniture against a wall is only visible from its open side, so the
# stops are spread around it: the scene graph needs 3 views at least 30 deg apart.
TOUR = [
    (-1.4, 0.6, True),                                          # living room entrance
    (-3.2, 1.0, False), (-4.8, 1.0, True),                      # TV corner, from the south
    (-4.7, 2.5, True), (-4.7, 3.6, True), (-4.8, 4.1, True),    # ... in front, and from the north
    (-4.7, 3.4, False), (-4.7, 1.0, False),
    (-4.8, -0.9, True), (-4.4, -3.0, True), (-4.3, -4.1, True),  # kitchen: fridge, dining table
    (-4.5, -0.9, False), (-1.4, -0.9, False), (-1.2, -3.4, True),
    (-1.2, -0.9, False), (0.0, 0.0, False),
    (1.6, 0.0, False), (1.8, 1.9, True),                        # bedroom: bedside from the south-west
    (2.2, 3.2, True), (2.3, 4.0, True),                         # ... west, north-west
    (2.2, 3.0, False), (2.2, 1.6, False), (3.0, 1.4, True), (4.7, 1.3, True),  # ... south
    (3.0, 1.3, False), (2.1, 1.0, False),
    (2.4, -0.4, False), (2.0, -2.4, True),
    (2.6, -0.5, False), (4.6, -0.5, False), (4.6, -2.4, True),  # bathroom
    (5.5, -2.4, True), (4.4, -2.6, False), (4.2, -3.8, True),
    (4.4, -2.4, False), (4.6, -0.5, False), (1.6, 0.0, False), (0.0, 0.0, False),
]


class Tour(Node):
    def __init__(self):
        super().__init__('home_tour')
        self.pose = None
        self.front = 9.0
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        # pose from SLAM (map -> base_link): odom drifts when the wheels slip on a bump
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self, spin_thread=False)
        self.odom_pose = None

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)
        self.pose = self.map_pose() or self.odom_pose

    def map_pose(self):
        try:
            t = self.tf_buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return (t.transform.translation.x, t.transform.translation.y, yaw)

    def on_scan(self, m):
        n = len(m.ranges)
        idx = [i for i in range(n) if abs(math.atan2(math.sin(m.angle_min + i * m.angle_increment),
                                                     math.cos(m.angle_min + i * m.angle_increment))) < 0.35]
        vals = [m.ranges[i] for i in idx if math.isfinite(m.ranges[i]) and m.ranges[i] > m.range_min]
        self.front = min(vals) if vals else 9.0

    def wait(self, sec):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def cmd(self, v=0.0, w=0.0):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def turn_to(self, yaw, tol=0.05):
        while True:
            self.wait(0.03)
            e = math.atan2(math.sin(yaw - self.pose[2]), math.cos(yaw - self.pose[2]))
            if abs(e) < tol:
                break
            self.cmd(0, max(-1.0, min(1.0, 2.5 * e)))
        self.cmd()

    def go(self, x, y):
        self.turn_to(math.atan2(y - self.pose[1], x - self.pose[0]), 0.08)
        while True:
            self.wait(0.03)
            dx, dy = x - self.pose[0], y - self.pose[1]
            d = math.hypot(dx, dy)
            if d < 0.08:
                break
            e = math.atan2(math.sin(math.atan2(dy, dx) - self.pose[2]),
                           math.cos(math.atan2(dy, dx) - self.pose[2]))
            if self.front < 0.22 and abs(e) < 0.5:
                self.get_logger().warn(f'obstacle {self.front:.2f} m ahead, skipping waypoint')
                break
            v = 0.0 if abs(e) > 0.6 else min(0.2, 0.6 * d)
            self.cmd(v, max(-1.2, min(1.2, 2.5 * e)))
        self.cmd()

    def look_around(self):
        # slow spin so YOLO (~3 Hz) gets several frames of everything
        y0 = self.pose[2]
        for k in range(1, 13):
            self.turn_to(y0 + k * math.pi / 6)
            self.wait(0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loops', type=int, default=1, help='0 = forever')
    ap.add_argument('--jitter', type=float, default=0.35)
    ap.add_argument('--no-spin', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--jitter-all', action='store_true', help='jitter lap 1 too')
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rclpy.init()
    n = Tour()
    while n.pose is None:
        n.wait(0.1)
    try:
        lap = 0
        while a.loops == 0 or lap < a.loops:
            lap += 1
            j = a.jitter if (lap > 1 or a.jitter_all) else 0.0
            for i, (x, y, look) in enumerate(TOUR):
                x, y = x + rng.uniform(-j, j), y + rng.uniform(-j, j)
                n.get_logger().info(f'lap {lap} [{i + 1}/{len(TOUR)}] -> ({x:.2f}, {y:.2f})')
                n.go(x, y)
                if look and not a.no_spin:
                    n.look_around()
            n.get_logger().info(f'lap {lap} done')
        n.get_logger().info('tour done')
    finally:
        n.cmd()
        n.wait(0.2)
        rclpy.shutdown()


if __name__ == '__main__':
    main()
