#!/usr/bin/env python3
"""Navigator - drives to an object chosen by scene_graph_node.

in   /goal_pose   PoseStamped   the OBJECT's position (not a place to stand)
     /map, /scan, TF map -> base_link
     /scene_graph/stop  String  anything -> stop
out  /cmd_vel, /plan (RViz), /scene_graph/nav_status (JSON)

1. inflate   cells closer than `robot_radius` to an obstacle are forbidden, cells
             closer than `soft_radius` cost extra, so paths keep to the middle
2. search    Dijkstra from the robot over the free cells
3. stand     cheapest reachable cell `stand_min`..`stand_max` from the object with a
             clear line of sight (the object itself is an obstacle, so never drive to it)
4. follow    steer to a point `lookahead` ahead on the path, replan every 2 s
5. face      turn towards the object, report "arrived"
"""
import heapq
import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clearance(blocked, res, reach):
    """Distance (m) from each cell to the nearest blocked cell, capped at `reach`."""
    import cv2
    d = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5) * res
    return np.minimum(d, reach)


def dijkstra(cost, start):
    """cost: 2D array, inf = forbidden. -> (distance, parent index)"""
    h, w = cost.shape
    c = cost.ravel().tolist()
    dist = [math.inf] * (h * w)
    parent = [-1] * (h * w)
    s = start[0] * w + start[1]
    dist[s] = 0.0
    q = [(0.0, s)]
    steps = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while q:
        d, i = heapq.heappop(q)
        if d > dist[i]:
            continue
        y, x = divmod(i, w)
        for dy, dx, ln in steps:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w:
                j = yy * w + xx
                nd = d + ln * c[j]
                if nd < dist[j]:
                    dist[j], parent[j] = nd, i
                    heapq.heappush(q, (nd, j))
    return np.array(dist).reshape(h, w), parent


def line_clear(blocked, a, b, skip_cells):
    """No blocked cell between a and b, ignoring the last `skip_cells` (the object itself)."""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    total = math.hypot(b[0] - a[0], b[1] - a[1])
    for k in range(n):
        if total * (1 - k / n) <= skip_cells:
            return True
        if blocked[int(round(a[0] + (b[0] - a[0]) * k / n)), int(round(a[1] + (b[1] - a[1]) * k / n))]:
            return False
    return True


def plan(grid, res, start, target, robot_radius=0.17, soft_radius=0.45, stand=(0.55, 0.95)):
    """grid: int array (100 occupied, 0 free, -1 unknown); start/target in cells (row, col).
    -> list of cells from start to the standing cell, or None."""
    occ = grid >= 50
    clear = clearance(occ | (grid < 0), res, soft_radius)
    cost = 1.0 + 4.0 * (1.0 - clear / soft_radius)
    cost[clear < robot_radius] = np.inf
    # the robot is where it is: allow it to leave even if it stands too close to something
    r = int(math.ceil((robot_radius + 0.05) / res))
    y0, x0 = max(0, start[0] - r), max(0, start[1] - r)
    patch = cost[y0:start[0] + r + 1, x0:start[1] + r + 1]
    patch[np.isinf(patch) & ~occ[y0:start[0] + r + 1, x0:start[1] + r + 1]] = 20.0
    dist, parent = dijkstra(cost, start)
    yy, xx = np.indices(grid.shape)
    d = np.hypot(yy - target[0], xx - target[1]) * res
    # big furniture (bed) has no free cell that near its centre: widen the ring step by step
    for extra in (0.0, 0.4, 0.8, 1.2, 1.6):
        ok = np.isfinite(dist) & (d >= stand[0]) & (d <= stand[1] + extra) & (clear >= robot_radius)
        cells = np.argwhere(ok)
        order = np.argsort(dist[ok] + 2.0 * extra * d[ok] / res)
        for k in order:
            cell = tuple(int(v) for v in cells[k])
            if line_clear(occ, cell, target, (0.4 + extra) / res):
                i, path = cell[0] * grid.shape[1] + cell[1], []
                while i != -1:
                    path.append(divmod(i, grid.shape[1]))
                    i = parent[i]
                return path[::-1]
    return None


class Navigator(Node):
    def __init__(self):
        super().__init__('navigator')
        p = self.declare_parameter
        p('robot_radius', 0.17)
        p('soft_radius', 0.45)
        p('stand_min', 0.55)
        p('stand_max', 0.95)
        p('max_v', 0.2)
        p('max_w', 1.0)
        p('lookahead', 0.3)
        self.g = lambda n: self.get_parameter(n).value
        self.map = self.target = self.path = None
        self.front = 9.0
        self.backing = 0
        self.fails = 0
        self.last_plan = -99.0
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'map', m), latched)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.create_subscription(String, '/scene_graph/stop', lambda _m: self.finish('stopped'), 10)
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/plan', latched)
        self.status = self.create_publisher(String, '/scene_graph/nav_status', 10)
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.create_timer(0.05, self.tick)
        self.get_logger().info('navigator ready')

    def on_scan(self, m):
        a = m.angle_min + np.arange(len(m.ranges)) * m.angle_increment
        r = np.asarray(m.ranges, float)
        ok = np.isfinite(r) & (r > m.range_min) & (np.abs(np.arctan2(np.sin(a), np.cos(a))) < 0.4)
        self.front = float(r[ok].min()) if ok.any() else 9.0

    def on_goal(self, m):
        self.target = (m.pose.position.x, m.pose.position.y)
        self.path, self.last_plan, self.fails, self.backing = None, -99.0, 0, 0
        self.report('planning')

    def report(self, state, **kw):
        d = {'state': state, **kw}
        if self.target:
            d['target'] = [round(v, 2) for v in self.target]
        self.status.publish(String(data=json.dumps(d)))
        self.get_logger().info(json.dumps(d))

    def finish(self, state, **kw):
        self.drive()
        if self.target:
            self.report(state, **kw)
        self.target = self.path = None

    def drive(self, v=0.0, w=0.0):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd.publish(t)

    def pose(self):
        try:
            t = self.tf_buf.lookup_transform('map', 'base_link', Time()).transform
        except Exception:  # noqa: BLE001
            return None
        q = t.rotation
        return (t.translation.x, t.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def replan(self, pose):
        info = self.map.info
        ox, oy, res = info.origin.position.x, info.origin.position.y, info.resolution
        grid = np.array(self.map.data, np.int16).reshape(info.height, info.width)

        def cell(x, y):
            return (int(min(max((y - oy) / res, 0), info.height - 1)), int(min(max((x - ox) / res, 0), info.width - 1)))
        cells = plan(grid, res, cell(*pose[:2]), cell(*self.target), self.g('robot_radius'),
                     self.g('soft_radius'), (self.g('stand_min'), self.g('stand_max')))
        if cells is None:
            return False
        first = self.path is None
        self.path = [(ox + (c + 0.5) * res, oy + (r + 0.5) * res) for r, c in cells]
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            q = PoseStamped()
            q.header = msg.header
            q.pose.position.x, q.pose.position.y, q.pose.orientation.w = x, y, 1.0
            msg.poses.append(q)
        self.path_pub.publish(msg)
        if first:
            length = sum(math.dist(a, b) for a, b in zip(self.path, self.path[1:]))
            self.report('driving', path_m=round(length, 2), stand=[round(v, 2) for v in self.path[-1]])
        return True

    def tick(self):
        if self.target is None:
            return
        pose = self.pose()
        if pose is None or self.map is None:
            return
        if self.backing > 0:  # something right in front: reverse a little, then replan
            self.backing -= 1
            self.drive(-0.08)
            if self.backing == 0:
                self.last_plan = -99.0
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        end = math.dist(pose[:2], self.path[-1]) if self.path else 9.0
        if end > 0.3 and now - self.last_plan > 2.0:
            self.last_plan = now
            if not self.replan(pose):
                self.fails += 1
                self.drive()
                if self.fails >= 3:
                    self.finish('failed', reason='no free path to the object')
                return
            self.fails = 0
            end = math.dist(pose[:2], self.path[-1])
        if not self.path:
            return
        if end < 0.1:
            e = wrap(math.atan2(self.target[1] - pose[1], self.target[0] - pose[0]) - pose[2])
            if abs(e) > 0.06:
                self.drive(0, max(-0.8, min(0.8, 2.0 * e)))
            else:
                self.finish('arrived', robot=[round(v, 2) for v in pose],
                            distance_m=round(math.dist(pose[:2], self.target), 2))
            return
        i = min(range(len(self.path)), key=lambda k: math.dist(pose[:2], self.path[k]))
        while i < len(self.path) - 1 and math.dist(pose[:2], self.path[i]) < self.g('lookahead'):
            i += 1
        gx, gy = self.path[i]
        e = wrap(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
        if self.front < 0.17 and abs(e) < 0.5:
            self.get_logger().warn(f'blocked {self.front:.2f} m ahead, backing up')
            self.backing = 25
            return
        mv, mw = self.g('max_v'), self.g('max_w')
        v = 0.0 if abs(e) > 0.7 else min(mv, 0.1 + 0.6 * end) * math.cos(e)
        self.drive(v, max(-mw, min(mw, 2.0 * e)))


def main(args=None):
    rclpy.init(args=args)
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.drive()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
