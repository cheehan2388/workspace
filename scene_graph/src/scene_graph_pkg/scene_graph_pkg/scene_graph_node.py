#!/usr/bin/env python3
"""
Scene Graph Node - 場景圖主節點 (ROS 外殼；合併/確認邏輯在 core.py)

輸入  /scene_graph/detections (String JSON, 來自 object_mapper)
      /scene_graph/query      (String, 語義查詢 e.g. "床旁邊的花瓶"；車子問問題時，也是用這個回答)
      /scene_graph/save       (String, 任意內容 -> 立即存檔)
輸出  /scene_graph/json, /scene_graph/markers, /scene_graph/query_result, /goal_pose, /scene_graph/stop
      /scene_graph/dialog     (String JSON, 每一步: {"who", "text"}，要使用者回答時多 "options", "wait_s")
查詢  harness.py: 規則 (query.py) 或 Claude (ask_claude.py) 選物體 → check.py 檢查 → 通過才開車，不清楚就回來問
記錄  每一筆偵測 append 到 det_log (jsonl)，可用 tools/replay_detections.py 離線重播調參

確認規則 (core.py): 同一個物體要從 >= min_views 個「不同方向」(相差 >= min_view_angle_deg)
被看到，且 hits >= min_hits，才會進入場景圖。
"""

import json
import math
import os
import queue
import threading
import time
from typing import Dict, List

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from scene_graph_pkg import ask_claude, harness
from scene_graph_pkg import query as query_lang
from scene_graph_pkg.core import Params, SceneGraphCore, SceneObject, is_on
from scene_graph_pkg.paths import workspace

DATA = os.path.join(workspace(), 'data')


class SceneGraphNode(Node):
    def __init__(self):
        super().__init__('scene_graph_node')
        p = self.declare_parameter
        p('merge_radius', 0.6)
        p('min_hits', 30)
        p('min_views', 3)
        p('min_view_angle_deg', 30.0)
        p('near_threshold', 2.0)
        p('query_max_near', 2.5)     # 「旁邊」: 兩個物體中心最多離多遠 (米)
        p('llm_model', 'claude-sonnet-4-6')   # 規則不確定時問誰；'' = 不問，只用規則
        p('answer_wait_s', 30.0)     # 車子問了問題，最多等使用者多久 (秒)
        p('save_path', os.path.join(DATA, 'scene_graph.json'))
        p('det_log', os.path.join(DATA, 'detections.jsonl'))   # '' = no log
        p('map_yaml', '')
        p('load_existing', False)
        p('autosave_s', 10.0)
        g = lambda n: self.get_parameter(n).value
        self.core = SceneGraphCore(Params(
            merge_radius=g('merge_radius'), min_hits=g('min_hits'), min_views=g('min_views'),
            min_view_angle_deg=g('min_view_angle_deg'), near_threshold=g('near_threshold')))
        self.save_path = g('save_path')
        self.map_yaml = g('map_yaml')
        self.dirty = False
        self.query_no = 0                    # 只有最新的指令可以讓車子動
        self.outbox = queue.Queue()          # 對話在另一條執行緒，要發布的東西都從這裡回到主執行緒
        self.waiting = None                  # 車子問了問題、正在等回答: (queue, 等到什麼時候)
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        if g('llm_model'):
            threading.Thread(target=ask_claude.preload, daemon=True).start()

        self.det_log = None
        if g('det_log'):
            os.makedirs(os.path.dirname(g('det_log')), exist_ok=True)
            self.det_log = open(g('det_log'), 'a', encoding='utf-8')

        if g('load_existing') and os.path.exists(self.save_path):
            with open(self.save_path, encoding='utf-8') as f:
                self.core.load(json.load(f))
            self.get_logger().info(f'載入場景圖: {self.save_path} ({len(self.core.objects)} 個物體)')

        self.create_subscription(String, '/scene_graph/detections', self.on_detections, 50)
        self.create_subscription(String, '/scene_graph/query', self.on_query, 10)
        self.create_subscription(String, '/scene_graph/save', lambda _m: self.save(), 10)

        self.nav_goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/scene_graph/markers', 10)
        self.query_result_pub = self.create_publisher(String, '/scene_graph/query_result', 10)
        self.scene_graph_pub = self.create_publisher(String, '/scene_graph/json', 10)
        self.dialog_pub = self.create_publisher(String, '/scene_graph/dialog', 50)
        self.stop_pub = self.create_publisher(String, '/scene_graph/stop', 10)

        self.create_timer(1.0, self.update_scene_graph)
        self.create_timer(g('autosave_s'), self._autosave)
        self.create_timer(0.05, self.empty_outbox)
        self.get_logger().info(f'Scene Graph Node 已啟動 (min_views={g("min_views")}, '
                               f'min_view_angle={g("min_view_angle_deg")} deg), 存檔: {self.save_path}')

    # ---------------- 物體追蹤 ----------------
    def on_detections(self, msg: String):
        try:
            dets = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        for d in dets:
            if self.det_log:
                self.det_log.write(json.dumps(d, ensure_ascii=False) + '\n')
            o, event = self.core.integrate(d)
            if event == 'confirmed':
                self.get_logger().info(
                    f'新物體確認: #{o.id} {o.label} at ({o.position[0]:.2f}, {o.position[1]:.2f}) '
                    f'views={o.n_views} hits={o.hits}')
            self.dirty = True
        if self.det_log:
            self.det_log.flush()

    def confirmed(self) -> List[SceneObject]:
        return self.core.confirmed()

    # ---------------- 輸出 ----------------
    def graph_dict(self) -> Dict:
        return self.core.to_dict({'map_yaml': self.map_yaml, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')})

    def update_scene_graph(self):
        self.scene_graph_pub.publish(String(data=json.dumps(self.graph_dict(), ensure_ascii=False)))
        self.publish_markers()

    def _autosave(self):
        if self.dirty:
            self.save()

    def save(self):
        path = self.save_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.graph_dict(), f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        self.dirty = False
        self.get_logger().info(f'場景圖已存檔: {path} ({len(self.confirmed())} 個物體, '
                               f'{len(self.core.objects)} 個候選)')

    def publish_markers(self):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        stamp = self.get_clock().now().to_msg()
        for o in self.confirmed():
            for kind in ('cube', 'text'):
                m = Marker()
                m.header.frame_id = 'map'
                m.header.stamp = stamp
                m.ns = kind
                m.id = o.id
                m.action = Marker.ADD
                m.pose.position.x, m.pose.position.y = o.position[0], o.position[1]
                m.pose.orientation.w = 1.0
                if kind == 'cube':
                    m.type = Marker.CUBE
                    m.pose.position.z = 0.15
                    m.scale.x = m.scale.y = m.scale.z = 0.3
                    m.color.g, m.color.a = 1.0, 0.8
                else:
                    m.type = Marker.TEXT_VIEW_FACING
                    m.pose.position.z = 0.5
                    if any(is_on(o, b) for b in self.confirmed()):  # else its label covers the table's
                        m.pose.position.y -= 0.35
                    m.scale.z = 0.25
                    m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                    m.text = f'#{o.id} {o.label} ({o.n_views}v)'
                ma.markers.append(m)
        self.marker_pub.publish(ma)

    # ---------------- 語義查詢 ----------------
    def on_query(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        self.get_logger().info(f'收到: {text}')
        self.dialog('你', text)
        waiting, self.waiting = self.waiting, None
        if harness.STOP.fullmatch(text):     # 不用想，先停車，也不管正在問什麼
            self.query_no += 1
            if waiting:
                waiting[0].put(None)
            self.stop_pub.publish(String(data=text))
            self.finish_query({'query': text, 'parsed': query_lang.parse(text), 'error': '停車'}, '停車了')
        elif waiting and time.monotonic() < waiting[1]:
            waiting[0].put(text)             # 這是在回答車子的問題
        else:
            self.query_no += 1
            # 要等 Claude 和使用者，放到另一條執行緒，偵測和地圖才不會停下來
            threading.Thread(target=self.talk, args=(self.query_no, text, self.confirmed(), self.robot_xy()), daemon=True).start()

    def talk(self, no, text, objects, robot):
        """一段對話，從使用者的指令到選好物體（或決定不去）。只有最新的那一段 (query_no) 可以說話和開車。"""
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        reach, wait = g('query_max_near'), g('answer_wait_s')

        def ask_user(question, options):
            box = queue.Queue()
            self.outbox.put((no, self.ask, (question, options, wait, box)))
            try:
                return box.get(timeout=wait + 1.0)
            except queue.Empty:
                return None

        def say(who, what):
            self.outbox.put((no, self.dialog, (who, what)))

        claude = ask_claude.Claude(g('llm_model'), reach, robot) if g('llm_model') else None
        want = query_lang.parse(text)
        try:
            tgt, ref, why = harness.run(text, objects, ask_user, say, robot, claude, reach)
        except Exception as e:  # noqa: BLE001 - 不管什麼原因，都要回答使用者，而且不能亂開
            tgt, ref, why = None, None, f'程式出錯，先不去（{e}）'
        result = self.make_result(text, want, tgt, ref, None if tgt else why, objects)
        result['claude_calls'] = claude.calls if claude else 0
        self.outbox.put((no, self.finish_query,
                         (result, (why or f'好，去{harness.place(tgt, objects)}') if tgt else why)))

    def empty_outbox(self):
        while not self.outbox.empty():
            no, do, args = self.outbox.get()
            if no == self.query_no:          # 已經有新的指令: 舊的對話不理
                do(*args)

    def dialog(self, who, text, **more):
        self.dialog_pub.publish(String(data=json.dumps({'who': who, 'text': text, **more}, ensure_ascii=False)))
        if who != '你':
            self.get_logger().info(f'{who}: {text} ' + ' '.join(f'{i}.{o}' for i, o in enumerate(more.get('options', []), 1)))

    def ask(self, question, options, wait, box):
        self.waiting = (box, time.monotonic() + wait)
        self.dialog('車', question, options=options, wait_s=wait)

    def robot_xy(self):
        try:
            t = self.tf_buf.lookup_transform('map', 'base_link', Time()).transform.translation
            return t.x, t.y
        except Exception:  # noqa: BLE001 - 還沒定位
            return None

    def finish_query(self, result: Dict, say: str):
        self.dialog('車', say)
        self.query_result_pub.publish(String(data=json.dumps(result, ensure_ascii=False)))
        if 'target_position' in result:
            self.publish_nav_goal(result['target_position'])

    @staticmethod
    def make_result(query, want, tgt, ref, err, objects) -> Dict:
        result = {'query': query, 'parsed': want}
        if ref:
            result['reference'] = {'id': ref.id, 'label': ref.label, 'position': ref.position}
        if err:
            result['error'] = err
            return result
        result['target'] = {'id': tgt.id, 'label': tgt.label, 'position': tgt.position}
        result['target_position'] = tgt.position
        if ref:
            result['distance_m'] = round(math.dist(tgt.position[:2], ref.position[:2]), 2)
            result['others'] = [{'id': o.id, 'distance_m': round(math.dist(o.position[:2], ref.position[:2]), 2)}
                                for o in objects if o.label == tgt.label and o.id not in (tgt.id, ref.id)]
        return result

    def publish_nav_goal(self, position):
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = float(position[0]), float(position[1])
        goal.pose.orientation.w = 1.0
        self.nav_goal_pub.publish(goal)
        self.get_logger().info(f'發布導航目標: ({position[0]:.2f}, {position[1]:.2f})')


def main(args=None):
    rclpy.init(args=args)
    node = SceneGraphNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node.dirty:      # nothing new seen (the demo only reads the graph): leave the file alone
                node.save()
        except Exception as e:  # noqa: BLE001
            print(f'save failed: {e}')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
