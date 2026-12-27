"""Scene graph core logic — pure Python, no ROS.

Used by scene_graph_node (live) and tools/replay_detections.py (offline), so the
same code decides what counts as an object in both places.

A *detection* is one YOLO hit already placed in the map frame by object_mapper:
    {"label", "conf", "x", "y", "sensor_xy": [cx, cy], "stamp", ...}

Pipeline per detection  (SceneGraphCore.integrate):
  1. associate : nearest existing object with the same label within
                 merge_radius(label)  -> else start a new candidate object
  2. update    : confidence-weighted mean position, hits += 1
                 If the mean has moved within merge_radius of another object with the
                 same label, the two are one thing seen in parts: fuse them
  3. viewpoint : bearing object -> camera. If it differs by >= min_view_angle
                 from every bearing already stored for this object, it is a new
                 *view*. Looking at the same thing from the same side adds hits,
                 never views.
  4. confirm   : views >= min_views  (and hits >= min_hits)
Only confirmed objects reach the published / saved scene graph.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# 大型物體: 從不同角度看到的表面點會差很遠，合併半徑要放大 (米)
MERGE_RADIUS_BY_LABEL = {
    'bed': 1.4, 'couch': 1.1, 'dining table': 0.9, 'refrigerator': 0.8,
    'tv': 0.8, 'toilet': 0.6, 'chair': 0.55,
}

# 「在上面」: 上面的東西離底下物體的中心最多多遠 (米)，大約是家具的半徑
ON_RADIUS_BY_LABEL = {'bed': 1.1, 'couch': 0.8, 'dining table': 0.6}
ON_RADIUS = 0.4
ON_MIN_HEIGHT = 0.25   # 而且要比底下的物體高這麼多 (兩者都是看得到的表面的平均高度)
FRONT_MIN_FOCUS = 0.5  # 0 = 四面八方都看過, 1 = 只從一個方向看過；低於這個值就沒有「正面」


def angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def is_on(a, b) -> bool:
    """Is `a` standing on `b`?  Above it, and inside its outline."""
    return (a.position[2] - b.position[2] >= ON_MIN_HEIGHT and
            math.dist(a.position[:2], b.position[:2]) <= ON_RADIUS_BY_LABEL.get(b.label, ON_RADIUS))


def front_of(o) -> Optional[float]:
    """Direction (rad) an object faces = the mean direction it was seen from.
    A TV against a wall can only be seen from the room, so that side is its front.
    None for something seen from all around (a table in the middle of the room)."""
    if not o.views:
        return None
    c = sum(math.cos(v) for v in o.views) / len(o.views)
    s = sum(math.sin(v) for v in o.views) / len(o.views)
    return math.atan2(s, c) if math.hypot(c, s) >= FRONT_MIN_FOCUS else None


def side_of(a, b) -> Optional[str]:
    """Where is `a` for a person standing in front of `b` and looking at it?
    'left_of' | 'right_of' | 'in_front_of' | 'behind', None if `b` has no front."""
    f = front_of(b)
    if f is None:
        return None
    dx, dy = a.position[0] - b.position[0], a.position[1] - b.position[1]
    front = dx * math.cos(f) + dy * math.sin(f)
    right = -dx * math.sin(f) + dy * math.cos(f)
    if abs(right) >= abs(front):
        return 'right_of' if right > 0 else 'left_of'
    return 'in_front_of' if front > 0 else 'behind'


@dataclass
class SceneObject:
    id: int
    label: str
    position: Tuple[float, float, float]
    confidence: float
    hits: int = 1
    views: List[float] = field(default_factory=list)  # bearings object->camera (rad)
    wsum: float = 0.0

    @property
    def n_views(self) -> int:
        return len(self.views)


@dataclass
class SpatialRelation:
    subject: int
    relation: str
    object: int
    distance: float


@dataclass
class Params:
    merge_radius: float = 0.6            # default for labels not in MERGE_RADIUS_BY_LABEL
    min_hits: int = 30                   # ~10 s in view at 3 Hz; false objects stayed below 25
    min_views: int = 3                   # distinct viewing directions to confirm
    min_view_angle_deg: float = 30.0     # two views must differ by at least this
    near_threshold: float = 2.0
    merge_radius_by_label: Dict[str, float] = field(default_factory=lambda: dict(MERGE_RADIUS_BY_LABEL))


class SceneGraphCore:
    def __init__(self, params: Optional[Params] = None):
        self.p = params or Params()
        self.objects: Dict[int, SceneObject] = {}
        self.next_id = 0
        self.relations: List[SpatialRelation] = []

    # ---------------- association / update ----------------
    def radius(self, label: str) -> float:
        return self.p.merge_radius_by_label.get(label, self.p.merge_radius)

    def integrate(self, det: dict) -> Tuple[Optional[SceneObject], str]:
        """Add one detection. Returns (object, event) where event is one of
        'new' | 'hit' | 'view' | 'confirmed'."""
        label, x, y, z = det['label'], float(det['x']), float(det['y']), float(det.get('z', 0.0))
        conf = float(det.get('conf', 1.0))
        sensor = det.get('sensor_xy')

        best, best_d = None, self.radius(label)
        for o in self.objects.values():
            if o.label != label:
                continue
            d = math.hypot(o.position[0] - x, o.position[1] - y)
            if d < best_d:
                best, best_d = o, d

        if best is None:
            o = SceneObject(self.next_id, label, (x, y, z), conf, 1, [], conf)
            if sensor is not None:
                o.views.append(math.atan2(sensor[1] - y, sensor[0] - x))
            self.objects[o.id] = o
            self.next_id += 1
            return o, 'new'

        was_confirmed = self.is_confirmed(best)
        w = best.wsum + conf
        bx, by, bz = best.position
        best.position = ((bx * best.wsum + x * conf) / w, (by * best.wsum + y * conf) / w,
                         (bz * best.wsum + z * conf) / w)
        best.wsum = w
        best.hits += 1
        best.confidence = max(best.confidence, conf)
        fused = self._fuse(best)
        if fused is not best:
            was_confirmed = False
            best = fused

        event = 'hit'
        if sensor is not None:
            bearing = math.atan2(sensor[1] - best.position[1], sensor[0] - best.position[0])
            min_sep = math.radians(self.p.min_view_angle_deg)
            if all(angle_diff(bearing, v) >= min_sep for v in best.views):
                best.views.append(bearing)
                event = 'view'
        if not was_confirmed and self.is_confirmed(best):
            event = 'confirmed'
        return best, event

    def _fuse(self, o: SceneObject) -> SceneObject:
        """Absorb same-label objects that are now within the merge radius of `o`.
        The older id survives, so ids already shown to the user stay valid."""
        while True:
            other = next((b for b in self.objects.values() if b is not o and b.label == o.label and
                          math.dist(b.position[:2], o.position[:2]) < self.radius(o.label)), None)
            if other is None:
                return o
            keep, drop = (o, other) if o.id < other.id else (other, o)
            w = keep.wsum + drop.wsum
            keep.position = tuple((a * keep.wsum + b * drop.wsum) / w
                                  for a, b in zip(keep.position, drop.position))
            keep.wsum = w
            keep.hits += drop.hits
            keep.confidence = max(keep.confidence, drop.confidence)
            min_sep = math.radians(self.p.min_view_angle_deg)
            for v in drop.views:
                if all(angle_diff(v, k) >= min_sep for k in keep.views):
                    keep.views.append(v)
            del self.objects[drop.id]
            o = keep

    def is_confirmed(self, o: SceneObject) -> bool:
        return o.hits >= self.p.min_hits and o.n_views >= self.p.min_views

    def confirmed(self) -> List[SceneObject]:
        return [o for o in self.objects.values() if self.is_confirmed(o)]

    # ---------------- relations ----------------
    def compute_relations(self) -> List[SpatialRelation]:
        rel = []
        objs = self.confirmed()
        for i, a in enumerate(objs):
            for b in objs[i + 1:]:
                d = math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1])
                if d < self.p.near_threshold:
                    rel.append(SpatialRelation(a.id, 'near', b.id, round(d, 3)))
                    for s, o in ((a, b), (b, a)):
                        if is_on(s, o):
                            rel.append(SpatialRelation(s.id, 'on', o.id, round(d, 3)))
                        elif not is_on(o, s) and side_of(s, o):
                            rel.append(SpatialRelation(s.id, side_of(s, o), o.id, round(d, 3)))
        for a in objs:
            others = [(math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1]), b)
                      for b in objs if b.id != a.id]
            if others:
                d, b = min(others, key=lambda t: t[0])
                rel.append(SpatialRelation(a.id, 'closest_to', b.id, round(d, 3)))
        self.relations = rel
        return rel

    # ---------------- (de)serialisation ----------------
    def object_dict(self, o: SceneObject) -> dict:
        return {'id': o.id, 'label': o.label,
                'position': [round(v, 3) for v in o.position],
                'confidence': round(o.confidence, 3), 'hits': o.hits,
                'views': o.n_views,
                'view_bearings_deg': sorted(round(math.degrees(v)) for v in o.views)}

    def to_dict(self, extra: Optional[dict] = None) -> dict:
        self.compute_relations()
        d = {'frame_id': 'map'}
        d.update(extra or {})
        d['params'] = {k: v for k, v in vars(self.p).items() if k != 'merge_radius_by_label'}
        d['params']['merge_radius_by_label'] = self.p.merge_radius_by_label
        d['objects'] = [self.object_dict(o) for o in self.confirmed()]
        d['relations'] = [vars(r) for r in self.relations]
        d['candidates'] = len(self.objects)
        return d

    def load(self, data: dict):
        for o in data.get('objects', []):
            obj = SceneObject(o['id'], o['label'], tuple(o['position']), o['confidence'], o['hits'],
                              [math.radians(b) for b in o.get('view_bearings_deg', [])],
                              o['confidence'] * o['hits'])
            self.objects[obj.id] = obj
            self.next_id = max(self.next_id, obj.id + 1)
