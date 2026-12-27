"""on / left / right / front / behind, and the sentences that ask for them."""
import math

import pytest

from scene_graph_pkg.core import Params, SceneGraphCore, SceneObject, is_on, side_of
from scene_graph_pkg.query import choose, parse


def obj(i, label, x, y, z, views=(0,)):
    return SceneObject(i, label, (x, y, z), 0.9, 50, views=[math.radians(v) for v in views])


# the living room: TV on the west wall facing +x
TV = obj(0, 'tv', -5.6, 2.5, 0.89, (-53, -23, 16, 46))
TABLE = obj(1, 'dining table', -3.9, 2.5, 0.12, (-150, -60, 30, 120))
LEFT = obj(2, 'vase', -5.6, 1.35, 0.31)
RIGHT = obj(3, 'vase', -5.6, 3.65, 0.31)
TOP = obj(4, 'vase', -3.95, 2.45, 0.68)
ROOM = [TV, TABLE, LEFT, RIGHT, TOP]


@pytest.mark.parametrize('text, want', [
    ('桌子上面的花瓶', TOP), ('帮我找桌上的花瓶', TOP), ('花瓶在桌子上面', TOP), ('茶几上的花瓶', TOP),
    ('電視機右邊的花瓶', RIGHT), ('电视机右边的花瓶', RIGHT), ('電視左邊的花瓶', LEFT), ('電視前面的花瓶', TOP),
    ('晚上去電視右邊的花瓶', RIGHT),
])
def test_sentence(text, want):
    tgt, _ref, err = choose(ROOM, parse(text))
    assert err is None
    assert tgt is want


@pytest.mark.parametrize('text', ['電視上面的花瓶', '電視後面的花瓶', '桌子左邊的花瓶', '床上的花瓶'])
def test_refuses(text):
    tgt, _ref, err = choose(ROOM, parse(text))
    assert tgt is None and err


def test_near_unchanged():
    assert parse('床旁边的花瓶') == {'target': 'vase', 'relation': 'near', 'reference': 'bed'}
    assert parse('床邊上的花瓶')['relation'] == 'near'


def test_floor_vase_beside_table_is_not_on_it():
    assert not is_on(obj(9, 'vase', -3.4, 2.5, 0.31), TABLE)


def test_no_front_no_side():
    assert side_of(TOP, TABLE) is None


def test_height_is_averaged_and_edges_saved():
    core = SceneGraphCore(Params(min_hits=1, min_views=1))
    core.integrate({'label': 'vase', 'x': 0, 'y': 0, 'z': 0.6, 'sensor_xy': [2, 0]})
    core.integrate({'label': 'vase', 'x': 0, 'y': 0, 'z': 0.8, 'sensor_xy': [2, 0]})
    core.integrate({'label': 'dining table', 'x': 0, 'y': 0, 'z': 0.1, 'sensor_xy': [2, 0]})
    d = core.to_dict()
    assert d['objects'][0]['position'][2] == pytest.approx(0.7)
    assert (0, 'on', 1) in [(r['subject'], r['relation'], r['object']) for r in d['relations']]
