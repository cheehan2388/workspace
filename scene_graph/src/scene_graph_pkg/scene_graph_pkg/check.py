"""May the robot drive on this answer?  Plain code, no AI: everything is computed again from the scene graph.

An answer is a dict (query.py makes one, ask_claude.py makes one, both are checked here):
  action        go | ask | none
  target_id     where to go
  relation      what the user's words mean, one of RELATIONS
  reference_id  the object it is compared with, None = nothing (or the robot, for closest_to / farthest_from)
  quote         the user's own words that single out this object
  options       ids to choose from, when the action is ask
"""
import math
import re

from scene_graph_pkg.core import is_on, side_of
from scene_graph_pkg.query import _S2T, FILLER, NAMES, WORD, names_in

RELATIONS = ['only_one', 'near', 'on', 'left_of', 'right_of', 'in_front_of', 'behind', 'closest_to', 'farthest_from',
             'any', 'other']
OK, WRONG, MANY, UNSURE = 'ok', 'wrong', 'many', 'unsure'      # drive / think again / ask which one / ask yes or no
MEANS = {**WORD, 'closest_to': '最近', 'farthest_from': '最遠', 'any': '都可以'}
# these meanings are only accepted when the user really used such a word
SAID = {'left_of': ('左', 'left'), 'right_of': ('右', 'right'), 'in_front_of': ('前', 'front'), 'behind': ('後', 'behind'),
        'farthest_from': ('遠', '远', 'far'),
        'any': ('都可以', '都行', '都好', '隨便', '随便', '隨意', '任何', '任一', '哪個都', '哪个都', '是但', 'whatever', 'any')}

NOT_COMPUTED = ('沒有', '没有', '比較', '比较', '不是')      # 沒有花瓶的桌子, 比較高的, 不是電視旁邊的: no relation covers these


def plain(text):
    return re.sub(r'\s+', '', text.translate(_S2T)).lower()


def matches(objects, label, relation, ref=None, robot=None, max_near=2.5):
    """Every object the description fits."""
    same = [o for o in objects if o.label == label]
    if relation in ('closest_to', 'farthest_from'):
        spot = ref.position[:2] if ref else robot
        same = [o for o in same if o is not ref]
        if spot is None or not same:
            return same
        return [(min if relation == 'closest_to' else max)(same, key=lambda o: math.dist(o.position[:2], spot))]
    if ref is None or relation == 'only_one':
        return same
    if relation == 'on':
        return [o for o in same if o is not ref and is_on(o, ref)]
    near = [o for o in same if o is not ref and math.dist(o.position[:2], ref.position[:2]) <= max_near]
    return near if relation == 'near' else [o for o in near if side_of(o, ref) == relation and not is_on(o, ref)]


def only_a_name(quote, label):
    """「花瓶」、「那個」: words that do not say which one."""
    words = [plain(w) for w in [*FILLER, *(n for n, lab in NAMES.items() if lab == label), label]]
    return not re.sub('|'.join(map(re.escape, sorted(words, key=len, reverse=True))), '', plain(quote))


def check(a, said, objects, robot=None, max_near=2.5):
    """said: everything the user has said so far.  -> (verdict, reason, the objects that fit)"""
    ids = {o.id: o for o in objects}
    if a['action'] == 'none':
        return OK, '', []
    if a['action'] == 'ask':
        if len(set(a['options']) & set(ids)) < 2:
            return WRONG, '要問的話，至少要有兩個存在的選項', []
        return OK, '', []

    # 1. does the object exist?
    t, ref, rel, quote = ids.get(a['target_id']), ids.get(a['reference_id']), a['relation'], plain(a['quote'])
    if t is None:
        return WRONG, f'場景圖裡沒有 #{a["target_id"]}', []
    # 2. did the user really say this?
    if not quote or not any(quote in plain(s) for s in said):
        return WRONG, f'使用者沒有說過「{a["quote"]}」，只能照抄一段', []
    # 3. do the words agree with the meaning?
    if any(w in quote for w in NOT_COMPUTED):
        rel, ref = 'other', None
    if rel in SAID and not any(w in plain(s) for s in said for w in SAID[rel]):
        return WRONG, f'使用者沒有說過「{MEANS[rel]}」，沒有適合的 relation 就填 other', []
    if rel == 'closest_to' and not ref and not any(w in plain(s) for s in said for w in ('近', 'near', 'close')):
        return WRONG, '使用者沒有說過「最近」', []
    sides = [r for r in ('left_of', 'right_of') if any(w in quote for w in SAID[r])]
    if sides and rel != 'other' and rel not in sides:
        return WRONG, f'「{a["quote"]}」說的是{MEANS[sides[0]]}，不是{MEANS.get(rel, rel)}', []
    named = [n for n in names_in(quote) if n != t.label]
    if named and ref and ref.label not in named:
        return WRONG, f'「{a["quote"]}」沒有提到 {ref.label}', []

    same = [o for o in objects if o.label == t.label]
    if rel == 'any':
        return OK, '', same
    # 4. compute the relation again
    fit = same if only_a_name(quote, t.label) or rel == 'other' else matches(objects, t.label, rel, ref, robot, max_near)
    if t not in fit:
        return WRONG, f'算出來不對：#{t.id} 不在 #{a["reference_id"]} 的{MEANS.get(rel, rel)}', fit
    # 5. is it the only one?
    if len(fit) == 1:
        return OK, '', fit
    if rel == 'other' and not only_a_name(quote, t.label):
        return UNSURE, f'「{a["quote"]}」程式算不出來，要先確認', [t]
    return MANY, f'有 {len(fit)} 個都符合，要問使用者', fit
