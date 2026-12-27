"""Understand "帮我找到床旁边的花瓶" (simplified or traditional) - pure Python, no ROS.

Not a language model: it looks for object names and one relation word in the sentence.
    <...> <reference> <relation> <...> <target>      e.g. 床 | 旁边 | 花瓶
To teach it a new word, add a line to NAMES or RELATIONS (traditional characters).
unclear() says which words these rules did not understand; ask_claude.py takes over from there.
"""
import math
import re

from scene_graph_pkg.core import front_of, is_on, side_of

# simplified -> traditional, only characters used by the tables below
_S2T = str.maketrans('边电视发马钟书笔脑后里离侧冲机头', '邊電視發馬鐘書筆腦後裡離側沖機頭')

NAMES = {
    '花瓶': 'vase', '瓶花': 'vase', '床': 'bed', '沙發': 'couch', '電視': 'tv', '電視機': 'tv',
    '餐桌': 'dining table', '茶几': 'dining table', '桌子': 'dining table', '桌': 'dining table',
    '冰箱': 'refrigerator', '馬桶': 'toilet',
    # not in our 7-class model, but usable with a COCO model
    '椅子': 'chair', '盆栽': 'potted plant', '植物': 'potted plant', '時鐘': 'clock', '瓶子': 'bottle',
    '杯子': 'cup', '筆電': 'laptop', '行李箱': 'suitcase', '水槽': 'sink', '烤箱': 'oven', '微波爐': 'microwave',
}
RELATIONS = {
    '旁邊': 'near', '附近': 'near', '邊上': 'near', '隔壁': 'near', '旁': 'near',
    '上面': 'on', '上邊': 'on', '上頭': 'on', '上': 'on',
    # as seen by a person standing in front of the reference and looking at it
    '左邊': 'left_of', '左側': 'left_of', '左面': 'left_of', '右邊': 'right_of', '右側': 'right_of', '右面': 'right_of',
    '前面': 'in_front_of', '前方': 'in_front_of', '後面': 'behind', '後方': 'behind',
}
# words that do not change which object is meant
FILLER = """幫我 帮我 麻煩 麻烦 請 请 你 我要 我想 可以 能不能 現在 现在 晚上 早上 帶我 带我 去 到 走 開 开 過 过 來 来 給 给 把 拿
找到 找 看看 看 一下 那個 那个 這個 这个 一個 一个 個 个 張 张 台 臺 那邊 這邊 这边 那裡 這裡 在 的 了 吧 嗎 吗 啊 呢""".split()
WORD = {'near': '旁邊', 'on': '上面', 'left_of': '左邊', 'right_of': '右邊', 'in_front_of': '前面', 'behind': '後面'}


def names_in(text):
    """Object labels in order of appearance, longest name first (電視機 before 電視)."""
    low, out, i = text.lower(), [], 0
    table = sorted([*NAMES.items(), *((v, v) for v in set(NAMES.values()))], key=lambda kv: -len(kv[0]))
    while i < len(low):
        hit = next(((n, lab) for n, lab in table if low.startswith(n, i)), None)
        if hit:
            out.append(hit[1])
            i += len(hit[0])
        else:
            i += 1
    return out


def parse(text):
    """-> {'target': label or None, 'relation': str or None, 'reference': label or None}"""
    t = text.translate(_S2T)
    found = [(m.start(), -len(w), w) for w in RELATIONS for m in re.finditer(re.escape(w), t)]   # 晚上去桌子上: every 上
    for pos, _n, word in sorted(found):
        before, after = names_in(t[:pos]), names_in(t[pos + len(word):])
        if before and after:       # 桌子上面的花瓶
            return {'target': after[-1], 'relation': RELATIONS[word], 'reference': before[-1]}
        if len(before) >= 2:       # 花瓶在桌子上面
            return {'target': before[0], 'relation': RELATIONS[word], 'reference': before[-1]}
    names = names_in(t)
    return {'target': names[-1] if names else None, 'relation': None, 'reference': None}


def unclear(text):
    """The part of the sentence the rules did not understand, '' when they used every word.
    靠近電視機的桌子 -> '靠近',  臥室裡的花瓶 -> '臥室裡',  床邊的花瓶 -> '邊'"""
    t = text.translate(_S2T).lower()
    known = {*NAMES, *NAMES.values(), *RELATIONS, *(w.translate(_S2T) for w in FILLER)}
    rest = re.sub('|'.join(map(re.escape, sorted(known, key=len, reverse=True))), ' ', t)
    rest = ' '.join(re.findall(r'\w+', rest))
    # every object name must have been used: one target, plus one reference if there is a relation
    if not rest and len(names_in(t)) > (2 if parse(text)['relation'] else 1):
        rest = text
    return rest


def why_not_sure(text, err):
    """Why the rules' answer should not be trusted, None when it can be. The robot tells the user this reason."""
    rest = unclear(text)
    return f'聽不懂「{rest}」' if rest else err


def choose(objects, want, max_near=2.5):
    """objects: things with .label, .position, .hits -> (target, reference, error text)"""
    if want['target'] is None:
        return None, None, '聽不懂要找什麼物體'
    tgts = [o for o in objects if o.label == want['target']]
    if not tgts:
        return None, None, f'場景圖裡沒有 {want["target"]}'
    if want['reference'] is None:
        return max(tgts, key=lambda o: o.hits), None, None
    refs = [o for o in objects if o.label == want['reference'] ]
    if not refs:
        return None, None, f'場景圖裡沒有 {want["reference"]}'
    pairs = [(math.dist(r.position[:2], t.position[:2]), r, t) for r in refs for t in tgts if r is not t]
    if not pairs:
        return None, None, f'場景圖裡只有一個 {want["target"]}，沒有別的可以比較'
    rel = want['relation']
    if rel == 'on':
        pairs = [p for p in pairs if is_on(p[2], p[1])]
    elif rel != 'near':
        if all(front_of(r) is None for r in refs):
            return None, None, f'{want["reference"]} 四面都看得到，沒有固定的正面，分不出{WORD[rel]}'
        pairs = [p for p in pairs if side_of(p[2], p[1]) == rel and not is_on(p[2], p[1])]
    if not pairs:
        return None, None, f'{want["reference"]} {WORD[rel]}沒有 {want["target"]}'
    d, ref, tgt = min(pairs, key=lambda p: p[0])
    if d > max_near:
        return None, ref, f'有 {want["target"]}，但離 {want["reference"]} {WORD[rel]}最近的也有 {d:.1f} 米，太遠了'
    return tgt, ref, None
