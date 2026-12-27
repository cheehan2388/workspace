"""Think -> check -> drive, ask the user, or think again.  No ROS, so it can be tested without a robot.

  sentence -> rules (query.py), Claude (ask_claude.py) only if the rules are not sure
           -> check.py -> OK      drive
                          WRONG   back to Claude with the reason       at most MAX_THINK times in a row
                          MANY    ask the user which one, think again  at most MAX_ASK times
                          UNSURE  ask the user yes or no
"""
import math
import re
import time

from scene_graph_pkg import query
from scene_graph_pkg.check import MANY, MEANS, OK, WRONG, check, only_a_name
from scene_graph_pkg.core import is_on, side_of

MAX_THINK, MAX_ASK, MAX_OPTIONS = 3, 2, 5
ZH = {'bed': '床', 'vase': '花瓶', 'couch': '沙發', 'dining table': '桌子', 'tv': '電視', 'refrigerator': '冰箱', 'toilet': '馬桶'}
UNIT = {'bed': '張', 'couch': '張', 'dining table': '張', 'tv': '台', 'refrigerator': '台'}
END = r'[的了啊呀喔哦吧啦。，！!. ]*'
STOP = re.compile(r'(請|请|快|快點|快点|馬上|马上|現在|现在|給我|给我|車子|车子)*'
                  r'(停|停下|停下來|停下来|停止|停車|停车|停一下|不要動|不要动|別動|别动|不要走|stop)' + END, re.I)
CANCEL = re.compile(r'(不要|不去|不用|算|取消|都不是|都不要|cancel)' + END, re.I)
YES = re.compile(r'(對|对|是|好|嗯|可以|沒錯|没错|去|1|yes|y|ok)' + END, re.I)
NO = re.compile(r'(不是|不對|不对|不|錯|错|2|no|n)' + END, re.I)
GO = re.compile(r'(算了|不要了|還是|还是|改|那|就|我要|我想|幫我|帮我|，|,|\s)*(去|到|找)(?!.*[的邊边旁裡里]$)')     # 「還是去冰箱好了」
NUMBER = re.compile(r'[選选第]?([1-5一二三四五])[個个號号張张台]?' + END)


def place(o, objects):
    """桌子上的花瓶, 電視左邊的花瓶: an object in words, from the scene graph (not from Claude)."""
    name = ZH.get(o.label, o.label)
    if sum(b.label == o.label for b in objects) == 1:
        return name
    for b in objects:
        if b is not o and is_on(o, b):
            return f'{ZH.get(b.label, b.label)}上的{name}'
    refs = [b for b in objects if sum(c.label == b.label for c in objects) == 1]
    if not refs:
        return f'{name} #{o.id}'
    b = min(refs, key=lambda b: math.dist(b.position[:2], o.position[:2]))
    near = math.dist(b.position[:2], o.position[:2]) <= 2.5
    return f'{ZH.get(b.label, b.label)}{MEANS.get(side_of(o, b), "旁邊") if near else "那一邊"}的{name}'


def number(text):
    """第二個 -> 2, None when the answer is not just a number"""
    m = NUMBER.fullmatch(text.strip())
    return '一二三四五'.find(m[1]) + 1 or int(m[1]) if m else None


class NewCommand(Exception):
    """The user did not answer the question but wants to go somewhere else."""


def run(text, *args, **kw):
    """See talk_it_over.  「去桌子」, which one? 「去冰箱好了」 starts again with the new sentence."""
    while True:
        try:
            return talk_it_over(text, *args, **kw)
        except NewCommand as e:
            text = str(e)


def talk_it_over(text, objects, ask_user, say, robot=None, claude=None, max_near=2.5):
    """-> (target or None, reference or None, why)
    ask_user(question, options)  the user's words, None when nobody answers
    say(who, text)               shows every step
    robot                        (x, y) on the map, None = not known
    claude(messages, objects)    an answer for check.py; RuntimeError when it can't be used"""
    ids = {o.id: o for o in objects}
    said, news, talk = [text], [f'使用者說：{text}'], []        # news = what Claude has not heard yet
    options, refused, thinks, asks = [], set(), 0, 0

    def ask(question, opts, yes_no=False):
        """-> (the object the user picked or None, reason to give up or None)"""
        nonlocal asks, thinks
        if asks == MAX_ASK:
            return None, '還是不清楚，不去了'
        asks, thinks = asks + 1, 0
        names = ['對', '不是'] if yes_no else [place(o, objects) for o in opts] if len(opts) <= MAX_OPTIONS else []
        reply = ask_user(question, names)
        if reply is None:
            return None, '沒有回答，不去了'
        reply = reply.strip()
        if CANCEL.fullmatch(reply):
            return None, '好，不去了'
        if yes_no and YES.fullmatch(reply):
            return opts[0], None
        if yes_no and NO.fullmatch(reply):
            refused.add(opts[0].id)
        k = number(reply) if names and not yes_no else None
        if k and k <= len(opts):
            return opts[k - 1], None
        other = query.parse(reply)['target']
        rest = re.sub('好了?$', '', GO.sub('', reply))
        if other and GO.match(reply) and other not in {o.label for o in opts} and only_a_name(rest, other):
            raise NewCommand(f'去{rest}')
        said.append(reply)
        news.append(f'機器人問：{question} ' + ' '.join(f'({place(o, objects)} = #{o.id})' for o in opts) + f'\n使用者回答：{reply}')
        return None, None

    # the free rules first; their answer has to pass the same check
    want = query.parse(text)
    guess, ref, err = query.choose(objects, want, max_near)
    doubt, a = query.why_not_sure(text, err), None
    if doubt:
        say('規則', doubt)
    else:
        a = {'action': 'go', 'target_id': guess.id, 'relation': want['relation'] or 'only_one', 'quote': text,
             'reference_id': ref.id if ref else None}
        say('規則', place(guess, objects))

    while True:
        if a is None:
            if thinks == MAX_THINK:
                return None, None, '還是不清楚，不去了'
            try:
                if claude is None:
                    raise RuntimeError('沒有開')
                talk.append({'role': 'user', 'content': '\n'.join(news)})
                news, thinks, t0 = [], thinks + 1, time.time()
                a = claude(talk, objects)
                t = ids.get(a['target_id'])
                if a['relation'] == 'only_one' and t and sum(o.label == t.label for o in objects) > 1:
                    a = {**a, 'relation': 'other'}      # there are more of them: something in the words made it choose
                say('Claude', (f'{place(t, objects)}，因為你說「{a["quote"]}」。{a["say"]}' if a['action'] == 'go' and t else
                               '要問清楚' if a['action'] == 'ask' else '不去') + f' ({time.time() - t0:.1f} 秒)')
            except RuntimeError as e:         # no key, no network: the user decides, the robot does not guess
                say('注意', f'問不到 Claude（{e}）')
                if not options and not guess:
                    return None, None, doubt
                picked, stop = (ask('請回答號碼，要哪一個？', options) if options else
                                ask(f'是{place(guess, objects)}嗎？', [guess], yes_no=True))
                if picked or stop:
                    return picked, None, stop or ''
                guess = guess if options else None
                continue

        verdict, why, fit = check(a, said, objects, robot, max_near)
        if a['action'] == 'go' and a['target_id'] in refused:
            verdict, why = WRONG, '使用者說不是這一個'
        say('檢查', ('退回：' if verdict == WRONG else '') + (why or '通過'))
        if verdict == WRONG:
            news.append(f'check.py 退回：{why}')
            a = None
            continue
        if a['action'] == 'none':
            return None, None, a['say']
        if a['action'] == 'go' and verdict == OK:
            t = ids[a['target_id']]
            if a['relation'] == 'any' and robot:
                t = min([o for o in options if o in fit] or fit, key=lambda o: math.dist(o.position[:2], robot))
            return t, ids.get(a['reference_id']), ''

        t = ids.get(a['target_id'])
        if a['action'] == 'ask':
            options = [ids[i] for i in dict.fromkeys(a['options']) if i in ids]
            picked, stop = ask(a['say'], options)
        elif verdict == MANY:
            options, unit = fit, UNIT.get(t.label, '個')
            picked, stop = ask(f'有 {len(fit)} {unit}{ZH.get(t.label, t.label)}，要哪一{unit}？', options)
        else:
            picked, stop = ask(f'是{place(t, objects)}嗎？', [t], yes_no=True)
        if picked or stop:
            return picked, None, stop or ''
        a = None
