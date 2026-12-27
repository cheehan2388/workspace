"""When is Claude asked, and what do we do with its answer?  No network: the client is a stand-in."""
import json
from types import SimpleNamespace as NS

import pytest

from scene_graph_pkg.core import SceneObject
from scene_graph_pkg.query import unclear

BED = SceneObject(0, 'bed', (4.3, 2.6, 0.27), 0.9, 50)
VASE = SceneObject(2, 'vase', (3.1, 3.2, 0.31), 0.9, 50)


@pytest.mark.parametrize('text', [
    '帮我找到床旁边的花瓶', '去電視機旁邊的桌子', '花瓶在桌子上面', '麻煩幫我找一下電視左邊的花瓶', '带我去沙发那边', '請去馬桶'])
def test_rules_understand_every_word(text):
    assert unclear(text) == ''


@pytest.mark.parametrize('text, word', [
    ('去靠近電視機的桌子', '靠近'), ('臥室裡的花瓶', '臥室'), ('床邊的花瓶', '邊'), ('不要去電視旁邊的桌子', '不要'),
    ('去電視機旁邊的桌子上面的花瓶', '花瓶')])      # three objects: the rules can only use two
def test_rules_missed_something(text, word):
    assert word in unclear(text)


def ask(answer, stop='end_turn'):
    pytest.importorskip('anthropic')
    from scene_graph_pkg.ask_claude import Claude
    reply = NS(stop_reason=stop, content=[NS(type='text', text=answer)], usage=NS(input_tokens=1, output_tokens=1))
    client = NS(beta=NS(messages=NS(create=lambda **_k: reply)))
    messages = [{'role': 'user', 'content': '臥室裡的花瓶'}]
    return Claude(client=client)(messages, [BED, VASE]), messages


def test_the_answer_and_the_conversation():
    a = {'action': 'go', 'target_id': 2, 'relation': 'near', 'reference_id': 0, 'quote': '臥室裡的', 'options': [], 'say': '在床旁邊'}
    answer, messages = ask(json.dumps(a))
    assert answer == a and [m['role'] for m in messages] == ['user', 'assistant']


@pytest.mark.parametrize('answer, stop', [('{"target_id": 2', 'max_tokens'), ('', 'refusal'), ('not json', 'end_turn'),
                                          ('{"target_id": 2}', 'end_turn')])
def test_no_usable_answer(answer, stop):
    with pytest.raises(RuntimeError):
        ask(answer, stop)
