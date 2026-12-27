"""When does the robot drive, ask back, or stay?  No network: Claude's answers are written here."""
import pytest

from scene_graph_pkg import harness
from scene_graph_pkg.check import MANY, OK, UNSURE, WRONG, check
from scene_graph_pkg.core import SceneObject

WEST = [-0.6, 0.0, 0.6]            # seen from the +x side: that side is the front
TV = SceneObject(9, 'tv', (-5.7, 2.4, 0.8), 0.9, 700, views=WEST)
LEFT = SceneObject(10, 'vase', (-5.6, 1.3, 0.3), 0.9, 690, views=WEST)
RIGHT = SceneObject(12, 'vase', (-5.6, 3.7, 0.4), 0.9, 310, views=WEST)
BED = SceneObject(0, 'bed', (4.3, 2.6, 0.3), 0.9, 800, views=WEST)
BEDSIDE = SceneObject(2, 'vase', (3.1, 3.2, 0.3), 0.9, 450, views=WEST)
HOME = [BED, BEDSIDE, TV, LEFT, RIGHT]


def go(target, relation, ref, quote):
    return {'action': 'go', 'target_id': target, 'relation': relation, 'reference_id': ref, 'quote': quote, 'options': [], 'say': ''}


def ask_which(*ids):
    return {'action': 'ask', 'target_id': None, 'relation': 'other', 'reference_id': None, 'quote': '', 'options': list(ids), 'say': '哪一個？'}


def talk(text, replies=(), claude=(), robot=(0, 0)):
    """-> (id of the target or None, questions asked, messages Claude saw)"""
    replies, claude, asked, seen = list(replies), list(claude), [], []

    def user(question, options):
        asked.append((question, options))
        return replies.pop(0) if replies else None

    def think(messages, _objects):
        seen.append(messages[-1]['content'])
        if not claude:
            raise RuntimeError('test')
        return claude.pop(0)
    target, _ref, _why = harness.run(text, HOME, user, lambda *_: None, robot, think)
    return target.id if target else None, asked, seen


@pytest.mark.parametrize('said, answer, verdict', [
    ('床那邊的', go(2, 'near', 0, '床那邊的'), OK),
    ('去花瓶', go(2, 'only_one', None, '花瓶'), MANY),
    ('去花瓶', go(2, 'closest_to', 0, '花瓶'), MANY),              # the words do not say "near the bed"
    ('電視旁邊的', go(10, 'near', 9, '電視旁邊的'), MANY),
    ('比較高的花瓶', go(2, 'other', None, '比較高的花瓶'), UNSURE),
    ('沒有電視的花瓶', go(10, 'near', 9, '沒有電視的花瓶'), UNSURE),
    ('右邊那個', go(10, 'left_of', 9, '右邊那個'), WRONG),          # true for #10, but not what the user said
    ('電視的', go(10, 'left_of', 9, '電視的'), WRONG),
    ('去花瓶', go(10, 'any', None, '花瓶'), WRONG),                # nobody said 都可以
    ('床那邊的', go(10, 'near', 9, '床那邊的'), WRONG),             # compared with the wrong object
    ('床那邊的', go(10, 'near', 0, '床那邊的'), WRONG),             # not near the bed
    ('床那邊的', go(2, 'near', 0, '臥室的'), WRONG),                # not the user's words
    ('床那邊的', go(99, 'near', 0, '床那邊的'), WRONG),
    ('去花瓶', ask_which(2), WRONG),
    ('去花瓶', ask_which(2, 10), OK)])
def test_check(said, answer, verdict):
    assert check(answer, [said], HOME, (0, 0))[0] == verdict


def test_clear_sentence_needs_no_question_and_no_claude():
    assert talk('床旁邊的花瓶') == (2, [], [])


def test_several_fit_ask_and_answer_with_a_number():
    target, asked, seen = talk('去花瓶', ['第二個'])
    assert target == 10 and len(asked) == 1 and len(asked[0][1]) == 3 and not seen


def test_answer_in_words_goes_to_claude():
    target, asked, seen = talk('去花瓶', ['床那邊的'], [go(2, 'near', 0, '床那邊的')])
    assert target == 2 and len(asked) == 1 and '床那邊的' in seen[0] and '#10' in seen[0]


def test_wrong_answer_goes_back_with_the_reason():
    target, _asked, seen = talk('臥室裡的花瓶', [], [go(10, 'near', 0, '臥室裡的'), go(2, 'near', 0, '臥室裡的')])
    assert target == 2 and '退回' in seen[1]


def test_limits():
    wrong = go(10, 'near', 0, '臥室裡的')
    assert talk('臥室裡的花瓶', [], [wrong] * 9)[0] is None                      # at most 3 tries
    target, asked, _seen = talk('去花瓶', ['嗯'] * 9, [ask_which(2, 10)] * 9)
    assert target is None and len(asked) == 2                                  # at most 2 questions


@pytest.mark.parametrize('replies', [[], ['不要了'], ['算了']])
def test_no_answer_or_cancel(replies):
    assert talk('去花瓶', replies)[0] is None


def test_confirm_what_cannot_be_computed():
    high = go(2, 'other', None, '比較高的')
    assert talk('比較高的花瓶', ['對'], [high])[0] == 2
    target, _asked, _seen = talk('比較高的花瓶', ['不是', '3'], [high, high, ask_which(2, 10, 12)])
    assert target == 12                                                        # #2 is not offered again as the answer


def test_whatever_means_nearest_to_the_robot():
    whatever = go(2, 'any', None, '都可以')
    assert talk('去花瓶', ['都可以'], [whatever], robot=(-3, 3.5))[0] == 12
    assert talk('去花瓶', ['都可以'], [whatever], robot=(3, 0))[0] == 2


def test_choice_that_cannot_be_computed_is_a_yes_or_no_question():
    target, asked, _seen = talk('去花瓶', ['好看的那個', '對'], [go(2, 'only_one', None, '好看的那個')])
    assert target == 2 and asked[1][1] == ['對', '不是']
    assert talk('去花瓶', ['不是電視旁邊的', '對'], [go(2, 'left_of', 0, '不是電視旁邊的')])[0] == 2


@pytest.mark.parametrize('reply, target', [('去電視好了', 9), ('算了去床', 0), ('還是去床吧', 0)])
def test_change_of_mind_is_a_new_command(reply, target):
    assert talk('去花瓶', [reply]) == (target, talk('去花瓶', [reply])[1], [])


@pytest.mark.parametrize('reply', ['去床那邊的', '床那邊的', '去床旁邊', '到床那裡'])
def test_answer_that_names_a_place_is_not_a_new_command(reply):
    target, _asked, seen = talk('去花瓶', [reply], [go(2, 'near', 0, '床')])
    assert target == 2 and len(seen) == 1


def test_without_claude_the_user_decides():
    assert talk('去靠近床的花瓶', ['不是'])[0] is None       # the rules' guess is wrong: it does not drive there
    assert talk('去花瓶', ['床那邊的', '1'])[0] == 2


@pytest.mark.parametrize('text, stop', [('停', 1), ('停下來！', 1), ('請停車', 1), ('不要動', 1), ('stop', 1), ('去停車場', 0), ('不要去床', 0)])
def test_stop_words(text, stop):
    assert bool(harness.STOP.fullmatch(text)) == bool(stop)
