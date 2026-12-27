"""Ask Claude which object is meant - no ROS.  harness.py calls this when the rules in query.py are not sure.

Claude gets robot_rules.md, a text version of the scene graph and the conversation so far. It answers with the id
of one of our objects and its evidence, which check.py computes again. It never gives a position.
Needs `pip install anthropic` and ANTHROPIC_API_KEY (tools/mapping.sh reads it from .env).
"""
import json
import math
import os

from scene_graph_pkg.check import RELATIONS
from scene_graph_pkg.core import is_on, side_of

RULES = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'robot_rules.md')


def preload():
    """Importing the SDK takes seconds while the simulator runs; do it before the first command."""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        pass


def describe(objects, max_near=2.5, robot=None):
    """The scene graph as text."""
    lines = [f'Robot at ({robot[0]:.2f}, {robot[1]:.2f})'] if robot else []
    lines.append('Objects:')
    lines += [f'#{o.id} {o.label} at ({o.position[0]:.2f}, {o.position[1]:.2f}), height {o.position[2]:.2f}' for o in objects]
    pairs = [(math.dist(a.position[:2], b.position[:2]), a, b) for i, a in enumerate(objects) for b in objects[i + 1:]]
    lines.append('Distances (m):')
    lines += [f'#{a.id} {a.label} - #{b.id} {b.label}: {d:.2f}' for d, a, b in sorted(pairs, key=lambda p: p[0])]
    lines.append('Relations:')
    for d, a, b in pairs:
        if d <= max_near:
            for s, o in ((a, b), (b, a)):
                rel = 'on' if is_on(s, o) else None if is_on(o, s) else side_of(s, o)
                if rel:
                    lines.append(f'#{s.id} {s.label} {rel} #{o.id} {o.label}')
    return '\n'.join(lines)


class Claude:
    """One conversation.  claude(messages, objects) -> an answer for check.py; adds the reply to messages."""

    def __init__(self, model='claude-sonnet-4-6', max_near=2.5, robot=None, timeout=20.0, client=None, effort='low'):
        self.model, self.max_near, self.robot, self.timeout, self.client, self.effort = model, max_near, robot, timeout, client, effort
        with open(RULES, encoding='utf-8') as f:
            self.rules = f.read().replace('{max_near}', str(max_near))
        self.calls = self.tokens_in = self.tokens_out = 0

    def __call__(self, messages, objects):
        if not objects:
            raise RuntimeError('場景圖是空的')
        try:
            import anthropic
        except ImportError:
            raise RuntimeError('沒有安裝 anthropic 套件') from None
        ids = [o.id for o in objects]
        one_id = {'anyOf': [{'type': 'integer', 'enum': ids}, {'type': 'null'}]}
        fields = {'action': {'type': 'string', 'enum': ['go', 'ask', 'none']}, 'target_id': one_id,
                  'relation': {'type': 'string', 'enum': RELATIONS}, 'reference_id': one_id, 'quote': {'type': 'string'},
                  'options': {'type': 'array', 'items': {'type': 'integer', 'enum': ids}}, 'say': {'type': 'string'}}
        schema = {'type': 'object', 'additionalProperties': False, 'required': list(fields), 'properties': fields}
        try:
            self.client = self.client or anthropic.Anthropic(timeout=self.timeout, max_retries=1)
            r = self.client.beta.messages.create(
                model=self.model, max_tokens=4000,
                betas=['server-side-fallback-2026-07-01'], fallbacks='default',   # another model answers if this one declines
                system=f'{self.rules}\n# 場景圖\n{describe(objects, self.max_near, self.robot)}',
                thinking={'type': 'adaptive'},
                output_config={'effort': self.effort, 'format': {'type': 'json_schema', 'schema': schema}},
                messages=messages)
        except anthropic.AuthenticationError:
            raise RuntimeError('API key 不能用') from None
        except anthropic.RateLimitError:
            raise RuntimeError('用量到上限了') from None
        except anthropic.APIStatusError as e:
            raise RuntimeError(f'API 錯誤 {e.status_code}: {e.message}') from None
        except anthropic.APIConnectionError:
            raise RuntimeError('連不上網路') from None
        except TypeError as e:       # what the SDK raises when no key is set
            if 'authentication' in str(e):
                raise RuntimeError('沒有設定 ANTHROPIC_API_KEY') from None
            raise
        self.calls += 1
        self.tokens_in += r.usage.input_tokens
        self.tokens_out += r.usage.output_tokens
        if r.stop_reason != 'end_turn':
            raise RuntimeError(f'沒有答案 ({r.stop_reason})')
        try:
            answer = json.loads([b.text for b in r.content if b.type == 'text'][-1])
            answer = {k: answer[k] for k in fields}
        except (IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError('答案格式不對') from None
        messages.append({'role': 'assistant', 'content': r.content})
        return answer
