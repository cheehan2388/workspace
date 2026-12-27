#!/usr/bin/env python3
"""Talk to the robot.
  python3 tools/find.py 帮我找到床旁边的花瓶 [--timeout 300]     # one command, ends when the robot is there
  python3 tools/find.py                                       # keep talking (Ctrl-C to leave)
  -v   also show how it decided: the rules, Claude, check.py
"""
import argparse
import json
import queue
import readline
import sys
import termios
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='*')
    ap.add_argument('--timeout', type=float, default=300)
    ap.add_argument('-v', action='store_true')
    a = ap.parse_args()
    once, typed, inbox = ' '.join(a.text), queue.Queue(), queue.Queue()
    rclpy.init()
    n = rclpy.create_node('find_cli')
    for topic in ('dialog', 'nav_status', 'query_result'):
        n.create_subscription(String, f'/scene_graph/{topic}', lambda m, k=topic: inbox.put((k, json.loads(m.data))), 50)
    pub = n.create_publisher(String, '/scene_graph/query', 10)
    t0, told = time.time(), False
    while pub.get_subscription_count() == 0:
        rclpy.spin_once(n, timeout_sec=0.1)
        if once and time.time() - t0 > 10:
            sys.exit('scene_graph_node 沒有在跑，先開 ./tools/mapping.sh demo')
        if not told and time.time() - t0 > 2:
            told = True
            print('waiting for scene_graph_node ...', flush=True)

    tty = sys.stdin.isatty() and sys.stdout.isatty()
    sys.stdin.reconfigure(errors='ignore')

    def show(text):
        """Print above the line that is being typed."""
        print(f'\r\033[K{text}\n> {readline.get_line_buffer()}' if tty else text, end='' if tty else '\n', flush=True)

    def read():
        """input() uses readline: backspace removes a whole Chinese character, not one byte of it."""
        try:
            while True:
                typed.put(input('> ' if tty else '').strip())
        except EOFError:
            if tty:
                typed.put(None)     # Ctrl-D
    if once:
        typed.put(once)
    threading.Thread(target=read, daemon=True).start()

    t0 = seen = time.time()
    while not once or time.time() - t0 < a.timeout:
        rclpy.spin_once(n, timeout_sec=0.05)
        if pub.get_subscription_count():
            seen = time.time()
        elif time.time() - seen > 5:        # the demo was closed
            return
        while not typed.empty():
            text = typed.get()
            if text is None:
                return
            if text:
                pub.publish(String(data=text))
        while not inbox.empty():
            kind, m = inbox.get()
            if kind == 'dialog':
                if m['who'] == '車':
                    show('\n'.join([m['text'], *(f'  {i}. {o}' for i, o in enumerate(m.get('options', []), 1))]))
                elif a.v and m['who'] != '你':
                    show(f'  [{m["who"]}] {m["text"]}')
            elif kind == 'query_result':
                if once and 'error' in m:
                    sys.exit(1)
            elif m['state'] == 'arrived':
                show('到了')
                if once:
                    return
            elif m['state'] == 'failed':
                show('過不去')
                if once:
                    sys.exit(1)
            elif m['state'] == 'stopped' and once:
                sys.exit(1)
    sys.exit('逾時')


if __name__ == '__main__':
    before = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    try:
        main()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if before:                  # leave the terminal as it was
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, before)
            print('\r\033[K', end='', flush=True)
