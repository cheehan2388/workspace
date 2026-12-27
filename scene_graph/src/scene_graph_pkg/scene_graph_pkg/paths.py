"""Where the project folder is (the one with data/, maps/, models/ and src/)."""
import os


def workspace():
    d = os.path.dirname(os.path.realpath(__file__))
    while d != os.path.dirname(d):
        if os.path.isdir(os.path.join(d, 'src', 'scene_graph_pkg')):
            return d
        d = os.path.dirname(d)
    return os.getcwd()
