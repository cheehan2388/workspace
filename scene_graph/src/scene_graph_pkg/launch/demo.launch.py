#!/usr/bin/env python3
"""The whole demo with one command: home + saved map + scene graph + navigation + a chat window.

  ros2 launch scene_graph_pkg demo.launch.py
  ros2 launch scene_graph_pkg demo.launch.py gui:=false rviz:=false chat:=false

Without Windows Terminal, open a second terminal and run ./tools/mapping.sh chat
"""
import getpass
import glob
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo, RegisterEventHandler,
                            Shutdown)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

SHARE = get_package_share_directory('scene_graph_pkg')
WS = os.path.abspath(os.path.join(SHARE, '..', '..', '..', '..'))         # <ws>/install/scene_graph_pkg/share/scene_graph_pkg
PYTHON = os.path.join(WS, '..', 'scene_graph_env', 'bin', 'python')       # has ultralytics and anthropic


def api_key():
    """ANTHROPIC_API_KEY from .env, only for scene_graph_node. Without it the robot uses the rules only."""
    path = os.path.join(WS, '.env')
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        pairs = [line.strip().removeprefix('export ').split('=', 1) for line in f if '=' in line and line[0] != '#']
    return {k.strip(): v.strip().strip('"\'') for k, v in pairs}


def chat_window():
    """tools/mapping.sh chat in its own Windows Terminal window, on the same ROS domain."""
    wt = glob.glob('/mnt/c/Users/*/AppData/Local/Microsoft/WindowsApps/wt.exe')
    if not wt:
        return LogInfo(msg='對話: 另外開一個終端機，執行 ./tools/mapping.sh chat')
    same = [f'{k}={os.environ[k]}' for k in ('ROS_DOMAIN_ID', 'GZ_PARTITION') if os.environ.get(k)]
    return ExecuteProcess(
        cmd=[wt[0], '-w', 'new', '--title', 'chat', '--suppressApplicationTitle',
             'wsl.exe', '-d', os.environ.get('WSL_DISTRO_NAME', 'Ubuntu'), '-u', getpass.getuser(), '--cd', WS,
             'env', *same, 'bash', './tools/mapping.sh', 'chat'],
        cwd='/mnt/c', condition=IfCondition(LaunchConfiguration('chat')))


def generate_launch_description():
    def node(module, *args, **kw):
        return ExecuteProcess(cmd=[PYTHON, '-m', f'scene_graph_pkg.{module}', '--ros-args', '-p', 'use_sim_time:=true', *args],
                              output='screen', **kw)

    map_yaml = LaunchConfiguration('map')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('chat', default_value='true'),
        DeclareLaunchArgument('map', default_value=os.path.join(WS, 'maps', 'home_map.yaml')),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(SHARE, 'launch', 'sim_home.launch.py')),
            launch_arguments={'gui': LaunchConfiguration('gui'), 'rviz': LaunchConfiguration('rviz'),
                              'slam': 'false', 'map': map_yaml}.items()),
        node('navigator'),
        # YOLO only shows what the camera sees: its detections go to another topic, so the saved graph stays as it is.
        # Two threads at low priority, else it slows the simulator down to a tenth of real time.
        node('object_mapper', '-p', 'rate_hz:=1.0', '-r', '/scene_graph/detections:=/scene_graph/live_detections',
             prefix='nice -n 10', additional_env={'OMP_NUM_THREADS': '2'}),
        node('scene_graph_node', '-p', 'load_existing:=true', '-p', "det_log:=''",
             '-p', ['map_yaml:=', map_yaml], additional_env=api_key()),
        chat_window(),
        # closing the Gazebo window ends everything, so no node is left over for the next demo
        RegisterEventHandler(OnProcessExit(
            on_exit=lambda event, _: [Shutdown(reason='Gazebo closed')] if event.process_name.startswith('gz') else [])),
    ])
