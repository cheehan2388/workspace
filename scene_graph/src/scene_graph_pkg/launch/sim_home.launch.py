#!/usr/bin/env python3
"""Gazebo 家庭場景 + SLAM

  ros2 launch scene_graph_pkg sim_home.launch.py              # 有 Gazebo 視窗
  ros2 launch scene_graph_pkg sim_home.launch.py gui:=false   # 無頭
  ros2 launch scene_graph_pkg sim_home.launch.py rviz:=true
  ros2 launch scene_graph_pkg sim_home.launch.py slam:=false map:=/path/home_map.yaml   # 用存好的地圖，只定位

Topics (ROS): /scan /odom /tf /clock /cmd_vel
              /camera/image  /camera/depth_image  /camera/camera_info
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            SetEnvironmentVariable)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('scene_graph_pkg')
    world = os.path.join(pkg, 'sim', 'worlds', 'home.sdf')
    models = os.path.join(pkg, 'sim', 'models')
    slam_launch = os.path.join(get_package_share_directory('slam_toolbox'), 'launch',
                               'online_async_launch.py')
    sim_time = {'use_sim_time': True}

    def static_tf(x, z, child, pitch=0.0):
        return Node(package='tf2_ros', executable='static_transform_publisher',
                    arguments=['--x', str(x), '--y', '0', '--z', str(z), '--pitch', str(pitch),
                               '--frame-id', 'base_link', '--child-frame-id', child],
                    parameters=[sim_time])

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('slam', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('map', default_value=''),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH',
                               models + os.pathsep + os.environ.get('GZ_SIM_RESOURCE_PATH', '')),

        ExecuteProcess(cmd=['gz', 'sim', '-r', world], output='screen',
                       condition=IfCondition(LaunchConfiguration('gui'))),
        ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', world], output='screen',
                       condition=UnlessCondition(LaunchConfiguration('gui'))),

        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             arguments=[
                 '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                 '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                 '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                 '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                 '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
                 '/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
                 '/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
                 '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
             ],
             parameters=[sim_time]),

        # 數字對應 sim/models/sg_robot/model.sdf 裡的 <pose>
        static_tf(-0.02, 0.11, 'lidar_link'),
        static_tf(0.04, 0.55, 'camera_link', 0.15),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(slam_launch),
            launch_arguments={'use_sim_time': 'true',
                              'slam_params_file': os.path.join(pkg, 'config', 'slam_home.yaml')}.items(),
            condition=IfCondition(LaunchConfiguration('slam'))),

        # slam:=false -> saved map + AMCL
        *[Node(package=pk, executable=ex, name=name, output='screen',
               parameters=[os.path.join(pkg, 'config', 'localize_home.yaml'), *extra],
               condition=UnlessCondition(LaunchConfiguration('slam')))
          for pk, ex, name, extra in (
              ('nav2_map_server', 'map_server', 'map_server', [{'yaml_filename': LaunchConfiguration('map')}]),
              ('nav2_amcl', 'amcl', 'amcl', []),
              ('nav2_lifecycle_manager', 'lifecycle_manager', 'lifecycle_manager', []))],

        Node(package='rviz2', executable='rviz2', parameters=[sim_time],
             arguments=['-d', os.path.join(pkg, 'config', 'mapping.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
