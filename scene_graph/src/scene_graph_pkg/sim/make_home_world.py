#!/usr/bin/env python3
"""Generate sim/worlds/home.sdf (+ home_objects.json ground truth).

12 m x 9 m apartment, world origin = robot spawn (so the SLAM map frame lines up
with world coordinates and the scene graph can be scored against ground truth).

     y
     ^   living room          |  study / bedroom
 4.5 +------------------------+-----------------------+
     | bookshelf              |  office    bed        |
     | TV  coffee  sofa       |  chair                |
     |                        |          +------------+ y=0.5 (x 3..6)
   0 |        dining   door-> R (0,0)    |  bathroom  |
     | fridge  chairs+table   |  chair   |  toilet    |
-4.5 +------------------------+----------+------------+ -> x
    -6                        0         3.5           6
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FUEL = 'https://fuel.gazebosim.org/1.0'

WALL_H = 2.0
WALL_T = 0.1

# (name, x1, y1, x2, y2) wall centre-line segments, axis aligned
WALLS = [
    ('outer_s', -6, -4.5, 6, -4.5), ('outer_n', -6, 4.5, 6, 4.5),
    ('outer_w', -6, -4.5, -6, 4.5), ('outer_e', 6, -4.5, 6, 4.5),
    ('mid_s', 0, -4.5, 0, -1.0), ('mid_n', 0, 1.0, 0, 4.5),          # 2 m doorway at x=0
    ('bed_s', 3.0, 0.5, 6, 0.5),                                       # bedroom / bathroom split
    ('bath_w', 3.5, -4.5, 3.5, -1.5),                                  # bathroom door y -1.5..0.5
]

# Classes our own YOLO is trained on (index = YOLO class id; Gazebo label = index + 1,
# 0 = background). Chairs are deliberately NOT a class: they stay in the scene unlabelled.
CLASSES = ['bed', 'couch', 'dining table', 'refrigerator', 'toilet', 'tv', 'vase']

# (instance name, model, label, x, y, z, yaw)
#   model: 'Owner/models/Name' on Gazebo Fuel, or 'model://name' in sim/models
#   label: one of CLASSES, or '' = not detected and not scored
FURNITURE = [
    ('tv_stand', 'OpenRobotics/models/TVStand', '', -5.6, 2.5, 0.0, math.pi / 2),
    ('tv', 'makerspet/models/tv_65in', 'tv', -5.6, 2.5, 0.87, 0.0),
    ('coffee_table', 'OpenRobotics/models/CoffeeTable', 'dining table', -3.9, 2.5, 0.0, 0.0),
    ('sofa', 'OpenRobotics/models/Sofa', 'couch', -2.2, 2.5, 0.0, math.pi / 2),
    ('bookshelf', 'OpenRobotics/models/Bookshelf', '', -3.0, 4.2, 0.0, 0.0),
    ('dining_table', 'OpenRobotics/models/Table', 'dining table', -3.0, -2.5, 0.0, 0.0),
    ('dining_chair_1', 'OpenRobotics/models/Dining Chair', '', -3.0, -1.6, 0.0, math.pi),
    ('dining_chair_2', 'OpenRobotics/models/Dining Chair', '', -3.0, -3.4, 0.0, 0.0),
    ('fridge', 'OpenRobotics/models/Refrigerator', 'refrigerator', -5.5, -4.0, 0.0, math.pi / 2),
    ('office_chair', 'OpenRobotics/models/OfficeChairBlack', '', 1.3, 3.7, 0.0, 0.0),
    ('bed', 'OpenRobotics/models/Bed', 'bed', 4.7, 3.1, 0.0, 0.0),
    ('wood_chair', 'OpenRobotics/models/Chair', '', 1.2, -3.6, 0.0, math.pi / 2),
    ('toilet', 'OpenRobotics/models/Toilet', 'toilet', 5.4, -3.9, 0.0, math.pi),
    # identical vases: only their surroundings tell them apart
    ('vase_tv_left', 'model://vase_blue_flowers', 'vase', -5.55, 1.35, 0.0, 0.0),
    ('vase_tv_right', 'model://vase_blue_flowers', 'vase', -5.55, 3.65, 0.0, 0.0),
    ('vase_bed', 'model://vase_blue_flowers', 'vase', 3.1, 3.2, 0.0, 0.0),
    ('vase_table', 'model://vase_blue_flowers', 'vase', -3.9, 2.5, 0.37, 0.0),   # on the coffee table
]


def wall_sdf(name, x1, y1, x2, y2, rgb=(0.85, 0.83, 0.78)):
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    length = math.hypot(x2 - x1, y2 - y1) + WALL_T
    yaw = math.atan2(y2 - y1, x2 - x1)
    geom = f'<box><size>{length:.3f} {WALL_T} {WALL_H}</size></box>'
    c = '{:.3f} {:.3f} {:.3f} 1'.format(*rgb)
    return f'''
    <model name="wall_{name}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {WALL_H / 2} 0 0 {yaw:.4f}</pose>
      <link name="link">
        <collision name="c"><geometry>{geom}</geometry></collision>
        <visual name="v"><geometry>{geom}</geometry>
          <material><ambient>{c}</ambient><diffuse>{c}</diffuse></material>
        </visual>
      </link>
    </model>'''


def furniture_sdf(name, model, label, x, y, z, yaw):
    uri = model if model.startswith('model://') else f'{FUEL}/{model.replace(" ", "%20")}'
    plugin = ''
    if label:  # read only by segmentation cameras (dataset capture)
        plugin = ('\n      <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                  f'<label>{CLASSES.index(label) + 1}</label></plugin>')
    return f'''
    <include>
      <name>{name}</name>
      <uri>{uri}</uri>
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>{plugin}
    </include>'''


def world_sdf(walls, furniture, extra='', name='home', wall_rgb=(0.85, 0.83, 0.78),
              floor_rgb=(0.55, 0.45, 0.35), ambient=0.6, sun=0.9, sun_dir=(-0.3, 0.2, -0.9),
              physics='<max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor>'):
    floor = '{:.3f} {:.3f} {:.3f} 1'.format(*floor_rgb)
    sun = min(sun, 1.0)  # SDF rejects colours above 1 and then the whole world fails to load
    parts = [f'''<?xml version="1.0"?>
<sdf version="1.8">
  <!-- 自動產生 (sim/make_home_world.py)，不要手改 -->
  <world name="{name}">
    <physics name="step" type="ignored">{physics}</physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <scene>
      <ambient>{ambient:.2f} {ambient:.2f} {ambient:.2f} 1</ambient>
      <background>0.7 0.8 0.9 1</background>
      <shadows>false</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>{sun:.2f} {sun:.2f} {sun:.2f} 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>{sun_dir[0]:.2f} {sun_dir[1]:.2f} {sun_dir[2]:.2f}</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>30 30</size></plane></geometry>
          <material><ambient>{floor}</ambient><diffuse>{floor}</diffuse></material>
        </visual>
      </link>
    </model>''']
    parts += [wall_sdf(*w, rgb=wall_rgb) for w in walls]
    parts += [furniture_sdf(*f) for f in furniture]
    parts.append(extra + '\n  </world>\n</sdf>\n')
    return '\n'.join(parts)


ROBOT = '''
    <include>
      <uri>model://sg_robot</uri>
      <name>sg_robot</name>
      <pose>0 0 0.01 0 0 0</pose>
    </include>'''


def main():
    os.makedirs(os.path.join(HERE, 'worlds'), exist_ok=True)
    with open(os.path.join(HERE, 'worlds', 'home.sdf'), 'w', encoding='utf-8') as f:
        f.write(world_sdf(WALLS, FURNITURE, ROBOT))
    gt = [{'name': n, 'label': lab, 'x': x, 'y': y} for n, _m, lab, x, y, _z, _yaw in FURNITURE if lab]
    with open(os.path.join(HERE, 'worlds', 'home_objects.json'), 'w', encoding='utf-8') as f:
        json.dump(gt, f, ensure_ascii=False, indent=2)
    print('wrote worlds/home.sdf and worlds/home_objects.json')


if __name__ == '__main__':
    main()
