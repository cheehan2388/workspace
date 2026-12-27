from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'scene_graph_pkg'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    package_data={package_name: ['robot_rules.md']},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.rviz')),
        (os.path.join('share', package_name, 'sim', 'worlds'), glob('sim/worlds/*')),
    ] + [
        # every model folder under sim/models, keeping sub-folders (meshes/)
        (os.path.join('share', package_name, d), [os.path.join(d, f) for f in files])
        for d, _dirs, files in os.walk('sim/models') if files
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cheehan2388',
    maintainer_email='cheehan2388@users.noreply.github.com',
    description='Scene graph of a simulated home (YOLO + RGB-D) and navigation to an object named in a sentence',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'scene_graph_node = scene_graph_pkg.scene_graph_node:main',
            'object_mapper = scene_graph_pkg.object_mapper:main',
            'navigator = scene_graph_pkg.navigator:main',
        ],
    },
)
