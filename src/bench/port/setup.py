from glob import glob
from setuptools import find_packages, setup


package_name = "coppelia_ros2_port"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Saulo José",
    maintainer_email="maintainer@example.com",
    description="Initial port of HeDCA-Bench to ROS 2 and CoppeliaSim.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "coppelia_bridge = coppelia_ros2_port.coppelia_bridge:main",
            "simulator = coppelia_ros2_port.simulator_node:main",
            "controller = coppelia_ros2_port.controller_node:main",
            "run_local = coppelia_ros2_port.run_local:main",
        ],
    },
)
