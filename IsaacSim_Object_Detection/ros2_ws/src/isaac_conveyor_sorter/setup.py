from glob import glob
import os
from setuptools import find_packages, setup

package_name = "isaac_conveyor_sorter"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="npthanh",
    maintainer_email="npthanh@todo.todo",
    description="RT-DETR object detection and conveyor sorter controller for NVIDIA Isaac Sim over ROS 2.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "rt_detr_node = isaac_conveyor_sorter.rt_detr_node:main",
            "sorter_controller = isaac_conveyor_sorter.sorter_controller:main",
        ],
    },
)
