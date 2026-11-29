from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            Node(
                package="isaac_conveyor_sorter",
                executable="rt_detr_node",
                name="rtdetr_node",
                output="screen",
            ),
            Node(
                package="isaac_conveyor_sorter",
                executable="sorter_controller",
                name="sorter_controller",
                output="screen",
            ),
        ]
    )
