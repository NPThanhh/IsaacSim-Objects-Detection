import json

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String

ANGLES = {"white": 0.0, "green": 45.0, "red": -45.0}  # degrees
JOINT_NAME = "sorter"
MIN_CONF = 0.60
CONFIRM_FRAMES = 3   # consecutive frames with the same class required to confirm
GAP_FRAMES = 5       # consecutive 'none' frames indicating the object has passed
TRAVEL_DELAY = 2.0   # s: travel time from camera to sorter
HOLD_TIME = 15.5     # s: hold diverter angle before returning to 0


class SorterController(Node):
    """Schedules diverter joint commands from RT-DETR detection results."""

    def __init__(self):
        super().__init__("sorter_controller")
        self.target_deg = 0.0
        self.events = []  # list of (execution_time, angle_deg)
        self.candidate, self.count, self.none_count = None, 0, 0
        self.armed = True

        self.create_subscription(String, "/detection/result", self.on_detection, 10)
        self.pub = self.create_publisher(JointState, "/sorter/joint_command", 10)
        self.create_timer(0.05, self.tick)
        self.get_logger().info("Sorter controller started")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_detection(self, msg):
        det = json.loads(msg.data)
        label = det["class"].strip().lower()

        if label == "none" or det["confidence"] < MIN_CONF:
            self.candidate, self.count = None, 0
            self.none_count += 1
            if self.none_count >= GAP_FRAMES:
                self.armed = True
            return

        self.none_count = 0
        if label not in ANGLES or not self.armed:
            self.candidate, self.count = None, 0
            return

        self.count = self.count + 1 if label == self.candidate else 1
        self.candidate = label
        if self.count >= CONFIRM_FRAMES:
            t = self.now() + TRAVEL_DELAY
            self.events += [(t, ANGLES[label]), (t + HOLD_TIME, 0.0)]
            self.events.sort()
            self.armed = False
            self.candidate, self.count = None, 0
            self.get_logger().info(f"{label} -> {ANGLES[label]:.0f} deg in {TRAVEL_DELAY:.1f}s")

    def tick(self):
        now = self.now()
        while self.events and self.events[0][0] <= now:
            self.target_deg = self.events.pop(0)[1]

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [JOINT_NAME]
        msg.position = [self.target_deg]  # target angle in degrees (Isaac Sim OmniGraph expects degrees)
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SorterController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
