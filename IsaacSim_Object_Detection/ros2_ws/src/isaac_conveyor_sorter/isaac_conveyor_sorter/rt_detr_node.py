import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import RTDETR


def _resolve_default_model() -> str:
    """Resolve models/best.pt relative to both source checkout and colcon install paths."""
    here = Path(__file__).resolve()
    for p in (
        here.parents[4] / "models" / "best.pt",
        here.parents[5] / "models" / "best.pt",
    ):
        if p.is_file():
            return str(p)
    return str(here.parents[4] / "models" / "best.pt")


def msg_to_bgr(msg: Image) -> np.ndarray:
    """Decode ROS 2 Image message into an OpenCV BGR uint8 array."""
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
    enc = msg.encoding.lower()
    if enc == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img[:, :, :3]


def bgr_to_msg(frame: np.ndarray, header) -> Image:
    """Encode an OpenCV BGR array into a ROS 2 Image message preserving timestamp header."""
    arr = np.ascontiguousarray(frame, dtype=np.uint8)
    msg = Image()
    msg.header = header
    msg.height, msg.width = arr.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = arr.shape[1] * 3
    msg.data = arr.tobytes()
    return msg


class RTDETRNode(Node):
    """ROS 2 node running real-time Ultralytics RT-DETR inference on /rgb frames."""

    def __init__(self, model_path: str):
        super().__init__("rtdetr_node")
        self.model_path = model_path
        self.get_logger().info(f"Loading model: {self.model_path}")
        self.model = RTDETR(self.model_path)
        self.last_cls = None
        self._fail_count = 0

        self.create_subscription(Image, "/rgb", self.image_callback, 10)
        self.image_pub = self.create_publisher(Image, "/detection/image", 10)
        self.detection_pub = self.create_publisher(String, "/detection/result", 10)
        self.get_logger().info("RT-DETR node ready")

    def image_callback(self, msg: Image):
        try:
            frame = msg_to_bgr(msg)
        except Exception as exc:
            self.get_logger().warn(f"decode error: {exc}")
            return

        try:
            result = self.model(frame, verbose=False)[0]
        except Exception as exc:
            self._fail_count += 1
            self.get_logger().error(f"Inference failed ({self._fail_count}): {exc}")
            if self._fail_count > 20:
                self.model = RTDETR(self.model_path)
                self._fail_count = 0
            return

        self._fail_count = 0
        boxes = result.boxes
        if len(boxes) > 0:
            idx = int(boxes.conf.argmax())
            x1, y1, x2, y2 = boxes.xyxy[idx].tolist()
            cls_id = int(boxes.cls[idx])
            conf = float(boxes.conf[idx])
            cls_name = str(self.model.names[cls_id]).strip().lower()
            payload = {
                "class": cls_name,
                "class_id": cls_id,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "center": [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
            }
        else:
            payload = {"class": "none", "confidence": 0.0, "bbox": None, "center": None}

        if payload["class"] != self.last_cls:
            self.last_cls = payload["class"]
            self.get_logger().info(f"{payload['class']}: {payload['confidence']:.2f}")

        det_msg = String()
        det_msg.data = json.dumps(payload)
        self.detection_pub.publish(det_msg)

        try:
            self.image_pub.publish(bgr_to_msg(result.plot(), msg.header))
        except Exception as exc:
            self.get_logger().warn(f"plot/publish error: {exc}")


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=_resolve_default_model())
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = RTDETRNode(parsed.model)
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
