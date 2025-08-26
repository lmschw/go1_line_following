import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import threading
import time

from rclpy.qos import qos_profile_sensor_data

class ZebraCrossingEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # 初始化 ROS2
        rclpy.init(args=None)
        self.node = rclpy.create_node('zebra_crossing_env_ros')

        self.bridge = CvBridge()
        self.image = None
        self.image_lock = threading.Lock()
        self.image_received = threading.Event()

        self.node.create_subscription(
            Image, '/go1/rgb/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        self.cmd_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)

        self.observation_space = spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(3)  # 0: 前进, 1: 左转, 2: 右转

        self.max_steps = 100
        self.current_step = 0

        # 创建图像显示窗口
        cv2.namedWindow("ZebraCrossing Observation", cv2.WINDOW_NORMAL)

    def image_callback(self, msg):
        with self.image_lock:
            self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.image_received.set()

    def _get_image(self):
        self.image_received.clear()
        while not self.image_received.is_set():
            rclpy.spin_once(self.node, timeout_sec=0.1)
        with self.image_lock:
            img = self.image.copy()
        img = cv2.resize(img, (84, 84)).astype(np.uint8)
        cv2.imshow("ZebraCrossing Observation", img)
        cv2.waitKey(1)
        return img

    def _send_action(self, action):
        twist = Twist()
        if action == 0:
            twist.linear.x = 0.2
        elif action == 1:
            twist.angular.z = 0.5
        elif action == 2:
            twist.angular.z = -0.5
        self.cmd_pub.publish(twist)
        time.sleep(0.5)

    def _compute_reward(self, obs):
        hsv = cv2.cvtColor(obs, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))

        green_ratio = np.sum(green_mask > 0) / green_mask.size

        reward = green_ratio
        M = cv2.moments(green_mask)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            if 40 <= cy <= 83 and 30 <= cx <= 53:
                reward += cy * 2 / 83
                reward = reward * 0.33
            if 80 <= cy <= 84 and 30 <= cx <= 53:
                reward += 20
        if reward < 0.05:
            reward -= 0.1
        print(f"[STEP {self.current_step}] reward = {reward:.3f}")
        return reward

    def _check_done(self, obs):
        hsv = cv2.cvtColor(obs, cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))
        M = cv2.moments(green_mask)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            if 70 <= cy <= 84 and 28 <= cx <= 56:
                return True
        return self.current_step >= self.max_steps

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        obs = self._get_image()
        return obs, {}

    def step(self, action):
        self._send_action(action)
        obs = self._get_image()
        reward = self._compute_reward(obs)
        done = self._check_done(obs)
        self.current_step += 1
        return obs, reward, done, False, {}

    def close(self):
        # 停止动作
        from geometry_msgs.msg import Twist
        twist = Twist()  # 所有字段为 0
        self.cmd_pub.publish(twist)
        time.sleep(0.2)  # 给时间让机器人停住

        self.node.destroy_node()
        rclpy.shutdown()

