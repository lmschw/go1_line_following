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
import pty
import os
import subprocess
import select

from gazebo_msgs.srv import SetEntityState
from gazebo_msgs.msg import EntityState

from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data

from scipy.spatial.transform import Rotation as R
from gazebo_msgs.srv import GetEntityState
import math
import subprocess

class ZebraCrossingEnv(gym.Env):
    def __init__(self, save_dir='images'):
        super().__init__()

        # 初始化 ROS2
        rclpy.init(args=None)
        self.node = rclpy.create_node('zebra_crossing_env')

        # 启动 junior_ctrl 进程（伪终端）
        self.master_fd, slave_fd = pty.openpty()
        self.junior_proc = subprocess.Popen(
            ['ros2', 'run', 'unitree_guide2', 'junior_ctrl'],
            stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, close_fds=True
        )
        os.close(slave_fd)  # 父进程不需要 slave 端
        self.node.get_logger().info("等待 junior_ctrl 启动……")
        # time.sleep(5)

        # 订阅保留（可用 sensor_data QoS）
        from rclpy.qos import qos_profile_sensor_data
        self.bridge = CvBridge()
        self.image = None
        self.image_lock = threading.Lock()
        self.image_received = threading.Event()
        self.node.create_subscription(
            Image, '/go1/rgb/image_raw',
            self.image_callback,
            qos_profile_sensor_data
        )

        cv2.namedWindow("ZebraCrossing Observation", cv2.WINDOW_NORMAL)

        # self.node.create_subscription(
        #     Image,
        #     '/go1/rgb/image_raw',
        #     self.image_callback,
        #     10
        # )

        # 运动指令发布器
        self.cmd_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)

        # Gazebo 重置服务客户端
        self.reset_client = self.node.create_client(SetEntityState, '/demo/set_entity_state')

        # Gym 空间
        self.observation_space = spaces.Box(low=0, high=255, shape=(84, 84, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(3)  # 0: 前进, 1: 左转, 2: 右转

        self.max_steps = 100
        self.current_step = 0

        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.fallen_count = 0

        self.last_cy = 0

        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.executor_thread.start()

    def _gui_loop(self):
        cv2.namedWindow("ZebraCrossing Observation", cv2.WINDOW_NORMAL)
        while not self.shutdown_gui.is_set():
            img = None
            with self.image_lock:
                img = self.image.copy() if self.image is not None else None

            if img is not None:
                img = cv2.resize(img, (84, 84))
                cv2.imshow("ZebraCrossing Observation", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.shutdown_gui.set()
                break

        cv2.destroyAllWindows()

    @staticmethod
    def euler_from_quaternion(quat):
        # ROS 四元数格式 [x, y, z, w]
        r = R.from_quat([quat[0], quat[1], quat[2], quat[3]])
        roll, pitch, yaw = r.as_euler('xyz', degrees=False)
        return roll, pitch, yaw

    def image_callback(self, msg):
        """ROS 回调，把最新一帧写到 self.image 并 set 事件"""
        with self.image_lock:
            self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.image_received.set()


    def _get_image(self):
        # 1) 清除旧标志，保证等到“下一帧”
        self.image_received.clear()

        # 2) 主动拉取直到回调 set 了事件
        while not self.image_received.is_set():
            rclpy.spin_once(self.node, timeout_sec=0.1)

        # 3) 拷贝、resize
        with self.image_lock:
            img = self.image.copy()
        img = cv2.resize(img, (84, 84)).astype(np.uint8)

        cv2.circle(img, center=(0, 80), radius=2, color=(0, 0, 255), thickness=-1)

        # 4) 显示并处理 GUI 事件
        cv2.imshow("ZebraCrossing Observation", img)
        cv2.waitKey(1)

        return img

    def _send_action(self, action):
        twist = Twist()
        if action == 0:  # 前进
            twist.linear.x = 0.2
        elif action == 1:  # 左转
            twist.angular.z = 0.5
        elif action == 2:  # 右转
            twist.angular.z = -0.5
        self.cmd_pub.publish(twist)
        time.sleep(0.5)

    def _compute_reward(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY)
        # 黑色区域阈值：像素值小于某个阈值（例如 50）
        black_mask = cv2.inRange(gray, 0, 50)

        # 黑色像素比例（整张图）
        black_ratio = np.sum(black_mask > 0) / black_mask.size
        reward = black_ratio * 30  # 或者乘一个系数，例如 reward = black_ratio * 2

        # 计算黑线质心（用于中心引导）
        M = cv2.moments(black_mask)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            # 奖励靠近图像底部中心的线段（可根据实际位置调整区域）
            if 30 <= cx <= 53:
                reward += 0.5  # 额外奖励
                if cy > self.last_cy:
                    reward += 0.5

            elif 80 <= cy <= 84 and 30 <= cx <= 53:
                reward = 20

        else:
            reward -= 0.2  # 没检测到黑线，惩罚
            cy = 0

        self.last_cy = cy




        print(f"[STEP {self.current_step}] reward = {reward:.3f}")
        return reward

    def _check_done(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY)
        black_mask = cv2.inRange(gray, 0, 50)
        M = cv2.moments(black_mask)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            if 80 <= cy <= 84 and 30 <= cx <= 53:

                print(f"[DONE] Black center at ({cx}, {cy}) → Success")
                return True
        return self.current_step >= self.max_steps

    # def _compute_reward(self, obs):
    #     hsv = cv2.cvtColor(obs, cv2.COLOR_BGR2HSV)
    #     green_mask = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))
    #
    #     green_ratio = np.sum(green_mask > 0) / green_mask.size
    #
    #     reward = green_ratio
    #     M = cv2.moments(green_mask)
    #     if M['m00'] != 0:
    #         cx = int(M['m10'] / M['m00'])
    #         cy = int(M['m01'] / M['m00'])
    #         if 40 <= cy <= 83 and 30 <= cx <= 53:
    #             reward += (cy*2 / 83)
    #             reward = reward * 0.33
    #         if 80 <= cy <= 84 and 30 <= cx <= 53:
    #             reward += 20
    #     if reward < 0.05:
    #         reward -= 0.1
    #     print(f"[STEP {self.current_step}] reward = {reward:.3f}")
    #     return reward
    #
    # def _check_done(self, obs):
    #     hsv = cv2.cvtColor(obs, cv2.COLOR_BGR2HSV)
    #     green_mask = cv2.inRange(hsv, (40, 50, 50), (80, 255, 255))
    #     M = cv2.moments(green_mask)
    #     if M['m00'] != 0:
    #         cx = int(M['m10'] / M['m00'])
    #         cy = int(M['m01'] / M['m00'])
    #         if 80 <= cy <= 84 and 30 <= cx <= 53:
    #             print(f"[DONE] Green center at ({cx}, {cy}) → Success")
    #             return True
    #     return self.current_step >= self.max_steps

    def reset_robot_position(self):
        # 等待并调用 Gazebo 服务重置位置
        while not self.reset_client.wait_for_service(timeout_sec=0.1):
            self.node.get_logger().warn('Waiting for /demo/set_entity_state service...')
            rclpy.spin_once(self.node, timeout_sec=0.1)  # ✅ 关键！强制处理 ROS 事件循环

        state = EntityState()
        state.name = 'GO1'
        state.pose.position.x = 0.0
        state.pose.position.y = 0.0
        state.pose.position.z = 0.2645
        state.pose.orientation.w = 1.0

        req = SetEntityState.Request()
        req.state = state
        future = self.reset_client.call_async(req)
        start = time.time()
        while not future.done():
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if time.time() - start > 5.0:
                self.node.get_logger().error("Timeout resetting robot pose")
                return
        self.node.get_logger().info("Robot pose reset")

    def send_key(self, char: str):
        """向 junior_ctrl 发送单个按键"""
        os.write(self.master_fd, char.encode())
        time.sleep(0.1)

    def set_motion_mode(self):
        """切换到运动（Trotting）模式"""
        self.node.get_logger().info("发送 '5' — Trotting")
        self.send_key('5')

    def set_stand_mode(self):
        """切换到固定站立（Fixed Stand）模式"""
        self.node.get_logger().info("发送 '2' — Fixed Stand")
        self.send_key('2')

    def stand_still(self):
        # 第一步：停止当前速度
        stop_twist = Twist()
        stop_twist.linear.x = 0.0
        stop_twist.angular.z = 0.0
        self.cmd_pub.publish(stop_twist)
        self.node.get_logger().info("✅ 已发送零速度指令停止机器人")

        time.sleep(2)  # 稍等一会儿，让运动停止生效

        # 第二步：进入站立模式（发送 '6'）
        self.set_stand_mode()
        time.sleep(0.5)

    def reset(self, *, seed=None, options=None):
        # ✅ 打印上一轮 episode 的步数
        if self.current_step > 0:
            self.node.get_logger().info(f"🎯 上一 episode 执行了 {self.current_step} 步")

        # episode 前进入运动模式
        super().reset(seed=seed)
        self.current_step = 0
        self.reset_robot_position()
        obs = self._get_image()
        time.sleep(1)
        self.set_motion_mode()
        time.sleep(2)
        return obs, {}

    def _check_fallen_or_gone(self):
        client = self.node.create_client(GetEntityState, '/demo/get_entity_state')
        if not client.wait_for_service(timeout_sec=2.0):
            self.node.get_logger().error("❌ get_entity_state 服务不可用")
            return True  # 视为异常

        req = GetEntityState.Request()
        req.name = 'GO1'
        req.reference_frame = ''
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future)
        res = future.result()
        if res is None or not res.success:
            self.node.get_logger().warn("❌ Gazebo 没返回姿态信息，实体可能丢失")
            return True

        pose = res.state.pose
        twist = res.state.twist
        z = pose.position.z

        # twist 为 NaN 表示实体消失
        if any(math.isnan(x) for x in [
            twist.linear.x, twist.linear.y, twist.linear.z,
            twist.angular.x, twist.angular.y, twist.angular.z
        ]):
            self.fallen_count += 1
            self.node.get_logger().error("❌ 实体 twist 为 NaN，可能已丢失")
        else:
            quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
            r = R.from_quat([quat[0], quat[1], quat[2], quat[3]])
            roll, pitch, _ = r.as_euler('xyz', degrees=False)

            # 🟡 判断条件：15度 ≈ 0.26 rad
            if abs(roll) > 0.26 or abs(pitch) > 0.26 or z < 0.04:
                self.fallen_count += 1
                self.node.get_logger().warn(
                    f"⚠️ 摔倒检测 → z={z:.3f}, roll={roll:.3f}, pitch={pitch:.3f} [连续次数: {self.fallen_count}]")
            else:
                self.fallen_count = 0  # 姿态正常，重置计数

        if self.fallen_count >= 20:
            self.node.get_logger().error("🛑 连续检测到摔倒/异常，触发仿真重启")
            self.fallen_count = 0
            return True

        return False

    def step(self, action):
        self._send_action(action)
        obs = self._get_image()
        reward = self._compute_reward(obs)
        done = self._check_done(obs)
        self.current_step += 1

        # 🟡 加入摔倒或消失检测
        if self._check_fallen_or_gone():
            self.node.get_logger().error("🔁 检测到异常，执行 reset_sim.sh 重启 Gazebo")

            subprocess.call(['gnome-terminal', '--', 'bash', './reset_sim.sh'])


            time.sleep(10)  # 等待 Gazebo 完全重启
            # 抛出异常通知外层重新构建环境并恢复训练
            raise RuntimeError("Gazebo crashed and was reset. Restart training loop.")

        if done:
            self.stand_still()
        return obs, reward, done, False, {}

    def close(self):
        # 发送停止命令
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)
        time.sleep(0.1)

        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

