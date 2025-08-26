import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from gazebo_msgs.srv import GetEntityState, SetEntityState
from gazebo_msgs.msg import EntityState
import os
import pty
import subprocess
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

class GoForwardNode(Node):
    def __init__(self):
        super().__init__('go_forward_controller')
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.get_logger().info("🚀 控制器初始化完成")

        self.get_client = self.create_client(GetEntityState, '/demo/get_entity_state')
        self.set_client = self.create_client(SetEntityState, '/demo/set_entity_state')

        # 启动 junior_ctrl
        self.master_fd, slave_fd = pty.openpty()
        self.junior_proc = subprocess.Popen(
            ['ros2', 'run', 'unitree_guide2', 'junior_ctrl'],
            stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, close_fds=True
        )
        os.close(slave_fd)
        self.get_logger().info("⏳ 正在启动 junior_ctrl...")
        time.sleep(3)

        # 摄像头订阅
        self.bridge = CvBridge()
        self.image = None
        self.create_subscription(Image, '/go1/rgb/image_raw', self.image_callback, 10)

    def image_callback(self, msg):
        """ROS 回调获取摄像头画面"""
        self.image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def save_image(self, filename="robot_photo.jpg"):
        if self.image is not None:
            cv2.imwrite(filename, self.image)
            self.get_logger().info(f"📸 已保存照片到 {filename}")
        else:
            self.get_logger().warn("⚠️ 当前没有可保存的图像")

    def send_key(self, char: str):
        os.write(self.master_fd, char.encode())
        time.sleep(0.1)

    def set_stand_mode(self):
        self.get_logger().info("🧍 切换到固定站立模式...")
        self.send_key('2')

    def set_motion_mode(self):
        self.get_logger().info("🏃 切换到运动模式 (Trotting)...")
        self.send_key('5')

    def get_robot_position(self):
        if not self.get_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error("❌ get_entity_state 服务不可用")
            return None
        req = GetEntityState.Request()
        req.name = 'GO1'
        req.reference_frame = ''
        future = self.get_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        res = future.result()
        if res is None or not res.success:
            self.get_logger().error("⚠️ 获取实体状态失败")
            return None
        pos = res.state.pose.position
        return pos.x, pos.y, pos.z

    def reset_robot_position(self):
        if not self.set_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error("❌ set_entity_state 服务不可用")
            return
        state = EntityState()
        state.name = 'GO1'
        state.pose.position.x = 0.0
        state.pose.position.y = 0.0
        state.pose.position.z = 0.41
        state.pose.orientation.x = 0.0
        state.pose.orientation.y = 0.0
        state.pose.orientation.z = 0.0
        state.pose.orientation.w = 1.0
        state.twist.linear.x = 0.0
        state.twist.angular.z = 0.0

        req = SetEntityState.Request()
        req.state = state
        future = self.set_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        self.get_logger().info("📌 已重置机器人到原点")

    def send_action(self, action):
        twist = Twist()
        if action == 0:
            twist.linear.x = 0.2
        elif action == 1:
            twist.angular.z = 0.5
        elif action == 2:
            twist.angular.z = -0.5

        duration = 0.7
        dt = 0.05
        steps = int(duration / dt)

        for _ in range(steps):
            self.cmd_pub.publish(twist)
            time.sleep(dt)

    def stop_junior_ctrl(self):
        if self.junior_proc and self.junior_proc.poll() is None:
            self.get_logger().info("🛑 正在关闭 junior_ctrl...")
            self.junior_proc.terminate()
            try:
                self.junior_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.get_logger().warn("⚠️ junior_ctrl 无响应，强制杀死")
                self.junior_proc.kill()


def main():
    rclpy.init()
    node = GoForwardNode()
    time.sleep(1.0)

    node.set_stand_mode()
    time.sleep(3)

    node.reset_robot_position()
    time.sleep(1.0)

    node.set_stand_mode()
    time.sleep(1.5)
    node.set_motion_mode()
    time.sleep(2.0)

    pos = node.get_robot_position()
    if pos:
        print(f"📍 初始位置: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")

    for i in range(36):
        node.get_logger().info(f"👉 第 {i+1} 次前进动作")
        node.send_action(0)

    pos = node.get_robot_position()
    if pos:
        print(f"📍 最终位置: x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")

    node.set_stand_mode()  # 🧍 走完后进入站立模式
    time.sleep(2)
    node.save_image("final_robot_photo.jpg")  # 📸 保存照片

    node.get_logger().info("✅ 前进动作完成")
    node.stop_junior_ctrl()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
