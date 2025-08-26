import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from cv_bridge import CvBridge
import cv2
import numpy as np
import random

class GreenPatchFollower(Node):

    def __init__(self):
        super().__init__('green_patch_follower')

        # 摄像头图像订阅
        self.subscription = self.create_subscription(
            Image,
            '/go1/rgb/image_raw',
            self.image_callback,
            10)

        # 控制指令发布
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)

        # OpenCV桥接器
        self.br = CvBridge()

        # Gazebo服务客户端：用于重新定位机器人
        self.set_state_client = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        while not self.set_state_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /gazebo/set_entity_state service...')

        # 初始位置中心点（你可以在此修改）
        self.initial_x = 0.0
        self.initial_y = 0.0

        # 定时器：每5秒执行一次重定位
        self.timer = self.create_timer(5.0, self.relocate_robot)

        self.get_logger().info('Green Patch Follower Node has been started.')

    def image_callback(self, data):
        # 转换ROS图像为OpenCV图像
        cv_image = self.br.imgmsg_to_cv2(data, desired_encoding='bgr8')
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # 检测绿色区域
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # 查找绿色块轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        cmd = Twist()

        if contours:
            # 最大绿色块
            largest_contour = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest_contour)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                height, width, _ = cv_image.shape
                error_x = cx - width / 2

                # 可视化中心
                cv2.drawMarker(cv_image, (cx, cy), color=(0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)

                self.get_logger().info(f"Green patch center: ({cx}, {cy}), error: {error_x:.2f}")

                cmd.linear.x = 0.2
                cmd.angular.z = -float(error_x) / (width / 2) * 0.5
        else:
            self.get_logger().info("No green patch detected. Stopping.")
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0

        # 显示图像
        try:
            cv2.imshow("Camera View", cv_image)
            cv2.imshow("Green Mask", mask)
            cv2.waitKey(1)
        except cv2.error as e:
            self.get_logger().warn(f"OpenCV display error: {e}")

        self.publisher_.publish(cmd)

    def relocate_robot(self):
        # 在±0.5米内随机移动
        dx = random.uniform(-0.5, 0.5)
        dy = random.uniform(-0.5, 0.5)
        new_x = self.initial_x + dx
        new_y = self.initial_y + dy

        # 设置新的位置
        state_msg = EntityState()
        state_msg.name = 'GO1'  # ← 替换为你的模型名
        state_msg.pose.position.x = new_x
        state_msg.pose.position.y = new_y
        state_msg.pose.position.z = 0.0
        state_msg.pose.orientation.w = 1.0

        req = SetEntityState.Request()
        req.state = state_msg

        future = self.set_state_client.call_async(req)

        def callback(future):
            if future.result() is not None:
                self.get_logger().info(f"Relocated robot to ({new_x:.2f}, {new_y:.2f})")
            else:
                self.get_logger().error("Failed to relocate robot.")

        future.add_done_callback(callback)

    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = GreenPatchFollower()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

