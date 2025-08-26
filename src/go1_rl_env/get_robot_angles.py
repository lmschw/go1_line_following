import rclpy
from rclpy.node import Node
from gazebo_msgs.srv import GetEntityState
from scipy.spatial.transform import Rotation as R
import math


class Go1StatePrinter(Node):
    def __init__(self):
        super().__init__('go1_state_printer')
        self.cli = self.create_client(GetEntityState, '/demo/get_entity_state')
        while not self.cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().info('等待 /demo/get_entity_state 服务中...')

        self.req = GetEntityState.Request()
        self.req.name = 'GO1'
        self.req.reference_frame = ''

    def print_state(self):
        future = self.cli.call_async(self.req)
        rclpy.spin_until_future_complete(self, future)
        res = future.result()

        if res is None or not res.success:
            print("❌ 无法获取 GO1 的状态。")
            return

        pos = res.state.pose.position
        ori = res.state.pose.orientation
        quat = [ori.x, ori.y, ori.z, ori.w]
        roll, pitch, yaw = R.from_quat(quat).as_euler('xyz', degrees=True)

        print("📍 位置（单位：米）:")
        print(f"  x = {pos.x:.3f}, y = {pos.y:.3f}, z = {pos.z:.3f}")
        print("🧭 朝向（单位：度）:")
        print(f"  roll = {roll:.2f}°, pitch = {pitch:.2f}°, yaw = {yaw:.2f}°")


def main():
    rclpy.init()
    node = Go1StatePrinter()
    node.print_state()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
