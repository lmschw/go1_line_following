import time
from zebra_crossing_env import ZebraCrossingEnv
from stable_baselines3.common.vec_env import DummyVecEnv
import cv2
import os
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
import rclpy

def set_robot_to_training_position(env):
    client = env.reset_client
    while not client.wait_for_service(timeout_sec=0.1):
        rclpy.spin_once(env.node, timeout_sec=0.1)
        env.node.get_logger().info("等待 /demo/set_entity_state 服务...")

    state = EntityState()
    state.name = 'GO1'
    state.pose.position.x = -2.0
    state.pose.position.y = -3.0
    state.pose.position.z = 0.2645
    state.pose.orientation.x = 0.0
    state.pose.orientation.y = 0.0
    state.pose.orientation.z = 0.4226
    state.pose.orientation.w = 0.9063

    req = SetEntityState.Request()
    req.state = state
    future = client.call_async(req)

    # 等待服务完成
    start = time.time()
    while not future.done():
        rclpy.spin_once(env.node, timeout_sec=0.1)
        if time.time() - start > 5.0:
            env.node.get_logger().error("❌ 设置位置超时")
            return
    env.node.get_logger().info("✅ 已将 GO1 设置回训练起点")


def main():
    env = ZebraCrossingEnv()
    vec_env = DummyVecEnv([lambda: env])

    # 设置训练起点位置
    set_robot_to_training_position(env)
    time.sleep(1.0)
    env.stand_still()
    time.sleep(2.0)
    env.set_motion_mode()
    time.sleep(3.0)

    # 保存路径
    save_folder = "images"
    os.makedirs(save_folder, exist_ok=True)

    # 每步前进并保存照片
    num_steps = 12
    for i in range(num_steps):
        print(f"[INFO] 第 {i + 1} 步：前进中...")
        env._send_action(0)  # 向前走
        time.sleep(0.7)

        env.get_robot_pose_and_orientation()
        print(f"[位置] 第 {i + 1} 步坐标：x = {env.current_x:.3f}, y = {env.current_y:.3f}")

        img = env._get_image()
        img_path = os.path.join(save_folder, f"step_{i + 1:02d}.jpg")
        cv2.imwrite(img_path, img)
        print(f"[INFO] 已保存图像: {img_path}")

    env.stand_still()
    print("✅ 行走完成，图像已保存")
    env.close()

if __name__ == "__main__":
    main()
