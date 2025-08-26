from stable_baselines3 import PPO
from zebra_crossing_env import ZebraCrossingEnv
from stable_baselines3.common.vec_env import DummyVecEnv
import time

def main():
    # 初始化环境
    env = ZebraCrossingEnv()
    env = DummyVecEnv([lambda: env])

    # 回到原点并进入站立模式
    # 固定初始位置和朝向
    start_x = 1.0  # 米
    start_y = -3.0  # 米
    start_yaw = 90.0  # 度
    env.envs[0].reset_robot_position_with_offset(start_x, start_y, start_yaw)
    time.sleep(1.0)
    env.envs[0].stand_still()  # 进入 stand + 零速
    time.sleep(2.0)  # 等待 Gazebo 动态稳定
    env.envs[0].set_motion_mode()
    time.sleep(5.0)  # 等待运动模式收敛

    # 加载模型
    model = PPO.load("ppo_zebra_crossing_final_0705", env=env)

    obs = env.reset()
    total_reward = 0
    done = False
    step_count = 0

    while not done:
        action, _ = model.predict(obs)
        obs, reward, done, info = env.step(action)
        print(f"[STEP {step_count}] reward = {reward[0]:.3f}")
        total_reward += reward[0]
        step_count += 1

    print(f"✅ 测试完成，总奖励: {total_reward:.3f}")
    env.envs[0].stand_still()
    env.close()

if __name__ == "__main__":
    main()
