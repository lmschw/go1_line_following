import os
import time
from zebra_crossing_env import ZebraCrossingEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
import rclpy

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CallbackList
from datetime import datetime

from custom_cnn import ArticleCNN
from stable_baselines3.common.policies import ActorCriticPolicy

class ArticlePolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        super(ArticlePolicy, self).__init__(
            observation_space, action_space, lr_schedule,
            features_extractor_class=ArticleCNN,
            features_extractor_kwargs=dict(features_dim=256),
            **kwargs
        )


class TimestepPrinter(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_rollout_end(self):
        print(f"[Callback] Timesteps so far: {self.model.num_timesteps}")
        return True



# 自动创建向量化环境
def make_env():
    if rclpy.ok():
        rclpy.shutdown()
    env = ZebraCrossingEnv(enable_random_mirror=True)
    env = Monitor(env)
    return DummyVecEnv([lambda: env])


# 自动加载已有模型（如存在），否则新建模型
def load_or_create_model(env, path="ppo_checkpoints/last_model"):
    if os.path.exists(path + ".zip"):
        print(f"[INFO] 加载已有模型 {path}.zip")
        model = PPO.load(
            path,
            env=env,
            policy_class=ArticlePolicy,  # ✅ 明确指定你的 policy
            custom_objects={
                "features_extractor": ArticleCNN,
                "observation_space": env.observation_space,  # 强制覆盖
            },
            device="cuda",
            strict=False
        )


    else:
        print(f"[INFO] 未找到模型，创建新模型")
        model = PPO(ArticlePolicy, env, verbose=1,
                    tensorboard_log="./ppo_go1_tensorboard/")
    return model

def main():
    os.makedirs("ppo_checkpoints", exist_ok=True)
    total_timesteps = 400_000
    trained_timesteps = 0

    checkpoint_callback = CheckpointCallback(
        save_freq=20000,
        save_path="./ppo_checkpoints/",
        name_prefix="ppo_zebra",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )

    # callback = CallbackList([checkpoint_callback, step_counter_callback])

    while trained_timesteps < total_timesteps:
        env = make_env()
        model = load_or_create_model(env)
        print("[INFO] 重新载入上次的模型")
        print(total_timesteps-model.num_timesteps)


        try:
            log_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            model.learn(
                total_timesteps=total_timesteps - model.num_timesteps,
                callback=checkpoint_callback,
                reset_num_timesteps=False,
                tb_log_name=f"run_{log_time}",
            )
            break  # 正常完成训练
        except RuntimeError as e:
            print(f"[⚠️ EXCEPTION] 训练中断：{e}")
            trained_timesteps = model.num_timesteps
            print(f"[INFO] 已训练 {trained_timesteps} steps，等待 Gazebo 恢复...")

            try:
                env.close()
            except Exception as close_err:
                print(f"[WARN] 关闭环境失败：{close_err}")

            if rclpy.ok():
                rclpy.shutdown()

            # 保存模型
            model.save("ppo_checkpoints/last_model")

            time.sleep(15)

    model.save("ppo_zebra_crossing_final_0710")
    print("[✅] 模型保存完成")

if __name__ == "__main__":
    main()
