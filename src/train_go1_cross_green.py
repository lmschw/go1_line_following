import gymnasium as gym
from stable_baselines3 import PPO
from go1_rl_env.go1_cross_green_env import Go1CrossGreenEnv


def main():
    env = Go1CrossGreenEnv()
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=100000)

    model.save("go1_cross_green_ppo")

if __name__ == "__main__":
    main()
