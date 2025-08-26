import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def find_event_files(log_root):
    event_files = []
    for root, dirs, files in os.walk(log_root):
        for f in files:
            if f.startswith("events.out.tfevents"):
                event_files.append(os.path.join(root, f))
    return event_files

def load_rewards(event_file, tag="rollout/ep_rew_mean"):
    acc = EventAccumulator(event_file)
    acc.Reload()
    tags = acc.Tags()
    if tag not in tags.get("scalars", []):
        return None, None
    events = acc.Scalars(tag)
    steps = [e.step for e in events]
    rewards = [e.value for e in events]
    return steps, rewards

def main():
    log_root = "./ppo_go1_tensorboard/"
    event_files = find_event_files(log_root)

    plt.figure(figsize=(10, 6))
    found_any = False

    for event_file in event_files:
        steps, rewards = load_rewards(event_file)
        if steps is None:
            continue
        run_name = os.path.basename(os.path.dirname(event_file))
        plt.plot(steps, rewards, label=run_name)
        found_any = True

    if not found_any:
        print("❌ 没有找到任何含有 rollout/ep_rew_mean 的日志")
        return

    plt.xlabel("Timesteps")
    plt.ylabel("Reward (rollout/ep_rew_mean)")
    plt.title("Reward Curves (Valid Runs Only)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("valid_reward_curves.png")
    plt.show()
    print("✅ 图像已保存为 valid_reward_curves.png")

if __name__ == "__main__":
    main()
