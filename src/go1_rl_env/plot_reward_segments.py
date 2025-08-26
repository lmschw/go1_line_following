import os
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def find_latest_tb_log(root_dir):
    all_dirs = [os.path.join(root_dir, d) for d in os.listdir(root_dir) if d.startswith("PPO_")]
    all_dirs = [d for d in all_dirs if os.path.isdir(d)]
    all_dirs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
    return all_dirs[0] if all_dirs else None

def split_into_segments(events):
    """将 events 按 step 递增顺序切分成多段"""
    segments = []
    current_segment = []
    last_step = -1
    for e in events:
        if e.step < last_step:
            # 检测到新一段训练
            segments.append(current_segment)
            current_segment = []
        current_segment.append(e)
        last_step = e.step
    if current_segment:
        segments.append(current_segment)
    return segments

def main():
    log_root = "./ppo_go1_tensorboard/"
    log_dir = find_latest_tb_log(log_root)
    if log_dir is None:
        print("❌ 没有找到 TensorBoard 日志目录")
        return

    print(f"✅ 使用日志目录: {log_dir}")
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()

    tags = event_acc.Tags().get("scalars", [])
    if "rollout/ep_rew_mean" not in tags:
        print("❌ 未找到 'rollout/ep_rew_mean' 标签")
        print("可用标签列表:", tags)
        return

    events = event_acc.Scalars("rollout/ep_rew_mean")
    segments = split_into_segments(events)

    for idx, seg in enumerate(segments):
        steps = [e.step for e in seg]
        values = [e.value for e in seg]
        plt.plot(steps, values, label=f"Segment {idx+1}")

    plt.xlabel("Timesteps")
    plt.ylabel("Reward")
    plt.title("Reward Curve (Segmented)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("reward_curve_segments.png")
    plt.show()

if __name__ == "__main__":
    main()
