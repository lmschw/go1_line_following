import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def find_event_files(log_root):
    """查找所有 events.out.tfevents.* 文件"""
    event_files = []
    for root, dirs, files in os.walk(log_root):
        for f in files:
            if f.startswith("events.out.tfevents"):
                event_files.append(os.path.join(root, f))
    return event_files

def inspect_event_file(event_file):
    """列出一个 event 文件中的所有标签"""
    print(f"\n📂 检查日志文件: {event_file}")
    try:
        acc = EventAccumulator(event_file)
        acc.Reload()
        tags = acc.Tags()
        for tag_type, tag_list in tags.items():
            print(f"  {tag_type.capitalize()}: {tag_list}")
    except Exception as e:
        print(f"  ❌ 无法读取: {e}")

def main():
    log_root = "./ppo_go1_tensorboard/"
    event_files = find_event_files(log_root)
    if not event_files:
        print("❌ 没有找到任何 events.out.tfevents.* 文件")
        return

    print(f"✅ 找到 {len(event_files)} 个日志文件")
    for event_file in event_files:
        inspect_event_file(event_file)

if __name__ == "__main__":
    main()

