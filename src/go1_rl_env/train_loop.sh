#!/bin/bash

while true; do
  echo "🟢 启动训练..."
  python3 train_ppo.py
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "✅ 训练成功完成"
    break
  else
    echo "🔁 检测到 Gazebo 重启请求，等待 10 秒后重启训练..."
    sleep 10
  fi
done
