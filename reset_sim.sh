#!/bin/bash

echo "🛑 Killing all Gazebo & ROS2 related processes..."

# 强制终止 ROS2 / Gazebo / 控制器相关进程
killall -9 gzserver gzclient ros2 python3 &> /dev/null
killall -9 robot_state_publisher controller_manager &> /dev/null
killall -9 spawner_FL_* spawner_FR_* spawner_RL_* spawner_RR_* &> /dev/null

# 卸载所有已加载的控制器（如 controller_manager 还在）
echo "⚙️ Attempting to unload known controllers (if controller_manager is alive)..."
controllers=(
    "FL_hip_controller" "FL_thigh_controller" "FL_calf_controller"
    "FR_hip_controller" "FR_thigh_controller" "FR_calf_controller"
    "RL_hip_controller" "RL_thigh_controller" "RL_calf_controller"
    "RR_hip_controller" "RR_thigh_controller" "RR_calf_controller"
    "joint_state_broadcaster"
)

for ctrl in "${controllers[@]}"; do
    ros2 control unload_controller $ctrl --force-kill &> /dev/null || true
done

echo "🧹 Cleaning Gazebo model cache and logs..."
rm -rf ~/.gazebo/log/*

echo "🧼 Cleaning ROS logs and node cache..."
rm -rf ~/.ros/log/*
rm -rf /tmp/launch_*
rm -rf /tmp/gazebo*
rm -rf /tmp/ros*

echo "🧽 Cleaning shared memory /dev/shm..."
rm -f /dev/shm/gazebo* /dev/shm/ros* /dev/shm/gz*

echo "✅ Gazebo and ROS2 environment fully cleaned."
