#!/bin/bash

echo "📺 当前 DISPLAY: $DISPLAY"
#export DISPLAY=:0
#export QT_QPA_PLATFORM_PLUGIN_PATH="/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms"


echo "🛑 Killing all Gazebo & ROS2 related processes..."
killall -9 gzserver gzclient ros2 junior_ctrl > /dev/null 2>&1
pkill -f rviz2

sleep 5

echo "🧹 Cleaning Gazebo model cache and logs..."
rm -rf ~/.gazebo/models/*
rm -rf ~/.gazebo/log/*
rm -f ~/.gazebo/prefs

echo "🧽 Cleaning /dev/shm and /tmp shared memory..."
rm -f /dev/shm/gazebo* /dev/shm/ros* /dev/shm/gz*
rm -rf /tmp/gazebo* /tmp/ros* /tmp/gz*

echo "✅ Done. Gazebo and ROS environment cleaned."

sleep 2

echo "🧠 Sourcing ROS2 and workspace setup..."
source /opt/ros/humble/setup.bash
source ~/go1_ws/install/setup.bash

# 🚀 启动 Gazebo 仿真环境（注意：不再用后台运行）
gnome-terminal -- ros2 launch go1_gazebo spawn_go1.launch.py world_file_name:=black_line_world.world

