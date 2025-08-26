#!/usr/bin/env python3
import pty
import os
import subprocess
import time
import select

def spawn_and_control():
    # 1) 打开一个伪终端
    master_fd, slave_fd = pty.openpty()

    # 2) 在伪终端里启动 junior_ctrl
    #    这样它的 stdin/stdout 都映射到这个 pty
    proc = subprocess.Popen(
        ['ros2', 'run', 'unitree_guide2', 'junior_ctrl'],
        stdin=slave_fd, stdout=slave_fd, stderr=slave_fd,
        close_fds=True
    )
    os.close(slave_fd)  # 在父进程中不用 slave

    # 3) 等它启动并进入循环
    print("等待 junior_ctrl 启动……")
    time.sleep(5)

    def send_key(char):
        os.write(master_fd, char.encode())
        # 给 KeyBoard 处理点时间
        time.sleep(0.1)

    # 4) 发送 “2” 让它站立
    print("发送 ‘2’ — Fixed Stand")
    send_key('2')

    time.sleep(3)

    # 5) 发送 “5” 让它进入运动模式
    print("发送 ‘5’ — Trotting")
    send_key('5')

    # 6) 你可以在这里继续发送更多命令，或读取输出：
    #    (演示如何读一点输出)
    time.sleep(1)
    if select.select([master_fd], [], [], 0)[0]:
        out = os.read(master_fd, 1024).decode(errors='ignore')
        print("junior_ctrl output:", out)

    # 7) （可选）结束子进程
    # proc.terminate()
    # os.close(master_fd)
    time.sleep(10)

if __name__ == '__main__':
    spawn_and_control()
