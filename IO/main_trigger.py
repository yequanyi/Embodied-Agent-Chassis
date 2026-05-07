# main_trigger.py
from gpiozero import Button
from time import sleep
from actuators import push_all, stop_all

# 初始化开关 (引脚 17)
switch = Button(17)

print("--- 自动化监控运行中 ---")
print("逻辑：短接后维持 0.5 秒，然后执行【推】")

try:
    while True:
        # 等待开关按下 (即短接)
        switch.wait_for_press()

        # 此时已经触发按下，等待 0.5 秒
        print("检测到信号，正在确认...")
        sleep(0.5)

        # 0.5秒后执行推的动作
        push_all()

        # 等待开关松开，防止在短接期间重复触发
        switch.wait_for_release()
        print("信号已释放，准备下一次检测。\n")

except KeyboardInterrupt:
    stop_all()