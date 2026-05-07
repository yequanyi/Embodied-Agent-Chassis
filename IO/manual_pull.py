# manual_pull.py
from actuators import pull_all, stop_all
from time import sleep

try:
    print("正在执行手动收回指令...")
    pull_all()

    # 假设推杆收回需要一段时间，比如 5 秒
    sleep(3)

except KeyboardInterrupt:
    pass
finally:
    stop_all()
    print("收回完成，程序退出。")