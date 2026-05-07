import time  # 引入时间模块
from gpiozero import OutputDevice

# 推杆 A (Actuator A)
pin_6 = OutputDevice(6)
pin_22 = OutputDevice(22)
pin_27 = OutputDevice(27)

# 推杆 B (Actuator B)
pin_5 = OutputDevice(5)
pin_23 = OutputDevice(23)
pin_24 = OutputDevice(24)


def push_all(duration=0.67):
    """
    推开推杆。
    :param duration: 持续运行的时间（秒），默认 0.1 秒。如果设为 0，则一直运行直到手动停止。
    """
    # 推杆 A
    pin_6.on()
    pin_27.off()
    pin_22.on()
    # 推杆 B
    pin_5.on()
    pin_23.off()
    pin_24.on()
    print(f"🚀 动作：全部推开 (运行 {duration} 秒)")

    # 控制运行时间并自动停止
    if duration > 0:
        time.sleep(duration)
        stop_all()


def pull_all(duration=0.67):
    """
    拉回推杆。
    :param duration: 持续运行的时间（秒），默认 0.1 秒。如果设为 0，则一直运行直到手动停止。
    """
    # 推杆 A
    pin_6.on()
    pin_27.on()
    pin_22.off()
    # 推杆 B
    pin_5.on()
    pin_23.on()
    pin_24.off()
    print(f"⬅️ 动作：全部拉回 (运行 {duration} 秒)")

    # 控制运行时间并自动停止
    if duration > 0:
        time.sleep(duration)
        stop_all()


def stop_all():
    pin_22.off()
    pin_27.off()
    pin_23.off()
    pin_24.off()
    print("⏹️ 停止：所有方向引脚复位")
