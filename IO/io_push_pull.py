from gpiozero import OutputDevice
from time import sleep

# --- 硬件引脚定义 ---
# 推杆 A (Actuator A)
pin_6 = OutputDevice(6)
pin_22 = OutputDevice(22)
pin_27 = OutputDevice(27)

# 推杆 B (Actuator B)
pin_5 = OutputDevice(5)
pin_23 = OutputDevice(23)
pin_24 = OutputDevice(24)


def actuator_a_push():
    pin_6.on()
    pin_27.off()  # 确保为 0
    pin_22.on()  # 设置为 1
    print("推杆 A：正在【推】")


def actuator_a_pull():
    pin_6.on()
    pin_27.on()
    pin_22.off()
    print("推杆 A：正在【拉】")


def actuator_b_push():
    pin_5.on()
    pin_23.off()  # 确保为 0
    pin_24.on()  # 设置为 1
    print("推杆 B：正在【推】 ")


def actuator_b_pull():
    pin_5.on()
    pin_23.on()
    pin_24.off()
    print("推杆 B：正在【拉】")


# --- 测试流程 ---
try:
    print("开始控制流程...")

    # 动作 1：全部推开
    actuator_a_push()
    actuator_b_push()
    sleep(5)  # 维持 5 秒

    # 动作 2：全部拉回
    print("\n改变状态...")
    actuator_a_pull()
    actuator_b_pull()
    sleep(5)

except KeyboardInterrupt:
    print("\n用户中断，正在复位引脚...")
finally:
    # 安全起见，退出时强制全 0（即全部执行拉回动作）
    pin_22.off()
    pin_27.off()
    pin_23.off()
    pin_24.off()
    print("程序结束。")