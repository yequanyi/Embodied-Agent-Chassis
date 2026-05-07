from gpiozero import Button
from time import sleep

# 实例化引脚 17 (物理引脚 11)
switch = Button(17)

print("--- 物理开关实时状态监控 ---")
print("提示：请尝试碰撞你接好的那两根杜邦线...")

while True:
    if switch.is_pressed:
        print("✅ 状态：闭合 (两线已接触)")
    else:
        print("❌ 状态：断开")
    sleep(0.2)