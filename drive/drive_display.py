import cv2
import numpy as np
from picamera2 import Picamera2
import time
import socket  # <--- 新增：用于发送画面给主控制台


def run_final_monitor():
    print("正在以 [模式 1: 原始数据驱动] 启动监控...")

    # --- 新增：初始化 UDP socket，准备将画面发给主控制台 ---
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dashboard_addr = ("127.0.0.1", 5555)

    try:
        # 1. 初始化相机
        picam2 = Picamera2()

        # 2. 配置相机（保持 640x480 以确保 50kg 底盘控制的实时性）
        # 这里虽然请求 RGB888，但根据测试，返回的数据已适配 OpenCV BGR
        config = picam2.create_preview_configuration(
            main={"format": 'RGB888', "size": (640, 480)}
        )
        picam2.configure(config)

        # 3. 启动硬件流
        picam2.start()
        print("--- 监控已启动 (颜色已校正) ---")

        prev_time = time.time()

        while True:
            # 4. 直接获取原始帧（模式 1 验证通过：无需 cvtColor）
            frame = picam2.capture_array()

            # 5. 计算实时性能
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time

            # 6. 显示信息
            cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # ========================================================
            # 7. 渲染画面：移除 cv2.imshow，将画面压缩通过 UDP 发送给主控制台
            # ========================================================
            try:
                # 压缩为 JPEG (质量 60)
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
                result, encoded_frame = cv2.imencode('.jpg', frame, encode_param)
                if result:
                    udp_sock.sendto(encoded_frame.tobytes(), dashboard_addr)
            except Exception as e:
                pass  # 忽略报错，保持稳定运行

            # 替代原本的 cv2.waitKey(1)，为了避免无限死循环占用过多 CPU，可加一个极短的睡眠
            # (如果 capture_array 自身是阻塞等待新帧的话，这行也可以省略)
            time.sleep(0.005)

    except Exception as e:
        print(f"\n[运行中断]: {e}")

    finally:
        # 8. 释放硬件权限，防止下次打开提示 'Device busy'
        try:
            picam2.stop()
            # cv2.destroyAllWindows()  # 去除旧的弹窗销毁逻辑
            print("相机已安全关闭。")
        except:
            pass

        # 安全关闭 socket 通信
        udp_sock.close()


if __name__ == "__main__":
    run_final_monitor()