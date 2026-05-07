import cv2
import threading
import time
import os
import math
from ultralytics import YOLO

# ================= 配置区域 =================
model_path = 'best.pt'
# 你的 RTSP 地址
camera_source = "rtsp://192.168.2.10:554/user=admin&password=&channel=1&stream=0.sdp?"

# 过滤条件
CONF_THRESHOLD = 0.8
TARGET_COUNT = 5  # 必须刚好是5个才更新

# 字体设置 (改大)
FONT_SCALE = 1.5  # 字体放大 (原来是0.6)
FONT_THICKNESS = 3  # 线条加粗 (原来是1)
TEXT_COLOR = (0, 255, 255)  # 黄色文字
# ===========================================

# 强制使用 UDP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;udp"


class LowLatencyStream:
    def __init__(self, url):
        self.url = url
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 0)
        self.ret = False
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()
        if not self.cap.isOpened():
            print("❌ 无法连接摄像头")
            self.stopped = True
            return
        self.t = threading.Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()
        print("✅ 摄像头已连接 (UDP极速模式)")

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                if ret:
                    self.ret = ret
                    self.frame = frame
                else:
                    time.sleep(0.001)

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def release(self):
        self.stopped = True
        self.t.join()
        self.cap.release()


def main():
    print(f"正在加载模型: {model_path} ...")
    try:
        model = YOLO(model_path)
    except:
        print("❌ 找不到 best.pt")
        return

    stream = LowLatencyStream(camera_source)
    if stream.stopped: return

    print(f"🚀 系统启动！仅在检测到 {TARGET_COUNT} 个目标时更新数据。")

    # === 记忆变量 ===
    last_valid_targets = []  # 存储上一次成功的5个点
    last_update_time = 0  # 上次更新时间
    is_holding = False  # 当前是否处于"保持"状态

    while True:
        ret, frame = stream.read()
        if not ret or frame is None:
            time.sleep(0.005)
            continue

        frame_h, frame_w = frame.shape[:2]
        screen_center_x, screen_center_y = int(frame_w / 2), int(frame_h / 2)

        # 1. 识别
        results = model.predict(source=frame, save=False, conf=0.5, verbose=False, device='cpu', imgsz=320)

        # 2. 提取当前帧的有效目标
        current_targets = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf >= CONF_THRESHOLD:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    current_targets.append({'cx': cx, 'cy': cy})

        # 3. 【核心逻辑】判断是否更新
        display_targets = []

        if len(current_targets) == TARGET_COUNT:
            # 如果刚好是5个，这就非常完美，更新数据
            current_targets.sort(key=lambda t: t['cx'])  # 按X排序
            last_valid_targets = current_targets
            last_update_time = time.time()
            display_targets = current_targets
            is_holding = False  # 实时模式

            # 画一个绿色的圆点在左上角，表示信号LOCKED
            cv2.circle(frame, (30, 30), 15, (0, 255, 0), -1)
            cv2.putText(frame, "LOCKED", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        else:
            # 如果不是5个（比如闪烁到了4个，或者误报了6个），就用上一次的
            if len(last_valid_targets) == TARGET_COUNT:
                display_targets = last_valid_targets
                is_holding = True  # 保持模式

                # 画一个红色的圆点，表示信号HOLDING
                cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
                cv2.putText(frame, f"HOLDING (Found {len(current_targets)})", (55, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            else:
                # 刚启动还没识别到过，显示寻找中
                cv2.putText(frame, "SEARCHING...", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        # 4. 绘制逻辑 (针对 display_targets 进行绘制)
        # 屏幕中心
        cv2.circle(frame, (screen_center_x, screen_center_y), 10, (255, 0, 255), -1)

        if display_targets:
            # 如果是保持状态，把线条颜色变灰一点，提示用户这是旧数据
            line_color = (255, 100, 0) if not is_holding else (100, 100, 100)
            text_color = TEXT_COLOR if not is_holding else (200, 200, 200)

            # 画点和序号
            for i, t in enumerate(display_targets):
                cv2.circle(frame, (t['cx'], t['cy']), 8, (0, 0, 255), -1)
                # 字体加大
                cv2.putText(frame, str(i + 1), (t['cx'] - 10, t['cy'] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 0, 255), FONT_THICKNESS)

            # 画相邻距离
            for i in range(len(display_targets) - 1):
                p1 = display_targets[i]
                p2 = display_targets[i + 1]
                dist = math.sqrt((p1['cx'] - p2['cx']) ** 2 + (p1['cy'] - p2['cy']) ** 2)

                cv2.line(frame, (p1['cx'], p1['cy']), (p2['cx'], p2['cy']), line_color, 3)

                mid_x, mid_y = int((p1['cx'] + p2['cx']) / 2), int((p1['cy'] + p2['cy']) / 2)
                # 字体加大
                cv2.putText(frame, f"{int(dist)}", (mid_x, mid_y - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, text_color, FONT_THICKNESS)

            # 画中心偏移
            mid_index = len(display_targets) // 2
            mid_target = display_targets[mid_index]

            # 画线到屏幕中心
            cv2.line(frame, (mid_target['cx'], mid_target['cy']),
                     (screen_center_x, screen_center_y), (0, 255, 255), 4)

            # 計算數值
            dist_to_center = math.sqrt((mid_target['cx'] - screen_center_x) ** 2 +
                                       (mid_target['cy'] - screen_center_y) ** 2)
            dx = mid_target['cx'] - screen_center_x
            dy = mid_target['cy'] - screen_center_y

            # 屏幕下方显示大字数据
            info_str = f"Center Dist: {int(dist_to_center)}"
            ctrl_str = f"DX:{dx} DY:{dy}"

            # 字体超级加大
            cv2.putText(frame, info_str, (20, frame_h - 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.putText(frame, ctrl_str, (20, frame_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 255, 100), 3)

        # 显示
        show_frame = cv2.resize(frame, (1024, 768))
        cv2.imshow("Stable System", show_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    stream.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()