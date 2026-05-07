import cv2
import numpy as np
import threading
import time
import os
from pupil_apriltags import Detector

# ================= 配置区域 =================
# 相机地址 (请确保密码正确)
RTSP_URL = "rtsp://192.168.2.10:554/user=admin&password=&channel=1&stream=1.sdp?"

# 标签真实边长 (单位: 米)
TAG_SIZE = 0.05

# 【核心优化 1】FFMPEG 极速低延迟配置
# 必须在 cv2.VideoCapture 之前设置
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"


# ===========================================

# === 【核心优化 2】多线程无缓冲相机类 ===
# 直接复用你提供的优秀代码结构
class ThreadedCamera:
    def __init__(self, src):
        print(f"🚀 正在连接相机 (极速模式)...")
        # 使用 CAP_FFMPEG 后端
        self.capture = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        # 缓冲区设为 1，只保留最新的一帧
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.capture.isOpened():
            print("❌ 无法连接相机！请检查 IP、密码或网络。")
            self.stopped = True
            return

        self.stopped = False
        self.frame = None
        self.lock = threading.Lock()
        self.new_frame_available = False

        # 启动后台线程不断读取视频流
        self.t = threading.Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()
        print("✅ 相机已启动，延迟已优化。")

    def update(self):
        while not self.stopped:
            ret, frame = self.capture.read()
            if ret:
                with self.lock:
                    self.frame = frame
                    self.new_frame_available = True
            else:
                # 如果读不到流，稍微睡一下避免死循环占满 CPU
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.new_frame_available:
                # 取走一帧后，标记为“无新帧”，直到线程再次更新
                # 这样可以防止处理同一帧两次
                self.new_frame_available = False
                return True, self.frame.copy()
            else:
                return False, None

    def release(self):
        self.stopped = True
        try:
            self.t.join(timeout=1)
        except:
            pass
        self.capture.release()


# === 绘图工具：动态坐标轴 ===
def draw_dynamic_axes(frame, tag, camera_params, tag_real_size):
    axis_length = tag_real_size * 0.8
    R = tag.pose_R
    t = tag.pose_t

    op = np.array([
        [0, axis_length, 0, 0],
        [0, 0, axis_length, 0],
        [0, 0, 0, -axis_length]
    ])
    cam_points = np.dot(R, op) + t

    fx, fy, cx, cy = camera_params
    img_points = []
    for i in range(4):
        x, y, z = cam_points[:, i]
        if z == 0: z = 0.0001
        u = int(fx * (x / z) + cx)
        v = int(fy * (y / z) + cy)
        img_points.append((u, v))

    origin = img_points[0]
    try:
        # X轴(红), Y轴(绿), Z轴(蓝)
        cv2.arrowedLine(frame, origin, img_points[1], (0, 0, 255), 2, tipLength=0.2)
        cv2.arrowedLine(frame, origin, img_points[2], (0, 255, 0), 2, tipLength=0.2)
        cv2.arrowedLine(frame, origin, img_points[3], (255, 0, 0), 2, tipLength=0.2)
    except:
        pass


def main():
    # 1. 初始化检测器 (为了速度，启用了降采样)
    at_detector = Detector(
        families='tag36h11',
        nthreads=4,  # Windows CPU 强，可以多给几个线程
        quad_decimate=2.0,  # 降采样，提速并减少噪点报错
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0
    )

    # 2. 启动多线程相机
    camera = ThreadedCamera(RTSP_URL)
    if getattr(camera, 'stopped', True):
        return

    # 3. 创建窗口
    window_name = "Low Latency AprilTag"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)

    print("程序运行中... 按 'q' 退出")

    while True:
        # 窗口关闭检测
        try:
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except:
            break

        # 4. 从多线程类中获取最新帧
        has_new_frame, frame = camera.read()

        # 如果没有新帧，稍微等一下，不进行计算
        if not has_new_frame or frame is None:
            time.sleep(0.001)
            continue

        # === 核心检测逻辑 ===
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # 虚拟内参 (后期记得替换为真实标定值)
        camera_params = [w, w, w / 2, h / 2]

        # 检测
        tags = at_detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=camera_params,
            tag_size=TAG_SIZE
        )

        # 绘制
        for tag in tags:
            # 过滤不可信的结果
            if tag.decision_margin < 15: continue

            pts = tag.corners.astype(int)
            cv2.polylines(frame, [pts], True, (200, 200, 200), 1)

            draw_dynamic_axes(frame, tag, camera_params, TAG_SIZE)

            z_dist = tag.pose_t[2][0]
            label = f"ID:{tag.tag_id} Z:{z_dist:.2f}m"
            cv2.putText(frame, label, (pts[0][0], pts[0][1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow(window_name, frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()