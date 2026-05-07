import cv2
import threading
import time
import os
import numpy as np
import socket  # <--- 新增：用于发送画面给主控制台
from hailo_platform import (HEF, VDevice, InferVStreams, InputVStreamParams,
                            OutputVStreamParams, FormatType, ConfigureParams, HailoStreamInterface)

# ================= 配置区域 =================
HEF_FILE = "best_s_320.hef"
RTSP_URL = "rtsp://192.168.1.10:554/user=admin&password=&channel=1&stream=1.sdp?"

# 1. 相机内参 (来自你的 AprilTag 标定结果)
CAMERA_MATRIX = np.array([[942.951887, 0, 388.771521],
                          [0, 1032.45605, 321.621045],
                          [0, 0, 1.0]], dtype=np.float32)
DIST_COEFFS = np.zeros((5, 1))

# 2. 修正系数
CORRECTION_FACTOR = 1.048

# 3. 物体 3D 坐标 (单位: cm)
# 按照你的定义：中间(-15,0,0)，其余四个在 (0, y, 0)
# 我们按照画面中从左到右 (X轴像素增加) 的顺序排列这些物理点：
# 物理 Y 负值在左，正值在右
OBJ_POINTS = np.array([
    [0.0, -30.0, 0.0],  # 点1: 最左侧 (Y=-30)
    [0.0, -15.0, 0.0],  # 点2: 次左侧 (Y=-15)
    [-15.0, 0.0, 0.0],  # 点3: 中间方块 (X=-15, 位于原点前方)
    [0.0, 15.0, 0.0],   # 点4: 次右侧 (Y=15)
    [0.0, 30.0, 0.0]    # 点5: 最右侧 (Y=30)
], dtype=np.float32)

TARGET_COUNT = 5
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.70

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"


# === 基础类与函数 ===
class ThreadedCamera:
    def __init__(self, src):
        self.capture = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.stopped = not self.capture.isOpened()
        self.frame = None
        self.lock = threading.Lock()
        self.new_frame_available = False
        self.t = threading.Thread(target=self.update, daemon=True)
        self.t.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.capture.read()
            if ret:
                with self.lock:
                    self.frame = frame
                    self.new_frame_available = True
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.new_frame_available:
                self.new_frame_available = False
                return True, self.frame.copy()
            return False, None

    def release(self):
        self.stopped = True
        self.capture.release()


def generate_anchors(strides=[8, 16, 32], input_size=320):
    anchors, stride_tensor = [], []
    for stride in strides:
        h, w = input_size // stride, input_size // stride
        xv, yv = np.meshgrid(np.arange(w), np.arange(h))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2) + 0.5
        anchors.append(grid)
        stride_tensor.append(np.full((h * w, 1), stride))
    return np.concatenate(anchors), np.concatenate(stride_tensor)


ANCHORS, STRIDES = generate_anchors()


def decode_boxes(dfl_feat, anchors, strides):
    pred_dist = dfl_feat.reshape(dfl_feat.shape[0], 4, 16)
    softmax_val = np.exp(pred_dist - np.max(pred_dist, axis=2, keepdims=True))
    softmax_val /= np.sum(softmax_val, axis=2, keepdims=True)
    dist = np.sum(softmax_val * np.arange(16, dtype=np.float32), axis=2)
    x1y1 = anchors - dist[:, :2]
    x2y2 = anchors + dist[:, 2:]
    return np.concatenate([x1y1, x2y2], axis=1) * strides


def yolo_postprocess_dfl(outputs, img_w, img_h):
    box_feat, score_feat = None, None
    for name, out in outputs.items():
        if 64 in out.shape:
            box_feat = out.reshape(-1, 64)
        elif 2100 in out.shape:
            score_feat = out.reshape(-1)

    if box_feat is None or score_feat is None: return []
    mask = score_feat > CONF_THRESHOLD
    if not np.any(mask): return []

    boxes = decode_boxes(box_feat[mask], ANCHORS[mask], STRIDES[mask])
    boxes[:, [0, 2]] *= (img_w / 320)
    boxes[:, [1, 3]] *= (img_h / 320)

    indices = cv2.dnn.NMSBoxes(boxes.tolist(), score_feat[mask].tolist(), CONF_THRESHOLD, IOU_THRESHOLD)
    res = []
    if len(indices) > 0:
        for i in indices.flatten():
            b = boxes[i].astype(int)
            res.append({'bbox': b, 'cx': (b[0] + b[2]) // 2, 'cy': (b[1] + b[3]) // 2})
    return res


# === PnP核心逻辑 ===
def get_pnp_pose(detections):
    if len(detections) != TARGET_COUNT:
        return None, None

    # 按照画面中从左到右排序，严格匹配 OBJ_POINTS 的顺序
    detections.sort(key=lambda t: t['cx'])
    img_points = np.array([[t['cx'], t['cy']] for t in detections], dtype=np.float32)

    # solvePnP 计算
    success, rvec, tvec = cv2.solvePnP(OBJ_POINTS, img_points, CAMERA_MATRIX, DIST_COEFFS)

    if success:
        # tvec[2] 是 Z轴(深度)，单位 cm -> 转为 m
        distance_m = (tvec[2][0] / 100.0) * CORRECTION_FACTOR

        # 旋转矩阵计算偏航角 (Yaw)
        rmat, _ = cv2.Rodrigues(rvec)
        # Yaw 代表小车轴线与无人机正面法线的夹角
        yaw = np.degrees(np.arctan2(rmat[0, 2], rmat[2, 2]))

        # 水平偏差 (cm)，可以用来判断是否正好正对着无人机中心 (tvec[1] 在此坐标系下通常对应水平位移)
        offset_x_cm = tvec[1][0]

        return distance_m, yaw
    return None, None


def main():
    camera = ThreadedCamera(RTSP_URL)
    if camera.stopped: return

    # --- 新增：初始化 UDP socket，准备将画面发给主控制台 ---
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dashboard_addr = ("127.0.0.1", 5555)

    # Hailo 模型加载
    vdevice = VDevice()
    hef = HEF(HEF_FILE)
    net_group = vdevice.configure(hef, ConfigureParams.create_from_hef(hef, HailoStreamInterface.PCIe))[0]
    in_params = InputVStreamParams.make(net_group, format_type=FormatType.UINT8)
    out_params = OutputVStreamParams.make(net_group, format_type=FormatType.FLOAT32)

    with net_group.activate(net_group.create_params()):
        with InferVStreams(net_group, in_params, out_params) as pipeline:
            while True:
                has_frame, frame = camera.read()
                if not has_frame:
                    time.sleep(0.01) # 防止卡顿
                    continue

                h, w = frame.shape[:2]
                center_x, center_y = w // 2, h // 2

                # 预处理与推理
                input_img = cv2.cvtColor(cv2.resize(frame, (320, 320)), cv2.COLOR_BGR2RGB)
                results = pipeline.infer(np.expand_dims(input_img, axis=0))
                detections = yolo_postprocess_dfl(results, w, h)

                # 画准星
                cv2.drawMarker(frame, (center_x, center_y), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)

                if len(detections) == TARGET_COUNT:
                    dist, yaw = get_pnp_pose(detections)
                    if dist is not None:
                        # 结果显示
                        info_color = (0, 255, 255)  # 黄色
                        cv2.putText(frame, f"Dist: {dist:.3f} m", (center_x + 20, center_y - 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, info_color, 2)
                        cv2.putText(frame, f"Yaw: {yaw:.2f} deg", (center_x + 20, center_y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, info_color, 2)

                        for d in detections:
                            cv2.rectangle(frame, (d['bbox'][0], d['bbox'][1]), (d['bbox'][2], d['bbox'][3]),
                                          (0, 255, 0), 2)
                else:
                    cv2.putText(frame, f"Detecting: {len(detections)}/5", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

                # ========================================================
                # 修改点：移除 cv2.imshow，将画面压缩通过 UDP 发送给主控制台
                # ========================================================
                try:
                    # 将画面缩小到 640x480 以确保 UDP 包不会超过 64KB 限制
                    display_frame = cv2.resize(frame, (640, 480))
                    # 压缩为 JPEG (质量 60)
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
                    result, encoded_frame = cv2.imencode('.jpg', display_frame, encode_param)
                    if result:
                        udp_sock.sendto(encoded_frame.tobytes(), dashboard_addr)
                except Exception as e:
                    pass # 忽略报错，默默继续

    camera.release()
    udp_sock.close() # 退出时关闭 socket

if __name__ == "__main__":
    main()