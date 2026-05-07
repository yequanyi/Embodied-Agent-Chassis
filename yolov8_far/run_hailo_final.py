import cv2
import threading
import time
import os
import math
import numpy as np
from hailo_platform import (HEF, VDevice, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType,
                            ConfigureParams, HailoStreamInterface)

# ================= 配置区域 =================
HEF_FILE = "best_s_320.hef"
# 相机地址 (请确认IP正确)
RTSP_URL = "rtsp://192.168.1.10:554/user=admin&password=&channel=1&stream=1.sdp?"

TARGET_COUNT = 5  # 目标锁定数量

# 阈值设置
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.70

# FFMPEG 极速低延迟配置
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"

# UI 颜色配置
COLOR_CENTER_LINE = (0, 255, 255)  # 黄色中线
COLOR_LOCKED = (0, 255, 0)  # 绿色锁定
COLOR_SEARCHING = (0, 165, 255)  # 橙色搜索
COLOR_DIST_LINE = (0, 0, 255)  # 红色距离线


# ===========================================

# === 锚点生成 (DFL解码必需) ===
def generate_anchors(strides=[8, 16, 32], input_size=320):
    anchors = []
    stride_tensor = []
    for stride in strides:
        h, w = input_size // stride, input_size // stride
        xv, yv = np.meshgrid(np.arange(w), np.arange(h))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2) + 0.5
        anchors.append(grid)
        stride_tensor.append(np.full((h * w, 1), stride))
    return np.concatenate(anchors), np.concatenate(stride_tensor)


ANCHORS, STRIDES = generate_anchors()


# === 多线程无缓冲相机 ===
class ThreadedCamera:
    def __init__(self, src):
        print(f"🚀 连接相机: {src}")
        self.capture = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.capture.isOpened():
            print("❌ 无法连接相机！请检查网络。")
            self.stopped = True
            return

        self.stopped = False
        self.frame = None
        self.lock = threading.Lock()
        self.new_frame_available = False

        self.t = threading.Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()
        print("✅ 相机已启动")

    def update(self):
        while not self.stopped:
            ret, frame = self.capture.read()
            if ret:
                with self.lock:
                    self.frame = frame
                    self.new_frame_available = True
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.new_frame_available:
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


# === DFL 解码核心逻辑 ===
def decode_boxes(dfl_feat, anchors, strides):
    n_anchors = dfl_feat.shape[0]
    pred_dist = dfl_feat.reshape(n_anchors, 4, 16)
    max_val = np.max(pred_dist, axis=2, keepdims=True)
    exp_val = np.exp(pred_dist - max_val)
    softmax_val = exp_val / np.sum(exp_val, axis=2, keepdims=True)
    indices = np.arange(16, dtype=np.float32)
    dist = np.sum(softmax_val * indices, axis=2)
    lt, rb = dist[:, :2], dist[:, 2:]
    x1y1 = anchors - lt
    x2y2 = anchors + rb
    return np.concatenate([x1y1, x2y2], axis=1) * strides


def yolo_postprocess_dfl(outputs, img_w, img_h):
    # 自动寻找对应的输出层
    box_feat = None
    score_feat = None

    # 遍历输出字典，根据形状判断哪个是框，哪个是分
    for name, out in outputs.items():
        if 64 in out.shape:
            reshaped = out.reshape(-1, 64)
            if reshaped.shape[0] == 2100: box_feat = reshaped
        elif 2100 in out.shape:
            reshaped = out.reshape(-1)
            if reshaped.shape[0] == 2100: score_feat = reshaped

    if box_feat is None or score_feat is None: return []

    scores = score_feat
    mask = scores > CONF_THRESHOLD
    if not np.any(mask): return []

    scores = scores[mask]
    box_feat = box_feat[mask]
    anchors = ANCHORS[mask]
    strides = STRIDES[mask]

    # 解码坐标
    boxes_xyxy = decode_boxes(box_feat, anchors, strides)

    # 映射回原图尺寸
    scale_x = img_w / 320
    scale_y = img_h / 320

    boxes_xyxy[:, 0] *= scale_x
    boxes_xyxy[:, 1] *= scale_y
    boxes_xyxy[:, 2] *= scale_x
    boxes_xyxy[:, 3] *= scale_y
    boxes_xyxy = boxes_xyxy.astype(int)

    # NMS
    indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), scores.tolist(), CONF_THRESHOLD, IOU_THRESHOLD)

    final_results = []
    if len(indices) > 0:
        for i in indices.flatten():
            box = boxes_xyxy[i]
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            final_results.append({'conf': float(scores[i]), 'bbox': box.tolist(), 'cx': cx, 'cy': cy})

    return final_results


def main():
    camera = ThreadedCamera(RTSP_URL)
    if getattr(camera, 'stopped', True): return

    print(f"🚀 加载模型: {HEF_FILE} ...")

    target = VDevice()
    hef = HEF(HEF_FILE)
    configure_params = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
    network_groups = target.configure(hef, configure_params)
    network_group = network_groups[0]

    input_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
    output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

    print("✅ 系统就绪，开始推理...")

    window_name = "Hailo Vertical Distance"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # 激活网络
    with network_group.activate(network_group.create_params()):
        with InferVStreams(network_group, input_params, output_params) as pipeline:

            while True:
                has_new_frame, frame = camera.read()
                if not has_new_frame or frame is None:
                    time.sleep(0.001)
                    continue

                h, w = frame.shape[:2]
                screen_center_x = w // 2

                # 绘制屏幕垂直中线
                cv2.line(frame, (screen_center_x, 0), (screen_center_x, h), COLOR_CENTER_LINE, 2)

                # === 【关键修改开始】预处理 ===
                # 1. Resize
                resized_img = cv2.resize(frame, (320, 320))

                # 2. BGR 转 RGB (OpenCV读的是BGR，模型要RGB)
                # 如果没有这一步，识别率会极低！
                resized_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)

                # 3. 增加 Batch 维度
                input_data = np.expand_dims(resized_img, axis=0)
                # === 【关键修改结束】 ===

                # 直接推理
                infer_results = pipeline.infer(input_data)

                # 后处理
                detections = yolo_postprocess_dfl(infer_results, w, h)

                # 状态逻辑
                valid_targets = detections

                if len(valid_targets) == TARGET_COUNT:
                    status_text = "LOCKED"
                    status_color = COLOR_LOCKED

                    # 按照 X 轴排序，找中间的
                    valid_targets.sort(key=lambda t: t['cx'])

                    # 遍历所有目标画框
                    for i, t in enumerate(valid_targets):
                        cx, cy = t['cx'], t['cy']
                        x1, y1, x2, y2 = t['bbox']

                        # 绘制目标框
                        cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)

                        # 计算到中线的水平距离 (垂直距离)
                        dist_to_center = cx - screen_center_x

                        # 画中心点
                        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

                        # 【核心】画出到中线的水平连线
                        cv2.line(frame, (cx, cy), (screen_center_x, cy), COLOR_DIST_LINE, 1)

                        # 显示距离数值
                        cv2.putText(frame, f"{dist_to_center}", (cx, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CENTER_LINE, 2)

                else:
                    status_text = f"SEARCHING {len(valid_targets)}/{TARGET_COUNT}"
                    status_color = COLOR_SEARCHING
                    for t in valid_targets:
                        x1, y1, x2, y2 = t['bbox']
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)

                # 显示状态栏
                cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)

                # 显示画面
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()