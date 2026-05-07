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

# 相机地址
RTSP_URL = "rtsp://192.168.2.10:554/user=admin&password=&channel=1&stream=1.sdp?"

TARGET_COUNT = 5

# 【UI 美化配置 - 精致模式】
FONT_SCALE = 0.6
FONT_THICKNESS = 1
BOX_THICKNESS = 1
LINE_THICKNESS = 1
POINT_RADIUS = 4
TEXT_COLOR = (0, 255, 255)

# 阈值设置
CONF_THRESHOLD = 0.65
IOU_THRESHOLD = 0.65

# FFMPEG 极速低延迟配置
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"


# ===========================================

# === 锚点生成 ===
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
        print(f"🚀 连接相机 (UI精致版)...")
        self.capture = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.capture.isOpened():
            print("❌ 无法连接相机！")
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
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.new_frame_available:
                self.new_frame_available = False
                return True, self.frame.copy()
            else:
                return False, None

    def release(self):
        self.stopped = True
        self.t.join()
        self.capture.release()


# === DFL 解码 ===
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
    box_feat = None
    score_feat = None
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

    boxes_xyxy = decode_boxes(box_feat, anchors, strides)

    scale_x = img_w / 320
    scale_y = img_h / 320

    boxes_xyxy[:, 0] *= scale_x
    boxes_xyxy[:, 1] *= scale_y
    boxes_xyxy[:, 2] *= scale_x
    boxes_xyxy[:, 3] *= scale_y
    boxes_xyxy = boxes_xyxy.astype(int)

    indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), scores.tolist(), CONF_THRESHOLD, IOU_THRESHOLD)

    final_results = []
    if len(indices) > 0:
        for i in indices.flatten():
            box = boxes_xyxy[i]
            final_results.append({'conf': float(scores[i]), 'class': 0, 'bbox': box.tolist()})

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

    print("✅ 系统运行中...")

    # 1. 在循环前显式创建窗口
    window_name = "Hailo Ultimate"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    with network_group.activate():
        with InferVStreams(network_group, input_params, output_params) as pipeline:

            last_valid_targets = []
            is_holding = False

            while True:
                has_new_frame, frame = camera.read()

                if not has_new_frame or frame is None:
                    time.sleep(0.001)
                    continue

                h, w = frame.shape[:2]
                cx_screen, cy_screen = w // 2, h // 2

                # 推理
                resized_img = cv2.resize(frame, (320, 320))
                input_data = np.expand_dims(resized_img, axis=0)

                t0 = time.time()
                infer_results = pipeline.infer(input_data)
                detections = yolo_postprocess_dfl(infer_results, w, h)
                fps = 1.0 / (time.time() - t0)

                # 提取目标
                current_targets = []
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    current_targets.append({'cx': cx, 'cy': cy})

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), BOX_THICKNESS)
                    cv2.putText(frame, f"{det['conf']:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0),
                                1)

                # 测距与绘制
                display_targets = []

                if len(current_targets) == TARGET_COUNT:
                    current_targets.sort(key=lambda t: t['cx'])
                    last_valid_targets = current_targets
                    display_targets = current_targets
                    is_holding = False
                    status_text = "LOCKED"
                    status_color = (0, 255, 0)
                else:
                    if len(last_valid_targets) == TARGET_COUNT:
                        display_targets = last_valid_targets
                        is_holding = True
                        status_text = f"HOLDING ({len(current_targets)})"
                        status_color = (0, 0, 255)
                    else:
                        status_text = f"SEARCHING...({len(current_targets)})"
                        status_color = (0, 255, 255)

                cv2.circle(frame, (20, 20), 8, status_color, -1)
                cv2.putText(frame, status_text, (35, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1)
                cv2.putText(frame, f"FPS: {int(fps)}", (w - 100, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

                cv2.circle(frame, (cx_screen, cy_screen), 3, (255, 0, 255), -1)

                if display_targets:
                    line_color = (255, 100, 0) if not is_holding else (100, 100, 100)
                    text_color = TEXT_COLOR if not is_holding else (200, 200, 200)

                    for i, t in enumerate(display_targets):
                        cv2.circle(frame, (t['cx'], t['cy']), POINT_RADIUS, (0, 0, 255), -1)
                        cv2.putText(frame, str(i + 1), (t['cx'] - 5, t['cy'] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (0, 0, 255), 1)

                    for i in range(len(display_targets) - 1):
                        p1, p2 = display_targets[i], display_targets[i + 1]
                        dist = math.sqrt((p1['cx'] - p2['cx']) ** 2 + (p1['cy'] - p2['cy']) ** 2)

                        cv2.line(frame, (p1['cx'], p1['cy']), (p2['cx'], p2['cy']), line_color, LINE_THICKNESS)
                        mid_x, mid_y = (p1['cx'] + p2['cx']) // 2, (p1['cy'] + p2['cy']) // 2
                        cv2.putText(frame, f"{int(dist)}", (mid_x, mid_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    text_color, 1)

                    mid_target = display_targets[len(display_targets) // 2]
                    cv2.line(frame, (mid_target['cx'], mid_target['cy']), (cx_screen, cy_screen), (0, 255, 255),
                             LINE_THICKNESS)

                    dx = mid_target['cx'] - cx_screen
                    dy = mid_target['cy'] - cy_screen
                    dist_center = int(math.sqrt(dx ** 2 + dy ** 2))

                    cv2.putText(frame, f"Dist: {dist_center}", (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 255), 1)
                    cv2.putText(frame, f"DX:{dx} DY:{dy}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100),
                                1)

                # ========================================================
                # 2. 【核心修复】先检查窗口是否存在，如果已关闭，直接跳出循环
                #    不要等到 imshow 重建窗口后再检查！
                # ========================================================
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        print("检测到窗口关闭，程序退出。")
                        break
                except:
                    # 防止 getWindowProperty 在某些极特殊情况下报错
                    break

                cv2.imshow(window_name, cv2.resize(frame, (1024, 768)))

                # 3. 按 'q' 也可以退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()