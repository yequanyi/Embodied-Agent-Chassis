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
CAMERA_SOURCE = "rtsp://192.168.2.10:554/user=admin&password=&channel=1&stream=0.sdp?"
TARGET_COUNT = 5

# 字体设置
FONT_SCALE = 1.5
FONT_THICKNESS = 3
TEXT_COLOR = (0, 255, 255)

# 阈值设置 (调回正常值)
CONF_THRESHOLD = 0.75
IOU_THRESHOLD = 0.65
# ===========================================

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


# === 预先生成锚点 (Anchors) ===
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


class LowLatencyStream:
    def __init__(self, url):
        self.url = url
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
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
        print("✅ 摄像头已连接 (TCP稳定模式)")

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                if ret:
                    self.ret = ret
                    self.frame = frame
                else:
                    time.sleep(0.005)

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def release(self):
        self.stopped = True
        self.t.join()
        self.cap.release()


# === DFL 解码算法 ===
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

    # 【修复】更强壮的层匹配逻辑
    for name, out in outputs.items():
        # 如果包含 64 这个维度，肯定是 Box 层
        if 64 in out.shape:
            # 强制 reshape 成 (2100, 64)
            # 这里的 -1 会自动处理 (1, 1, 2100, 64) 这种情况
            reshaped = out.reshape(-1, 64)
            if reshaped.shape[0] == 2100:
                box_feat = reshaped

        # 如果包含 2100 但不包含 64，肯定是 Score 层
        elif 2100 in out.shape:
            # 强制压平成 (2100,)
            reshaped = out.reshape(-1)
            if reshaped.shape[0] == 2100:
                score_feat = reshaped

    if box_feat is None or score_feat is None:
        # 只打印一次错误，避免刷屏 (这里我直接不打印了，返回空即可)
        return []

    scores = score_feat  # 已经是 (2100,)

    mask = scores > CONF_THRESHOLD
    if not np.any(mask):
        return []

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
            final_results.append({
                'conf': float(scores[i]),
                'class': 0,
                'bbox': box.tolist()
            })

    return final_results


def main():
    stream = LowLatencyStream(CAMERA_SOURCE)
    if stream.stopped: return

    print(f"🚀 [DFL解码+修复版] 加载模型: {HEF_FILE} ...")

    target = VDevice()
    hef = HEF(HEF_FILE)
    configure_params = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
    network_groups = target.configure(hef, configure_params)
    network_group = network_groups[0]

    input_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
    output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

    print("✅ NPU 就绪，激活中...")

    with network_group.activate():
        with InferVStreams(network_group, input_params, output_params) as pipeline:
            print("🚀 系统运行中...")
            last_valid_targets = []
            is_holding = False

            while True:
                ret, frame = stream.read()
                if not ret or frame is None:
                    time.sleep(0.005)
                    continue

                h, w = frame.shape[:2]
                cx_screen, cy_screen = w // 2, h // 2

                input_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized_img = cv2.resize(input_frame, (320, 320))
                input_data = np.expand_dims(resized_img, axis=0)

                t0 = time.time()
                infer_results = pipeline.infer(input_data)

                detections = yolo_postprocess_dfl(infer_results, w, h)
                fps = 1.0 / (time.time() - t0)

                current_targets = []
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    current_targets.append({'cx': cx, 'cy': cy})

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame, f"{det['conf']:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0),
                                2)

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

                cv2.circle(frame, (30, 30), 15, status_color, -1)
                cv2.putText(frame, status_text, (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)
                cv2.putText(frame, f"FPS: {int(fps)}", (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.circle(frame, (cx_screen, cy_screen), 10, (255, 0, 255), -1)

                if display_targets:
                    line_color = (255, 100, 0) if not is_holding else (100, 100, 100)
                    text_color = TEXT_COLOR if not is_holding else (200, 200, 200)

                    for i, t in enumerate(display_targets):
                        cv2.circle(frame, (t['cx'], t['cy']), 8, (0, 0, 255), -1)
                        cv2.putText(frame, str(i + 1), (t['cx'] - 10, t['cy'] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                                    FONT_SCALE, (0, 0, 255), FONT_THICKNESS)

                    for i in range(len(display_targets) - 1):
                        p1, p2 = display_targets[i], display_targets[i + 1]
                        dist = math.sqrt((p1['cx'] - p2['cx']) ** 2 + (p1['cy'] - p2['cy']) ** 2)
                        cv2.line(frame, (p1['cx'], p1['cy']), (p2['cx'], p2['cy']), line_color, 3)
                        mid_x, mid_y = (p1['cx'] + p2['cx']) // 2, (p1['cy'] + p2['cy']) // 2
                        cv2.putText(frame, f"{int(dist)}", (mid_x, mid_y - 20), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                                    text_color, FONT_THICKNESS)

                    mid_target = display_targets[len(display_targets) // 2]
                    cv2.line(frame, (mid_target['cx'], mid_target['cy']), (cx_screen, cy_screen), (0, 255, 255), 4)

                    dx = mid_target['cx'] - cx_screen
                    dy = mid_target['cy'] - cy_screen
                    dist_center = int(math.sqrt(dx ** 2 + dy ** 2))
                    cv2.putText(frame, f"Dist: {dist_center}", (20, h - 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                                (0, 255, 255), 3)
                    cv2.putText(frame, f"DX:{dx} DY:{dy}", (20, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 255, 100),
                                3)

                cv2.imshow("Hailo System", cv2.resize(frame, (1024, 768)))
                if cv2.waitKey(1) & 0xFF == ord('q'): break

    stream.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()