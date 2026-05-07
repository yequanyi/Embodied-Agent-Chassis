import cv2
import threading
import time
import os
import numpy as np
from hailo_platform import (HEF, VDevice, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType,
                            ConfigureParams, HailoStreamInterface)

# ================= 配置区域 =================
HEF_FILE = "best_s_320.hef"

# 你的相机信息
CAM_IP = "192.168.2.10"  # 已更新为你提供的 IP
CAM_USER = "admin"
CAM_PWD = ""  # 你的密码是空的

# 雄迈相机专用极速 GStreamer 管道
# 核心技术：latency=0 (零缓冲) + drop=1 (只取最新帧) + avdec_h264 (快速解码)
GST_PIPELINE = (
    f"rtspsrc location=rtsp://{CAM_IP}:554/user={CAM_USER}&password={CAM_PWD}&channel=1&stream=0.sdp? "
    "latency=0 ! "  # 【关键】告诉相机不要缓冲，有多少发多少
    "rtph264depay ! "  # 解包
    "h264parse ! "
    "avdec_h264 ! "  # 解码 (如果有v4l2h264dec也可以用，但avdec兼容性最好)
    "videoconvert ! "
    "video/x-raw, format=BGR ! "  # 转为 OpenCV 需要的 BGR 格式
    "appsink drop=1 sync=false"  # 【关键】sync=false 表示不进行时钟同步，尽最大可能快
)

TARGET_COUNT = 5
CONF_THRESHOLD = 0.60  # 调整后的置信度
IOU_THRESHOLD = 0.45  # 调整后的 IOU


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


class GStreamerStream:
    def __init__(self):
        print(f"🚀 正在尝试连接雄迈相机 (GStreamer 硬件加速)...")
        print(f"📡 地址: {CAM_IP}")

        # 使用 GStreamer 后端
        self.cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)

        if not self.cap.isOpened():
            print("❌ 无法连接相机！请检查：")
            print("   1. 网线插好了吗？")
            print("   2. 树莓派能 ping 通 192.168.2.10 吗？")
            self.stopped = True
            return

        self.ret = False
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()

        self.t = threading.Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()
        print("✅ 极速流已连接！延迟应在 100ms 以内")

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def release(self):
        self.stopped = True
        self.t.join()
        self.cap.release()


# === DFL 解码算法 (保持不变) ===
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
    stream = GStreamerStream()
    if getattr(stream, 'stopped', True): return

    print(f"🚀 加载模型: {HEF_FILE} ...")

    target = VDevice()
    hef = HEF(HEF_FILE)
    configure_params = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
    network_groups = target.configure(hef, configure_params)
    network_group = network_groups[0]

    input_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
    output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

    print("✅ NPU 激活中...")

    with network_group.activate():
        with InferVStreams(network_group, input_params, output_params) as pipeline:
            print("🚀 系统运行中 (雄迈极速版)...")

            while True:
                ret, frame = stream.read()
                if not ret or frame is None:
                    time.sleep(0.005)
                    continue

                h, w = frame.shape[:2]
                # 雄迈的颜色通常不需要转，如果发现红色变蓝色，取消下面这行的注释
                # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                resized_img = cv2.resize(frame, (320, 320))
                input_data = np.expand_dims(resized_img, axis=0)

                t0 = time.time()
                infer_results = pipeline.infer(input_data)
                detections = yolo_postprocess_dfl(infer_results, w, h)
                fps = 1.0 / (time.time() - t0)

                # 绘制
                for det in detections:
                    x1, y1, x2, y2 = det['bbox']
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{det['conf']:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0),
                                2)

                cv2.putText(frame, f"FPS: {int(fps)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

                # 为了防止卡顿，可以把 imshow 缩小一点
                cv2.imshow("Hailo XM", cv2.resize(frame, (1024, 768)))

                if cv2.waitKey(1) & 0xFF == ord('q'): break

    stream.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()