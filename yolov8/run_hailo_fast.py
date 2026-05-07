import cv2
import threading
import time
import os
import numpy as np
from hailo_platform import (HEF, VDevice, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType,
                            ConfigureParams, HailoStreamInterface)

# ================= 配置区域 =================
HEF_FILE = "best_s_320.hef"

# 你的相机 RTSP 地址 (你验证过能连通的那个)
# 注意：密码为空时，有时候需要保留 password= 后面什么都不写
RTSP_URL = "rtsp://192.168.2.10:554/user=admin&password=&channel=1&stream=0.sdp?"

TARGET_COUNT = 5
CONF_THRESHOLD = 0.60
IOU_THRESHOLD = 0.45

# ===========================================
# 【核心黑科技】FFMPEG 极速低延迟配置
# 1. rtsp_transport;tcp: 使用TCP传输，防止花屏
# 2. fflags;nobuffer: 禁用水管缓存，数据来了马上画
# 3. max_delay;0: 最大延迟设为0
# ===========================================
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0"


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


class FastStream:
    def __init__(self):
        print(f"🚀 正在尝试连接相机 (FFMPEG 极速版)...")
        print(f"📡 地址: {RTSP_URL}")

        # 使用默认后端 (FFMPEG)，但依靠上面的环境变量加速
        self.cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

        # 将缓冲区设为最小 (虽然对 RTSP 流效果有限，但必须设)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            print("❌ 无法连接相机！")
            self.stopped = True
            return

        self.ret = False
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()

        self.t = threading.Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()
        print("✅ 相机已连接！")

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                # 如果断流，稍作等待尝试重连 (简单处理)
                time.sleep(0.01)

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
    stream = FastStream()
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
            print("🚀 系统运行中 (极速 FFMPEG 版)...")

            while True:
                ret, frame = stream.read()
                if not ret or frame is None:
                    time.sleep(0.005)
                    continue

                h, w = frame.shape[:2]

                # 雄迈相机颜色测试：
                # 如果发现颜色反了（红变蓝），请启用下面这行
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

                cv2.imshow("Hailo Fast", cv2.resize(frame, (1024, 768)))

                if cv2.waitKey(1) & 0xFF == ord('q'): break

    stream.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()