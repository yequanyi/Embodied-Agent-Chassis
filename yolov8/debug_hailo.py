import cv2
import numpy as np
import os
from hailo_platform import (HEF, VDevice, InferVStreams, InputVStreamParams, OutputVStreamParams, FormatType,
                            ConfigureParams, HailoStreamInterface)

# ================= 配置 =================
HEF_FILE = "best_s_320.hef"
# =======================================

# 尝试修复 Qt 报错 (强制使用 xcb)
os.environ["QT_QPA_PLATFORM"] = "xcb"


def inspect_model():
    print(f"🔍 [诊断模式] 正在分析模型: {HEF_FILE} ...")

    try:
        target = VDevice()
        hef = HEF(HEF_FILE)

        # 打印 HEF 里的输入输出信息
        print("\n📋 模型元数据 (HEF Info):")
        inputs = hef.get_input_vstream_infos()
        outputs = hef.get_output_vstream_infos()

        for i, info in enumerate(inputs):
            print(f"   [Input {i}] 名: {info.name}, 形状: {info.shape}, 格式: {info.format.type}")

        for i, info in enumerate(outputs):
            print(f"   [Output {i}] 名: {info.name}, 形状: {info.shape}, 格式: {info.format.type}")

        # 配置并激活
        configure_params = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
        network_groups = target.configure(hef, configure_params)
        network_group = network_groups[0]

        input_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
        output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)

        print("\n🚀 正在进行一次推理测试...")

        with network_group.activate():
            with InferVStreams(network_group, input_params, output_params) as pipeline:
                # 造一个 320x320 的纯黑假图片
                dummy_input = np.zeros((1, 320, 320, 3), dtype=np.uint8)

                # 推理
                results = pipeline.infer(dummy_input)

                print("\n✅ 推理成功！收到以下输出数据:")
                print("=" * 40)

                # 【关键】打印实际收到的数据形状
                for name, data in results.items():
                    print(f"🔹 层名称: '{name}'")
                    print(f"   - 数据形状 (Shape): {data.shape}")
                    print(f"   - 数据类型 (Dtype): {data.dtype}")

                    # 尝试分析它是不是我们要找的层
                    if data.shape[-1] == 5 or (len(data.shape) > 1 and data.shape[1] == 5):
                        print("   ✅ **这个看起来像目标层！**")
                    else:
                        print("   ❌ 这个不太像目标层")
                    print("-" * 20)

                print("=" * 40)
                print("请把上面 'Shape' 的信息截图或复制发给我！")

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")


if __name__ == "__main__":
    inspect_model()