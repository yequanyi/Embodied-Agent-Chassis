# Embodied-Agent-Chassis

> **基于 LLM 驱动的多 Agent 具身智能底盘控制系统 · 实现非标环境下的视觉对齐与异常自愈**

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Raspberry%20Pi%205-brightgreen" alt="Platform">
  <img src="https://img.shields.io/badge/Edge%20AI-Hailo--8L%20NPU-blue" alt="Edge AI">
  <img src="https://img.shields.io/badge/Detection-YOLOv8-yellow" alt="YOLOv8">
  <img src="https://img.shields.io/badge/Protocol-Modbus%20TCP-orange" alt="Modbus TCP">
  <img src="https://img.shields.io/badge/UI-PyQt5-purple" alt="PyQt5">
  <img src="https://img.shields.io/badge/Load-50kg%20Chassis-red" alt="50kg Chassis">
</p>

---

## 📸 项目概览

<!-- 这里建议替换为你的实物照片 -->
<div align="center">
  <table>
    <tr>
      <td><img src="./docs/assets/chassis_photo.jpg" alt="底盘实物" width="400"/></td>
      <td><img src="./docs/assets/dashboard_screenshot.png" alt="控制面板" width="400"/></td>
    </tr>
    <tr>
      <td align="center"><b>50kg 履带底盘（100mm 履带）</b></td>
      <td align="center"><b>PyQt5 中央控制面板</b></td>
    </tr>
  </table>
</div>

---

## 🧠 背景与痛点

在 **非标环境工业车辆视觉联调** 场景中，传统方案通常高度依赖人工标定和硬编码的位姿补偿逻辑。实践证明，这种方式存在两大根本性困境：

1. **硬编码的脆弱性**：当底盘在复杂地形（碎石、沙土、斜坡）上运行时，摩擦力和地面反作用力高度非线性，预设的姿态解算公式几乎无法覆盖所有工况。
2. **小角度姿态解算的精度瓶颈**：传统 PnP 解算在小偏转角下极易受噪声干扰，导致位姿估计抖动剧烈，进而使闭环控制系统产生振荡或发散。

**本项目提出**：利用 **LLM ReAct 推理框架** 作为中央决策大脑，白盒化接管 PnP 解算后的位姿偏差分析，动态生成补偿策略，替代传统硬编码逻辑，让底盘具备在复杂环境下的 **视觉对齐能力** 与 **异常自愈能力**。

---

## 🏗️ 核心架构与逻辑流

```
┌─────────────────────────────────────────────────────────────────┐
│                     🧠 LLM Agent (推理大脑)                      │
│   ┌──────────────┐   ┌────────────────┐   ┌─────────────────┐  │
│   │  ReAct 推理   │──▶│  偏差分析引擎   │──▶│ 动态补偿策略生成  │  │
│   └──────────────┘   └────────────────┘   └─────────────────┘  │
├───────────────────────────┬─────────────────────────────────────┤
│                           │                                     │
│         ┌─────────────────▼──────────────────┐                 │
│         │         🔍 感知层 (Perception)       │                 │
│         │  ┌──────────────────────────────┐  │                 │
│         │  │  Raspberry Pi 5 + Hailo-8L   │  │                 │
│         │  │        YOLOv8 目标检测        │  │                 │
│         │  │    高频推理 (30+ FPS)         │  │                 │
│         │  └──────────────┬───────────────┘  │                 │
│         └─────────────────┼──────────────────┘                 │
│                           │                                     │
│         ┌─────────────────▼──────────────────┐                 │
│         │      📐 位姿解算 (PnP Solver)        │                 │
│         │   solvePnP + 相机标定参数 + 5点对应   │                 │
│         │   输出: 距离(m)、偏航角(°)、水平偏差    │                 │
│         └─────────────────┬──────────────────┘                 │
│                           │                                     │
│         ┌─────────────────▼──────────────────┐                 │
│         │       ⚙️ 控制层 (Control)            │                 │
│         │  ┌──────────────────────────────┐  │                 │
│         │  │   Modbus TCP 协议写入 PLC     │  │                 │
│         │  │   寄存器 0x204, 0x206         │  │                 │
│         │  │   驱动 50kg 重型底盘精准动作    │  │                 │
│         │  └──────────────────────────────┘  │                 │
│         └────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

### 感知层：边缘端实时检测

- **硬件**：Raspberry Pi 5 + Hailo-8L 神经处理单元（13 TOPS）
- **模型**：YOLOv8s（输入 320×320，经 HEF 转换后推理）
- **性能**：在边缘端实现 **30+ FPS** 稳定的高频目标检测
- **功能**：实时检测 5 个特征点，为 PnP 解算提供稳定的 2D-3D 对应关系

### 推理大脑：LLM Agent 接管姿态解算

传统 PnP 解算仅输出原始位姿数据，而本项目由 LLM Agent 接管后续分析：

1. **接收感知数据**：距离 (m)、偏航角 (°)、水平偏差 (cm)
2. **白盒化推理**：结合相机内参、地面摩擦系数估计、底盘结构参数，Agent 分析当前位姿偏差是否在可接受范围内
3. **动态生成补偿策略**：Agent 通过 ReAct 框架，输出具体的底盘动作指令（前进/后退/原地转向调节）

### 控制层：低延迟执行

- **通信协议**：Modbus TCP，毫秒级写入
- **PLC 寄存器映射**：
  - `0x204` — 左履带速度/方向
  - `0x206` — 右履带速度/方向
- **执行能力**：50kg 级履带底盘，100mm 履带宽度，具备原地转向能力

---

## 🛠️ 技术栈概览

### 硬件

| 组件 | 型号/规格 | 作用 |
|------|-----------|------|
| 核心计算单元 | Raspberry Pi 5 | 主控运算与通信调度 |
| 边缘 AI 加速器 | Hailo-8L (13 TOPS) | YOLOv8 模型推理加速 |
| 底层执行器 | PLC + 50kg 履带底盘 | 高扭矩动力输出 |
| 履带规格 | 100mm 宽幅履带 | 增强复杂地形通过性 |
| 视觉传感器 | RTSP 工业相机 / Pi Camera 2 | 目标识别与定位 |
| 推杆执行器 | GPIO 双路推杆 | 机械对接/分离动作 |

### 软件 & 算法

| 层级 | 技术 | 用途 |
|------|------|------|
| 目标检测 | **YOLOv8** (YOLOv8s) | 5 点特征实时检测 |
| 位姿解算 | **OpenCV solvePnP** | 2D-3D 对应 → 6-DoF 姿态 |
| 边缘推理框架 | **HailoRT** (hailo_platform) | NPU 模型加载与流水线推理 |
| 通信协议 | **Modbus TCP** | PLC 寄存器读写控制 |
| 上位机界面 | **PyQt5** | 中央控制台 (视频/状态/控制) |
| 电池监控 | **Tkinter** → PyQt5 统一 | BMS 协议数据解析 |
| AI 决策框架 | **LLM ReAct** | 位姿偏差分析与补偿策略生成 |
| 底层 IO | **gpiozero** | 推杆电机 GPIO 控制 |

---

## 📊 性能与落地成果

| 指标 | 数值 | 对比/说明 |
|------|------|-----------|
| 视觉检测帧率 | **≥30 FPS** (320×320 输入) | Hailo-8L 边缘推理 |
| PnP 解算精度 | 厘米级距离误差 | 经 AprilTag 标定校正 |
| 传统联调时间缩短 | **预估 60%+** | LLM Agent 替代人工硬编码调试 |
| 原地转向成功率 | **显著提升** | 动态补偿策略适应地形摩擦力变化 |
| 通信延迟 | **<10ms** (Modbus TCP) | PLC 寄存器写入响应 |
| 底盘负载能力 | **50 kg** | 100mm 宽履带 |

---

## 📂 项目结构

```
Embodied-Agent-Chassis/
├── dashboard.py              # PyQt5 中央控制台 (主界面)
├── yolov8/                   # 近距 YOLOv8 + Hailo 推理
│   ├── run_final.py          # 近距检测主程序
│   ├── run_hailo_system.py   # Hailo 系统化推理
│   └── best_s_320.hef        # YOLOv8s 模型 (HEF 格式)
├── yolov8_far/               # 远距 PnP 视觉对齐
│   ├── run_pnp.py            # PnP 解算 + YOLO 检测
│   └── best_s_320.hef        # 远距模型
├── drive/                    # 底盘驱动 & 相机
│   └── drive_display.py      # Pi Camera 2 监控
├── IO/                       # 推杆执行器控制
│   ├── actuators.py          # GPIO 推杆驱动
│   ├── main_trigger.py       # 物理开关触发推杆
│   ├── manual_pull.py        # 手动拉回推杆
│   ├── io.py                 # 开关状态检测
│   └── io_push_pull.py       # 推杆循环测试
├── battery/                  # 电池管理系统
│   ├── battery.py            # Tkinter BMS 监控
│   └── battery_charging.py   # 充电控制逻辑
├── docs/                     # 文档与图片资源
│   └── assets/
└── .gitignore
```

---

## 📄 License

本项目基于 MIT 协议开源，详见 [LICENSE](./LICENSE) 文件。

---

> **Built with ❤️ for real-world embodied intelligence.**  
> 如有问题或商业合作意向，欢迎提交 Issue 或联系作者。
