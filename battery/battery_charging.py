import tkinter as tk
from tkinter import ttk, messagebox
import socket
import threading
import time

# -------------------------- 配置参数 --------------------------
SERVER_IP = "0.0.0.0"
SERVER_PORT = 4455
WPC_ADDR = 0x01  # 无线充电接收端从机地址 [cite: 1, 18]
BMS_ADDR = 0x02  # 电池从机地址


class DualMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("机器人动力系统监控 (WPC 01 + BMS 02)")
        self.root.geometry("550x850")
        self.root.configure(padx=20, pady=20)

        self.is_connected = False
        self.client_socket = None
        self.client_addr = ""

        # 综合数据字典
        self.data = {
            # 无线充电端数据 (Addr: 01) [cite: 2, 3]
            'wpc_v': 0.0, 'wpc_i': 0.0, 'wpc_t': 0.0,
            'wpc_status': "未充电", 'wpc_err': "正常",
            # 电池端数据 (Addr: 02)
            'bat_soc': 0.0, 'bat_v': 0.0, 'bat_i': 0.0,
            'bat_t': 0.0, 'bat_cap': 0
        }

        self.setup_ui()

        # 启动后台 TCP 服务器
        threading.Thread(target=self.start_tcp_server, daemon=True).start()

        # 启动 UI 刷新和指令轮询循环
        self.update_ui_loop()
        self.poll_device_loop()

    def setup_ui(self):
        """初始化 GUI 界面布局"""
        # 1. 状态指示栏
        self.status_var = tk.StringVar(value="等待设备连接 (监听端口: 4455)...")
        self.status_label = tk.Label(self.root, textvariable=self.status_var, font=("Helvetica", 10, "bold"), fg="red")
        self.status_label.pack(pady=5)

        # 2. 无线充电显示区 (WPC - 01)
        wpc_frame = tk.LabelFrame(self.root, text=" 无线充电接收端 (Address: 01) ", fg="#1A5276",
                                  font=("Helvetica", 11, "bold"))
        wpc_frame.pack(fill="x", padx=10, pady=10)

        self.wpc_labels = {}
        wpc_fields = [("接收电压:", "wpc_v", "V"), ("接收电流:", "wpc_i", "A"),
                      ("设备温度:", "wpc_t", "°C"), ("系统状态:", "wpc_status", "")]
        for i, (txt, key, unit) in enumerate(wpc_fields):
            tk.Label(wpc_frame, text=txt).grid(row=i, column=0, sticky="w", padx=20, pady=5)
            lbl = tk.Label(wpc_frame, text="--", font=("Helvetica", 11, "bold"), fg="#2980B9")
            lbl.grid(row=i, column=1, sticky="e", padx=20)
            self.wpc_labels[key] = lbl

        # 3. 充电控制按钮区
        ctrl_frame = tk.Frame(wpc_frame)
        ctrl_frame.grid(row=len(wpc_fields), column=0, columnspan=2, pady=10)

        btn_start = tk.Button(ctrl_frame, text="⚡ 开始充电", bg="#27AE60", fg="white", font=("Helvetica", 10, "bold"),
                              command=self.action_start_charge, width=15)
        btn_start.pack(side="left", padx=10)

        btn_stop = tk.Button(ctrl_frame, text="🔌 停止充电", bg="#E67E22", fg="white", font=("Helvetica", 10, "bold"),
                             command=self.action_stop_charge, width=15)
        btn_stop.pack(side="left", padx=10)

        # 4. 电池显示区 (BMS - 02)
        bat_frame = tk.LabelFrame(self.root, text=" 电池组状态 (Address: 02) ", fg="#117A65",
                                  font=("Helvetica", 11, "bold"))
        bat_frame.pack(fill="x", padx=10, pady=10)

        self.bat_labels = {}
        bat_fields = [("电池总压:", "bat_v", "V"), ("实时电流:", "bat_i", "A"),
                      ("电池温度:", "bat_t", "°C"), ("剩余容量:", "bat_cap", "mAh")]
        for i, (txt, key, unit) in enumerate(bat_fields):
            tk.Label(bat_frame, text=txt).grid(row=i, column=0, sticky="w", padx=20, pady=5)
            lbl = tk.Label(bat_frame, text="--", font=("Helvetica", 11, "bold"), fg="#16A085")
            lbl.grid(row=i, column=1, sticky="e", padx=20)
            self.bat_labels[key] = lbl

        # 5. SOC 进度条区
        tk.Label(self.root, text="电池剩余电量 (SOC)", font=("Helvetica", 10)).pack(pady=(10, 0))
        self.soc_var = tk.StringVar(value="0.0 %")
        tk.Label(self.root, textvariable=self.soc_var, font=("Helvetica", 20, "bold"), fg="#27AE60").pack()
        self.soc_progress = ttk.Progressbar(self.root, orient="horizontal", length=450, mode="determinate")
        self.soc_progress.pack(pady=10)

    # -------------------------- 通信逻辑 --------------------------

    def calc_crc16(self, data: bytes) -> bytes:
        """Modbus RTU CRC16 计算 [cite: 4, 5, 6, 7]"""
        crc = 0xFFFF
        for pos in data:
            crc ^= pos
            for _ in range(8):
                if (crc & 1) != 0:
                    crc >>= 1
                    crc ^= 0xA001
                else:
                    crc >>= 1
        return bytes([crc & 0xFF, (crc >> 8) & 0xFF])

    def action_start_charge(self):
        """发送开始充电指令 (默认地址模式) [cite: 9, 16]"""
        if self.is_connected:
            # 指令: 01 06 00 00 00 B1 + CRC [cite: 16]
            cmd = bytes.fromhex("01 06 00 00 00 B1")
            cmd += self.calc_crc16(cmd)
            self.client_socket.sendall(cmd)
        else:
            messagebox.showwarning("连接中断", "请先连接设备后再发送指令。")

    def action_stop_charge(self):
        """发送停止充电指令 (默认地址模式) [cite: 9, 23]"""
        if self.is_connected:
            # 指令: 01 06 00 00 00 B2 + CRC [cite: 23]
            cmd = bytes.fromhex("01 06 00 00 00 B2")
            cmd += self.calc_crc16(cmd)
            self.client_socket.sendall(cmd)
        else:
            messagebox.showwarning("连接中断", "请先连接设备后再发送指令。")

    def poll_device_loop(self):
        """交替轮询无线充 (01) 和电池 (02) 数据"""
        if self.is_connected and self.client_socket:
            try:
                # 1. 轮询无线充 (Addr 01) - 读取寄存器 01-06 [cite: 2]
                wpc_cmd = bytes([WPC_ADDR, 0x03, 0x00, 0x01, 0x00, 0x06])
                wpc_cmd += self.calc_crc16(wpc_cmd)
                self.client_socket.sendall(wpc_cmd)

                time.sleep(0.1)  # 短暂延迟避免总线冲突

                # 2. 轮询电池 (Addr 02)
                bat_cmd = bytes.fromhex("02 04 00 00 00 1F")
                bat_cmd += self.calc_crc16(bat_cmd)
                self.client_socket.sendall(bat_cmd)

            except Exception as e:
                print(f"指令轮询错误: {e}")

        # 每 500ms 轮询一轮
        self.root.after(500, self.poll_device_loop)

    def parse_frame(self, frame: bytes):
        """解析接收到的 Modbus 数据帧"""
        if len(frame) < 5 or self.calc_crc16(frame[:-2]) != frame[-2:]:
            return

        addr = frame[0]
        # 无线充 (01) 解析 [cite: 2]
        if addr == WPC_ADDR:
            # 寄存器 0x01: 电压 (0.01V), 0x02: 电流 (0.01A), 0x03: 温度 (0.01℃)
            self.data['wpc_v'] = int.from_bytes(frame[3:5], 'big') * 0.01
            self.data['wpc_i'] = int.from_bytes(frame[5:7], 'big') * 0.01
            self.data['wpc_t'] = int.from_bytes(frame[7:9], 'big') * 0.01
            # 寄存器 0x06: 系统状态 [cite: 2, 3]
            status_map = {0: "未充电", 1: "辅助对准", 2: "正在充电", 3: "关机中", 4: "保护中"}
            self.data['wpc_status'] = status_map.get(frame[14], "未知")

        # 电池 (02) 解析
        elif addr == BMS_ADDR:
            self.data['bat_soc'] = int.from_bytes(frame[3:5], 'big') * 0.1
            self.data['bat_t'] = int.from_bytes(frame[5:7], 'big', signed=True) * 0.1
            self.data['bat_v'] = int.from_bytes(frame[7:9], 'big') * 0.01
            self.data['bat_i'] = int.from_bytes(frame[9:11], 'big', signed=True) * 0.01
            self.data['bat_cap'] = int.from_bytes(frame[35:39], 'big')

    def update_ui_loop(self):
        """刷新 UI 控件显示的数值"""
        if self.is_connected:
            self.status_var.set(f"已连接: {self.client_addr}")
            self.status_label.config(fg="green")

            # WPC UI
            self.wpc_labels['wpc_v'].config(text=f"{self.data['wpc_v']:.2f} V")
            self.wpc_labels['wpc_i'].config(text=f"{self.data['wpc_i']:.2f} A")
            self.wpc_labels['wpc_t'].config(text=f"{self.data['wpc_t']:.2f} °C")
            self.wpc_labels['wpc_status'].config(text=self.data['wpc_status'])

            # BMS UI
            self.bat_labels['bat_v'].config(text=f"{self.data['bat_v']:.2f} V")
            self.bat_labels['bat_i'].config(text=f"{self.data['bat_i']:.2f} A")
            self.bat_labels['bat_t'].config(text=f"{self.data['bat_t']:.1f} °C")
            self.bat_labels['bat_cap'].config(text=f"{self.data['bat_cap']} mAh")

            # SOC
            self.soc_progress['value'] = self.data['bat_soc']
            self.soc_var.set(f"{self.data['bat_soc']:.1f} %")
        else:
            self.status_var.set("等待设备连接...")
            self.status_label.config(fg="red")

        self.root.after(200, self.update_ui_loop)

    def start_tcp_server(self):
        """后端 TCP 服务器线程，处理客户端连接"""
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((SERVER_IP, SERVER_PORT))
        s.listen(1)
        while True:
            conn, addr = s.accept()
            # 如果已有连接则断开，仅支持单个网关接入
            self.disconnect_client()
            self.client_socket = conn
            self.client_addr = f"{addr[0]}:{addr[1]}"
            self.is_connected = True
            threading.Thread(target=self.recv_data_handler, args=(conn,), daemon=True).start()

    def recv_data_handler(self, client_socket):
        """数据接收与组包处理"""
        buffer = b""
        while self.is_connected:
            try:
                data = client_socket.recv(1024)
                if not data: break
                buffer += data
                # 最小 Modbus 响应包长度为 5
                while len(buffer) >= 5:
                    expected_len = buffer[2] + 5
                    if len(buffer) >= expected_len:
                        self.parse_frame(buffer[:expected_len])
                        buffer = buffer[expected_len:]
                    else:
                        break
            except:
                break
        self.disconnect_client()

    def disconnect_client(self):
        self.is_connected = False
        if self.client_socket:
            try:
                self.client_socket.close()
            except:
                pass
            self.client_socket = None


if __name__ == "__main__":
    root = tk.Tk()
    app = DualMonitorApp(root)
    root.mainloop()