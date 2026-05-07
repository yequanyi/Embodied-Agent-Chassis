import tkinter as tk
from tkinter import ttk
import socket
import threading
import time

# -------------------------- 配置参数 --------------------------
SERVER_IP = "0.0.0.0"  # 监听所有可用网络接口
SERVER_PORT = 4455  # 端口号，需与设备端配置一致


# -------------------------------------------------------------

class BatteryMonitorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("电池状态监控 (RS485 to TCP)")
        self.root.geometry("400x500")  # 稍微拉高一点以容纳新数据
        self.root.configure(padx=20, pady=20)

        # 状态变量
        self.is_connected = False
        self.client_socket = None
        self.client_addr = ""

        # 电池数据字典
        self.battery_data = {
            'soc': 0.0,  # 电量百分比 %
            'temp': 0.0,  # 温度 °C
            'volts': 0.0,  # 电压 V
            'amps': 0.0,  # 电流 A
            'power': 0.0,  # 功率 W
            'rem_cap': 0,  # 剩余容量 mAh
            'charge_status': "未知"  # 充放电状态 (0:静止 1:放电 2:充电)
        }

        self.setup_ui()

        # 启动后台TCP服务器线程
        server_thread = threading.Thread(target=self.start_tcp_server, daemon=True)
        server_thread.start()

        # 启动定时任务
        self.update_ui_loop()
        self.poll_device_loop()

    def setup_ui(self):
        """初始化GUI界面"""
        # 状态指示区
        self.status_var = tk.StringVar(value="等待设备连接中...\n(监听端口: 4455)")
        self.status_label = tk.Label(self.root, textvariable=self.status_var, fg="red", font=("Helvetica", 11, "bold"))
        self.status_label.pack(pady=(0, 20))

        # 数据展示区 (使用LabelFrame包裹)
        data_frame = tk.LabelFrame(self.root, text=" 实时电池数据 ", font=("Helvetica", 12))
        data_frame.pack(fill="both", expand=True, padx=10, pady=5)

        # 使用网格布局放置数据
        self.labels = {}
        fields = [
            ("电压 (V):", "volts", "0.00 V", "#2E86C1"),
            ("电流 (A):", "amps", "0.00 A", "#E67E22"),
            ("功率 (W):", "power", "0.0 W", "#8E44AD"),
            ("温度 (°C):", "temp", "0.0 °C", "#D35400"),
            ("剩余容量 (mAh):", "rem_cap", "0 mAh", "#16A085"),
            ("充放电状态:", "charge_status", "未知", "#C0392B")  # 新增充放电状态
        ]

        for i, (text, key, default, color) in enumerate(fields):
            tk.Label(data_frame, text=text, font=("Helvetica", 12)).grid(row=i, column=0, sticky="w", padx=20, pady=10)
            val_label = tk.Label(data_frame, text=default, font=("Helvetica", 14, "bold"), fg=color)
            val_label.grid(row=i, column=1, sticky="e", padx=20, pady=10)
            self.labels[key] = val_label

        # SOC电量进度条区
        soc_frame = tk.Frame(self.root)
        soc_frame.pack(fill="x", pady=20)
        tk.Label(soc_frame, text="剩余电量 (SOC):", font=("Helvetica", 12)).pack(anchor="w", padx=10)

        self.soc_var = tk.StringVar(value="0.0 %")
        tk.Label(soc_frame, textvariable=self.soc_var, font=("Helvetica", 16, "bold"), fg="#27AE60").pack(pady=5)

        self.soc_progress = ttk.Progressbar(soc_frame, orient="horizontal", length=350, mode="determinate")
        self.soc_progress.pack(pady=5)

    def calc_crc16(self, data: bytes) -> bytes:
        """计算Modbus RTU CRC16校验码"""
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

    def poll_device_loop(self):
        """定时向设备发送查询指令 (加快为每 200 毫秒 1 次)"""
        if self.is_connected and self.client_socket:
            try:
                # 按照说明书构造指令：首地址02，功能码04
                # 读取从 00H 开始的 31 个寄存器 (00H 到 1EH)，一共 62 字节数据
                # 十六进制: 02 04 00 00 00 1F (1F的十六进制是十进制的31)
                req_frame = bytes.fromhex("02 04 00 00 00 1F")
                req_frame += self.calc_crc16(req_frame)

                self.client_socket.sendall(req_frame)
            except Exception as e:
                print(f"发送查询指令失败: {e}")
                self.disconnect_client()

        # 加快轮询速度：每隔 200 毫秒执行一次
        self.root.after(200, self.poll_device_loop)

    def parse_modbus_frame(self, frame: bytes):
        """解析接收到的Modbus数据帧并更新字典"""
        # 检查CRC
        if self.calc_crc16(frame[:-2]) != frame[-2:]:
            print("数据包CRC校验错误！")
            return

        try:
            # 依据说明书解析数据 (数据区从第3字节开始)
            # 00H: SOC百分比
            self.battery_data['soc'] = int.from_bytes(frame[3:5], 'big') * 0.1
            # 01H: 温度
            self.battery_data['temp'] = int.from_bytes(frame[5:7], 'big', signed=True) * 0.1
            # 02H: 电压
            self.battery_data['volts'] = int.from_bytes(frame[7:9], 'big') * 0.01
            # 03H: 电流
            self.battery_data['amps'] = int.from_bytes(frame[9:11], 'big', signed=True) * 0.01
            # 04H-05H: 功率 (32位)
            self.battery_data['power'] = int.from_bytes(frame[11:15], 'big', signed=True) * 0.1
            # 10H-11H: 剩余容量 (偏移位置: 3 + 16*2 = 35)
            self.battery_data['rem_cap'] = int.from_bytes(frame[35:39], 'big')

            # 1EH: 充放电状态 (偏移位置: 3 + 30*2 = 63)
            # 说明书要求：0:静止 1:放电 2:充电
            if len(frame) >= 65:
                status_code = int.from_bytes(frame[63:65], 'big')
                if status_code == 0:
                    self.battery_data['charge_status'] = "静止"
                elif status_code == 1:
                    self.battery_data['charge_status'] = "放电 ⚡"
                elif status_code == 2:
                    self.battery_data['charge_status'] = "充电 🔋"
                else:
                    self.battery_data['charge_status'] = f"未知 ({status_code})"

        except Exception as e:
            print(f"数据解析错误: {e}")

    def update_ui_loop(self):
        """定时更新UI界面 (加快为每 100 毫秒一次)"""
        if self.is_connected:
            self.status_var.set(f"设备已连接: {self.client_addr}")
            self.status_label.config(fg="green")

            # 更新文本
            self.labels['volts'].config(text=f"{self.battery_data['volts']:.2f} V")
            self.labels['amps'].config(text=f"{self.battery_data['amps']:.2f} A")
            self.labels['power'].config(text=f"{self.battery_data['power']:.1f} W")
            self.labels['temp'].config(text=f"{self.battery_data['temp']:.1f} °C")
            self.labels['rem_cap'].config(text=f"{self.battery_data['rem_cap']} mAh")
            self.labels['charge_status'].config(text=f"{self.battery_data['charge_status']}")

            # 更新SOC进度条
            soc_val = self.battery_data['soc']
            self.soc_var.set(f"{soc_val:.1f} %")
            self.soc_progress['value'] = soc_val
        else:
            self.status_var.set("等待设备连接中...\n(监听端口: 4455)")
            self.status_label.config(fg="red")

        # 加快UI刷新速度：每隔 100 毫秒刷新一次
        self.root.after(100, self.update_ui_loop)

    def recv_data_handler(self, client_socket):
        """独立线程：接收TCP数据并进行粘包/分包处理"""
        buffer = b""
        while self.is_connected:
            try:
                recv_bytes = client_socket.recv(1024)
                if not recv_bytes:
                    break
                buffer += recv_bytes

                # Modbus RTU 组包逻辑
                while len(buffer) >= 5:
                    # 检查帧头：地址02，功能码04
                    if buffer[0] == 0x02 and buffer[1] == 0x04:
                        # 期望的帧总长度 = 1(地址) + 1(功能码) + 1(数据长度标示) + 数据长度 + 2(CRC)
                        expected_len = buffer[2] + 5
                        if len(buffer) >= expected_len:
                            frame = buffer[:expected_len]
                            buffer = buffer[expected_len:]  # 截断已处理的数据
                            self.parse_modbus_frame(frame)
                        else:
                            break  # 数据不够一帧，等待继续接收
                    else:
                        # 帧头不对，丢弃第一个字节重新寻找帧头
                        buffer = buffer[1:]
            except Exception as e:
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

    def start_tcp_server(self):
        """TCP服务器主逻辑"""
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            server_socket.bind((SERVER_IP, SERVER_PORT))
            server_socket.listen(1)
            print(f"TCP 服务器启动，端口 {SERVER_PORT} 等待连接...")

            while True:
                client_sock, addr = server_socket.accept()
                print(f"设备接入: {addr}")

                # 如果已经有设备连接，先断开旧的
                if self.is_connected:
                    self.disconnect_client()

                self.client_socket = client_sock
                self.client_addr = f"{addr[0]}:{addr[1]}"
                self.is_connected = True

                # 开启接收线程
                recv_thread = threading.Thread(target=self.recv_data_handler, args=(client_sock,), daemon=True)
                recv_thread.start()

        except Exception as e:
            print(f"服务器错误: {e}")
        finally:
            server_socket.close()


if __name__ == "__main__":
    root = tk.Tk()
    app = BatteryMonitorApp(root)
    root.mainloop()