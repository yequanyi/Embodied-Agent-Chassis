import sys
import os
import socket
import time
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout,
                             QVBoxLayout, QGridLayout, QPushButton, QTextEdit,
                             QGroupBox, QMessageBox, QLabel, QProgressBar)
from PyQt5.QtCore import QProcess, QProcessEnvironment, QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont, QPixmap


# ==================== 本地视频接收线程 ====================
class VideoReceiver(QThread):
    """后台独立线程：负责通过 UDP 接收子进程发来的 JPEG 图像并更新 UI"""
    frame_received = pyqtSignal(bytes)

    def __init__(self, port=5555):
        super().__init__()
        self.port = port
        self.running = True

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", self.port))
        sock.settimeout(0.5)
        while self.running:
            try:
                data, addr = sock.recvfrom(65536)
                self.frame_received.emit(data)
            except socket.timeout:
                continue
            except Exception:
                break
        sock.close()


# ==================== 后台通信线程 (WPC 01 + BMS 02) ====================
class BatteryWorker(QThread):
    """后台独立线程：负责 TCP 监听、多设备 Modbus 轮询与指令发送"""
    data_updated = pyqtSignal(dict)  # 发送解析后的综合数据到 GUI
    status_updated = pyqtSignal(str, bool)  # 发送连接状态到 GUI

    def __init__(self, port=4455):
        super().__init__()
        self.server_ip = "0.0.0.0"
        self.server_port = port
        self.running = True
        self.is_connected = False
        self.client_socket = None
        # 综合数据字典
        self.data = {
            'wpc_v': 0.0, 'wpc_i': 0.0, 'wpc_t': 0.0,
            'wpc_status': "未连接", 'wpc_fault': 0,
            'soc': 0.0, 'temp': 0.0, 'volts': 0.0, 'amps': 0.0, 'power': 0.0,
            'rem_cap': 0, 'charge_status': "未知"
        }

    def calc_crc16(self, data: bytes) -> bytes:
        """标准 Modbus RTU CRC16 校验"""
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

    def send_command(self, hex_str):
        """外部调用接口：发送 16 进制控制指令"""
        if self.is_connected and self.client_socket:
            try:
                cmd = bytes.fromhex(hex_str)
                self.client_socket.sendall(cmd)
                return True
            except Exception:
                return False
        return False

    def run(self):
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server_socket.bind((self.server_ip, self.server_port))
            server_socket.listen(1)
            self.status_updated.emit(f"等待设备连接 (端口: {self.server_port})", False)
            while self.running:
                server_socket.settimeout(1.0)
                try:
                    client_sock, addr = server_socket.accept()
                except socket.timeout:
                    continue
                self.is_connected = True
                self.client_socket = client_sock
                self.status_updated.emit(f"设备已连接: {addr[0]}", True)
                self.handle_client(client_sock)
        finally:
            server_socket.close()

    def handle_client(self, client_sock):
        client_sock.settimeout(0.1)
        buffer = b""
        last_poll_time = 0
        toggle = True

        while self.running and self.is_connected:
            curr_time = time.time()
            # 每 200ms 轮询一次设备
            if curr_time - last_poll_time >= 0.2:
                try:
                    if toggle:
                        # 轮询无线充 (Addr 01): 读取 01-06 寄存器
                        req = bytes([0x01, 0x03, 0x00, 0x01, 0x00, 0x06])
                    else:
                        # 轮询电池 (Addr 02): 批量读取指令
                        req = bytes.fromhex("02 04 00 00 00 1F")
                    req += self.calc_crc16(req)
                    client_sock.sendall(req)
                    last_poll_time = curr_time
                    toggle = not toggle
                except Exception:
                    break

            try:
                recv_bytes = client_sock.recv(1024)
                if not recv_bytes:
                    break
                buffer += recv_bytes
                while len(buffer) >= 5:
                    expected_len = buffer[2] + 5
                    if len(buffer) >= expected_len:
                        self.parse_frame(buffer[:expected_len])
                        buffer = buffer[expected_len:]
                    else:
                        break
            except socket.timeout:
                continue
            except Exception:
                break

        self.is_connected = False
        self.status_updated.emit("等待连接...", False)
        try:
            client_sock.close()
        except:
            pass

    def parse_frame(self, frame: bytes):
        if self.calc_crc16(frame[:-2]) != frame[-2:]:
            return
        addr = frame[0]
        try:
            if addr == 0x01:  # 无线充数据解析
                # 0x01:电压, 0x02:电流, 0x03:温度, 0x05:故障码, 0x06:系统状态
                self.data['wpc_v'] = int.from_bytes(frame[3:5], 'big') * 0.01
                self.data['wpc_i'] = int.from_bytes(frame[5:7], 'big') * 0.01
                self.data['wpc_t'] = int.from_bytes(frame[7:9], 'big') * 0.01
                self.data['wpc_fault'] = int.from_bytes(frame[11:13], 'big')
                st_map = {0: "未充电", 1: "辅助对准", 2: "正在充电", 3: "关机中", 4: "保护中"}
                self.data['wpc_status'] = st_map.get(frame[14], "未知")
            elif addr == 0x02:  # 电池数据解析
                self.data['soc'] = int.from_bytes(frame[3:5], 'big') * 0.1
                self.data['temp'] = int.from_bytes(frame[5:7], 'big', signed=True) * 0.1
                self.data['volts'] = int.from_bytes(frame[7:9], 'big') * 0.01
                self.data['amps'] = int.from_bytes(frame[9:11], 'big', signed=True) * 0.01
                self.data['power'] = int.from_bytes(frame[11:15], 'big', signed=True) * 0.1
                self.data['rem_cap'] = int.from_bytes(frame[35:39], 'big')
                if len(frame) >= 65:
                    st_code = int.from_bytes(frame[63:65], 'big')
                    self.data['charge_status'] = {0: "静止", 1: "放电 ⚡", 2: "充电 🔋"}.get(st_code, "未知")
            self.data_updated.emit(self.data)
        except Exception:
            pass


# ==================== 主控 GUI ====================
class CarDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能小车中央控制台 (无线充 01 & 电池 02)")
        self.resize(1150, 850)
        self.current_process = None
        self.init_ui()

        # 启动后端通信线程
        self.battery_thread = BatteryWorker(port=4455)
        self.battery_thread.status_updated.connect(self.update_battery_status_ui)
        self.battery_thread.data_updated.connect(self.update_battery_data_ui)
        self.battery_thread.start()

        # 启动视频接收线程
        self.video_thread = VideoReceiver(port=5555)
        self.video_thread.frame_received.connect(self.update_video_frame)
        self.video_thread.start()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # 左侧区域 (视频 + 终端)
        left_widget = QWidget()
        left_vbox = QVBoxLayout(left_widget)
        self.video_label = QLabel("目前没有摄像头画面")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background: #000; color: #aaa; font-size: 20px; border: 2px solid #333;")
        self.video_label.setMinimumSize(640, 480)

        self.terminal_output = QTextEdit()
        self.terminal_output.setReadOnly(True)
        self.terminal_output.setStyleSheet("background: #1e1e1e; color: #00ff00; font-family: Consolas;")
        self.terminal_output.setMaximumHeight(150)
        self.terminal_output.append(">>> 系统初始化完成。")

        left_vbox.addWidget(self.video_label, 5)
        left_vbox.addWidget(self.terminal_output, 1)
        main_layout.addWidget(left_widget, 6)

        # 右侧控制区域
        right_vbox = QVBoxLayout()

        # 1. 功能控制组 (推杆与核心脚本)
        func_group = QGroupBox("功能控制")
        f_layout = QVBoxLayout()

        btn_configs = [
            ("1. 视觉对齐 (run_pnp.py)", "./yolov8_far/run_pnp.py"),
            ("2. 驱动显示 (drive_display.py)", "./drive/drive_display.py"),
            ("3. 检测推杆 (main_trigger.py)", "./IO/main_trigger.py"),
            ("4. 放下推杆 (manual_pull.py)", "./IO/manual_pull.py")
        ]

        for name, path in btn_configs:
            btn = QPushButton(name)
            btn.clicked.connect(lambda ch, p=path: self.run_script(p))
            f_layout.addWidget(btn)

        self.btn_stop = QPushButton("🛑 停止当前运行的脚本")
        self.btn_stop.setStyleSheet("background: #ff4c4c; color: white; font-weight: bold; padding: 5px;")
        self.btn_stop.clicked.connect(self.stop_current_script)
        f_layout.addWidget(self.btn_stop)
        func_group.setLayout(f_layout)

        # 2. 动力系统状态组 (WPC 01 + BMS 02)
        power_group = QGroupBox("动力与充电系统状态")
        p_layout = QVBoxLayout()

        self.lbl_bat_status = QLabel("等待连接...")
        self.lbl_bat_status.setAlignment(Qt.AlignCenter)
        p_layout.addWidget(self.lbl_bat_status)

        grid = QGridLayout()
        # 无线充数据显示 (01)
        grid.addWidget(QLabel("接收端温度:"), 0, 0);
        self.lbl_wpc_t = self.create_data_lbl("#D35400");
        grid.addWidget(self.lbl_wpc_t, 0, 1)
        grid.addWidget(QLabel("无线充故障码:"), 1, 0);
        self.lbl_wpc_fault = self.create_data_lbl("#ff0000");
        grid.addWidget(self.lbl_wpc_fault, 1, 1)
        grid.addWidget(QLabel("充电头状态:"), 2, 0);
        self.lbl_wpc_st = self.create_data_lbl("#27AE60");
        grid.addWidget(self.lbl_wpc_st, 2, 1)

        # 电池数据显示 (02)
        grid.addWidget(QLabel("电池电压:"), 0, 2);
        self.lbl_volts = self.create_data_lbl("#2E86C1");
        grid.addWidget(self.lbl_volts, 0, 3)
        grid.addWidget(QLabel("电池电流:"), 1, 2);
        self.lbl_amps = self.create_data_lbl("#E67E22");
        grid.addWidget(self.lbl_amps, 1, 3)
        grid.addWidget(QLabel("电池状态:"), 2, 2);
        self.lbl_charge_st = self.create_data_lbl("#C0392B");
        grid.addWidget(self.lbl_charge_st, 2, 3)
        p_layout.addLayout(grid)

        # SOC 进度条
        soc_hbox = QHBoxLayout()
        soc_hbox.addWidget(QLabel("剩余电量 (SOC):"))
        self.lbl_soc = QLabel("0.0 %");
        self.lbl_soc.setStyleSheet("color: #27AE60; font-weight: bold;")
        soc_hbox.addWidget(self.lbl_soc);
        p_layout.addLayout(soc_hbox)
        self.soc_bar = QProgressBar();
        self.soc_bar.setRange(0, 100);
        p_layout.addWidget(self.soc_bar)

        # 3. 核心充电控制按钮
        ctrl_hbox = QHBoxLayout()
        self.btn_charge_on = QPushButton("⚡ 开始充电")
        self.btn_charge_on.setStyleSheet("background: #27AE60; color: white; font-weight: bold; height: 35px;")
        self.btn_charge_on.clicked.connect(self.action_charge_start)

        self.btn_charge_off = QPushButton("🔌 停止充电")
        self.btn_charge_off.setStyleSheet("background: #E67E22; color: white; font-weight: bold; height: 35px;")
        self.btn_charge_off.clicked.connect(self.action_charge_stop)

        ctrl_hbox.addWidget(self.btn_charge_on);
        ctrl_hbox.addWidget(self.btn_charge_off)
        p_layout.addWidget(QLabel("无线充控制:"))
        p_layout.addLayout(ctrl_hbox)

        power_group.setLayout(p_layout)
        right_vbox.addWidget(func_group, 4)
        right_vbox.addWidget(power_group, 6)
        main_layout.addLayout(right_vbox, 4)

    def create_data_lbl(self, col):
        l = QLabel("--");
        l.setStyleSheet(f"color: {col}; font-weight: bold;");
        return l

    def action_charge_start(self):
        """发送开始充电指令 (Addr 01)"""
        if self.battery_thread.send_command("01 06 00 00 00 B1 49 BE"):
            self.print_terminal("📡 已发送：【开始充电】指令 (从机 01)")

    def action_charge_stop(self):
        """发送停止充电指令 (Addr 01)"""
        if self.battery_thread.send_command("01 06 00 00 00 B2 09 BF"):
            self.print_terminal("📡 已发送：【停止充电】指令 (从机 01)")

    def update_battery_data_ui(self, d):
        # 更新无线充 UI
        self.lbl_wpc_t.setText(f"{d['wpc_t']:.2f} ℃")
        self.lbl_wpc_fault.setText(str(d['wpc_fault']))

        # 故障诊断逻辑
        if d['wpc_fault'] != 0:
            self.lbl_wpc_fault.setStyleSheet("color: #ff0000; font-weight: bold; font-size: 14px;")
            if d['wpc_fault'] == 13:
                self.print_terminal("⚠️ 检测到故障码 13：疑似输入电压不足或通讯超时。请检查发射端电源适配器功率是否足够。")
        else:
            self.lbl_wpc_fault.setStyleSheet("color: #000; font-weight: normal;")

        self.lbl_wpc_st.setText(d['wpc_status'])

        # 更新电池 UI
        self.lbl_volts.setText(f"{d['volts']:.2f} V")
        self.lbl_amps.setText(f"{d['amps']:.2f} A")
        self.lbl_charge_st.setText(d['charge_status'])
        self.lbl_soc.setText(f"{d['soc']:.1f} %")
        self.soc_bar.setValue(int(d['soc']))

    def update_battery_status_ui(self, msg, connected):
        self.lbl_bat_status.setText(msg)
        self.lbl_bat_status.setStyleSheet(f"color: {'green' if connected else 'red'}; font-weight: bold;")

    def update_video_frame(self, data):
        px = QPixmap()
        if px.loadFromData(data, 'JPEG'):
            self.video_label.setPixmap(px.scaled(self.video_label.size(), Qt.KeepAspectRatio))

    def print_terminal(self, txt):
        self.terminal_output.append(f"> {txt}")
        self.terminal_output.verticalScrollBar().setValue(self.terminal_output.verticalScrollBar().maximum())

    def run_script(self, path):
        self.stop_current_script()
        self.print_terminal(f"🚀 启动脚本: {path}")
        self.current_process = QProcess(self)
        self.current_process.setProcessEnvironment(QProcessEnvironment.systemEnvironment())
        self.current_process.setWorkingDirectory(os.path.dirname(os.path.abspath(path)))
        # 读取输出并打印到终端
        self.current_process.readyReadStandardOutput.connect(lambda: self.print_terminal(
            self.current_process.readAllStandardOutput().data().decode(errors='ignore').strip()))
        self.current_process.readyReadStandardError.connect(lambda: self.print_terminal(
            f"ERR: {self.current_process.readAllStandardError().data().decode(errors='ignore').strip()}"))
        self.current_process.start("python3", ["-u", os.path.basename(path)])

    def stop_current_script(self):
        if self.current_process and self.current_process.state() == QProcess.Running:
            self.current_process.kill()
            self.current_process = None
            self.print_terminal("⏹️ 已终止当前运行的脚本")
            self.video_label.clear();
            self.video_label.setText("画面已停止")

    def closeEvent(self, event):
        self.stop_current_script()
        self.battery_thread.running = False
        self.video_thread.running = False
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    win = CarDashboard()
    win.show()
    sys.exit(app.exec_())