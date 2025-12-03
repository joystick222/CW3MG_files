import datetime, os


class AssemblySessionLogger:
    def __init__(self, base_dir: str = r"D:\CW3MG检测记录"):
        self.base_dir = base_dir
        self.session_dir = None
        self.log_file = None
        self.current_session_active = False
        # 确保基础目录存在
        os.makedirs(self.base_dir, exist_ok=True)

    def start_session(self):
        """开始新的会话，创建新的时间戳文件夹"""
        # 如果当前有活跃会话，先结束它
        if self.current_session_active:
            self.end_session()

        # 获取当前日期用于创建日期文件夹
        now = datetime.datetime.now()
        date_str = now.strftime('%Y-%m-%d')
        date_dir = os.path.join(self.base_dir, date_str)

        # 创建日期目录
        os.makedirs(date_dir, exist_ok=True)

        # 在日期目录下创建会话文件夹
        session_name = f"session_{now.strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = os.path.join(date_dir, session_name)
        self.log_file = os.path.join(self.session_dir, "event.log")

        # 创建目录和清空日志文件
        os.makedirs(self.session_dir, exist_ok=True)
        open(self.log_file, 'w', encoding='utf-8').close()

        self.current_session_active = True

    def end_session(self):
        """结束当前会话，清理会话内容"""
        if self.current_session_active:
            # 清理会话状态
            self.current_session_active = False
            self.session_dir = None
            self.log_file = None

    def log(self, message: str):
        """记录一条日志"""
        if self.current_session_active:
            self._write_log(message)

    def _write_log(self, message: str):
        """实际写入日志文件"""
        if self.log_file:
            now = datetime.datetime.now()
            time_str = f"{now.hour}:{now.minute:02d}:{now.second:02d}"
            line = f"{time_str} {message}\n"
            try:
                with open(self.log_file, 'a', encoding='utf-8') as f:
                    f.write(line)
            except Exception as e:
                print(f"写入日志失败: {e}")
