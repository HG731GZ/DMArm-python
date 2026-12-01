"""记录所选电机的实际反馈，CSV 写盘由独立线程完成。"""

import csv
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from time import perf_counter

LOG_DIR = Path(__file__).resolve().parent / "log"


class FeedbackLog:
    def __init__(self, node, directory=LOG_DIR):
        self.node = node
        self.name = f"motor_{node}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        directory.mkdir(exist_ok=True)
        self.queue = SimpleQueue()
        self.start = perf_counter()
        self.samples = 0
        self.error = None
        self.file = (directory / self.name).open("x", newline="", encoding="utf-8-sig")
        self.writer = csv.writer(self.file)
        self.thread = Thread(target=self.write_rows, name="单电机反馈记录")
        try:
            self.writer.writerow(("elapsed_s", "node", "mode", "position_rad", "velocity_rad_s",
                                  "torque_Nm", "mos_degC", "rotor_degC", "status",
                                  "position_code", "velocity_code", "torque_code", "position_velocity_rad_s",
                                  "position_velocity_weight", "rx_timestamp_us", "vmax_rad_s", "selected_velocity_rad_s"))
            self.file.flush()
            self.thread.start()
        except (OSError, RuntimeError):
            self.file.close()
            raise

    def append(self, motor):
        if motor.node == self.node and self.error is None:
            self.queue.put((motor.feedback_at, motor.mode, motor.feedback))

    def write_rows(self):
        last_flush = self.start
        try:
            with self.file:
                while (sample := self.queue.get()) is not None:
                    stamp, mode, feedback = sample
                    self.writer.writerow((f"{stamp - self.start:.9f}", self.node, mode, *feedback, feedback.velocity))
                    self.samples += 1
                    if stamp - last_flush >= 0.5:
                        self.file.flush()
                        last_flush = stamp
        except OSError as error:
            self.error = error

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise OSError(f"反馈日志 {self.name} 写入失败：{self.error}")
