"""双电机跟随的逐拍 CSV 与事件日志，由后台线程按发生顺序写入。"""

import csv
from contextlib import ExitStack
from datetime import datetime
from queue import Empty, SimpleQueue
from threading import Thread
from time import perf_counter

from dmarm import PROJECT_DIR

LOG_ROOT = PROJECT_DIR / "logs" / "mit_motor_follow"
FLUSH_INTERVAL_S = 0.25  # 持续采样时将 CSV 刷入文件的间隔，单位 s
SAMPLES_PER_BATCH = 16  # 每积累 16 拍唤醒写入线程，事件和停止立即提交尾批
DIAGNOSTIC_COLUMNS = ("cycle", "missed_total", "can_exchange_ms", "leader_mos_c", "leader_rotor_c",
                      "follower_mos_c", "follower_rotor_c")


class FollowLog:
    def __init__(self, sample_columns, root=LOG_ROOT):
        self.directory = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.directory.mkdir(parents=True)
        self.queue = SimpleQueue()
        self.pending = []
        self.started_at = perf_counter()
        self.error = ""
        # 两个文件和 CSV 表头均在使能前创建，每次启动独占一个目录。
        with ExitStack() as files:
            self.events = files.enter_context((self.directory / "events.log").open("x", encoding="utf-8-sig"))
            self.trace = files.enter_context((self.directory / "samples.csv").open("x", newline="", encoding="utf-8-sig"))
            self.writer = csv.writer(self.trace)
            self.writer.writerow((*sample_columns, *DIAGNOSTIC_COLUMNS))
            self.trace.flush()
            self.thread = Thread(target=self.write, name="双电机跟随日志")
            try:
                self.thread.start()
            except RuntimeError as error:
                raise OSError(f"日志写入线程启动失败：{error}") from error
            self.files = files.pop_all()

    def event(self, name, detail):
        if not self.error:
            self.submit_samples()
            stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            self.queue.put(f"{stamp}  +{perf_counter() - self.started_at:.6f} s  [{name}] {detail}\n")

    def sample(self, sample, cycle, missed, exchange_ms, leader, follower):
        if not self.error:
            self.pending.append((*sample, cycle, missed, exchange_ms, leader.mos, leader.rotor, follower.mos, follower.rotor))
            if len(self.pending) == SAMPLES_PER_BATCH:
                self.submit_samples()

    def submit_samples(self):
        if self.pending:
            self.queue.put(self.pending)
            self.pending = []

    def write(self):
        next_flush = self.started_at + FLUSH_INTERVAL_S
        try:
            while True:
                try:
                    item = self.queue.get(timeout=FLUSH_INTERVAL_S)
                except Empty:
                    self.trace.flush()
                    continue
                if item is None:
                    break
                if isinstance(item, str):
                    self.events.write(item)
                    self.events.flush()
                else:
                    self.writer.writerows(item)
                    if perf_counter() < next_flush:
                        continue
                self.trace.flush()
                next_flush = perf_counter() + FLUSH_INTERVAL_S
        except OSError as error:
            self.error = str(error)

    def close(self):
        self.submit_samples()
        self.queue.put(None)
        self.thread.join()
        try:
            self.files.close()
        except OSError as error:
            self.error = str(error)
        return self.error
