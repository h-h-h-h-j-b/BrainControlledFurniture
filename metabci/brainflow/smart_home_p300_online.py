# -*- coding: utf-8 -*-

from pathlib import Path
from datetime import datetime

from metabci.brainda.algorithms.smart_home_p300_decoder import SmartHomeP300Decoder


class SmartHomeP300OnlineSession:
    """
    智能家居 P300 在线预测会话。

    它属于 brainflow，负责：
    1. 启动在线 EEG + marker 缓存；
    2. 调用 brainda decoder；
    3. 把预测结果返回给 brainstim。
    """

    def __init__(
        self,
        subject_name,
        model_paths,
        device_handle,
        save_root,
        srate=250,
        epoch_seconds=1.0,
        stim_round=5,
    ):
        self.subject_name = str(subject_name)
        self.model_paths = model_paths
        self.device_handle = device_handle
        self.save_root = Path(save_root)

        self.srate = int(srate)
        self.epoch_seconds = float(epoch_seconds)
        self.stim_round = int(stim_round)

        self.decoder = None
        self.started = False

        # 防止同一个 trial 重复返回
        self.last_decode_key = None

    def start(self):
        if self.device_handle is None:
            raise RuntimeError("实时预测设备尚未连接")

        self.save_root.mkdir(parents=True, exist_ok=True)

        self.decoder = SmartHomeP300Decoder(
            model_paths=self.model_paths,
            srate=self.srate,
            epoch_seconds=self.epoch_seconds,
            stim_round=self.stim_round,
        )

        # 这里复用采集器。
        # start_recording 虽然名字是 recording，
        # 实际会启动 EEG 读取线程和 marker 读取线程。
        self.device_handle.start_recording(
            save_root=self.save_root,
        )

        self.started = True
        print("[OnlineSession] started")

    def get_result(self, page_name=None, timeout=0.01):
        if not self.started:
            return None

        if self.decoder is None:
            return None

        eeg_ch_time, sample_times, markers, channel_names = self.device_handle.get_snapshot()

        if eeg_ch_time is None:
            return None

        if not markers:
            return None

        result = self.decoder.decode_latest(
            page_name=page_name,
            eeg_ch_time=eeg_ch_time,
            markers=markers,
            channel_names=channel_names,
        )

        if result is None:
            return None

        # 用当前页面 + 最后一个 flash 的 sample 点作为唯一标记
        # 避免同一个 trial 在 response_time 内被返回多次
        legal_last_sample = markers[-1].get("sample", -1)

        decode_key = (
            str(page_name).lower(),
            int(legal_last_sample),
        )

        if decode_key == self.last_decode_key:
            return None

        self.last_decode_key = decode_key

        return result

    def stop(self):
        if not self.started:
            return

        run_id = "online_" + datetime.now().strftime("%Y%m%d_%H%M%S")

        try:
            self.device_handle.stop_recording(run_id=run_id)
        finally:
            self.started = False
            print("[OnlineSession] stopped")
