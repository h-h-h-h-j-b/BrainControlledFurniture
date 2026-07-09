# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import scipy.signal as signal
import torch
import torch.nn.functional as F

from metabci.brainda.algorithms.smart_home_p300_trainer import load_model_module
from metabci.brainda.datasets.smart_home_p300_dataset import SMART_HOME_16_EEG_CH_NAMES


PAGE_CONFIG = {
    "main": {
        "group": "Main",
        "rows": 3,
        "cols": 3,
    },
    "ac": {
        "group": "AC",
        "rows": 3,
        "cols": 3,
    },
    "phone": {
        "group": "Phone",
        "rows": 5,
        "cols": 3,
    },
    "tv": {
        "group": "TV",
        "rows": 5,
        "cols": 3,
    },
}


class SmartHomeP300Decoder:
    """
    智能家居 P300 在线解码器。

    功能：
    1. 加载训练好的页面模型；
    2. 从在线 EEG 中选出 16 个训练通道；
    3. 根据 flash marker 切 epoch；
    4. 模型预测每个 flash 的 P300 概率；
    5. 行列概率累加，得到 target_id。
    """

    def __init__(
        self,
        model_paths,
        srate=250,
        epoch_seconds=1.0,
        stim_round=5,
    ):
        self.model_paths = model_paths
        self.srate = int(srate)
        self.epoch_seconds = float(epoch_seconds)
        self.stim_round = int(stim_round)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.models = {}
        self._load_models()

        # 和训练保持一致：0.5~40 Hz
        self.b, self.a = signal.butter(
            N=2,
            Wn=40.0,
            btype="lowpass",
            fs=self.srate,
        )

    def _get_model_path(self, group_name):
        """
        根据页面名找模型路径。

        支持：
        1. 四模型方案：Main / AC / Phone / TV
        2. 两模型方案：grid3x3 / grid5x3
        """

        mode = self.model_paths.get("mode", "")

        if mode == "four":
            return self.model_paths.get(group_name)

        if mode == "two":
            if group_name in ["Main", "AC"]:
                return self.model_paths.get("grid3x3")
            if group_name in ["Phone", "TV"]:
                return self.model_paths.get("grid5x3")

        return None

    def _build_model(self, checkpoint):
        model_file = Path(checkpoint["model_file"])
        model_name = str(checkpoint["model_name"]).lower()

        input_shape = checkpoint["input_shape"]
        C = int(input_shape["eeg_channels"])
        T = int(input_shape["time_samples"])
        N = int(checkpoint.get("n_classes", 2))

        module = load_model_module(model_file)

        if model_name == "deepconvnet":
            return module.DeepConvNet(
                C,
                T,
                15,
                0.5,
                N,
                "maxpool",
            )

        if model_name == "eegnet":
            return module.EEGNet(
                F1=8,
                D=2,
                C=C,
                T=T,
                dropout=0.5,
                N=N,
                filter_len=64,
                hyper_sphere=False,
            )

        raise RuntimeError(f"暂不支持在线加载模型：{model_name}")

    def _load_one_model(self, model_path):
        checkpoint = torch.load(
            str(model_path),
            map_location=self.device,
        )

        model = self._build_model(checkpoint)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()

        selected_channels = checkpoint.get("selected_channels", None)

        if not selected_channels:
            # 兜底：如果旧模型没保存 selected_channels，就按当前配置取
            selected_channels = get_smart_home_eeg_channels()

        info = {
            "model": model,
            "checkpoint": checkpoint,
            "selected_channels": list(selected_channels),
            "rows": int(checkpoint.get("rows", 0)),
            "cols": int(checkpoint.get("cols", 0)),
        }

        return info

    def _load_models(self):
        for group_name in ["Main", "AC", "Phone", "TV"]:
            model_path = self._get_model_path(group_name)

            if model_path is None:
                continue

            self.models[group_name] = self._load_one_model(model_path)

        if not self.models:
            raise RuntimeError("没有加载到任何实时预测模型")

    def _select_model_channels(self, eeg_ch_time, channel_names, selected_channels):
        """
        根据模型训练时保存的 selected_channels 选择在线 EEG 通道。

        eeg_ch_time:
            channels × samples

        selected_channels:
            checkpoint 里的通道名列表，例如 32 个或 16 个。
        """

        selected_channels = list(selected_channels)

        if channel_names is None:
            # 如果设备没有返回通道名，就默认在线通道顺序和训练数据一致。
            return eeg_ch_time[:len(selected_channels), :]

        name_to_index = {
            str(name).upper(): idx
            for idx, name in enumerate(channel_names)
        }

        indices = []

        for ch in selected_channels:
            key = str(ch).upper()

            if key not in name_to_index:
                raise RuntimeError(
                    f"在线 EEG 缺少训练通道：{ch}，当前通道名={channel_names}"
                )

            indices.append(name_to_index[key])

        return eeg_ch_time[indices, :]

    def _preprocess_epochs(self, epochs):
        """
        尽量复刻训练时 SmartHomeP300ERPParadigm 的处理。

        epochs:
            epochs × channels × time
        """

        epochs = epochs.astype(np.float32)

        # 注意：这里先不要乘 1e-6。
        # 你的离线训练最终进入 _extract_old_style_sequences 前又乘回了 1e6，
        # 模型实际看到的是旧系统风格的量级，然后再 z-score。
        epochs = signal.filtfilt(
            self.b,
            self.a,
            epochs,
            axis=-1,
        )

        epochs = signal.detrend(
            epochs,
            axis=-1,
            type="linear",
        )

        mean = np.mean(epochs, axis=-1, keepdims=True)
        std = np.std(epochs, axis=-1, keepdims=True)

        epochs = (epochs - mean) / (std + 1e-8)

        return epochs.astype(np.float32)

    def decode_latest(
        self,
        page_name,
        eeg_ch_time,
        markers,
        channel_names=None,
    ):
        """
        解码最近一个完整 trial。

        返回 None 表示暂时还没有结果。
        返回 dict 表示预测完成。
        """

        page_name = str(page_name).lower()

        if page_name not in PAGE_CONFIG:
            return None

        cfg = PAGE_CONFIG[page_name]
        group_name = cfg["group"]
        rows = int(cfg["rows"])
        cols = int(cfg["cols"])

        if group_name not in self.models:
            return None

        model_info = self.models[group_name]
        model = model_info["model"]
        selected_channels = model_info["selected_channels"]

        n_flash_per_round = rows + cols
        need_flash_num = n_flash_per_round * self.stim_round

        legal_flash_codes = set(range(1, n_flash_per_round + 1))

        flash_markers = [
            m for m in markers
            if int(m.get("code", 0)) in legal_flash_codes
        ]

        if len(flash_markers) < need_flash_num:
            return None

        # 取最近一个完整 trial 的 flash marker
        use_markers = flash_markers[-need_flash_num:]

        flash_codes = [
            int(m["code"])
            for m in use_markers
        ]

        flash_samples = [
            int(m["sample"])
            for m in use_markers
        ]

        model_pack = self.models[group_name]
        model = model_pack["model"]
        selected_channels = model_pack["selected_channels"]

        eeg_model = self._select_model_channels(
            eeg_ch_time=eeg_ch_time,
            channel_names=channel_names,
            selected_channels=selected_channels,
        )

        epoch_samples = int(round(self.epoch_seconds * self.srate))

        epochs = []

        for sample in flash_samples:
            start = int(sample)
            end = start + epoch_samples

            if start < 0:
                return None

            # 最后一个 flash 后面还没有够 1 秒 EEG，先不预测
            if end > eeg_model.shape[1]:
                return None

            epochs.append(eeg_model[:, start:end])

        epochs = np.asarray(epochs, dtype=np.float32)
        epochs = self._preprocess_epochs(epochs)

        x = torch.tensor(
            epochs[:, None, :, :],
            dtype=torch.float32,
            device=self.device,
        )

        # model = self.models[group_name]

        with torch.no_grad():
            logits = model(x)

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            prob = F.softmax(logits / 10.0, dim=1)[:, 1]

            p_target = prob.detach().cpu().numpy()

        # 累加每个 flash_code 的 P300 分数
        scores = np.zeros(n_flash_per_round, dtype=float)

        for code, p in zip(flash_codes, p_target):
            code = int(code)

            if 1 <= code <= n_flash_per_round:
                scores[code - 1] += float(p)

        # 旧系统编码：
        # code 1~cols 是列
        # code cols+1~cols+rows 是行
        col_scores = scores[:cols]
        row_scores = scores[cols: cols + rows]

        pred_col = int(np.argmax(col_scores))
        pred_row = int(np.argmax(row_scores))

        target_id = pred_row * cols + pred_col

        confidence = (col_scores[pred_col] + row_scores[pred_row]) / max(1, 2 * self.stim_round)

        return {
            "page": page_name,
            "target_id": int(target_id),
            "confidence": float(confidence),
        }
