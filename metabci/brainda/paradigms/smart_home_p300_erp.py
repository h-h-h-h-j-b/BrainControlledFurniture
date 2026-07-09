'''
1. 固定 16 导联选择
2. raw hook：滤波
3. get_binary_data：把 MetaBCI 的 time-encoding 输出转换成深度模型训练用 X/y
'''
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from mne.filter import filter_data
import numpy as np
import pandas as pd
import scipy.signal as signal
import mne

from metabci.brainda.paradigms.p300 import P300
from metabci.brainda.algorithms.decomposition.base import TimeDecodeTool
from metabci.brainda.datasets.smart_home_p300_dataset import get_smart_home_eeg_channels


def old_z_score(x):
    """
    旧代码 BLDA_Main.py 里的 z_score。

    x:
        epochs × channels × time
    """

    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)

    return (x - mean) / (std + 1e-8)


def old_detrend(x):
    """
    旧代码 BLDA.preprocess() 里对每个 epoch 做线性去趋势。
    """

    return signal.detrend(
        x,
        axis=-1,
        type="linear",
    )

class SmartHomeP300ERPParadigm(P300):
    """
    脑控智能家居 P300 离线处理范式。

    作用：
        1. 使用 MetaBCI BaseTimeEncodingParadigm 流程提取 minor-event epochs；
        2. 固定选择 16 个 EEG 导联；
        3. 通过 raw_hook 做滤波；
        4. 将 flash code 转换成 P300 / non-P300 二分类标签。
    """

    def __init__(
        self,
        channels=None,
        minor_event_intervals=None,
        srate=None,
        l_freq=0.5,
        h_freq=40.0,
    ):
        if channels is None:
            channels = get_smart_home_eeg_channels()

        if minor_event_intervals is None:
            minor_event_intervals = [(0.0, 1.0)]

        super().__init__(
            channels=channels,
            minor_event_intervals=minor_event_intervals,
            srate=srate,
        )

        self.l_freq = l_freq
        self.h_freq = h_freq

        self.register_raw_hook(self._smart_home_raw_hook)

    def _smart_home_raw_hook(self, raw, caches):
        """
        在 epoch 前对连续数据滤波。

        注意：
            stim 通道不会被 picks='eeg' 滤波。
        """

        raw = raw.copy()

        raw.filter(
            l_freq=self.l_freq,
            h_freq=self.h_freq,
            picks="eeg",
            method="iir",
            verbose=False,
        )

        return raw, caches

    # def get_binary_data(
    #     self,
    #     dataset,
    #     subjects,
    #     n_jobs=1,
    #     verbose=False,
    # ):
    #     """
    #     返回深度模型训练需要的数据。
    #
    #     输出：
    #         X: epochs × 16 × time
    #         y: epochs
    #
    #     y:
    #         0 = non-target
    #         1 = target
    #     """
    #
    #     X_trials, y_trials, meta = self.get_data(
    #         dataset,
    #         subjects=subjects,
    #         return_concat=False,
    #         n_jobs=n_jobs,
    #         verbose=verbose,
    #     )
    #
    #     decode_tool = TimeDecodeTool(
    #         dataset,
    #         feature_operation="sum",
    #     )
    #
    #     # MetaBCI target_calibrate 输出 1/2：
    #     #     1 = non-target
    #     #     2 = target
    #     y_target_trials = decode_tool.target_calibrate(
    #         y_trials,
    #         meta.event,
    #     )
    #
    #     X_list = []
    #     y_list = []
    #     meta_rows = []
    #
    #     for trial_i, (trial_X, trial_y) in enumerate(zip(X_trials, y_target_trials)):
    #         # trial_X: flashes × channels × time
    #         # trial_y: flashes, value in {1, 2}
    #
    #         binary_y = np.asarray(trial_y, dtype=int) - 1
    #
    #         X_list.append(trial_X)
    #         y_list.append(binary_y)
    #
    #         for flash_i in range(len(binary_y)):
    #             meta_rows.append(
    #                 {
    #                     "trial_index": trial_i,
    #                     "flash_index": flash_i,
    #                     "event": meta.iloc[trial_i]["event"],
    #                     "subject": meta.iloc[trial_i]["subject"],
    #                     "session": meta.iloc[trial_i]["session"],
    #                     "run": meta.iloc[trial_i]["run"],
    #                     "label": int(binary_y[flash_i]),
    #                 }
    #             )
    #
    #     if not X_list:
    #         raise RuntimeError("没有从数据中提取到任何 P300 epoch")
    #
    #     X = np.concatenate(X_list, axis=0)
    #     y = np.concatenate(y_list, axis=0)
    #     binary_meta = pd.DataFrame(meta_rows)
    #
    #     return X, y, binary_meta
    # def get_binary_data(
    #         self,
    #         dataset,
    #         subjects,
    #         n_jobs=1,
    #         verbose=False,
    # ):
    #     """
    #     按旧 P300 智能家居系统的 trigger 逻辑提取训练数据。
    #
    #     逻辑：
    #         1. 在整段 Raw 中寻找 target trigger，例如 100~108；
    #         2. 对每个 target trigger，往后寻找固定数量的 flash trigger；
    #         3. 对每个 flash trigger 后面截取 1 秒 EEG；
    #         4. 根据 target 对应的行/列，生成 target / non-target 标签。
    #
    #     输出：
    #         X: epochs × 16 × time
    #         y: epochs
    #
    #     y:
    #         0 = non-target
    #         1 = target
    #     """
    #
    #     import mne
    #     import numpy as np
    #     import pandas as pd
    #
    #     from metabci.brainda.datasets.smart_home_p300_dataset import (
    #         SMART_HOME_GROUPS,
    #         SMART_HOME_16_EEG_CH_NAMES,
    #     )
    #
    #     if isinstance(subjects, (str, int)):
    #         subjects = [subjects]
    #
    #     group = SMART_HOME_GROUPS[dataset.group_name]
    #
    #     rows = int(group["rows"])
    #     cols = int(group["cols"])
    #     minor_codes = set(group["minor_codes"])
    #     encode_loop = int(dataset.encode_loop)
    #
    #     n_flash_per_sequence = rows + cols
    #     expected_flash_count = n_flash_per_sequence * encode_loop
    #
    #     # target code -> target_id
    #     # 例如 107 -> 7，314 -> 14
    #     target_code_to_id = {}
    #
    #     for event_name, value in group["events"].items():
    #         code = int(value[0])
    #         target_id = int(event_name.split("_")[-1])
    #         target_code_to_id[code] = target_id
    #
    #     X_list = []
    #     y_list = []
    #     meta_rows = []
    #
    #     all_data = dataset.get_data(subjects)
    #
    #     for subject, sessions in all_data.items():
    #         for session, runs in sessions.items():
    #             for run, raw in runs.items():
    #
    #                 # ------------------------------------------------------------
    #                 # 1. raw hook：滤波等
    #                 # ------------------------------------------------------------
    #                 caches = {}
    #
    #                 if self._raw_hook:
    #                     raw, caches = self._raw_hook(raw, caches)
    #
    #                 # ------------------------------------------------------------
    #                 # 2. 选 16 个 EEG 导联
    #                 # ------------------------------------------------------------
    #                 ch_names_upper = [ch.upper() for ch in raw.ch_names]
    #
    #                 picks = []
    #
    #                 for ch in SMART_HOME_16_EEG_CH_NAMES:
    #                     ch_upper = ch.upper()
    #
    #                     if ch_upper not in ch_names_upper:
    #                         raise RuntimeError(
    #                             f"数据中找不到通道 {ch}，当前通道为：{raw.ch_names}"
    #                         )
    #
    #                     picks.append(ch_names_upper.index(ch_upper))
    #
    #                 eeg = raw.get_data(picks=picks)
    #
    #                 # RawArray 里如果 EEG 是 V，这里转回 μV；
    #                 # 如果前面没有乘 1e-6，这里尺度也不会影响 z-score 训练。
    #                 eeg = eeg * 1e6
    #
    #                 sfreq = float(raw.info["sfreq"])
    #                 epoch_samples = int(round(self.minor_event_intervals[0][1] * sfreq))
    #
    #                 # ------------------------------------------------------------
    #                 # 3. 从 stim 通道找所有 trigger
    #                 # ------------------------------------------------------------
    #                 try:
    #                     events = mne.find_events(
    #                         raw,
    #                         stim_channel="stim",
    #                         shortest_event=0,
    #                         initial_event=True,
    #                         output="onset",
    #                         verbose=False,
    #                     )
    #                 except Exception as e:
    #                     stim = raw.get_data(picks=["stim"])[0]
    #                     unique_codes = np.unique(stim[stim > 0]).astype(int)
    #
    #                     raise RuntimeError(
    #                         f"mne.find_events 没有找到事件。"
    #                         f"stim 非零值为：{unique_codes.tolist()}。"
    #                         f"原始错误：{e}"
    #                     )
    #
    #                 if events is None or len(events) == 0:
    #                     stim = raw.get_data(picks=["stim"])[0]
    #                     unique_codes = np.unique(stim[stim > 0]).astype(int)
    #
    #                     raise RuntimeError(
    #                         f"当前 run 没有找到任何 trigger。"
    #                         f"subject={subject}, session={session}, run={run}, "
    #                         f"stim 非零值为：{unique_codes.tolist()}"
    #                     )
    #
    #                 event_samples = events[:, 0].astype(int)
    #                 event_codes = events[:, 2].astype(int)
    #
    #                 target_indices = [
    #                     i for i, code in enumerate(event_codes)
    #                     if int(code) in target_code_to_id
    #                 ]
    #
    #                 if len(target_indices) == 0:
    #                     unique_codes = np.unique(event_codes).astype(int)
    #
    #                     raise RuntimeError(
    #                         f"当前 run 找到了 trigger，但没有找到 target trigger。"
    #                         f"subject={subject}, session={session}, run={run}, "
    #                         f"当前 trigger 包含：{unique_codes.tolist()}，"
    #                         f"期望 target trigger：{sorted(target_code_to_id.keys())}"
    #                     )
    #
    #                 # ------------------------------------------------------------
    #                 # 4. 每个 target trigger 后，找后面的 flash trigger
    #                 # ------------------------------------------------------------
    #                 for local_trial_index, target_event_index in enumerate(target_indices):
    #                     target_sample = int(event_samples[target_event_index])
    #                     target_code = int(event_codes[target_event_index])
    #                     target_id = int(target_code_to_id[target_code])
    #
    #                     # 下一个 target 的位置，防止跨 trial
    #                     if local_trial_index + 1 < len(target_indices):
    #                         next_target_sample = int(
    #                             event_samples[target_indices[local_trial_index + 1]]
    #                         )
    #                     else:
    #                         next_target_sample = eeg.shape[1]
    #
    #                     flash_events = []
    #
    #                     for sample, code in zip(event_samples, event_codes):
    #                         sample = int(sample)
    #                         code = int(code)
    #
    #                         if sample <= target_sample:
    #                             continue
    #
    #                         if sample >= next_target_sample:
    #                             break
    #
    #                         if code in minor_codes:
    #                             flash_events.append((sample, code))
    #
    #                     # 如果当前 trial 里 flash 不够，尝试不按 next target 截断，
    #                     # 直接取 target 后面最先出现的 expected_flash_count 个 flash。
    #                     # 这可以兼容部分旧数据 target/sequence 组织方式。
    #                     if len(flash_events) < expected_flash_count:
    #                         flash_events = []
    #
    #                         for sample, code in zip(event_samples, event_codes):
    #                             sample = int(sample)
    #                             code = int(code)
    #
    #                             if sample <= target_sample:
    #                                 continue
    #
    #                             if code in minor_codes:
    #                                 flash_events.append((sample, code))
    #
    #                             if len(flash_events) >= expected_flash_count:
    #                                 break
    #
    #                     if len(flash_events) < expected_flash_count:
    #                         print(
    #                             f"[WARN] 跳过 trial：subject={subject}, "
    #                             f"run={run}, target={target_code}, "
    #                             f"flash 数量不足，找到 {len(flash_events)}，"
    #                             f"期望 {expected_flash_count}"
    #                         )
    #                         continue
    #
    #                     flash_events = flash_events[:expected_flash_count]
    #
    #                     # ------------------------------------------------------------
    #                     # 5. 对每个 flash trigger 后截取 1 秒 EEG
    #                     # ------------------------------------------------------------
    #                     for flash_index, (flash_sample, flash_code) in enumerate(flash_events):
    #                         start = int(flash_sample)
    #                         stop = start + epoch_samples
    #
    #                         if stop > eeg.shape[1]:
    #                             print(
    #                                 f"[WARN] 跳过 epoch：数据长度不足。"
    #                                 f"sample={flash_sample}, stop={stop}, "
    #                                 f"n_times={eeg.shape[1]}"
    #                             )
    #                             continue
    #
    #                         epoch = eeg[:, start:stop]
    #
    #                         label = int(
    #                             self._is_target_flash(
    #                                 target_id=target_id,
    #                                 flash_code=flash_code,
    #                                 rows=rows,
    #                                 cols=cols,
    #                             )
    #                         )
    #
    #                         X_list.append(epoch)
    #                         y_list.append(label)
    #
    #                         trial_uid = (
    #                             f"{subject}|{session}|{run}|"
    #                             f"trial{local_trial_index}|target{target_code}"
    #                         )
    #
    #                         sequence_index = flash_index // n_flash_per_sequence
    #                         flash_in_sequence = flash_index % n_flash_per_sequence
    #
    #                         meta_rows.append(
    #                             {
    #                                 "subject": subject,
    #                                 "session": session,
    #                                 "run": run,
    #
    #                                 # 用于把同一个 trial 的 30/40 个 flash 聚起来
    #                                 "trial_uid": trial_uid,
    #                                 "trial_index": local_trial_index,
    #
    #                                 "target_code": target_code,
    #                                 "target_id": target_id,
    #
    #                                 "flash_code": flash_code,
    #                                 "flash_index": flash_index,
    #
    #                                 # 第几轮 sequence，0~4
    #                                 "sequence_index": sequence_index,
    #
    #                                 # 当前轮 sequence 内第几个 flash
    #                                 "flash_in_sequence": flash_in_sequence,
    #
    #                                 "label": label,
    #                             }
    #                         )
    #
    #                         # meta_rows.append(
    #                         #     {
    #                         #         "subject": subject,
    #                         #         "session": session,
    #                         #         "run": run,
    #                         #         "target_code": target_code,
    #                         #         "target_id": target_id,
    #                         #         "flash_code": flash_code,
    #                         #         "flash_index": flash_index,
    #                         #         "label": label,
    #                         #     }
    #                         # )
    #
    #     if len(X_list) == 0:
    #         raise RuntimeError(
    #             "没有提取到任何 P300 epoch。"
    #             "请检查：1）数据最后一行是否为 trigger；"
    #             "2）target trigger 是否为 100/200/300/400 段；"
    #             "3）flash trigger 是否为 1~6 或 1~8；"
    #             "4）每个 target 后是否真的有 5 个 sequence。"
    #         )
    #
    #     X = np.stack(X_list, axis=0)
    #     y = np.asarray(y_list, dtype=int)
    #     meta = pd.DataFrame(meta_rows)
    #
    #     # ------------------------------------------------------------
    #     # 6. epochs hook：去趋势、z-score 等
    #     # ------------------------------------------------------------
    #     X = self._detrend_epochs(X)
    #     X = self._zscore_epochs(X)
    #
    #     print(
    #         f"[SmartHomeP300ERPParadigm] group={dataset.group_name}, "
    #         f"X={X.shape}, y={y.shape}, "
    #         f"target={int(np.sum(y == 1))}, non-target={int(np.sum(y == 0))}"
    #     )
    #
    #     return X, y, meta

    def get_binary_data(
            self,
            dataset,
            subjects=None,
            n_jobs=1,
            verbose=False,
    ):
        """
        使用旧代码方式提取 P300 二分类训练数据。

        和原 MetaBCI 版的区别：
            原 MetaBCI：
                target trigger 后找完整 5 轮 flash，
                一个 trial 一次性切 30/40 个 epoch。

            旧代码方式：
                按 sequence 切。
                每收齐一轮 flash code，就补 1 秒数据，
                然后切出这一轮里的 6/8 个 epoch。
        """

        if subjects is None:
            subjects = dataset.subjects

        group_name = dataset.group_name
        group_cfg = dataset.group_cfg

        all_X = []
        all_y = []
        all_meta = []

        data = dataset.get_data(subjects=subjects)

        for subject, sessions in data.items():
            for session, runs in sessions.items():
                for run, raw in runs.items():
                    raw = raw.copy()

                    sfreq = float(raw.info["sfreq"])

                    if int(round(sfreq)) != 250:
                        print(
                            f"[WARN] 当前采样率是 {sfreq} Hz，"
                            f"旧代码默认是 250 Hz。"
                        )

                    # =================================================
                    # 选 EEG 通道
                    # =================================================
                    if self.select_channels is None:
                        eeg_ch_names = [
                            ch
                            for ch in raw.ch_names
                            if ch.lower() != "stim"
                        ]
                    else:
                        eeg_ch_names = self.select_channels

                    picks = mne.pick_channels(
                        raw.ch_names,
                        include=eeg_ch_names,
                        ordered=True,
                    )

                    eeg = raw.get_data(picks=picks) * 1e6

                    # =================================================
                    # 找 stim 通道
                    # =================================================
                    stim_picks = mne.pick_types(
                        raw.info,
                        stim=True,
                        eeg=False,
                    )

                    if len(stim_picks) == 0:
                        # 兜底：按通道名找 stim
                        stim_picks = mne.pick_channels(
                            raw.ch_names,
                            include=["stim", "STIM"],
                            ordered=False,
                        )

                    if len(stim_picks) == 0:
                        raise RuntimeError(
                            f"{subject}/{session}/{run} 没有找到 stim 通道。"
                        )

                    stim = raw.get_data(picks=stim_picks[:1])[0]

                    # stim trigger 必须保持整数
                    stim = np.rint(stim).astype(np.int64)

                    all_data = np.vstack(
                        [
                            eeg,
                            stim[None, :],
                        ]
                    )

                    X, y, meta = self._extract_old_style_sequences(
                        all_data=all_data,
                        group_name=group_name,
                        group_cfg=group_cfg,
                        subject=subject,
                        session=session,
                        run=run,
                        ch_names=eeg_ch_names,
                    )

                    all_X.append(X)
                    all_y.append(y)
                    all_meta.append(meta)

        X = np.concatenate(all_X, axis=0)
        y = np.concatenate(all_y, axis=0)
        meta = pd.concat(all_meta, axis=0, ignore_index=True)

        print("[DEBUG] trial_uid size distribution:")
        print(meta.groupby("trial_uid").size().value_counts().sort_index())

        print("[DEBUG] sequence count distribution:")
        print(meta.groupby("trial_uid")["sequence_index"].nunique().value_counts().sort_index())

        print(
            f"[OldStyleERP] final group={group_name}, "
            f"X={X.shape}, "
            f"y={y.shape}, "
            f"target={int(np.sum(y == 1))}, "
            f"non-target={int(np.sum(y == 0))}"
        )

        return X, y, meta

    def _is_target_flash(self, target_id, flash_code, rows, cols):
        """
        复刻旧系统 The_RULE。

        旧系统：
            code 1~cols 是列
            code cols+1~cols+rows 是行
        """
        target_id = int(target_id)
        flash_code = int(flash_code)
        rows = int(rows)
        cols = int(cols)

        row = target_id // cols
        col = target_id % cols

        target_col_code = col + 1
        target_row_code = cols + row + 1

        return flash_code in [target_row_code, target_col_code]

    def _detrend_epochs(self, X):
        """
        X: epochs × channels × time
        """

        import scipy.signal as signal

        return signal.detrend(
            X,
            axis=-1,
            type="linear",
        )

    def _zscore_epochs(self, X):
        """
        X: epochs × channels × time
        """

        import numpy as np

        mean = np.mean(X, axis=-1, keepdims=True)
        std = np.std(X, axis=-1, keepdims=True)

        return (X - mean) / (std + 1e-8)

    def _old_lowpass_filter(self, eeg, sfreq):
        """
        复刻旧代码 BLDA_Main.py：

            self.myfilter = butter(2, 40, 'lowpass', sfreq, True)

        也就是：
            2 阶 Butterworth
            40 Hz 低通
            filtfilt 零相位滤波
        """

        b, a = signal.butter(
            N=2,
            Wn=40,
            btype="lowpass",
            fs=float(sfreq),
        )

        return signal.filtfilt(
            b,
            a,
            eeg,
            axis=-1,
        )

    def _extract_old_style_sequences(
            self,
            all_data,
            group_name,
            group_cfg,
            subject,
            session,
            run,
            ch_names,
    ):
        """
        稳定版旧式 P300 切段。

        不再用 need_to_pack_offset 状态机收 sequence。
        直接根据 trigger onset：

            target trigger: 100/200/300/400 段，表示 trial 开始
            flash trigger : 1~6 或 1~8，表示每个 row/col flash

        每个 target 后取 encode_loop 轮 flash：
            Main/AC: 5 * 6 = 30
            Phone/TV: 5 * 8 = 40

        这样可以避免：
            1. 补 1 秒尾巴时吃掉下一轮 flash；
            2. 上一个 trial 的最后一轮被分到下一个 trial；
            3. 4轮/6轮、3轮这类 trial_uid 分布错误。
        """

        import numpy as np
        import pandas as pd

        sfreq = 250
        epoch_samples = int(round(float(sfreq) * 1.0))

        rows = int(group_cfg["rows"])
        cols = int(group_cfg["cols"])

        minor_codes = set(int(v) for v in group_cfg["minor_codes"])
        n_flash_per_sequence = rows + cols

        encode_loop = 5
        expected_flash_count = int(encode_loop) * int(n_flash_per_sequence)

        # ------------------------------------------------------------
        # target code -> target_id
        # 例如 Main: 100 -> 0, 108 -> 8
        # Phone: 300 -> 0, 314 -> 14
        # ------------------------------------------------------------
        target_code_to_id = {}

        for event_name, value in group_cfg["events"].items():
            code = int(value[0])

            try:
                target_id = int(str(event_name).split("_")[-1])
            except Exception:
                target_id = code

            target_code_to_id[code] = target_id

        target_codes = sorted(target_code_to_id.keys())

        X_list = []
        y_list = []
        meta_rows = []

        # ------------------------------------------------------------
        # all_data: EEG + stim
        # 最后一行是 stim trigger
        # ------------------------------------------------------------
        eeg = all_data[:-1, :].astype(np.float64)
        stim = all_data[-1, :].astype(int)

        # ------------------------------------------------------------
        # 先对连续 EEG 做旧代码 40Hz 低通
        # 这样就不用为了每个 sequence 再补 1 秒尾巴
        # ------------------------------------------------------------
        try:
            eeg = self._old_lowpass_filter(
                eeg,
                sfreq=sfreq,
            )
        except Exception as e:
            raise RuntimeError(
                f"{group_name} 连续 EEG 低通滤波失败：{e}"
            )

        # ------------------------------------------------------------
        # 提取 trigger onset
        # stim 可能一个 trigger 持续多个采样点，所以不能直接 np.where(stim > 0)
        # 只取从 0 -> 非0，或者 code 发生变化的第一个点
        # ------------------------------------------------------------
        event_samples = []
        event_codes = []

        prev_code = 0

        for sample, code in enumerate(stim):
            code = int(code)

            if code > 0 and code != prev_code:
                event_samples.append(int(sample))
                event_codes.append(int(code))

            prev_code = code

        event_samples = np.asarray(event_samples, dtype=int)
        event_codes = np.asarray(event_codes, dtype=int)

        if len(event_codes) == 0:
            raise RuntimeError(
                f"{group_name} 没有找到任何 trigger。"
                f"subject={subject}, session={session}, run={run}"
            )

        # ------------------------------------------------------------
        # 找 target trigger
        # ------------------------------------------------------------
        target_event_indices = [
            i
            for i, code in enumerate(event_codes)
            if int(code) in target_code_to_id
        ]

        if len(target_event_indices) == 0:
            raise RuntimeError(
                f"{group_name} 没有找到 target trigger。"
                f"当前 trigger 包含：{sorted(set(event_codes.tolist()))}，"
                f"期望 target trigger：{target_codes}"
            )

        # ------------------------------------------------------------
        # 每个 target 后取 30/40 个 flash trigger
        # ------------------------------------------------------------
        for local_trial_index, target_event_index in enumerate(target_event_indices):
            target_sample = int(event_samples[target_event_index])
            target_code = int(event_codes[target_event_index])
            target_id = int(target_code_to_id[target_code])

            # 下一个 target 的 sample，用于防止跨 trial 抓 flash
            if local_trial_index + 1 < len(target_event_indices):
                next_target_sample = int(
                    event_samples[target_event_indices[local_trial_index + 1]]
                )
            else:
                next_target_sample = int(eeg.shape[-1])

            flash_events = []

            for sample, code in zip(event_samples, event_codes):
                sample = int(sample)
                code = int(code)

                if sample <= target_sample:
                    continue

                if sample >= next_target_sample:
                    break

                if code in minor_codes:
                    flash_events.append((sample, code))

            # --------------------------------------------------------
            # 正常必须刚好够 30/40 个 flash
            # 如果多了，只取前 expected_flash_count 个
            # 如果少了，跳过这个 trial，并打印出来
            # --------------------------------------------------------
            if len(flash_events) < expected_flash_count:
                print(
                    f"[WARN] {group_name} 跳过不完整 trial："
                    f"subject={subject}, session={session}, run={run}, "
                    f"trial={local_trial_index}, target={target_code}, "
                    f"flash={len(flash_events)}/{expected_flash_count}"
                )
                continue

            flash_events = flash_events[:expected_flash_count]

            trial_uid = (
                f"{subject}_{session}_{run}_"
                f"trial{local_trial_index}_target{target_code}"
            )

            target_row = int(target_id) // int(cols)
            target_col = int(target_id) % int(cols)

            # 旧系统：1~cols 是列，cols+1~cols+rows 是行
            target_col_code = int(target_col) + 1
            target_row_code = int(cols) + int(target_row) + 1

            for flash_index, (flash_sample, flash_code) in enumerate(flash_events):
                flash_sample = int(flash_sample)
                flash_code = int(flash_code)

                start = flash_sample
                stop = start + epoch_samples

                if stop > eeg.shape[-1]:
                    print(
                        f"[WARN] {group_name} 跳过 epoch："
                        f"sample={flash_sample}, stop={stop}, "
                        f"n_times={eeg.shape[-1]}"
                    )
                    continue

                epoch = eeg[:, start:stop]

                label = int(
                    flash_code == target_row_code
                    or flash_code == target_col_code
                )

                sequence_index = int(flash_index) // int(n_flash_per_sequence)
                flash_in_sequence = int(flash_index) % int(n_flash_per_sequence)

                X_list.append(epoch)
                y_list.append(label)

                meta_rows.append(
                    {
                        "subject": subject,
                        "session": session,
                        "run": run,
                        "group": group_name,

                        "trial_uid": trial_uid,
                        "trial_index": int(local_trial_index),

                        "target_code": int(target_code),
                        "target_id": int(target_id),

                        "flash_code": int(flash_code),
                        "flash_index": int(flash_index),

                        "sequence_index": int(sequence_index),
                        "flash_in_sequence": int(flash_in_sequence),

                        "label": int(label),
                    }
                )

        if len(X_list) == 0:
            raise RuntimeError(
                f"{group_name} 没有切出任何 epoch。"
                f"请检查 trigger 是否包含 target={target_codes} 和 flash={sorted(minor_codes)}。"
            )

        X = np.stack(X_list, axis=0).astype(np.float32)
        y = np.asarray(y_list, dtype=np.int64)
        meta = pd.DataFrame(meta_rows)

        # ------------------------------------------------------------
        # 旧代码后处理：detrend + z-score
        # ------------------------------------------------------------
        X = old_detrend(X)
        X = old_z_score(X).astype(np.float32)

        print("[DEBUG] trial_uid size distribution:")
        print(meta.groupby("trial_uid").size().value_counts().sort_index())

        print("[DEBUG] sequence count distribution:")
        print(meta.groupby("trial_uid")["sequence_index"].nunique().value_counts().sort_index())

        print(
            f"[OldStyleERP] group={group_name}, "
            f"X={X.shape}, "
            f"target={int(np.sum(y == 1))}, "
            f"non-target={int(np.sum(y == 0))}"
        )

        return X, y, meta

