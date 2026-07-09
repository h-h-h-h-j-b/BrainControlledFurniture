# 数据库对象

from pathlib import Path
from typing import Union, Optional, Dict

import numpy as np
import mne
from mne import create_info
from mne.io import RawArray

from metabci.brainda.datasets.base import BaseTimeEncodingDataset

# SMART_HOME_FULL_CH_NAMES = [
#     "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3",
#     "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1",
#     "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz",
#     "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2",
#     "stim",
# ]

SMART_HOME_FULL_CH_NAMES = [
    "FP1", "FZ", "F3", "F7", "FT9", "FC5", "FC1", "C3",
    "T7", "TP9", "CP5", "CP1", "PZ", "P3", "P7", "O1",
    "OZ", "O2", "P4", "P8", "TP10", "CP6", "CP2", "CZ",
    "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "FP2",
    "stim",
]


# SMART_HOME_16_EEG_CH_NAMES = [
#     "F3", "Fz", "F4",
#     "FC1", "FC2",
#     "C3", "Cz", "C4",
#     "CP1", "CP2",
#     "P3", "Pz", "P4",
#     "O1", "Oz", "O2",
# ]

SMART_HOME_16_EEG_CH_NAMES = [
    "F3", "FZ", "F4",
    "FC1", "FC2",
    "C3", "CZ", "C4",
    "CP1", "CP2",
    "P3", "PZ", "P4",
    "O1", "OZ", "O2",
]


# SMART_HOME_16_EEG_CH_NAMES = [
#     "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3",
#     "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1",
#     "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz",
#     "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2",
# ]

# ============================================================
# 智能家居 P300 训练/预测使用的 EEG 通道模式
# 只需要改这里：
#   "16" -> 使用 16 通道
#   "32" -> 使用 32 通道
# ============================================================
SMART_HOME_CHANNEL_MODE = "16"  # 改这个代码即可

SMART_HOME_32_EEG_CH_NAMES = SMART_HOME_FULL_CH_NAMES[:-1]  # 去掉 stim

def get_smart_home_eeg_channels(channel_mode=None):
    """
    返回训练/预测用的 EEG 通道名，不包含 stim 通道。
    """
    if channel_mode is None:
        channel_mode = SMART_HOME_CHANNEL_MODE

    channel_mode = str(channel_mode).lower()

    if channel_mode in ["16", "16ch", "16_channels"]:
        return list(SMART_HOME_16_EEG_CH_NAMES)

    if channel_mode in ["32", "32ch", "32_channels", "full"]:
        return list(SMART_HOME_32_EEG_CH_NAMES)

    raise ValueError(
        f"不支持的通道模式：{channel_mode}，只能是 '16' 或 '32'"
    )

def _build_events(page_name, offset, n_targets, trial_window):
    events = {}

    for i in range(n_targets):
        events[f"{page_name}_{i}"] = (
            offset + i,
            (0, trial_window),
        )

    return events

SMART_HOME_GROUPS = {
    "Main": {
        "pages": ["Main"],
        "rows": 3,
        "cols": 3,
        "minor_codes": list(range(1, 7)),
        "events": _build_events(
            page_name="Main",
            offset=100,
            n_targets=9,
            trial_window=9.0,
        ),
    },

    "AC": {
        "pages": ["AC"],
        "rows": 3,
        "cols": 3,
        "minor_codes": list(range(1, 7)),
        "events": _build_events(
            page_name="AC",
            offset=200,
            n_targets=9,
            trial_window=9.0,
        ),
    },

    "Phone": {
        "pages": ["Phone"],
        "rows": 5,
        "cols": 3,
        "minor_codes": list(range(1, 9)),
        "events": _build_events(
            page_name="Phone",
            offset=300,
            n_targets=15,
            trial_window=11.0,
        ),
    },

    "TV": {
        "pages": ["TV"],
        "rows": 5,
        "cols": 3,
        "minor_codes": list(range(1, 9)),
        "events": _build_events(
            page_name="TV",
            offset=400,
            n_targets=15,
            trial_window=11.0,
        ),
    },
}


def old_style_target_flash_codes(rows, cols, target_id):
    """
    复刻旧系统 The_RULE / code_to_rc 的行列编码。

    旧系统编码规则：
        code 1 ~ cols        = 列
        code cols+1 ~ cols+rows = 行

    例如 AC/Main 3x3:
        code 1,2,3 = 第1/2/3列
        code 4,5,6 = 第1/2/3行

    例如 Phone/TV 5x3:
        code 1,2,3 = 第1/2/3列
        code 4,5,6,7,8 = 第1/2/3/4/5行
    """
    target_id = int(target_id)
    rows = int(rows)
    cols = int(cols)

    row = target_id // cols
    col = target_id % cols

    target_col_code = col + 1
    target_row_code = cols + row + 1

    return int(target_row_code), int(target_col_code)


def build_row_col_encode(rows, cols, target_id):
    """
    返回 MetaBCI time-encoding 所需的 encode。

    约定：
        1 = non-target
        2 = target

    注意：
        这里使用旧系统编码：
            code 1~cols 是列
            code cols+1~cols+rows 是行
    """
    target_row_code, target_col_code = old_style_target_flash_codes(
        rows=rows,
        cols=cols,
        target_id=target_id,
    )

    target_codes = {target_row_code, target_col_code}

    code = []

    for flash_code in range(1, rows + cols + 1):
        if flash_code in target_codes:
            code.append(2)
        else:
            code.append(1)

    return code



def build_group_encode(group_name):
    group = SMART_HOME_GROUPS[group_name]
    rows = group["rows"]
    cols = group["cols"]

    encode = {}

    for event_name in group["events"].keys():
        target_id = int(event_name.split("_")[-1])
        encode[event_name] = build_row_col_encode(rows, cols, target_id)

    return encode


class SmartHomeP300Dataset(BaseTimeEncodingDataset):
    """
    脑控智能家居 P300 数据集。

    原始数据格式：
        33 × samples

    其中：
        前 32 行为 EEG
        最后一行为 stim trigger

    本数据集仍保留 32 EEG + stim 的原始结构，
    但训练时由 paradigm 选择 16 个 EEG 导联。
    """

    def __init__(
        self,
        data_root,
        group_name="grid3x3",
        srate=250,
        encode_loop=5,
        paradigm="p300",
    ):
        if group_name not in SMART_HOME_GROUPS:
            raise ValueError(
                f"group_name 必须是 {list(SMART_HOME_GROUPS.keys())}，当前是 {group_name}"
            )

        self.data_root = Path(data_root)

        self.group_name = group_name
        self.group_cfg = SMART_HOME_GROUPS[group_name]

        group = SMART_HOME_GROUPS[group_name]

        subjects = self._scan_subjects()    # 扫描是否为合格的被试
        minor_events = {
            str(code): (code, (0.0, 1.0))
            for code in group["minor_codes"]
        }

        super().__init__(
            dataset_code=f"SmartHomeP300_{group_name}",
            subjects=subjects,
            events=group["events"],
            channels=SMART_HOME_FULL_CH_NAMES[:-1],
            srate=srate,
            paradigm=paradigm,
            minor_events=minor_events,
            encode=build_group_encode(group_name),
            encode_loop=encode_loop,
        )

    # 扫描是否为合格的被试
    def _scan_subjects(self):
        if not self.data_root.exists():
            return []

        subjects = []

        for path in sorted(self.data_root.iterdir()):
            if not path.is_dir():
                continue

            if any((path / page).exists() for page in ["Main", "AC", "Phone", "TV"]):
                subjects.append(path.name)

        return subjects

    def data_path(
        self,
        subject: Union[str, int],
        path: Optional[Union[str, Path]] = None,
        force_update: bool = False,
        update_path: Optional[bool] = None,
        proxies: Optional[Dict[str, str]] = None,
        verbose: Optional[Union[bool, str, int]] = None,
    ):
        subject_dir = self.data_root / str(subject)

        if not subject_dir.exists():
            raise FileNotFoundError(f"找不到被试数据目录：{subject_dir}")

        group = SMART_HOME_GROUPS[self.group_name]

        sessions = []

        for page in group["pages"]:
            page_dir = subject_dir / page

            if not page_dir.exists():
                continue

            files = []

            for file_path in sorted(page_dir.glob("*.npy")):
                name = file_path.name.lower()
                # 只读取符合条件的文件
                if "stim" in name:
                    continue

                if "test" in name:
                    continue

                if "speller_block" not in name:
                    continue

                files.append(file_path)

            if files:
                sessions.append(files)

        return sessions

    def _load_npy_as_raw(self, file_path):
        raw_np = np.load(file_path)

        if raw_np.ndim != 2:
            raise ValueError(f"{file_path} 不是二维数组，shape={raw_np.shape}")

        if raw_np.shape[0] == 33:
            data = raw_np
        elif raw_np.shape[1] == 33:
            data = raw_np.T
        else:
            raise ValueError(
                f"{file_path} 应为 33×samples 或 samples×33，当前 shape={raw_np.shape}"
            )

        eeg = data[:32, :]
        stim = data[32:33, :]

        # MNE 里 EEG 单位是 V；如果你的旧数据已经是 μV，可乘 1e-6。
        # 如果旧数据本来就是 V，就不要乘。
        # 这里按 BrainVision/RDA 常见保存值为 μV 处理。
        eeg = eeg * 1e-6

        mne_data = np.vstack([eeg, stim])

        ch_names = SMART_HOME_FULL_CH_NAMES
        ch_types = ["eeg"] * 32 + ["stim"]

        info = create_info(
            ch_names=ch_names,
            sfreq=self.srate,
            ch_types=ch_types,
        )

        raw = RawArray(
            mne_data,
            info,
            verbose=False,
        )

        return raw

    def _get_single_subject_data(
        self,
        subject: Union[str, int],
        verbose: Optional[Union[bool, str, int]] = False,
    ):
        sessions = {}
        file_groups = self.data_path(subject)

        run_index = 0

        for sess_index, files in enumerate(file_groups):
            runs = {}

            for file_path in files:
                run_name = f"run_{run_index:03d}"
                runs[run_name] = self._load_npy_as_raw(file_path)
                run_index += 1

            sessions[f"session_{sess_index:03d}"] = runs

        return sessions
