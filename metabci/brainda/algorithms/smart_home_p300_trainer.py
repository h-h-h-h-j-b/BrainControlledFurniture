# 这个文件负责训练，不负责预处理。

# -*- coding: utf-8 -*-
from collections import Counter
from sklearn.metrics import f1_score, classification_report

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
# from sklearn.metrics import accuracy_score
# from sklearn.model_selection import train_test_split
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from metabci.brainda.datasets.smart_home_p300_dataset import (
    SmartHomeP300Dataset,
    SMART_HOME_GROUPS,
    get_smart_home_eeg_channels,
)
from metabci.brainda.paradigms.smart_home_p300_erp import SmartHomeP300ERPParadigm

def old_sample_weight(sy):
    """
    复刻旧系统 misc.py 里的 sample_weight。

    sy:
        flash 级别标签，0=non-target，1=target

    返回：
        class_weight，例如 [1.0, 2.0]
    """
    sy = np.asarray(sy, dtype=int)

    labels = sorted(np.unique(sy).tolist())
    counts = np.array([np.sum(sy == label) for label in labels], dtype=float)

    weights = np.max(counts) / np.maximum(counts, 1.0)

    out = np.ones(int(np.max(labels)) + 1, dtype=np.float32)

    for label, weight in zip(labels, weights):
        out[int(label)] = float(weight)

    return out


def set_old_style_seed(seed=5):
    """
    旧系统里有 torch.manual_seed(5)，这里统一固定一下随机性。
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_old_style_meta_aliases(meta):
    """
    给 meta 增加一些接近旧系统语义的字段，方便后面 debug。

    原字段仍保留：
        target_code
        target_id
        sequence_index
        flash_code
        label
    """
    meta = meta.copy()

    if "target_code" in meta.columns:
        meta["true_by"] = meta["target_code"].astype(int)
        meta["by"] = meta["target_code"].astype(int)

    if "label" in meta.columns:
        meta["sy"] = meta["label"].astype(int)

    if "sequence_index" in meta.columns:
        # 旧代码打印 seq_id 时通常从 1 开始
        meta["seq_id"] = meta["sequence_index"].astype(int) + 1

    if "flash_code" in meta.columns:
        meta["flash_id"] = meta["flash_code"].astype(int)

    return meta


def split_by_run_with_one_test_file(
    flash_X,
    sy,
    meta,
    valid_size=0.2,
    random_state=42,
    test_run=None,
    test_run_strategy="last",
):
    """
    正确划分方式：

    1. 先按 run/file 留出一个完整 test_run；
    2. 剩下的 run 作为 train_valid；
    3. train_valid 里面再按 trial 划分 train/valid。

    重点：
        valid 不能随机抽 flash；
        valid 必须保留完整 trial。
    """
    if "run" not in meta.columns:
        raise RuntimeError("meta 中缺少 run 字段，无法按数据文件划分训练/测试。")

    if "trial_uid" not in meta.columns:
        raise RuntimeError("meta 中缺少 trial_uid 字段，无法按 trial 划分。")

    if "target_id" not in meta.columns:
        raise RuntimeError("meta 中缺少 target_id 字段，无法按 target 分层划分。")

    run_list = sorted(meta["run"].astype(str).unique().tolist())

    if len(run_list) < 2:
        print("[WARN] 当前页面只有 1 个 run，无法留独立 test_run，将只做 train/valid。")
        test_run = None
    else:
        if test_run is None:
            if test_run_strategy == "last":
                test_run = run_list[-1]
            elif test_run_strategy == "first":
                test_run = run_list[0]
            else:
                raise ValueError("test_run_strategy 只能是 'last' 或 'first'。")

    if test_run is not None:
        test_mask = meta["run"].astype(str).to_numpy() == str(test_run)
    else:
        test_mask = np.zeros(len(meta), dtype=bool)

    train_valid_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]

    if len(train_valid_idx) == 0:
        raise RuntimeError("训练集为空，请检查 test_run 设置。")

    rng = np.random.default_rng(random_state)

    tv_meta = meta.iloc[train_valid_idx].copy()
    tv_meta["_orig_idx"] = train_valid_idx

    # 用 run + trial_uid 做唯一 trial key，避免不同 run 的 trial_uid 撞名
    tv_meta["_trial_key"] = (
        tv_meta["run"].astype(str)
        + "||"
        + tv_meta["trial_uid"].astype(str)
    )

    trial_info = (
        tv_meta[["_trial_key", "target_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    valid_keys = []

    # 尽量保证每个 target_id 都有验证 trial
    for target_id, sub_df in trial_info.groupby("target_id", sort=False):
        keys = sub_df["_trial_key"].to_numpy()
        rng.shuffle(keys)

        if len(keys) <= 1:
            continue

        n_valid = max(1, int(round(len(keys) * valid_size)))
        valid_keys.extend(keys[:n_valid].tolist())

    # 如果数据太少，兜底：从所有 trial 里抽一部分做 valid
    if len(valid_keys) == 0:
        keys = trial_info["_trial_key"].to_numpy()
        rng.shuffle(keys)

        n_valid = max(1, int(round(len(keys) * valid_size)))
        valid_keys = keys[:n_valid].tolist()

    valid_keys = set(valid_keys)

    valid_mask = tv_meta["_trial_key"].isin(valid_keys).to_numpy()

    valid_idx = tv_meta.loc[valid_mask, "_orig_idx"].to_numpy(dtype=int)
    train_idx = tv_meta.loc[~valid_mask, "_orig_idx"].to_numpy(dtype=int)

    if len(train_idx) == 0 or len(valid_idx) == 0:
        raise RuntimeError(
            f"train/valid 划分失败：train={len(train_idx)}, valid={len(valid_idx)}"
        )

    return {
        "train_idx": np.asarray(train_idx, dtype=int),
        "valid_idx": np.asarray(valid_idx, dtype=int),
        "test_idx": np.asarray(test_idx, dtype=int),
        "test_run": test_run,
        "run_list": run_list,
    }



def predict_flash_labels(model, flash_X, device, batch_size=256):
    """
    对 flash 级别样本预测：
        返回 pred 和 p_target。
    """
    model.eval()

    X_t = torch.tensor(
        flash_X[:, None, :, :],
        dtype=torch.float32,
    )

    loader = DataLoader(
        TensorDataset(X_t),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    preds = []
    probs = []

    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(device)

            logits = model(bx)

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            prob = torch.softmax(logits, dim=1)[:, 1]
            pred = torch.argmax(logits, dim=1)

            probs.append(prob.detach().cpu().numpy())
            preds.append(pred.detach().cpu().numpy())

    return np.concatenate(preds), np.concatenate(probs)


def load_model_module(model_file):
    model_file = Path(model_file)

    spec = importlib.util.spec_from_file_location(
        model_file.stem,
        str(model_file),
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module

def stratified_train_valid_split(X, y, test_size=0.1, random_state=42):
    """
    不依赖 sklearn 的分层训练/验证集划分。

    X: epochs × channels × time
    y: epochs
    """

    rng = np.random.default_rng(random_state)

    train_indices = []
    valid_indices = []

    classes = np.unique(y)

    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)

        n_valid = max(1, int(round(len(cls_indices) * test_size)))

        valid_indices.extend(cls_indices[:n_valid])
        train_indices.extend(cls_indices[n_valid:])

    train_indices = np.asarray(train_indices, dtype=int)
    valid_indices = np.asarray(valid_indices, dtype=int)

    rng.shuffle(train_indices)
    rng.shuffle(valid_indices)

    return (
        X[train_indices],
        X[valid_indices],
        y[train_indices],
        y[valid_indices],
    )

def simple_accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.size == 0:
        return 0.0

    return float(np.mean(y_true == y_pred))

def split_by_trial(X, y, meta, test_size=0.2, random_state=42):
    """
    按 trial_uid 划分训练集和验证集。

    这样同一个 trial 的所有 flash 会一起进入训练集或验证集，
    后面才能计算 1~5 轮累积识别准确率。
    """

    required_cols = ["trial_uid", "target_id"]

    for col in required_cols:
        if col not in meta.columns:
            raise RuntimeError(
                f"meta 中缺少字段 {col}，无法按 trial 计算 5 轮准确率。"
            )

    rng = np.random.default_rng(random_state)

    trial_info = (
        meta[["trial_uid", "target_id"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    valid_trials = []

    for target_id, sub_df in trial_info.groupby("target_id"):
        trial_ids = sub_df["trial_uid"].to_numpy()
        rng.shuffle(trial_ids)

        if len(trial_ids) <= 1:
            continue

        n_valid = max(1, int(round(len(trial_ids) * test_size)))
        valid_trials.extend(trial_ids[:n_valid].tolist())

    valid_trials = set(valid_trials)

    valid_mask = meta["trial_uid"].isin(valid_trials).to_numpy()
    train_mask = ~valid_mask

    train_idx = np.where(train_mask)[0]
    valid_idx = np.where(valid_mask)[0]

    if len(train_idx) == 0 or len(valid_idx) == 0:
        raise RuntimeError(
            "按 trial 划分训练/验证失败，请检查每个 target 是否至少有多个 trial。"
        )

    return (
        X[train_idx],
        X[valid_idx],
        y[train_idx],
        y[valid_idx],
        meta.iloc[train_idx].reset_index(drop=True),
        meta.iloc[valid_idx].reset_index(drop=True),
    )

def five_round_command_accuracy(
    model,
    X,
    meta,
    rows,
    cols,
    device,
    batch_size=256,
    max_rounds=5,
):
    """
    按 trial 计算 1~5 轮 command accuracy。

    注意：
        这个函数要求输入的 X/meta 里面保留完整 trial。
        如果输入是随机 flash valid，就会出现 3~5 轮 None。
    """

    required_cols = ["trial_uid", "target_id", "flash_code"]

    for col in required_cols:
        if col not in meta.columns:
            raise RuntimeError(f"meta 中缺少字段 {col}，无法计算 5 轮准确率。")

    meta_eval = meta.copy().reset_index(drop=True)

    if "seq_id" not in meta_eval.columns:
        if "sequence_index" in meta_eval.columns:
            meta_eval["seq_id"] = meta_eval["sequence_index"].astype(int) + 1
        else:
            raise RuntimeError("meta 中缺少 seq_id / sequence_index，无法判断第几轮。")

    model.eval()

    X_t = torch.tensor(
        X[:, None, :, :],
        dtype=torch.float32,
    )

    loader = DataLoader(
        TensorDataset(X_t),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    scores = []

    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)

            logits = model(xb)

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            # 比 softmax 概率更适合做累加：
            # target logit - non-target logit
            prob = F.softmax(logits.cpu() / 10.0, dim=-1)[:, 1]
            scores.append(prob.detach().cpu().numpy())

    scores = np.concatenate(scores, axis=0)

    meta_eval["p300_score"] = scores

    n_flash_per_sequence = rows + cols

    correct = {r: 0 for r in range(1, max_rounds + 1)}
    total = {r: 0 for r in range(1, max_rounds + 1)}

    # 如果有 run，就用 run + trial_uid 分组，避免不同 run 的 trial_uid 混在一起
    if "run" in meta_eval.columns:
        group_cols = ["run", "trial_uid"]
    else:
        group_cols = ["trial_uid"]

    for _, df in meta_eval.groupby(group_cols, sort=False):
        df = df.sort_values(["seq_id", "flash_code"]).reset_index(drop=True)

        target_id = int(df["target_id"].iloc[0])

        for r in range(1, max_rounds + 1):
            use_df = df[df["seq_id"].astype(int) <= r].copy()

            # 必须保证前 r 轮完整：
            # 每一轮都应该有 flash_code = 1..rows+cols
            complete = True

            for seq in range(1, r + 1):
                seq_codes = sorted(
                    use_df.loc[
                        use_df["seq_id"].astype(int) == seq,
                        "flash_code",
                    ]
                    .astype(int)
                    .unique()
                    .tolist()
                )

                if seq_codes != list(range(1, n_flash_per_sequence + 1)):
                    complete = False
                    break

            if not complete:
                continue

            flash_scores = np.zeros(n_flash_per_sequence, dtype=float)

            for _, row in use_df.iterrows():
                flash_code = int(row["flash_code"])

                if 1 <= flash_code <= n_flash_per_sequence:
                    flash_scores[flash_code - 1] += float(row["p300_score"])

            col_scores = flash_scores[:cols]
            row_scores = flash_scores[cols: cols + rows]

            pred_col = int(np.argmax(col_scores))
            pred_row = int(np.argmax(row_scores))

            pred_target_id = pred_row * cols + pred_col

            total[r] += 1

            if pred_target_id == target_id:
                correct[r] += 1

    round_acc = {}

    for r in range(1, max_rounds + 1):
        if total[r] == 0:
            round_acc[r] = None
        else:
            round_acc[r] = float(correct[r] / total[r])

    return round_acc

class FocalLoss(nn.modules.loss._WeightedLoss):
    """
    尽量复刻旧系统 read_data_AC.py 里的 FocalLoss。
    """

    def __init__(self, weight=None, gamma=2, reduction="mean"):
        super(FocalLoss, self).__init__(weight, reduction=reduction)
        self.gamma = gamma
        self.weight = weight

    def forward(self, input, target):
        ce_loss = F.cross_entropy(
            input,
            target,
            reduction=self.reduction,
            weight=self.weight,
        )

        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()

        return focal_loss

def mixup_batch(x, y, alpha=0.4):
    """
    旧代码里的 mixup = [True, 0.4]。

    x:
        batch EEG，形状为 B × 1 × C × T

    y:
        batch 标签，形状为 B
    """

    if alpha <= 0:
        return x, y, y, 1.0

    lam = np.random.beta(alpha, alpha)

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1.0 - lam) * x[index]
    y_a = y
    y_b = y[index]

    return mixed_x, y_a, y_b, lam


def mixup_loss(loss_fn, logits, y_a, y_b, lam):
    return lam * loss_fn(logits, y_a) + (1.0 - lam) * loss_fn(logits, y_b)

def make_old_style_scheduler(optimizer, max_epoch, warmup_epochs=4):
    """
    复刻旧代码：
        LinearWarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs=4,
            max_epochs=max_epoch,
        )

    这里用 PyTorch LambdaLR 实现，避免依赖旧工程里的 misc.py。
    """

    max_epoch = int(max_epoch)
    warmup_epochs = int(warmup_epochs)

    def lr_lambda(epoch):
        # epoch 从 0 开始
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))

        progress = float(epoch - warmup_epochs) / float(
            max(1, max_epoch - warmup_epochs)
        )

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)

def sort_like_old_system(flash_X, sy, meta):
        """
        按旧系统方式排序：
            run -> trial_uid -> seq_id -> flash_code

        排序后，每个 sequence 内部都是：
            flash_code = 1,2,3,4,5,6
        或者：
            flash_code = 1,2,3,4,5,6,7,8

        注意：
            flash_X、sy、meta 必须一起排序，不能只排序 sy。
        """
        meta = meta.copy()

        if "seq_id" not in meta.columns:
            if "sequence_index" in meta.columns:
                meta["seq_id"] = meta["sequence_index"].astype(int) + 1
            else:
                raise RuntimeError("meta 缺少 seq_id / sequence_index，无法按旧系统排序")

        required_cols = ["run", "trial_uid", "seq_id", "flash_code"]

        for col in required_cols:
            if col not in meta.columns:
                raise RuntimeError(f"meta 缺少 {col}，无法按旧系统排序")

        meta["_old_order_index"] = np.arange(len(meta))

        meta_sorted = meta.sort_values(
            by=["run", "trial_uid", "seq_id", "flash_code"],
            ascending=True,
        ).reset_index(drop=True)

        sorted_idx = meta_sorted["_old_order_index"].to_numpy(dtype=int)

        flash_X_sorted = flash_X[sorted_idx]
        sy_sorted = sy[sorted_idx]

        meta_sorted = meta_sorted.drop(columns=["_old_order_index"])

        return flash_X_sorted, sy_sorted, meta_sorted

def check_old_style_seq_labels(sy, meta, group_name, n_codes):
    """
    检查旧系统语义下，同一个 trial 的 5 个 sequence 标签是否一致。

    对 AC/Main：
        n_codes = 6

    对 Phone/TV：
        n_codes = 8
    """
    meta = meta.copy()

    if "seq_id" not in meta.columns:
        meta["seq_id"] = meta["sequence_index"].astype(int) + 1

    meta["_idx"] = np.arange(len(meta))

    bad_trials = []

    for (run, trial_uid), df in meta.groupby(["run", "trial_uid"], sort=False):
        df = df.sort_values(["seq_id", "flash_code"])
        idx = df["_idx"].to_numpy(dtype=int)

        y_trial = sy[idx]

        if len(y_trial) % n_codes != 0:
            bad_trials.append((run, trial_uid, "长度异常", len(y_trial)))
            continue

        y_mat = y_trial.reshape(-1, n_codes)

        if not np.all(y_mat == y_mat[0]):
            bad_trials.append((run, trial_uid, y_mat.copy()))

    print(f"[Check][{group_name}] bad trial count = {len(bad_trials)}")

    if len(bad_trials) > 0:
        print("[Check] 第一个异常 trial:")
        print(bad_trials[0])
    else:
        print(f"[Check][{group_name}] 所有 trial 内部 seq 标签一致。")


class SmartHomeP300Trainer:
    """
    脑控智能家居 P300 模型训练器。

    注意：
        数据读取和预处理不在这里做；
        这里只调用 dataset + paradigm，然后训练模型。
    """

    def __init__(
        self,
        model_file,
        data_root,
        output_root=None,
        srate=250,
        epoch_seconds=1.0,
        max_epoch=80,
        batch_size=64,
        lr=1e-3,
        dropout=0.5,
        valid_size=0.2,
        random_state=42,
        test_run=None,
        test_run_strategy="last",
        max_seq_num=5,
        selected_channels=None,
    ):
        self.model_file = Path(model_file)
        self.data_root = Path(data_root)
        self.output_root = Path(output_root) if output_root is not None else self.data_root

        self.srate = int(srate)
        self.epoch_seconds = float(epoch_seconds)
        self.max_epoch = int(max_epoch)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.dropout = float(dropout)

        self.model_name = self.model_file.stem

        self.selected_channels = get_smart_home_eeg_channels()
        self.channel_mode = str(len(self.selected_channels))

        self.valid_size = float(valid_size)
        self.random_state = int(random_state)

        # 默认最后一个数据文件/run 作为独立测试文件
        self.test_run = test_run
        self.test_run_strategy = test_run_strategy

        self.max_seq_num = int(max_seq_num)

        # 你前面已经做了 16/32 通道变量，这里直接接上
        if selected_channels is not None:
            self.selected_channels = list(selected_channels)
        else:
            self.selected_channels = list(get_smart_home_eeg_channels())


    def build_model(self, C, T, N=2):
        module = load_model_module(self.model_file)
        name = self.model_file.stem.lower()

        if name == "deepconvnet":
            return module.DeepConvNet(
                C,
                T,
                15,
                self.dropout,
                N,
                "maxpool",
            )

        if name == "eegnet":
            return module.EEGNet(
                F1=8,
                D=2,
                C=C,
                T=T,
                dropout=self.dropout,
                N=N,
                filter_len=64,
                hyper_sphere=False,
            )

        if name == "attdeepconvnet":
            backbone = module.DeepConvNet(
                C=C,
                T=T,
                size=15,
                dropout=self.dropout,
                N=N,
                pool_type="maxpool",
                max_norm_ratio=1,
                hyper_sphere=False,
                channel_rate=1,
                act="elu",
                padding=0,
            )

            tfm = module.Transformer(
                in_features=96,
                d_model=96,
                nheads=6,
                num_encoder_layers=8,
                feedforward_dim=128,
                pool="attn",
                N=N,
            )

            return module.DCN_FPN_TFM(
                conv_dim=96,
                backbone=backbone,
                tfm=tfm,
                freeze_backbone=False,
            )

        raise ValueError(
            f"暂不支持模型文件：{self.model_file.name}，"
            "当前支持 DeepConvNet.py、EEGNet.py、AttDeepConvNet.py"
        )

    def load_group_data(self, subject_name, group_name):
        dataset = SmartHomeP300Dataset(
            data_root=self.data_root,
            group_name=group_name,
            srate=self.srate,
            encode_loop=5,
        )

        paradigm = SmartHomeP300ERPParadigm(
            channels=self.selected_channels,
            minor_event_intervals=[(0.0, self.epoch_seconds)],
            srate=None,
            l_freq=0.5,
            h_freq=40.0,
        )

        X, y, meta = paradigm.get_binary_data(
            dataset,
            subjects=[subject_name],
            n_jobs=1,
            verbose=False,
        )

        return X, y, meta


    def fit_group(self, X, y, meta, group_name, output_path):
        """
        每个页面训练一个模型。

        命名尽量靠近旧系统：
            flash_X = 每个 flash 的 EEG epoch
            sy      = 每个 flash 的 0/1 标签
            by      = trial 的真实目标 trigger
        """

        if len(np.unique(y)) < 2:
            raise ValueError(f"{group_name} 数据只有一个类别，无法训练二分类模型")

        device = "cuda" if torch.cuda.is_available() else "cpu"

        group_cfg = SMART_HOME_GROUPS[group_name]
        rows = int(group_cfg["rows"])
        cols = int(group_cfg["cols"])
        max_seq_num = int(getattr(self, "max_seq_num", 5))

        # ------------------------------------------------------------
        # 0. 旧系统风格命名
        # ------------------------------------------------------------
        flash_X = X
        sy = np.asarray(y, dtype=np.int64)
        meta = add_old_style_meta_aliases(meta)

        flash_X, sy, meta = sort_like_old_system(flash_X, sy, meta)

        n_codes = rows + cols

        check_old_style_seq_labels(
            sy=sy,
            meta=meta,
            group_name=group_name,
            n_codes=n_codes,
        )

        print("[DEBUG] 已按旧系统顺序排序：run -> trial_uid -> seq_id -> flash_code")
        print("[DEBUG] sy 前 30 个:", sy[:30])


        print(f"\n[TrainData][{group_name}] flash_X shape = {flash_X.shape}")
        print(f"[TrainData][{group_name}] sy count = {Counter(sy.tolist())}")

        if "trial_uid" in meta.columns:
            print(f"[TrainData][{group_name}] 每个 trial 的 flash 数量分布：")
            print(meta.groupby("trial_uid").size().value_counts().sort_index())

        if "seq_id" in meta.columns:
            print(f"[TrainData][{group_name}] 每个 trial 的 seq 数量分布：")
            print(meta.groupby("trial_uid")["seq_id"].nunique().value_counts().sort_index())

        # ------------------------------------------------------------
        # 1. 按数据文件/run 留 1 个独立测试文件
        # ------------------------------------------------------------
        split_info = split_by_run_with_one_test_file(
            flash_X=flash_X,
            sy=sy,
            meta=meta,
            valid_size=getattr(self, "valid_size", 0.2),
            random_state=getattr(self, "random_state", 42),
            test_run=getattr(self, "test_run", None),
            test_run_strategy=getattr(self, "test_run_strategy", "last"),
        )

        train_idx = split_info["train_idx"]
        valid_idx = split_info["valid_idx"]
        test_idx = split_info["test_idx"]
        test_run = split_info["test_run"]

        debug_dir = Path(output_path).parent / "debug_compare"
        debug_dir.mkdir(parents=True, exist_ok=True)

        # 保存所有数据，包括 test_run
        np.save(debug_dir / f"{group_name}_new_all_flash_X.npy", flash_X[:, None, :, :])
        np.save(debug_dir / f"{group_name}_new_all_sy.npy", sy)

        # 保存训练+验证数据，排除 test_run
        train_valid_mask = np.ones(len(sy), dtype=bool)
        train_valid_mask[test_idx] = False

        train_valid_idx_in_original_order = np.where(train_valid_mask)[0]

        new_train_valid_X = flash_X[train_valid_idx_in_original_order]
        new_train_valid_y = sy[train_valid_idx_in_original_order]
        new_train_valid_meta = meta.iloc[train_valid_idx_in_original_order].reset_index(drop=True)

        np.save(
            debug_dir / f"{group_name}_new_train_valid_flash_X.npy",
            new_train_valid_X[:, None, :, :],
        )
        np.save(
            debug_dir / f"{group_name}_new_train_valid_sy.npy",
            new_train_valid_y,
        )

        new_train_valid_meta.to_csv(
            debug_dir / f"{group_name}_new_train_valid_meta.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"[DEBUG] saved train_valid compare files: "
            f"{new_train_valid_X[:, None, :, :].shape}"
        )

        X_train = flash_X[train_idx]
        X_valid = flash_X[valid_idx]
        X_test = flash_X[test_idx] if len(test_idx) > 0 else None

        y_train = sy[train_idx]
        y_valid = sy[valid_idx]
        y_test = sy[test_idx] if len(test_idx) > 0 else None

        meta_train = meta.iloc[train_idx].reset_index(drop=True)
        meta_valid = meta.iloc[valid_idx].reset_index(drop=True)
        meta_test = meta.iloc[test_idx].reset_index(drop=True) if len(test_idx) > 0 else None

        print(
            f"[Split][{group_name}] runs={split_info['run_list']}, "
            f"test_run={test_run}"
        )
        print(
            f"[Split][{group_name}] "
            f"train={len(y_train)} {Counter(y_train.tolist())}, "
            f"valid={len(y_valid)} {Counter(y_valid.tolist())}, "
            f"test={0 if y_test is None else len(y_test)} "
            f"{Counter(y_test.tolist()) if y_test is not None else {}}"
        )

        # ------------------------------------------------------------
        # 2. 类别权重，使用旧系统 sample_weight 逻辑
        # ------------------------------------------------------------
        class_weight_np = old_sample_weight(y_train)
        class_weight = torch.tensor(
            class_weight_np,
            dtype=torch.float32,
        ).to(device)

        print(f"[{group_name}] class_weight = {class_weight_np}")

        X_train_t = torch.tensor(X_train, dtype=torch.float32)[:, None, :, :]
        y_train_t = torch.tensor(y_train, dtype=torch.long)

        train_loader = DataLoader(
            TensorDataset(X_train_t, y_train_t),
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )

        # ------------------------------------------------------------
        # 3. 构建模型
        # ------------------------------------------------------------
        C = int(flash_X.shape[1])
        T = int(flash_X.shape[2])

        set_old_style_seed(5)

        model = self.build_model(C=C, T=T, N=2).to(device)

        loss_fn = FocalLoss(
            weight=class_weight,
            gamma=2,
        )

        optimizer = torch.optim.RAdam(
            model.parameters(),
            lr=self.lr,
        )

        scheduler = make_old_style_scheduler(
            optimizer,
            max_epoch=self.max_epoch,
            warmup_epochs=4,
        )

        use_mixup = True
        mixup_alpha = 0.4

        best_score = -1.0
        best_epoch_acc = -1.0
        best_valid_mf1 = -1.0
        best_target_recall = -1.0
        best_non_target_recall = -1.0
        best_round_acc_valid = None
        best_round_acc_test = None
        best_test_flash_acc = None
        best_test_mf1 = None
        best_state = None

        # ------------------------------------------------------------
        # 4. 训练循环
        # ------------------------------------------------------------
        for epoch in range(1, self.max_epoch + 1):
            model.train()

            for bx, by in train_loader:
                bx = bx.to(device)
                by = by.to(device)

                optimizer.zero_grad()

                if use_mixup:
                    bx_mix, y_a, y_b, lam = mixup_batch(
                        bx,
                        by,
                        alpha=mixup_alpha,
                    )

                    logits = model(bx_mix)

                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]

                    loss = mixup_loss(
                        loss_fn,
                        logits,
                        y_a,
                        y_b,
                        lam,
                    )

                else:
                    logits = model(bx)

                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]

                    loss = loss_fn(logits, by)

                loss.backward()
                optimizer.step()

                if hasattr(model, "max_norm"):
                    model.max_norm()

            # 旧系统每个 epoch 后会 scheduler.step()
            scheduler.step()

            # --------------------------------------------------------
            # 5. valid：flash 级别 P300 二分类指标
            # --------------------------------------------------------
            pred_valid, _ = predict_flash_labels(
                model=model,
                flash_X=X_valid,
                device=device,
                batch_size=self.batch_size,
            )

            epoch_acc = simple_accuracy_score(y_valid, pred_valid)

            valid_mf1 = f1_score(
                y_valid,
                pred_valid,
                average="macro",
                zero_division=0,
            )

            report = classification_report(
                y_valid,
                pred_valid,
                output_dict=True,
                zero_division=0,
            )

            non_target_recall = report.get("0", {}).get("recall", 0.0)
            target_recall = report.get("1", {}).get("recall", 0.0)

            # --------------------------------------------------------
            # 6. valid：1~5 轮 command-level accuracy
            # --------------------------------------------------------
            round_acc_valid = five_round_command_accuracy(
                model=model,
                X=X_valid,
                meta=meta_valid,
                rows=rows,
                cols=cols,
                device=device,
                batch_size=self.batch_size,
                max_rounds=max_seq_num,
            )

            valid_round_text = "，".join(
                [
                    f"valid_{r}轮={round_acc_valid[r]:.4f}"
                    if round_acc_valid[r] is not None
                    else f"valid_{r}轮=None"
                    for r in range(1, max_seq_num + 1)
                ]
            )

            round_acc_test_current = None

            if X_test is not None and len(X_test) > 0:
                round_acc_test_current = five_round_command_accuracy(
                    model=model,
                    X=X_test,
                    meta=meta_test,
                    rows=rows,
                    cols=cols,
                    device=device,
                    batch_size=self.batch_size,
                    max_rounds=max_seq_num,
                )

                test_round_text = "，".join(
                    [
                        f"test_{r}轮={round_acc_test_current[r]:.4f}"
                        if round_acc_test_current[r] is not None
                        else f"test_{r}轮=None"
                        for r in range(1, max_seq_num + 1)
                    ]
                )
            else:
                test_round_text = "no independent test_run"

            round_acc_text = valid_round_text + " | " + test_round_text

            # --------------------------------------------------------
            # 7. 用 macro-F1 保存最佳模型
            # --------------------------------------------------------
            current_score = float(valid_mf1)

            if current_score > best_score:
                best_score = float(current_score)
                best_epoch_acc = float(epoch_acc)
                best_valid_mf1 = float(valid_mf1)
                best_target_recall = float(target_recall)
                best_non_target_recall = float(non_target_recall)

                best_round_acc_valid = {
                    int(k): None if v is None else float(v)
                    for k, v in round_acc_valid.items()
                }

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                # ----------------------------------------------------
                # 8. 独立测试文件：只在最佳模型刷新时评估
                # ----------------------------------------------------
                if X_test is not None and len(X_test) > 0:
                    pred_test, _ = predict_flash_labels(
                        model=model,
                        flash_X=X_test,
                        device=device,
                        batch_size=self.batch_size,
                    )

                    best_test_flash_acc = simple_accuracy_score(y_test, pred_test)

                    best_test_mf1 = f1_score(
                        y_test,
                        pred_test,
                        average="macro",
                        zero_division=0,
                    )

                    if round_acc_test_current is not None:
                        best_round_acc_test = {
                            int(k): None if v is None else float(v)
                            for k, v in round_acc_test_current.items()
                        }
                    else:
                        best_round_acc_test = None

            print(
                f"[{group_name}][{self.model_name}] "
                f"epoch={epoch:03d}, "
                f"flash_acc={epoch_acc:.4f}, "
                f"mf1={valid_mf1:.4f}, "
                f"target_recall={target_recall:.4f}, "
                f"non_target_recall={non_target_recall:.4f}, "
                f"best_mf1={best_score:.4f}, "
                f"{round_acc_text}"
            )

        if best_state is None:
            raise RuntimeError(f"{group_name} 没有得到有效模型参数")

        # ------------------------------------------------------------
        # 9. 保存模型
        # ------------------------------------------------------------
        selected_channels = getattr(self, "selected_channels", None)

        if selected_channels is None:
            selected_channels = []

        checkpoint = {
            "model_name": self.model_name,
            "model_file": str(self.model_file),
            "group_name": group_name,

            "state_dict": best_state,

            "input_shape": {
                "batch": None,
                "channels": 1,
                "eeg_channels": int(C),
                "time_samples": int(T),
            },

            "selected_channels": list(selected_channels),
            "n_classes": 2,

            # 旧系统语义
            "max_seq_num": int(max_seq_num),
            "rows": int(rows),
            "cols": int(cols),

            # valid flash-level
            "best_epoch_acc": float(best_epoch_acc),
            "best_valid_mf1": float(best_valid_mf1),
            "best_target_recall": float(best_target_recall),
            "best_non_target_recall": float(best_non_target_recall),

            # best_score 现在就是 valid macro-F1
            "best_score": float(best_score),

            # valid command-level
            "best_round_acc_valid": best_round_acc_valid,

            # independent test file
            "test_run": test_run,
            "best_test_flash_acc": best_test_flash_acc,
            "best_test_mf1": best_test_mf1,
            "best_round_acc_test": best_round_acc_test,

            # 兼容旧字段
            "best_valid_acc": float(best_epoch_acc),
            "best_round_acc": best_round_acc_test
            if best_round_acc_test is not None
            else best_round_acc_valid,

            "note": (
                "One model is trained for this page. "
                "One run/file is held out as independent test data when available. "
                "Training target is flash-level P300 binary classification: "
                "0=non-target, 1=target. "
                "best_score is validation macro-F1. "
                "best_round_acc_test is command-level 1~5 sequence accuracy on held-out file."
            ),
        }

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, output_path)

        return {
            "group_name": group_name,
            "model_path": str(output_path),

            "test_run": test_run,

            "best_valid_acc": float(best_epoch_acc),
            "best_valid_mf1": float(best_valid_mf1),
            "best_target_recall": float(best_target_recall),
            "best_non_target_recall": float(best_non_target_recall),
            "best_score": float(best_score),

            "best_round_acc_valid": best_round_acc_valid,
            "best_test_flash_acc": best_test_flash_acc,
            "best_test_mf1": best_test_mf1,
            "best_round_acc_test": best_round_acc_test,

            "n_flash_total": int(len(sy)),
            "n_target": int(np.sum(sy == 1)),
            "n_non_target": int(np.sum(sy == 0)),
        }

    def fit_subject(self, subject_name):
        subject_dir = self.data_root / subject_name

        if not subject_dir.exists():
            raise FileNotFoundError(f"被试数据不存在：{subject_dir}")

        model_dir = subject_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            "subject_name": subject_name,
            "model_name": self.model_name,
            "model_file": str(self.model_file),
            "data_root": str(self.data_root),
            "selected_channels": self.selected_channels,
            "channel_mode": self.channel_mode,
            "model_strategy": "four_page_models",
            "groups": {},
        }

        results = {}
        ggg = ["Main", "AC", "Phone", "TV"]
        # ggg = ["AC",]
        for group_name in ggg:
            try:
                print(f"[SmartHomeP300Trainer] 开始训练页面模型：{group_name}")

                X, y, meta = self.load_group_data(
                    subject_name=subject_name,
                    group_name=group_name,
                )

                channel_tag = f"{len(self.selected_channels)}eeg"

                output_path = (
                        model_dir
                        / f"{subject_name}_{group_name}_{self.model_name}_{channel_tag}.pth"
                )

                result = self.fit_group(
                    X=X,
                    y=y,
                    meta=meta,
                    group_name=group_name,
                    output_path=output_path,
                )

                result["page_name"] = group_name
                summary["groups"][group_name] = result
                results[group_name] = result

                # 兼容原来每个页面文件夹里放模型的习惯
                page_dir = subject_dir / group_name

                if page_dir.exists():
                    copied_path = page_dir / f"{group_name}_{self.model_name}_{channel_tag}.pth"
                    shutil.copy2(output_path, copied_path)

            except Exception as e:
                error_msg = str(e)
                print(f"[SmartHomeP300Trainer][WARN] {group_name} 训练失败：{error_msg}")

                summary["groups"][group_name] = {
                    "status": "failed",
                    "error": error_msg,
                }

                continue

        summary_path = model_dir / f"training_summary_{self.model_name}_4page_{channel_tag}.json"

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        if not results:
            raise RuntimeError("没有训练出任何模型，请检查四个页面的数据。")

        model_paths = {
            group_name: result["model_path"]
            for group_name, result in results.items()
        }

        msg = ["模型训练完成，模型已保存："]

        return {
            "message": "\n".join(msg),
            "summary_path": str(summary_path),
            "model_paths": model_paths,
            "results": results,
        }
