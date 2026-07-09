# 程序入口：主要负责组装采集、范式刺激等功能

from pathlib import Path

import numpy as np
from psychopy import monitors

from metabci.brainstim.framework import SmartHomeExperiment
from metabci.brainstim.paradigm import paradigm

from metabci.brainflow.amplifiers import BrainVisionRDARecorder

from metabci.brainda.algorithms.smart_home_p300_trainer import SmartHomeP300Trainer

from metabci.brainflow.smart_home_p300_online import SmartHomeP300OnlineSession

from configs import PAGE_ORDER, build_pages


collector_box = {"collector": None}

online_session_box = {
    "session": None,
}

# 数据保存的路径
PROJECT_ROOT = Path(__file__).resolve().parents[1]
METABCI_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data"
P300_MODEL_ROOT = (
    METABCI_ROOT
    / "metabci"
    / "brainda"
    / "algorithms"
    / "P300_model"
)

# 负责连接 BrainVision Recorder 的 RDA TCP 服务
def connect_device():
    collector = BrainVisionRDARecorder(
        host="localhost",
        port=51244,
        marker_source_id="brain_controlled_furniture_marker",
        timeout=2.0,
    )

    try:
        collector.connect()

        if hasattr(collector, "wait_for_data_block"):
            has_data = collector.wait_for_data_block(timeout=2.0)

            if not has_data:
                raise RuntimeError("已连接到 RDA，但没有收到 EEG 数据")

        collector_box["collector"] = collector
        return collector

    except Exception:
        try:
            collector.close()
        except Exception:
            pass

        collector_box["collector"] = None
        raise

# ====采集数据===============================================
# 正式进入 P300 刺激前调用：启用RDA读取线程和LSL marker读取线程+准备保存的路径
def before_collection(save_root, run_id=None):
    collector = collector_box.get("collector")

    if collector is None:
        raise RuntimeError("采集设备尚未连接")

    collector.start_recording(save_root=save_root)

# 在P300刺激结束后调用：结束RDA和LSL marker线程+把缓存的内容保存（真正的保存逻辑在brainflow里）
def after_collection(save_root, run_id=None):
    collector = collector_box.get("collector")

    if collector is not None:
        collector.stop_recording(run_id=run_id)

# ====训练模型===============================================
def train_callback(model_file, subject_name, data_root, output_root=None):
    trainer = SmartHomeP300Trainer(
        model_file=model_file,
        data_root=data_root,
        output_root=output_root,
        srate=250,
        epoch_seconds=1.0,
        max_epoch=80,
        batch_size=64,
        lr=1e-3,
        dropout=0.5,
    )

    return trainer.fit_subject(subject_name)

# ====实时预测===============================================
def before_online(subject_name, model_paths, device_handle=None):
    """
    实时预测开始前调用。

    这里做三件事：
    1. 拿到在线设备；
    2. 加载被试模型；
    3. 启动 EEG + marker 在线缓存。
    """

    print("[Online] subject_name:", subject_name)
    print("[Online] model_paths:", model_paths)

    collector = device_handle

    if collector is None:
        collector = collector_box.get("collector")

    if collector is None:
        raise RuntimeError("实时预测设备尚未连接，请先点击连接设备")

    save_root = DATA_ROOT / str(subject_name) / "Online"

    session = SmartHomeP300OnlineSession(
        subject_name=subject_name,
        model_paths=model_paths,
        device_handle=collector,
        save_root=save_root,
        srate=250,
        epoch_seconds=1.0,
        stim_round=5,
    )

    session.start()

    online_session_box["session"] = session

    print("[Online] session started")

def after_online(subject_name, model_paths, device_handle=None):
    """
    实时预测结束后调用。
    """

    session = online_session_box.get("session")

    if session is not None:
        try:
            session.stop()
        except Exception as e:
            print("[Online] stop error:", repr(e))

    online_session_box["session"] = None

    print("[Online] stopped:", subject_name)


def online_result_receiver(page_name=None, model_paths=None, timeout=0.01):
    """
    brainstim 每轮闪烁结束后，会调用这个函数拿预测结果。

    返回 None：暂无预测结果。
    返回 dict：预测完成。
    """

    session = online_session_box.get("session")

    if session is None:
        return None

    return session.get_result(
        page_name=page_name,
        timeout=timeout,
    )




if __name__ == "__main__":

    mon = monitors.Monitor(
        name="primary_monitor",
        width=59.6,
        distance=60,
        verbose=False,
    )

    mon.setSizePix([1920, 1080])
    mon.save()

    bg_color_warm = np.array([0, 0, 0])
    win_size = np.array([1920, 1080])

    # 核心范式类
    ex = SmartHomeExperiment(
        monitor=mon,
        bg_color_warm=bg_color_warm,
        screen_id=0,
        win_size=win_size,
        is_fullscr=True,          # 全屏
        record_frames=False,
        disable_gc=True,          # 减少采集/闪烁过程中突然垃圾回收
        process_priority="high",  # 提高 PsychoPy 刺激线程优先级
        use_fbo=False,

        build_pages_func=build_pages,
        paradigm_func=paradigm,
        page_order=PAGE_ORDER,

        raw_data_root=str(DATA_ROOT),

        # 第一阶段先用 None，只测试 UI、范式、日志保存
        # 第二阶段再改成 "BrainControlledFurniture"
        device_type="BrainControlledFurniture",

        connect_device_callback=connect_device,         # 连接设备
        before_collection_callback=before_collection,   # 刺激之前
        after_collection_callback=after_collection,     # 刺激之后

        collection_params={
            "display_time": 1.0,
            "index_time": 1.5,
            "rest_time": 0.5,
            "response_time": 1.0,
            "port_addr": None,
            "nrep": 1,
            "lsl_source_id": None,
            "online": False,
            "page_break_time": 3.0,
            "shuffle_each_trial": False,

            # 采集器和 brainstim 必须用同一个 source_id
            "marker_source_id": "brain_controlled_furniture_marker",
        },
        # 模型训练相关
        model_root=str(P300_MODEL_ROOT),
        train_data_root=str(DATA_ROOT),
        train_output_root=str(DATA_ROOT),
        train_callback=train_callback,

        # 实时预测相关
        online_data_root=str(DATA_ROOT),
        connect_online_device_callback=connect_device,
        before_online_callback=before_online,
        after_online_callback=after_online,
        online_result_receiver=online_result_receiver,
    )

    ex.run()    # 显示主界面
