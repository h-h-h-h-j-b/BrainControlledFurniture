from pathlib import Path
from datetime import datetime

import numpy as np
from psychopy import monitors, core

from metabci.brainstim.framework import SmartHomeExperiment

# 从 stim_demo2 导入已经写好的刺激页面构建函数和范式运行函数
from brainstim_p300.stim_demo import build_pages
from brainstim_p300.stim_demo import run_smart_home_p300_stimulus

def mock_connect_device():
    """
    模拟设备连接函数。

    当前阶段只做页面流程测试，所以直接返回 True。

    后面真正接采集设备时，这里替换成：
    - 连接 BrainVision RDA
    - 或连接 LSL EEG stream
    - 或连接其他采集设备

    返回：
    - True: 连接成功
    - False: 连接失败
    """

    return True


def create_session_save_root(subject):
    """
    根据被试名称创建当前 session 的保存目录。

    保存路径示例：
    BrainControlledFurniture/data/raw/sub-001/ses-20260629-153000

    参数：
    - subject: 被试名称

    返回：
    - save_root: Path 对象
    """

    session = "ses-" + datetime.now().strftime("%Y%m%d-%H%M%S")

    save_root = (
        Path("BrainControlledFurniture")
        / "data"
        / "raw"
        / subject
        / session
    )

    save_root.mkdir(parents=True, exist_ok=True)

    return save_root

def main():
    """
    系统主函数。

    页面流程：
    主界面
        ├── Data Collection
        │       └── 采集配置页
        │               └── Start Collection
        │                       └── SmartHomeP300 诱发页面
        ├── Model Training
        └── Online Prediction
    """

    # =========================
    # 1. 创建显示器配置
    # =========================
    mon = monitors.Monitor(
        name="primary_monitor",
        width=59.6,
        distance=60,
        verbose=False,
    )
    mon.setSizePix([1920, 1080])
    mon.save()

    # =========================
    # 2. 创建 SmartHomeExperiment
    # =========================
    ex = SmartHomeExperiment(
        monitor=mon,
        bg_color_warm=np.array([0, 0, 0]),
        screen_id=0,
        win_size=np.array([1920, 1080]),

        # 调试阶段建议 False，方便看报错
        # 正式实验时可以改成 True
        is_fullscr=False,

        record_frames=False,
        disable_gc=False,
        process_priority="normal",
        use_fbo=False,
    )

    # 获取 PsychoPy window
    win = ex.get_window()

    # =========================
    # 3. 构建四个 SmartHomeP300 页面
    # =========================
    smart_home_pages = build_pages(win)

    # =========================
    # 4. 主循环
    # =========================
    while True:
        # 进入系统主界面
        home_result = ex.run_home()
        action = home_result.get("action")

        # 退出系统
        if action == "quit":
            break

        # -------------------------
        # Data Collection 页面流程
        # -------------------------
        elif action == "collect":

            # 进入数据采集配置界面
            collect_result = ex.run_collection_config(
                connect_callback=mock_connect_device
            )

            # 如果用户点击 Back 或 Esc，则回到主界面
            if collect_result.get("action") != "start_collection":
                continue

            # 获取被试名称
            subject = collect_result["subject"]

            # 创建保存目录
            save_root = create_session_save_root(subject)

            # 进入 SmartHomeP300 诱发范式
            #
            # 当前阶段只解决页面流程，所以 device_type 先用 "None"。
            # 这样不会要求 LSL marker 或采集设备存在。
            #
            # 后面接入采集后，应改为：
            # device_type="BrainControlledFurniture"
            run_smart_home_p300_stimulus(
                win=win,
                smart_home_pages=smart_home_pages,
                save_root=save_root,
                online=False,
                device_type="None",
            )

            # 范式结束后，会回到 while True，再显示主界面

        # -------------------------
        # Model Training 占位
        # -------------------------
        elif action == "train":
            # 当前阶段暂不实现
            # 后面这里会跳转到模型训练页面或启动 brainda 训练流程
            print("Model Training page is not implemented yet.")
            core.wait(1.0)

        # -------------------------
        # Online Prediction 占位
        # -------------------------
        elif action == "online":
            # 当前阶段暂不实现
            # 后面这里会跳转到在线预测页面或启动 brainflow 在线闭环
            print("Online Prediction page is not implemented yet.")
            core.wait(1.0)

    # 关闭 PsychoPy
    win.close()
    core.quit()


if __name__ == "__main__":
    main()