# -*- coding: utf-8 -*-
"""
BrainControlledFurniture P300 brainstim demo.

这个文件是智能家居 P300 范式的 brainstim 入口。

作用：
1. 创建 PsychoPy 显示窗口；
2. 定义 main / phone / tv / ac 四个页面配置；
3. 实例化四个 SmartHomeP300 页面；
4. 注册到 MetaBCI Experiment；
5. 启动 MetaBCI 初始选择界面；
6. 选择 BrainControlledFurniture P300 后，连续采集四个页面。
"""

from pathlib import Path
from datetime import datetime

import numpy as np
from psychopy import monitors

from metabci.brainstim.framework import Experiment
from metabci.brainstim.paradigm import SmartHomeP300, paradigm

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
ICON_DIR = PARENT_DIR / "icons"

# 四个页面的采集顺序
# 当前设计为：
#   主界面 -> 电话界面 -> 电视界面 -> 空调界面
PAGE_ORDER = ["main", "phone", "tv", "ac"]
# PAGE_ORDER = ["ac"]

# 四个页面的布局和 trigger 配置
PAGE_CONFIGS = {
    "main": {
        # 页面描述，用于提示文字和日志
        "description": "Main Menu",

        # 页面行列数
        "rows": 3,
        "columns": 3,

        # 页面显示内容，row-major 顺序
        "layout": [
            ["meal", "water", "toilet"],
            ["sleep", "light", "phone"],
            ["tv", "ac", "sos"],
        ],

        "icon_layout": [
            ["meal.png", "water.png", "toilet.png"],
            ["sleep.png", "light.png", "phone.png"],
            ["tv.png", "ac.png", "sos.png"],
        ],

        "icon_base_dir": str(ICON_DIR),

        # target trigger 偏移量
        # main 的 target trigger 为 100-108
        "target_offset": 100,

        # 当前页面可以作为目标的元素编号
        "target_ids": list(range(9)),

        # 页面开始和结束 trigger
        "page_start_code": 90,
        "page_end_code": 91,
    },

    "phone": {
        "description": "Phone Control",
        "rows": 5,
        "columns": 3,
        "layout": [
            ["1", "2", "3"],
            ["4", "5", "6"],
            ["7", "8", "9"],
            ["*", "0", "#"],
            ["home", "call", "del"],
        ],

        "icon_layout": [
            ["", "", ""],
            ["", "", ""],
            ["", "", ""],
            ["", "", ""],
            ["home.png", "phone.png", "del.png"],
        ],

        "icon_base_dir": str(ICON_DIR),

        # phone 的 target trigger 为 300-314
        "target_offset": 300,
        "target_ids": list(range(15)),
        "page_start_code": 92,
        "page_end_code": 93,
    },

    "tv": {
        "description": "TV Control",
        "rows": 5,
        "columns": 3,
        "layout": [
            ["", "up", ""],
            ["left", "OK", "right"],
            ["", "down", ""],
            ["back", "vol_up", "vol_down"],
            ["Home", "menu", "Mute"],
        ],

        "icon_layout": [
            ["", "up.png", ""],
            ["left.png", "ok.png", "right.png"],
            ["", "down.png", ""],
            ["back.png", "vol_up.png", "vol_down.png"],
            ["home.png", "menu.png", "mute.png"],
        ],

        "icon_base_dir": str(ICON_DIR),

        # tv 的 target trigger 为 400-414
        "target_offset": 400,
        "target_ids": [1, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14],
        "page_start_code": 94,
        "page_end_code": 95,
    },

    "ac": {
        "description": "Air Conditioner Control",
        "rows": 3,
        "columns": 3,
        "layout": [
            ["cold", "up", "hot"],
            ["wind_lr", "down", "wind_ud"],
            ["home", "wind_speed", "open"],
        ],

        "icon_layout": [
            ["cold.png", "up.png", "hot.png"],
            ["wind_lr.png", "down.png", "wind_ud.png"],
            ["home.png", "wind_speed.png", "open.png"],
        ],

        "icon_base_dir": str(ICON_DIR),

        # ac 的 target trigger 为 200-208
        "target_offset": 200,
        "target_ids": list(range(9)),
        "page_start_code": 96,
        "page_end_code": 97,
    },
}


def build_pages(win):
    """
    根据 PAGE_CONFIGS 创建四个 SmartHomeP300 页面对象。

    参数
    ----
    win : psychopy.visual.Window
        MetaBCI Experiment 创建的显示窗口。

    返回
    ----
    pages : dict
        {
            "main": SmartHomeP300(...),
            "phone": SmartHomeP300(...),
            "tv": SmartHomeP300(...),
            "ac": SmartHomeP300(...)
        }
    """

    pages = {}

    for page_name, page_config in PAGE_CONFIGS.items():
        # 创建当前页面对象
        page = SmartHomeP300(
            win=win,
            page_name=page_name,
            page_config=page_config,
        )

        # 配置当前页面的显示参数和闪烁参数
        page.config_page(
            icon_scale=0.58,  # 图标大小

            # 每个元素的宽高，单位 pix
            stim_length=180,
            stim_width=180,

            # 文字大小
            symbol_height=50,

            # 文字颜色，PsychoPy rgb 范围通常是 -1 到 1
            tex_color=(-1, -1, -1),

            # 屏幕刷新率
            refresh_rate=60,

            # 每次行/列闪烁持续时间，单位秒
            stim_duration=0.09,

            # 闪烁间隔，单位秒
            stim_ISI=0.09,

            # 每个 trial 内行列闪烁重复轮数
            stim_round=5,

            # 普通状态背景颜色
            normal_color=(0, 0, 0),

            # 闪烁状态颜色
            flash_color=(1, 1, 1),

            # 元素透明度
            stim_opacity=0.65,

            # 目标提示箭头大小
            index_height=60,

            # 在线反馈区域背景色
            response_bg_color=(0, 0, 0),

            # 字体
            # 如果使用中文，Windows 下推荐 Microsoft YaHei
            # 如果在 Linux/Mac 上运行，需要换成系统已有字体
            # font="Microsoft YaHei",
            font="Arial",
        )

        pages[page_name] = page

    return pages


if __name__ == "__main__":

    # =========================
    # 1. 配置显示器
    # =========================

    # 创建 PsychoPy 显示器对象
    # width 是屏幕物理宽度，单位 cm
    # distance 是被试距离屏幕距离，单位 cm
    mon = monitors.Monitor(
        name="primary_monitor",
        width=59.6,
        distance=60,
        verbose=False,
    )

    # 设置屏幕分辨率
    mon.setSizePix([1920, 1080])

    # 保存显示器配置
    mon.save()

    # =========================
    # 2. 创建 MetaBCI Experiment
    # =========================

    # 初始界面背景色
    bg_color_warm = np.array([0, 0, 0])

    # 范式运行时背景色
    bg_color = np.array([0, 0, 0])

    # 窗口大小
    win_size = np.array([1920, 1080])

    # 创建 MetaBCI 实验对象
    ex = Experiment(
        monitor=mon,
        bg_color_warm=bg_color_warm,

        # 使用第几个屏幕
        screen_id=0,

        # 窗口大小
        win_size=win_size,

        # 第一阶段建议 False，方便调试
        # 正式采集时可以改成 True
        is_fullscr=False,

        # 是否记录每一帧
        record_frames=False,

        # 是否禁用垃圾回收
        disable_gc=False,

        # 进程优先级
        process_priority="normal",

        # 是否使用 frame buffer object
        use_fbo=False,
    )

    # 获取 PsychoPy window
    win = ex.get_window()

    # =========================
    # 3. 创建四个 SmartHomeP300 页面
    # =========================

    smart_home_pages = build_pages(win)

    # =========================
    # 4. 配置数据保存路径
    # =========================

    # 被试编号
    subject = "sub-001"

    # session 名称，使用当前时间避免覆盖旧数据
    session = "ses-" + datetime.now().strftime("%Y%m%d-%H%M%S")

    # 保存根目录
    # 运行后会生成：
    # BrainControlledFurniture/data/raw/sub-001/ses-xxxx/
    save_root = Path("BrainControlledFurniture") / "data" / "raw" / subject / session

    # =========================
    # 5. 注册智能家居 P300 范式
    # =========================

    ex.register_paradigm(
        # 在 MetaBCI 初始界面显示的范式名称
        "BrainControlledFurniture P300",

        # 使用原来的 paradigm() 函数
        paradigm,

        # 注意：
        # 对 smart_home_p300 来说，这里传入的是四个页面组成的 dict
        VSObject=smart_home_pages,

        # PsychoPy window
        win=win,

        # 背景色
        bg_color=bg_color,

        # 页面开始提示时间
        display_time=1.0,

        # target 提示时间
        index_time=1.5,

        # target 提示后休息时间
        rest_time=0.5,

        # 在线反馈时间
        # 当前是离线采集校准，暂时设为 0
        response_time=0.0,

        # 触发设备地址
        # LSL / None 模式下不需要
        port_addr=None,

        # 每个 target 重复采集次数
        # 例如 main 有 9 个 target，nrep=5，则 main 有 45 个 trial
        nrep=1,

        # 使用我们新增的 paradigm 分支
        pdim="smart_home_p300",

        # 在线模式的 LSL source id
        # 第一版离线采集暂时不用
        lsl_source_id=None,

        # 是否在线预测
        # 当前先做校准采集，所以 False
        online=False,

        # 第一阶段建议用 None，不发送 trigger，只调试页面和日志保存
        # 页面确认没问题后，改成：
        # device_type="BrainControlledFurniture"
        device_type="None",

        # 四个页面采集顺序
        page_order=PAGE_ORDER,

        # 数据保存路径
        save_root=str(save_root),

        # 每个页面采集结束后的休息时间
        page_break_time=3.0,

        # 每个 trial 前是否重新随机行列闪烁顺序
        shuffle_each_trial=True,
    )

    # =========================
    # 6. 启动 MetaBCI 实验
    # =========================

    # 运行后会先进入 MetaBCI 初始界面
    # 在界面中选择 BrainControlledFurniture P300 即可开始采集
    ex.run()
