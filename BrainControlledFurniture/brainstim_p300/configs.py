from pathlib import Path
import numpy as np
from psychopy import visual
from metabci.brainstim.paradigm import SmartHomeP300

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
ICON_DIR = PARENT_DIR / "icons"

# 四个页面的采集顺序
# 当前设计为：
#   主界面 -> 电话界面 -> 电视界面 -> 空调界面
PAGE_ORDER = ["main", "phone", "tv", "ac"]
# PAGE_ORDER = ["phone"]

# 四个页面的布局和 trigger 配置
# description          页面说明
# rows                 行数
# columns              列数
# layout               页面显示内容
# icon_layout          图标文件
# icon_base_dir        图标根目录
# target_offset        目标 trigger 偏移
# target_ids           当前页面需要采集哪些目标
# page_start_code      页面开始 trigger
# page_end_code        页面结束 trigger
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
            ["num_1.png", "num_2.png", "num_3.png"],
            ["num_4.png", "num_5.png", "num_6.png"],
            ["num_7.png", "num_8.png", "num_9.png"],
            ["num_xing.png", "num_0.png", "num_jing.png"],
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

# 根据 PAGE_CONFIGS 创建四个 SmartHomeP300 页面对象。
def build_pages(win):
    """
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