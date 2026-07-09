# -*- coding: utf-8 -*-
import datetime
import gc
from collections import OrderedDict
from functools import partial
import numpy as np
from psychopy import core, visual, event, logging
from psychopy.hardware import keyboard
from .utils import _check_array_like, _clean_dict
import re
from pathlib import Path

import threading
import traceback

class Experiment:
    """Paradigm start screen.

    author: Lichao Xu

    Created on: 2020-07-30

    update log:
        2022-08-10 by Wei Zhao

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win_size: tuple,shape(width,high)
            Size of the window in pixels [x, y].
        screen_id: int
            The id of screen. Specifies the physical screen on which the stimulus will appear;
            the default value is 0, and the value can be >0 if multiple screens are present.
        is_fullscr: bool
             Whether to create a window in 'full screen' mode.
        monitor: Monitor
             The monitor to be used during the experiment, if None the default monitor profile will be used.
        bg_color_warm: ndarray,shape(red,green,blue)
            The background color of the start screen, in [r, g, b] format, with values between -1.0 and 1.0.
        record_frames: bool
            Record time elapsed per frame, providing an accurate measurement of the frame interval
            to determine if the frame was discarded.
        disable_gc: bool
            Disable the garbage collector.
        process_priority: str
            Processing Priority.
        use_fbo: bool
            The FBO for a particular window can be switched for multi-window drawing,
            but is not needed in the general paradigm.

    Attributes
    ----------
        win_size: tuple,shape(width,high)
            Size of the window in pixels [x, y].
        screen_id: int
            The id of screen. Specifies the physical screen on which the stimulus will appear;
            the default value is 0, and the value can be >0 if multiple screens are present.
        is_fullscr: bool
             Whether to create a window in 'full screen' mode.
        monitor: Monitor
             The monitor to be used during the experiment, if None the default monitor profile will be used.
        bg_color_warm: ndarray,shape(red,green,blue)
            The background color of the start screen, in [r, g, b] format, with values between -1.0 and 1.0.
        record_frames: bool
            Record time elapsed per frame, providing an accurate measurement of the frame interval
            to determine if the frame was discarded.
        current_win: None
            If the display window does not exist, the window is created according to the initialization parameters.
        cache_stims: Dict
            Preserving the stimulus realization of the paradigm.
        paradigms: OrderedDict
            User-created paradigms that allow multiple paradigms to be created at the same time.
        current_paradigm: None
            The current opt-in paradigm.

    Tip
    ----
    .. code-block:: python
        :caption: An example of drawing the start screen

        from psychopy import monitors
        import numpy as np
        from brainstim.framework import Experiment
        mon = monitors.Monitor(
                name='primary_monitor',
                width=59.6, distance=60,
                verbose=False
            )
        mon.setSizePix([1920, 1080])     # Resolution of the monitor
        mon.save()
        bg_color_warm = np.array([0, 0, 0])
        win_size=np.array([1920, 1080])
        # press esc or q to exit the start selection screen
        ex = Experiment(
            monitor=mon,
            bg_color_warm=bg_color_warm, # background of paradigm selecting interface[-1~1,-1~1,-1~1]
            screen_id=0,
            win_size=win_size,           # Paradigm border size (expressed in pixels), default[1920,1080]
            is_fullscr=True,             # True full window, then win_size parameter defaults to the screen resolution
            record_frames=False,
            disable_gc=False,
            process_priority='normal',
            use_fbo=False)
        ex.register_paradigm(name, func, *args, **kwargs)

    See Also
    ----------
        _check_array_like(value, length=None)：
            Confirm the array dimension.
        _clean_dict(old_dict, includes=[])：
            Clear the dictionary.

    """

    def __init__(
        self,
        win_size=(800, 600),
        screen_id=0,
        is_fullscr=False,
        monitor=None,
        bg_color_warm=np.array([0, 0, 0]),
        record_frames=True,
        disable_gc=False,
        process_priority="normal",
        use_fbo=False,
    ):
        # global keys to exit experiment
        # only works in pyglet backend,the num lock key should be released first
        if not _check_array_like(win_size, 2):
            raise ValueError("win_size should be a 2 elements array-like object.")
        self.win_size = win_size

        if not isinstance(screen_id, int):
            raise ValueError("screen_id should be an int object")
        self.screen_id = screen_id

        if not _check_array_like(bg_color_warm, 3):
            raise ValueError("bg_color should be 3 elements array-like object.")
        self.bg_color_warm = bg_color_warm

        self.is_fullscr = is_fullscr
        self.monitor = monitor
        self.record_frames = record_frames

        # windows
        self.current_win = None

        # stimuli
        self.cache_stims = {}

        # paradigms
        self.paradigms = OrderedDict()
        self.current_paradigm = None

        # high performance twicking
        visual.useFBO = use_fbo
        if process_priority == "normal":
            pass
        elif process_priority == "high":
            core.rush(True)
        elif process_priority == "realtime":
            # Only makes a diff compared to 'high' on Windows.
            core.rush(True, realtime=True)
        else:
            print(
                "Invalid process priority:",
                process_priority,
                "Process running at normal.",
            )
            process_priority = "normal"

        if disable_gc:
            gc.disable()

    def initEvent(self):
        """Init operations before run."""
        self.global_clock = core.Clock()
        logging.setDefaultClock(self.global_clock)
        logging.console.setLevel(logging.WARNING)
        self.log_file = logging.LogFile(
            "logLastRun.log", filemode="w", level=logging.DATA
        )

        logging.warning(
            "============start experiment at {}============".format(
                datetime.datetime.now()
            )
        )
        event.clearEvents()
        event.globalKeys.add(key="escape", func=self.closeEvent)

    def closeEvent(self):
        """Close operation after run."""
        logging.warning(
            "============end Experiemnt at {}============".format(
                datetime.datetime.now()
            )
        )
        # fixed sys.meta_path error
        _clean_dict(self.cache_stims)
        # restore gamma map
        core.quit()

    def register_paradigm(self, name, func, *args, **kwargs):
        """Create Paradigms, which allows multiple paradigms to be created at the same time.

        Parameters:
            name: str
                Paradigm name.
            func:
                Paradigm realization function.

        """
        # fixed supplied arguments
        self.paradigms[name] = partial(func, *args, **kwargs)

    def unregister_paradigm(self, name):
        """Clear the created paradigm with the name "name".

        Parameters:
            name:str
                Paradigm name.

        """
        # clean stims
        self.cache_stims[name] = None
        del self.cache_stims[name]

        # clean paradigms
        self.paradigms[name] = None
        del self.paradigms[name]

    def get_window(self):
        """If the display window does not exist, the window is created according to the initialization parameters.

        update log:
            2022-08-10 by Wei Zhao

        """
        if not self.current_win:
            self.current_win = visual.Window(
                # the only-one option in psychopy, pygame is deprecated and glfw has lots of bugs
                winType="pyglet",
                units="pix",  # default pixel unit in this framework
                allowGUI=False,
                # Here are timing related options
                waitBlanking=False,  # much faster
                useFBO=False,
                checkTiming=True,
                numSamples=2,
                # user specified options
                size=self.win_size,
                screen=self.screen_id,
                monitor=self.monitor,
                fullscr=self.is_fullscr,
                color=self.bg_color_warm,
            )
            self.current_win.flip()
        return self.current_win

    def warmup(self, strict=True):
        """Set the window parameters further.

        """
        win = self.get_window()
        fps = win.getActualFrameRate(
            nIdentical=10, nMaxFrames=100, nWarmUpFrames=10, threshold=1
        )  # keep int refresh rate
        if strict and fps is None:
            raise ValueError(
                "Can't get stable refresh rate. Close unnecessary programs or buy a better graphic cards."
            )

        self.fps = (
            int(np.rint(fps)) if fps is not None else int(1 / win.monitorFramePeriod)
        )
        self.frame_period = 1 / self.fps
        logging.warning(
            "Current screen refresh rate {}Hz and frame period {:.2f}ms".format(
                self.fps, self.frame_period * 1000
            )
        )
        win.recordFrameIntervals = self.record_frames
        win.refreshThreshold = 1 / self.fps + 0.002
        win.setMouseVisible(False)

    def update_startup(self):
        """Draw the start screen according to the custom paradigm and the stimulus implementation is saved in
        self.cache_stims.

        """
        win = self.get_window()
        stims = self.cache_stims.setdefault("startup", OrderedDict())

        # check cache stims
        if "expguide_textstim" not in stims:
            stims["expguide_textstim"] = visual.TextStim(
                win,
                text="Welcome to the BCI world!\nPress Enter to select one of the following paradigms\nPress q to "
                     "quit\n"
                "You can press esc to leave the program at any time!",
                units="height",
                pos=[0, 0.3],
                height=0.04,
                color="#ff944d",
                bold=False,
                alignText="center",
                anchorHoriz="center",
                wrapWidth=2,
            )

        # remove useless paradigms
        excludes = ["expguide_textstim"]
        stims = _clean_dict(stims, list(self.paradigms.keys()) + excludes)

        # update paradigm parameters
        names = list(self.paradigms.keys())
        if names and self.current_paradigm is None:
            self.current_paradigm = names[0]

        for i, name in enumerate(names):
            if name not in stims:
                stims[name] = visual.TextStim(
                    win,
                    text=name,
                    units="height",
                    pos=[0, -i * 0.03],
                    height=0.04,
                    color="#cccccc",
                    alignText="center",
                    anchorHoriz="center",
                    wrapWidth=1,
                )
            stims[name].setPos([0, -0.1 - i * 0.05])
            if name == self.current_paradigm:
                stims[name].setColor("#ff944d")
            else:
                stims[name].setColor("#cccccc")

        # draw all of them according to insert order
        for stim_name in stims:
            stims[stim_name].draw()

    def run(self):
        """Run the main loop."""
        self.initEvent()
        self.warmup()
        win = self.get_window()

        if self.record_frames:
            fps_textstim = visual.TextStim(
                win,
                text="",
                units="norm",
                pos=[-0.95, 0.95],
                height=0.03,
                color="#f2f2f2",
                alignText="left",
                anchorHoriz="left",
            )

        trialClock = core.Clock()
        t = lastFPSupdate = 0

        pindex = 0
        # capture runtime errors
        try:
            while True:
                t = trialClock.getTime()
                keys = event.getKeys(keyList=["q", "up", "down", "return"])

                # exit program
                if "q" in keys:
                    break

                # select paradigm
                names = list(self.paradigms.keys())
                if names:
                    if "up" in keys:
                        pindex -= 1
                        pindex = pindex % len(names)
                    elif "down" in keys:
                        pindex += 1
                        pindex = pindex % len(names)
                    self.current_paradigm = names[pindex]

                if "return" in keys:
                    old_color = win.color
                    logging.warning("Start paradigm {}".format(self.current_paradigm))
                    self.paradigms[self.current_paradigm](win=win)
                    logging.warning("Finish paradigm {}".format(self.current_paradigm))
                    win.color = old_color

                # main interface
                self.update_startup()

                if self.record_frames:
                    if t - lastFPSupdate > 1:
                        fps_textstim.text = "%i fps" % win.fps()
                        lastFPSupdate += 1
                    fps_textstim.draw()

                win.flip()

        except Exception as e:
            print("Error Info:", e)
            raise e
        finally:
            if self.record_frames:
                win.saveFrameIntervals("logLastFrameIntervals.log")
            win.close()
            self.closeEvent()


class SmartHomeExperiment(Experiment):

    # 子界面状态
    STATE_HOME = "home"
    STATE_COLLECTION = "collection"
    STATE_TRAIN = "train"
    STATE_ONLINE = "online"
    STATE_MODEL_SELECT = "model_select"
    STATE_DATA_SELECT = "data_select"
    STATE_ONLINE_SUBJECT_SELECT = "online_subject_select"

    def __init__(
            self,
            *args,
            build_pages_func=None,
            paradigm_func=None,
            page_order=None,
            raw_data_root="BrainControlledFurniture/data/raw",
            collection_params=None,
            device_type="None",
            connect_device_callback=None,
            before_collection_callback=None,
            after_collection_callback=None,

            #  模型训练
            model_root=None,
            train_data_root=None,
            train_output_root=None,
            train_callback=None,

            # 实时预测
            online_data_root=None,
            connect_online_device_callback=None,
            before_online_callback=None,
            after_online_callback=None,
            online_result_receiver=None,
            **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.build_pages_func = build_pages_func
        self.paradigm_func = paradigm_func
        self.page_order = page_order or ["main", "phone", "tv", "ac"]
        self.raw_data_root = raw_data_root
        self.collection_params = collection_params or {}
        self.device_type = device_type

        self.connect_device_callback = connect_device_callback
        self.before_collection_callback = before_collection_callback
        self.after_collection_callback = after_collection_callback

        self.state = self.STATE_HOME
        self.subject_name = ""
        self.device_connected = False
        self.device_handle = None
        self.status_text = "Ready"

        self.device_connecting = False
        self._connect_thread = None
        self._connect_attempt_id = 0
        self._connect_started_at = None
        self.connect_timeout_sec = 4.0

        self.mouse = None
        self._last_mouse_pressed = False

        self.kb = None  # 键盘

        self._exit_requested = False    # 是否请求退出系统

        # 被试名称输入框是否处于激活状态。
        # True 表示用户点击过输入框，此时键盘输入会写入 subject_name。
        # False 表示输入框未激活。
        self.subject_input_active = False

        # 模型训练模块配置
        self.model_root = Path(model_root) if model_root is not None else None
        self.train_data_root = Path(train_data_root) if train_data_root is not None else Path(raw_data_root)
        self.train_output_root = Path(train_output_root) if train_output_root is not None else self.train_data_root
        self.train_callback = train_callback

        self.selected_model_path = None
        self.selected_subject_name = None

        self.training_running = False
        self.training_thread = None
        self.training_result = None
        self.training_error = None

        # =========================
        # 可滚动选择列表状态
        # =========================
        self.visible_list_count = 4
        self.model_select_offset = 0
        self.data_select_offset = 0
        self.online_model_select_offset = 0

        # 默认实时预测也从 BrainControlledFurniture/data 下面找被试模型
        self.online_data_root = (
            Path(online_data_root)
            if online_data_root is not None
            else self.train_data_root
        )

        # 实时预测连接设备回调
        # 默认复用数据采集的 connect_device_callback
        self.connect_online_device_callback = (
            connect_online_device_callback
            if connect_online_device_callback is not None
            else connect_device_callback
        )

        self.before_online_callback = before_online_callback
        self.after_online_callback = after_online_callback

        # 在线预测结果接收函数
        # 后面 brainflow 在线解码完成后，就从这里把预测结果传给 brainstim
        self.online_result_receiver = online_result_receiver

        self.online_device_connected = False
        self.online_device_handle = None

        self.selected_online_subject_name = None
        self.selected_online_model_paths = None

        # 当前是否正在返回主界面，防止递归 / 重入
        self._returning_home = False

        # 当前是否真的处于采集运行中
        self.collection_running = False

        # 当前是否真的处于实时预测运行中
        self.online_running = False

        # 当前采集保存路径和 run_id
        self.current_save_root = None
        self.current_run_id = None

    def _request_exit(self):
        """
        请求退出系统。

        这个函数不会直接强制结束 Python 进程，
        而是把退出标志设置为 True。
        这样可以让 finally 里面的 win.close() 和 closeEvent() 正常执行，
        避免 PsychoPy 窗口异常关闭。
        """
        self._exit_requested = True
        self.status_text = "正在退出系统..."

    def _read_keyboard_keys(self):
        """
        读取当前帧的键盘输入。

        优先使用 psychopy.hardware.keyboard.Keyboard。
        这个接口支持 waitRelease=False，可以在按键按下瞬间返回，
        不需要等待用户按 Enter 或释放按键。

        如果当前 PsychoPy 环境不支持 keyboard.Keyboard，
        则回退到 event.getKeys()。
        """

        # 优先使用新版 Keyboard 接口
        if self.kb is not None:
            key_events = self.kb.getKeys(
                waitRelease=False,  # 按下立刻返回，不等待释放
                clear=True  # 读取后清空事件，避免重复输入
            )

            # key_events 里面每个元素是 KeyPress 对象，
            # 取它的 name，例如 'a'、'1'、'backspace'、'escape'
            keys = [key_event.name for key_event in key_events]
            return keys

        # 兜底方案：如果 Keyboard 不可用，再使用旧接口
        return event.getKeys()

    def _check_exit_key(self, keys):
        """
        检查是否按下退出键。

        规则：
            1. 如果输入框没有激活，Q / ESC 都可以退出系统。
            2. 如果输入框已经激活，只允许 ESC 退出系统。
               这样被试名称里可以正常输入 q。
        """

        # 输入框激活时，只允许 ESC 退出
        if self.subject_input_active:
            if "escape" in keys:
                self._exit_requested = True
                self.status_text = "正在退出系统..."
                return True

            return False

        # 输入框未激活时，Q / ESC 都可以退出
        if "q" in keys or "Q" in keys or "escape" in keys:
            self._exit_requested = True
            self.status_text = "正在退出系统..."
            return True

        return False

    def _make_button(self, win, text, pos, size=(360, 80)):
        """
        创建按钮。

        参数：
            win: PsychoPy 窗口
            text: 按钮文字
            pos: 按钮中心位置，单位 pix
            size: 按钮大小，格式为 (宽度, 高度)

        返回：
            rect: 按钮矩形
            label: 按钮文字
        """

        # 按钮矩形。
        # Rect 的 pos 表示矩形中心点。
        # 所以 pos=(0, y) 时，按钮框水平居中。
        rect = visual.Rect(
            win=win,
            width=size[0],
            height=size[1],
            pos=pos,
            units="pix",
            fillColor=(0.15, 0.15, 0.15),
            lineColor=(0.8, 0.8, 0.8),
            lineWidth=2,
        )

        # 按钮文字。
        # anchorHoriz 和 anchorVert 都设为 center，
        # 让文字中心点对齐按钮中心点。
        label = visual.TextStim(
            win=win,
            text=text,
            pos=pos,
            units="pix",
            height=32,
            color=(1, 1, 1),
            font="Microsoft YaHei",
            bold=True,
            alignText="center",
            anchorHoriz="center",
            anchorVert="center",
        )

        return rect, label

    # 绘制输入框
    def _draw_input_box(self, win, text, placeholder, pos=(0, 0), size=(420, 60), active=False,):
        """
        绘制输入框。

        参数：
            win: PsychoPy 窗口
            text: 当前输入内容
            placeholder: 没有输入内容时显示的提示文字
            pos: 输入框中心位置，单位 pix
            size: 输入框大小，格式为 (宽度, 高度)
            active: 输入框是否处于激活状态

        返回：
            rect: 输入框矩形对象，用于后续判断鼠标是否点击到输入框
        """

        # 激活状态下边框稍微亮一点，提示用户当前可以输入
        line_color = (1, 1, 1) if active else (0.75, 0.75, 0.75)

        # 输入框矩形
        rect = visual.Rect(
            win=win,
            width=size[0],
            height=size[1],
            pos=pos,
            units="pix",
            fillColor=(0.10, 0.10, 0.10),
            lineColor=line_color,
            lineWidth=2,
        )

        rect.draw()

        # 如果当前没有输入内容，则显示输入框内提示
        if text.strip():
            show_text = text
            text_color = (1, 1, 1)
        else:
            show_text = placeholder
            text_color = (0.65, 0.65, 0.65)

        # 激活时显示一个简单光标
        if active and text.strip():
            show_text = show_text + "|"

        # 输入框文字
        label = visual.TextStim(
            win=win,
            text=show_text,
            pos=pos,
            units="pix",
            height=26,
            color=text_color,
            font="Microsoft YaHei",
            bold=False,
            alignText="center",
            anchorHoriz="center",
            anchorVert="center",
            wrapWidth=size[0] - 30,
        )

        label.draw()

        return rect

    def _draw_button(self, button):
        rect, label = button
        rect.draw()
        label.draw()

    def _draw_scroll_list(
            self,
            win,
            items,
            title,
            clicked,
            mouse_pos,
            offset,
            visible_count=4,
            start_y=120,
            item_size=(420, 58),
            item_gap=18,
            scrollbar_x=320,
            scrollbar_center_y=20,
            scrollbar_height=300,
    ):
        """
        绘制一个最多显示 visible_count 条的可滚动按钮列表。

        用于：
            1. 模型选择界面
            2. 数据选择界面
            3. 后续实时预测的被试模型选择界面

        返回：
            selected_item, new_offset, back_clicked
        """

        from psychopy import visual

        # ------------------------------------------------------------
        # 1. 标题
        # ------------------------------------------------------------
        self._draw_text(
            win,
            title,
            pos=(0, 250),
            height=48,
            color=(1, 1, 1),
            bold=True,
        )

        total = len(items)

        # 没有项目
        if total == 0:
            self._draw_text(
                win,
                "暂无可选项",
                pos=(0, 80),
                height=28,
                color=(1, 0.85, 0.2),
                bold=True,
            )

            btn_back = self._make_button(
                win,
                "返回",
                pos=(0, -255),
                size=(260, 56),
            )
            self._draw_button(btn_back)

            if self._button_clicked(btn_back, clicked, mouse_pos):
                return None, 0, True

            return None, 0, False

        # ------------------------------------------------------------
        # 2. 限制 offset 范围
        # ------------------------------------------------------------
        max_offset = max(0, total - visible_count)
        offset = max(0, min(offset, max_offset))

        # ------------------------------------------------------------
        # 3. 绘制可见的列表项
        # ------------------------------------------------------------
        visible_items = items[offset: offset + visible_count]

        buttons = []

        for i, item_text in enumerate(visible_items):
            y = start_y - i * (item_size[1] + item_gap)

            btn = self._make_button(
                win,
                item_text,
                pos=(0, y),
                size=item_size,
            )

            self._draw_button(btn)

            real_index = offset + i
            buttons.append((btn, real_index, item_text))

        # ------------------------------------------------------------
        # 4. 返回按钮
        # ------------------------------------------------------------
        btn_back = self._make_button(
            win,
            "返回",
            pos=(0, -255),
            size=(260, 56),
        )
        self._draw_button(btn_back)

        # ------------------------------------------------------------
        # 5. 绘制滚动条
        # ------------------------------------------------------------
        if total > visible_count:
            # 滚动条背景
            track = visual.Rect(
                win=win,
                width=18,
                height=scrollbar_height,
                pos=(scrollbar_x, scrollbar_center_y),
                units="pix",
                fillColor=(-0.35, -0.35, -0.35),
                lineColor=(0.7, 0.7, 0.7),
                lineWidth=1.5,
            )
            track.draw()

            # 滑块高度
            thumb_height = max(50, scrollbar_height * visible_count / total)

            # 根据 offset 计算滑块位置
            if max_offset == 0:
                thumb_y = scrollbar_center_y
            else:
                top_y = scrollbar_center_y + (scrollbar_height - thumb_height) / 2
                bottom_y = scrollbar_center_y - (scrollbar_height - thumb_height) / 2

                ratio = offset / max_offset
                thumb_y = top_y - ratio * (top_y - bottom_y)

            thumb = visual.Rect(
                win=win,
                width=22,
                height=thumb_height,
                pos=(scrollbar_x, thumb_y),
                units="pix",
                fillColor=(0.2, 0.6, 1.0),
                lineColor=(0.9, 0.9, 0.9),
                lineWidth=1.5,
            )
            thumb.draw()

            # 上下箭头提示
            up_text = visual.TextStim(
                win=win,
                text="▲",
                pos=(scrollbar_x, scrollbar_center_y + scrollbar_height / 2 + 25),
                units="pix",
                height=22,
                color=(1, 1, 1),
                font="Microsoft YaHei",
                bold=True,
            )
            up_text.draw()

            down_text = visual.TextStim(
                win=win,
                text="▼",
                pos=(scrollbar_x, scrollbar_center_y - scrollbar_height / 2 - 25),
                units="pix",
                height=22,
                color=(1, 1, 1),
                font="Microsoft YaHei",
                bold=True,
            )
            down_text.draw()

        # ------------------------------------------------------------
        # 6. 鼠标滚轮控制
        # ------------------------------------------------------------
        # 注意：
        # 这一段就加在“画完滚动条之后，点击逻辑之前”
        if total > visible_count and hasattr(self, "mouse") and self.mouse is not None:
            wheel_rel = self.mouse.getWheelRel()

            # 向上滚：显示更靠前的项目
            if wheel_rel[1] > 0:
                offset = max(0, offset - 1)

            # 向下滚：显示更靠后的项目
            elif wheel_rel[1] < 0:
                offset = min(max_offset, offset + 1)

        # ------------------------------------------------------------
        # 7. 点击列表项
        # ------------------------------------------------------------
        for btn, real_index, item_text in buttons:
            if self._button_clicked(btn, clicked, mouse_pos):
                return item_text, offset, False

        # ------------------------------------------------------------
        # 8. 点击返回
        # ------------------------------------------------------------
        if self._button_clicked(btn_back, clicked, mouse_pos):
            return None, offset, True

        # ------------------------------------------------------------
        # 9. 点击滚动条区域
        # ------------------------------------------------------------
        if total > visible_count and clicked:
            sb_left = scrollbar_x - 18
            sb_right = scrollbar_x + 18
            sb_top = scrollbar_center_y + scrollbar_height / 2
            sb_bottom = scrollbar_center_y - scrollbar_height / 2

            if sb_left <= mouse_pos[0] <= sb_right and sb_bottom <= mouse_pos[1] <= sb_top:
                # 点击滚动条上半部分，向上滚
                if mouse_pos[1] > scrollbar_center_y:
                    offset = max(0, offset - 1)

                # 点击滚动条下半部分，向下滚
                else:
                    offset = min(max_offset, offset + 1)

        return None, offset, False

    def _button_clicked(self, button, clicked, mouse_pos):
        if not clicked:
            return False

        rect, _ = button
        return rect.contains(mouse_pos)

    def _draw_text(self, win, text, pos, height=36, color=(1, 1, 1), bold=False):
        stim = visual.TextStim(
            win=win,
            text=text,
            pos=pos,
            units="pix",
            height=height,
            color=color,
            font="Microsoft YaHei",
            bold=bold,
            wrapWidth=1200,
            alignText="center",
        )
        stim.draw()

    # 底部状态栏
    def _draw_status_bar(self, win, text=None):
        """
        绘制底部状态提示栏。

        作用：
            1. 先用一个背景矩形覆盖原来的状态文字
            2. 再绘制新的状态文字
            3. 避免新旧提示文字重叠

        参数：
            win: PsychoPy 窗口
            text: 要显示的状态文字；如果为 None，则显示 self.status_text
        """

        # 如果没有传入 text，就使用当前对象里的状态文字
        if text is None:
            text = self.status_text

        # 先画一个背景矩形，把原来的提示文字盖住
        # fillColor 使用 self.bg_color_warm，和当前界面背景保持一致
        status_bg = visual.Rect(
            win=win,
            width=1000,
            height=60,
            pos=(0, -285),
            units="pix",
            fillColor=self.bg_color_warm,
            lineColor=self.bg_color_warm,
        )
        status_bg.draw()

        # 再画新的状态提示文字
        status_text = visual.TextStim(
            win=win,
            text=text,
            pos=(0, -285),
            units="pix",
            height=24,
            color=(1, 0.85, 0.2),
            font="Microsoft YaHei",
            bold=False,
            alignText="center",
            anchorHoriz="center",
            anchorVert="center",
            wrapWidth=1000,
        )
        status_text.draw()

    # 画图标
    def _draw_start_icon(self, win):
        """
        绘制开始界面顶部图标。

        图标路径：
            MetaBCI/BrainControlledFurniture/icons/wuyi.png

        注意：
        这里使用 pathlib 自动兼容 Windows 和 Linux 路径。
        """

        metabci_root = Path(__file__).resolve().parents[2]
        icon_path = metabci_root / "BrainControlledFurniture" / "icons" / "wuyi.png"

        if not icon_path.exists():
            # 图标不存在时不要让程序崩掉，只打印提示
            print("[UI] start icon not found:", icon_path)
            return

        icon = visual.ImageStim(
            win=win,
            image=str(icon_path),
            units="pix",

            # 大标题上方。你可以根据实际界面微调 y
            pos=(0, 400),

            # 图标大小，也可以改成 100 或 140
            size=(240, 240),
            interpolate=True,
        )

        icon.draw()

    # 主界面
    def _draw_home(self, win, clicked, mouse_pos):
        # 顶部 P300
        # p300_title = visual.TextStim(
        #     win=win,
        #     text="P300脑控智能家居系统",
        #     pos=(0, 310),
        #     units="pix",
        #     height=70,
        #     color=(1, 1, 1),
        #     font="Arial",
        #     bold=True,
        # )
        # p300_title.draw()

        self._draw_start_icon(win)

        # 中文标题
        cn_title = visual.TextStim(
            win=win,
            text="基于MetaBCI平台的P300人机交互智能家居系统",
            pos=(-300, 230),
            units="pix",
            height=54,
            color=(1, 1, 1),
            font="Microsoft YaHei",
            bold=True,
            alignText="center",
            anchorHoriz="center",
            anchorVert="center",
        )
        cn_title.draw()

        # 英文副标题
        # subtitle = visual.TextStim(
        #     win=win,
        #     text="Brain-Controlled Smart Home System",
        #     pos=(0, 175),
        #     units="pix",
        #     height=28,
        #     color=(0.85, 0.85, 0.85),
        #     font="Arial",
        # )
        # subtitle.draw()

        btn_collect = self._make_button(win, "数据采集", (0, 40), size=(420, 80))
        btn_train = self._make_button(win, "模型训练", (0, -80), size=(420, 80))
        btn_online = self._make_button(win, "实时预测", (0, -200), size=(420, 80))

        for btn in [btn_collect, btn_train, btn_online]:
            self._draw_button(btn)

        self._draw_text(
            win,
            "按 Esc / Q 退出系统",
            pos=(0, -360),
            height=24,
            color=(0.75, 0.75, 0.75),

        )

        if self._button_clicked(btn_collect, clicked, mouse_pos):
            self.state = self.STATE_COLLECTION
            self.status_text = "请连接采集设备并输入被试名称"

        elif self._button_clicked(btn_train, clicked, mouse_pos):
            self.state = self.STATE_TRAIN
            self.status_text = "请选择模型和数据文件"

        elif self._button_clicked(btn_online, clicked, mouse_pos):
            self.state = self.STATE_ONLINE
            self.status_text = "请连接设备并选择被试模型"

    # 数据采集子界面（UI）
    def _draw_collection(self, win, clicked, mouse_pos):
        """
        绘制数据采集设置界面。

        这一版界面布局：
            1. 所有按钮本身都水平居中
            2. “设备状态”紧跟在“连接采集设备”按钮右侧
            3. 被试名称使用输入框
            4. 删除多余说明文字，让页面更简洁
        """
        self._check_device_connect_timeout()
        # ------------------------------------------------------------
        # 1. 页面标题（大标题）
        # ------------------------------------------------------------
        self._draw_text(
            win,
            "数据采集",
            pos=(0, 270),
            height=52,
            color=(1, 1, 1),
            bold=True,
        )

        # ------------------------------------------------------------
        # 2. 连接设备按钮 + 设备状态
        # ------------------------------------------------------------

        # 连接按钮
        connect_btn_width = 360
        connect_btn_height = 70
        connect_btn_pos = (0, 150)

        connect_btn_text = "正在连接..." if self.device_connecting else "连接采集设备"

        btn_connect = self._make_button(
            win,
            connect_btn_text,
            pos=connect_btn_pos,
            size=(connect_btn_width, connect_btn_height),
        )

        self._draw_button(btn_connect)

        # 根据设备连接状态切换文字和颜色
        if self.device_connecting:
            device_status_text = "设备状态：正在连接..."
            device_status_color = (1, 0.8, -0.2)  # 黄色
        elif self.device_connected:
            device_status_text = "设备状态：已连接"
            device_status_color = (-0.3, 1, -0.3)  # 绿色
        else:
            device_status_text = "设备状态：未连接"
            device_status_color = (1, -0.35, -0.35)  # 红色

        # 设备状态文字 （在连接按钮右侧）
        # 连接按钮右边界 = connect_btn_pos[0] + connect_btn_width / 2
        # 再加 20 像素间距
        device_status_x = connect_btn_pos[0] + connect_btn_width / 2 + 15

        device_status = visual.TextStim(
            win=win,
            text=device_status_text,
            pos=(device_status_x, connect_btn_pos[1]),
            units="pix",
            height=26,
            color=device_status_color,
            font="Microsoft YaHei",
            bold=True,
            alignText="left",
            anchorHoriz="left",
            anchorVert="center",
        )
        device_status.draw()

        # ------------------------------------------------------------
        # 3. 被试名称输入框
        # ------------------------------------------------------------
        input_rect = self._draw_input_box(
            win=win,
            text=self.subject_name,
            placeholder="请输入被试名称",
            pos=(0, 55),
            size=(360, 60),
            active=self.subject_input_active,
        )

        # 点击输入框，激活输入状态
        if clicked and input_rect.contains(mouse_pos):
            self.subject_input_active = True
            self.status_text = "请输入被试名称"

        # 点击输入框外部，取消输入状态
        elif clicked and not input_rect.contains(mouse_pos):
            self.subject_input_active = False

        # ------------------------------------------------------------
        # 4. 开始采集按钮
        # ------------------------------------------------------------

        # 开始采集按钮水平居中
        btn_start = self._make_button(
            win,
            "开始采集",
            pos=(0, -55),
            size=(360, 70),
        )
        self._draw_button(btn_start)

        # ------------------------------------------------------------
        # 5. 返回主界面按钮
        # ------------------------------------------------------------

        # 返回按钮水平居中
        btn_back = self._make_button(
            win,
            "返回主界面",
            pos=(0, -155),
            size=(360, 70),
        )
        self._draw_button(btn_back)

        # ------------------------------------------------------------
        # 6. 底部状态提示
        # ------------------------------------------------------------
        self._draw_status_bar(win)

        # ------------------------------------------------------------
        # 7. 按钮点击逻辑
        # ------------------------------------------------------------

        # 点击“连接采集设备”
        if self._button_clicked(btn_connect, clicked, mouse_pos):
            if not self.device_connecting:
                self._connect_device()

        # 点击“开始采集”
        elif self._button_clicked(btn_start, clicked, mouse_pos):
            self._start_collection(win)

        # 点击“返回主界面”
        elif self._button_clicked(btn_back, clicked, mouse_pos):
            self._return_home_safely()

            self.status_text = "Ready"
            self.subject_input_active = False

    # 模型训练子界面（UI）
    def _draw_train(self, win, clicked, mouse_pos):
        """
        绘制模型训练配置界面。

        布局：
            1. 所有按钮本身水平居中
            2. “当前模型”紧跟在“模型选择”按钮右侧
            3. “当前数据”紧跟在“数据选择”按钮右侧
            4. 模型选择 / 数据选择页面的黄色提示不在这里显示
        """

        # ------------------------------------------------------------
        # 1. 页面标题
        # ------------------------------------------------------------
        self._draw_text(
            win,
            "模型训练",
            pos=(0, 270),
            height=52,
            color=(1, 1, 1),
            bold=True,
        )

        # ------------------------------------------------------------
        # 2. 通用按钮参数
        # ------------------------------------------------------------
        btn_width = 360
        btn_height = 70

        btn_x = 0

        model_btn_pos = (btn_x, 150)
        data_btn_pos = (btn_x, 50)
        start_btn_pos = (btn_x, -50)
        back_btn_pos = (btn_x, -150)

        # ------------------------------------------------------------
        # 3. 模型选择按钮 + 当前模型状态
        # ------------------------------------------------------------
        btn_model = self._make_button(
            win,
            "模型选择",
            pos=model_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_model)

        model_text = (
            self.selected_model_path.name
            if self.selected_model_path is not None
            else "未选择"
        )

        # 状态文字固定从按钮右侧开始
        status_x = model_btn_pos[0] + btn_width / 2 + 15

        model_status = visual.TextStim(
            win=win,
            text=f"当前模型：{model_text}",
            pos=(status_x, model_btn_pos[1]),
            units="pix",
            height=24,
            color=(0.95, 0.95, 0.95),
            font="Microsoft YaHei",
            bold=False,
            alignText="left",
            anchorHoriz="left",
            anchorVert="center",
        )
        model_status.draw()

        # ------------------------------------------------------------
        # 4. 数据选择按钮 + 当前数据状态
        # ------------------------------------------------------------
        btn_data = self._make_button(
            win,
            "数据选择",
            pos=data_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_data)

        subject_text = (
            self.selected_subject_name
            if self.selected_subject_name is not None
            else "未选择"
        )

        data_status = visual.TextStim(
            win=win,
            text=f"当前数据：{subject_text}",
            pos=(status_x, data_btn_pos[1]),
            units="pix",
            height=24,
            color=(0.95, 0.95, 0.95),
            font="Microsoft YaHei",
            bold=False,
            alignText="left",
            anchorHoriz="left",
            anchorVert="center",
        )
        data_status.draw()

        # ------------------------------------------------------------
        # 5. 开始训练按钮
        # ------------------------------------------------------------
        btn_start = self._make_button(
            win,
            "开始训练",
            pos=start_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_start)

        # ------------------------------------------------------------
        # 6. 返回主界面按钮
        # ------------------------------------------------------------
        btn_back = self._make_button(
            win,
            "返回主界面",
            pos=back_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_back)

        # ------------------------------------------------------------
        # 7. 底部状态提示
        # ------------------------------------------------------------
        # 训练页只在必要时显示状态栏：
        # 例如：请先选择模型、请先选择数据、训练中、训练失败等。
        if (
                self.training_running
                or ("请先" in str(self.status_text))
                or ("失败" in str(self.status_text))
                or ("完成" in str(self.status_text))
                or ("训练中" in str(self.status_text))
        ):
            self._draw_status_bar(win)

        # ------------------------------------------------------------
        # 8. 按钮点击逻辑
        # ------------------------------------------------------------
        if self.training_running:
            return

        if self._button_clicked(btn_model, clicked, mouse_pos):
            self.state = self.STATE_MODEL_SELECT
            self.model_select_offset = 0
            self.status_text = ""

        elif self._button_clicked(btn_data, clicked, mouse_pos):
            self.state = self.STATE_DATA_SELECT
            self.data_select_offset = 0
            self.status_text = ""

        elif self._button_clicked(btn_start, clicked, mouse_pos):
            self._start_training()

        elif self._button_clicked(btn_back, clicked, mouse_pos):
            # self.state = self.STATE_HOME
            self._return_home_safely()

            self.status_text = "Ready"

    # 模型文件的选择
    def _draw_model_select(self, win, clicked, mouse_pos):

        model_files = self._scan_p300_model_files()
        model_names = [p.name for p in model_files]

        selected_name, self.model_select_offset, back_clicked = self._draw_scroll_list(
            win=win,
            items=model_names,
            title="选择模型",
            clicked=clicked,
            mouse_pos=mouse_pos,
            offset=self.model_select_offset,
            visible_count=self.visible_list_count,
        )

        if selected_name is not None:
            for p in model_files:
                if p.name == selected_name:
                    self.selected_model_path = p
                    self.state = self.STATE_TRAIN
                    self.status_text = ""
                    return

        if back_clicked:
            self.state = self.STATE_TRAIN
            self.status_text = ""

    # 数据文件的选择
    def _draw_data_select(self, win, clicked, mouse_pos):
        subjects = self._scan_subject_folders()

        selected_name, self.data_select_offset, back_clicked = self._draw_scroll_list(
            win=win,
            items=subjects,
            title="选择数据",
            clicked=clicked,
            mouse_pos=mouse_pos,
            offset=self.data_select_offset,
            visible_count=self.visible_list_count,
        )

        if selected_name is not None:
            self.selected_subject_name = selected_name
            self.state = self.STATE_TRAIN
            self.status_text = ""
            return

        if back_clicked:
            self.state = self.STATE_TRAIN
            self.status_text = ""

    def _scan_p300_model_files(self):
        """
        扫描 metabci/brainda/algorithms/P300_model 下可用于训练的模型文件。

        这里默认选择 .py 文件。
        每个 .py 文件里应该提供 train_smart_home_p300(...) 函数。
        """

        if self.model_root is None:
            return []

        if not self.model_root.exists():
            return []

        files = []

        for path in sorted(self.model_root.glob("*.py")):
            if path.name.startswith("_"):
                continue

            if path.name == "__init__.py":
                continue

            files.append(path)

        return files

    # 扫描被试文件夹
    def _scan_subject_folders(self):
        """
        扫描 BrainControlledFurniture/data 下的被试文件夹。
        每个被试文件夹里面应该包含 Main / Phone / TV / AC。
        """

        if self.train_data_root is None:
            return []

        if not self.train_data_root.exists():
            return []

        subjects = []

        for path in sorted(self.train_data_root.iterdir()):
            if not path.is_dir():
                continue

            # 至少有一个页面文件夹，才认为是被试数据
            has_page = any((path / page).exists() for page in ["Main", "Phone", "TV", "AC"])

            if has_page:
                subjects.append(path.name)

        return subjects

    # 扫描可用于实时预测的被试文件夹。
    def _scan_online_subject_folders(self):
        """
        扫描可用于实时预测的被试文件夹。

        这里不要求一定已经有模型。
        用户点击某个被试后，再检查里面是否存在模型参数。
        """

        if self.online_data_root is None:
            return []

        if not self.online_data_root.exists():
            return []

        subjects = []

        for path in sorted(self.online_data_root.iterdir()):
            if not path.is_dir():
                continue

            has_page = any(
                (path / page).exists()
                for page in ["Main", "Phone", "TV", "AC"]
            )

            has_models = (path / "models").exists()

            if has_page or has_models:
                subjects.append(path.name)

        return subjects

    # 被试输入框
    def _handle_subject_input(self, keys):
        """
        处理被试名称输入。

        输入框激活后，支持：
            英文字母
            数字
            下划线
            短横线
            Backspace 删除
        """

        # 只有数据采集界面允许输入
        if self.state != self.STATE_COLLECTION:
            return

        # 输入框没有激活时，不处理键盘
        if not self.subject_input_active:
            return

        for key in keys:
            key = str(key)

            # 删除
            if key == "backspace":
                self.subject_name = self.subject_name[:-1]

            # 空格转成下划线
            elif key == "space":
                self.subject_name += "_"

            # 短横线
            elif key in ["minus", "-"]:
                self.subject_name += "-"

            # 下划线
            elif key in ["underscore", "_"]:
                self.subject_name += "_"

            # 回车不处理
            elif key in ["return", "enter"]:
                pass

            # 普通英文字母和数字
            elif len(key) == 1:
                key_lower = key.lower()

                if re.match(r"[a-z0-9]", key_lower):
                    self.subject_name += key_lower

        # 限制长度
        self.subject_name = self.subject_name[:24]

    # 检验是否能连接设备
    # def _connect_device(self):
    #     try:
    #         if self.connect_device_callback is not None:
    #             handle = self.connect_device_callback()     # handle就是一个类
    #
    #             if handle is False or handle is None:
    #                 raise RuntimeError("connect_device_callback returned empty handle.")
    #
    #             self.device_handle = handle
    #
    #         self.device_connected = True
    #         self.status_text = "设备连接成功"
    #
    #     except Exception as e:
    #         self.device_handle = None
    #         self.device_connected = False
    #         self.status_text = f"设备连接失败：{e}"

    def _connect_device(self):
        """
        启动后台线程连接设备。
        注意：这里不直接等待设备，避免 PsychoPy 界面卡死。
        """
        if self.device_connecting:
            self.status_text = "正在连接设备，请稍候..."
            return

        self._connect_attempt_id += 1
        attempt_id = self._connect_attempt_id

        self.device_connecting = True
        self.device_connected = False
        self.device_handle = None
        self._connect_started_at = core.getTime()
        self.status_text = "正在连接设备..."

        self._connect_thread = threading.Thread(
            target=self._connect_device_worker,
            args=(attempt_id,),
            name="DeviceConnectThread",
            daemon=True,
        )
        self._connect_thread.start()

    def _connect_device_worker(self, attempt_id):
        """
        后台线程里真正执行设备连接。
        如果界面层已经超时，就忽略这个旧线程的结果。
        """
        handle = None

        try:
            if self.connect_device_callback is not None:
                handle = self.connect_device_callback()

                if handle is False or handle is None:
                    raise RuntimeError("没有连接到有效设备")

            # 如果这个线程已经过期，不再改 UI 状态
            if attempt_id != self._connect_attempt_id:
                try:
                    if handle is not None and hasattr(handle, "close"):
                        handle.close()
                except Exception:
                    pass
                return

            self.device_handle = handle
            self.device_connected = True
            self.status_text = "设备连接成功"

        except Exception as e:
            if attempt_id == self._connect_attempt_id:
                self.device_handle = None
                self.device_connected = False
                self.status_text = f"设备未连接：{e}"

        finally:
            if attempt_id == self._connect_attempt_id:
                self.device_connecting = False
                self._connect_started_at = None

    def _check_device_connect_timeout(self):
        """
        防止一直显示“正在连接...”。
        超过 connect_timeout_sec 后，界面直接回到未连接状态。
        """
        if not self.device_connecting:
            return

        if self._connect_started_at is None:
            return

        elapsed = core.getTime() - self._connect_started_at

        if elapsed >= self.connect_timeout_sec:
            # 让当前连接线程失效
            self._connect_attempt_id += 1

            self.device_connecting = False
            self.device_connected = False
            self.device_handle = None
            self._connect_started_at = None

            self.status_text = "设备未连接：连接超时或没有收到 EEG 数据"

    # 检查设备是否连接
    def _can_start_collection(self):
        """
        检查是否允许开始数据采集。

        开始采集前必须满足：
            1. 采集设备已经连接
            2. 被试名称不为空
        """

        if not getattr(self, "device_connected", False) or self.device_handle is None:
            self.status_text = "请先连接采集设备"
            print("[Collection] device is not connected")
            return

        if not self.device_connected:
            self.status_text = "请先连接采集设备"
            return False

        if not self.subject_name.strip():
            self.status_text = "请输入被试名称"
            return False

        return True

    # 检查训练是否允许
    def _can_start_training(self):
        """
        检查是否允许开始训练。
        """

        if self.selected_model_path is None:
            self.status_text = "请先选择模型"
            return False

        if self.selected_subject_name is None:
            self.status_text = "请先选择被试数据"
            return False

        if self.train_callback is None:
            self.status_text = "train_callback 未设置"
            return False

        return True

    # 启动模型训练
    def _start_training(self):
        """
        启动模型训练。

        为了不让 PsychoPy 界面完全卡死，这里用后台线程训练。
        """

        if not self._can_start_training():
            return

        if self.training_running:
            self.status_text = "模型正在训练中，请勿重复点击"
            return

        self.training_running = True
        self.training_result = None
        self.training_error = None
        self.status_text = "模型训练中，请等待训练完成..."

        # 开一个线程
        self.training_thread = threading.Thread(
            target=self._training_worker,
            name="SmartHomeP300TrainingWorker",
            daemon=True,
        )

        self.training_thread.start()

    # 后台训练线程
    def _training_worker(self):
        """
        后台训练线程。

        注意：
            真正训练函数不写在 brainstim。
            这里仅调用 main.py 传入的 train_callback。
        """

        try:
            result = self.train_callback(
                model_file=str(self.selected_model_path),
                subject_name=str(self.selected_subject_name),
                data_root=str(self.train_data_root),
                output_root=str(self.train_output_root),
            )

            self.training_result = result

            if isinstance(result, dict):
                short_msg = result.get("message", "模型训练完成")
            else:
                short_msg = "模型训练完成"

            self.status_text = short_msg

        except Exception as e:
            self.training_error = traceback.format_exc()
            print(self.training_error)
            self.status_text = f"模型训练失败：{e}"

        finally:
            self.training_running = False

    # 对被试名正则化
    def _safe_subject_name(self):
        name = self.subject_name.strip()
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
        return name or "sub-unknown"

    # 开始采集
    def _start_collection(self, win):
        if not self._can_start_collection():
            return

        if self.build_pages_func is None:
            self.status_text = "build_pages_func 未设置"
            return

        if self.paradigm_func is None:
            self.status_text = "paradigm_func 未设置"
            return

        subject = self._safe_subject_name()                         # 把被试的名字进行正则化
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")  # 当前的数据

        # 一个被试一个文件夹
        save_root = Path(self.raw_data_root) / subject
        save_root.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------
        # 在底部状态栏显示开始采集提示
        # ------------------------------------------------------------
        self.status_text = "即将开始 P300 数据采集，请保持注视目标提示"
        self._draw_status_bar(win, self.status_text)

        win.flip()      # 刷新窗口，让新的底部提示显示出来。
        core.wait(0.5)  # 停留 1 秒，让被试看见提示，然后进入 P300 范式。

        recording_started = False   # 标记采集是否开始
        main_error = None

        try:
            smart_home_pages = self.build_pages_func(win)

            if self.before_collection_callback is not None:     # 采集之前
                self.before_collection_callback(save_root=save_root, run_id=run_id)
                recording_started = True    # 标记采集开始
                self.collection_running = True

            params = dict(self.collection_params)   # 范式诱发的参数配置
            # 真正的P300刺激
            self.paradigm_func(
                VSObject=smart_home_pages,
                win=win,
                bg_color=np.array([0, 0, 0]),
                display_time=params.get("display_time", 1.0),
                index_time=params.get("index_time", 1.5),
                rest_time=params.get("rest_time", 0.5),
                response_time=params.get("response_time", 0.0),
                port_addr=params.get("port_addr", None),
                nrep=params.get("nrep", 1),
                pdim="smart_home_p300",
                lsl_source_id=params.get("lsl_source_id", None),
                online=params.get("online", False),
                device_type=self.device_type,
                page_order=self.page_order,
                save_root=str(save_root),
                page_break_time=params.get("page_break_time", 3.0),
                shuffle_each_trial=params.get("shuffle_each_trial", True),
                run_id=run_id,
            )

        except Exception as e:
            main_error = e

        finally:
            if recording_started and self.after_collection_callback is not None:    # 采集结束之后
                try:
                    self.after_collection_callback(save_root=save_root, run_id=run_id)
                except Exception as stop_error:
                    if main_error is None:
                        main_error = stop_error
                    else:
                        print("停止采集时也发生错误：", repr(stop_error))
            self.collection_running = False

        # 是否有错，没有就采集完成
        if main_error is not None:
            self.status_text = f"采集过程出错：{main_error}"
            self.state = self.STATE_COLLECTION
        else:
            self.status_text = f"采集完成，数据已保存到：{save_root}"
            # self.state = self.STATE_HOME
            self._return_home_safely()


    # 安全返回主界面
    def _return_home_safely(self):
        """
        安全返回主界面。

        重要原则：
        1. 这个函数内部绝对不能再调用 self._return_home_safely()；
        2. 没有连接设备时，不能强行 stop 设备；
        3. 没有真正开始采集 / 实时预测时，不调用 after_collection / after_online；
        4. 无论清理过程是否报错，最后都要允许返回主界面。
        """

        # 防止极端情况下重复进入，例如鼠标连点或异常重入
        if getattr(self, "_returning_home", False):
            self.state = self.STATE_HOME
            self.status_text = "Ready"
            return

        self._returning_home = True

        try:
            # ------------------------------------------------------------
            # 1. 停止实时预测：只有真的在实时预测运行时才停止
            # ------------------------------------------------------------
            try:
                if getattr(self, "online_running", False):
                    if self.after_online_callback is not None:
                        self.after_online_callback(
                            subject_name=str(
                                getattr(self, "selected_online_subject_name", "")
                            ),
                            model_paths=getattr(
                                self,
                                "selected_online_model_paths",
                                None,
                            ),
                            device_handle=getattr(
                                self,
                                "online_device_handle",
                                None,
                            ),
                        )

            except Exception as e:
                # 这里只打印错误，不要递归调用 _return_home_safely()
                print("[UI] return home: stop online failed:", repr(e))

            finally:
                # 不管停止是否成功，都把运行状态清掉
                self.online_running = False

            # ------------------------------------------------------------
            # 2. 停止数据采集：只有真的开始采集后才停止
            # ------------------------------------------------------------
            try:
                if getattr(self, "collection_running", False):
                    if self.after_collection_callback is not None:
                        self.after_collection_callback(
                            save_root=getattr(self, "current_save_root", None),
                            run_id=getattr(self, "current_run_id", None),
                        )

            except Exception as e:
                # 这里只打印错误，不要递归调用 _return_home_safely()
                print("[UI] return home: stop collection failed:", repr(e))

            finally:
                self.collection_running = False

            # ------------------------------------------------------------
            # 3. 最后无条件回主界面
            # ------------------------------------------------------------
            self.state = self.STATE_HOME
            self.status_text = "Ready"
            self.subject_input_active = False

            # 清空键盘事件，避免返回后残留按键触发别的逻辑
            try:
                event.clearEvents()
            except Exception:
                pass

            # 防止鼠标按住不放，回到主界面后又触发按钮
            try:
                self._last_mouse_pressed = True
            except Exception:
                pass

        finally:
            self._returning_home = False

    def _draw_placeholder_page(self, win, title, message, clicked, mouse_pos):
        self._draw_text(
            win,
            title,
            pos=(0, 220),
            height=52,
            color=(1, 1, 1),
            bold=True,
        )

        self._draw_text(
            win,
            message,
            pos=(0, 80),
            height=30,
            color=(0.85, 0.85, 0.85),
        )

        btn_back = self._make_button(win, "返回主界面", (0, -120))
        self._draw_button(btn_back)

        if self._button_clicked(btn_back, clicked, mouse_pos):
            # self.state = self.STATE_HOME
            self._return_home_safely()
            self.status_text = "Ready"

    def _find_online_model_set(self, subject_name):
        """
        根据被试名称查找实时预测所需模型。

        支持两种情况：

        1. 两模型方案：
            grid3x3: Main + AC
            grid5x3: Phone + TV

        2. 四模型方案：
            Main
            AC
            Phone
            TV

        返回：
            {
                "mode": "two",
                "subject": subject_name,
                "grid3x3": Path(...),
                "grid5x3": Path(...),
            }

        或：
            {
                "mode": "four",
                "subject": subject_name,
                "Main": Path(...),
                "AC": Path(...),
                "Phone": Path(...),
                "TV": Path(...),
            }

        如果找不到完整模型，返回 None。
        """

        subject_dir = Path(self.online_data_root) / str(subject_name)
        model_dir = subject_dir / "models"

        if not subject_dir.exists():
            return None

        search_dirs = []

        if model_dir.exists():
            search_dirs.append(model_dir)

        # 兼容你之前可能把模型复制到页面文件夹里的情况
        for page in ["Main", "AC", "Phone", "TV"]:
            page_dir = subject_dir / page
            if page_dir.exists():
                search_dirs.append(page_dir)

        if not search_dirs:
            return None

        def find_latest(patterns):
            candidates = []

            for search_dir in search_dirs:
                for pattern in patterns:
                    candidates.extend(search_dir.glob(pattern))

            candidates = [
                p for p in candidates
                if p.is_file() and p.suffix.lower() in [".pth", ".pt"]
            ]

            if not candidates:
                return None

            candidates = sorted(
                candidates,
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )

            return candidates[0]

        # ------------------------------------------------------------
        # 1. 优先检查两模型方案
        # ------------------------------------------------------------
        grid3x3 = find_latest([
            "*grid3x3*16eeg*.pth",
            "*Grid3x3*16eeg*.pth",
            "*3x3*16eeg*.pth",
        ])

        grid5x3 = find_latest([
            "*grid5x3*16eeg*.pth",
            "*Grid5x3*16eeg*.pth",
            "*5x3*16eeg*.pth",
        ])

        if grid3x3 is not None and grid5x3 is not None:
            return {
                "mode": "two",
                "subject": subject_name,
                "grid3x3": grid3x3,
                "grid5x3": grid5x3,
            }

        # ------------------------------------------------------------
        # 2. 再检查四页面模型方案
        # ------------------------------------------------------------
        page_models = {}

        for page in ["Main", "AC", "Phone", "TV"]:
            model_path = find_latest([
                f"*_{page}_*32eeg*.pth",
                f"*{page}*32eeg*.pth",

                f"*_{page}_*16eeg*.pth",
                f"*{page}*16eeg*.pth",

                f"*_{page}_*.pth",
                f"*{page}*.pth",
            ])

            if model_path is not None:
                page_models[page] = model_path

        # 允许只找到部分页面模型，方便先调试 AC
        if page_models:
            return {
                "mode": "four",
                "subject": subject_name,
                **page_models,
            }

        return None

    def _sync_online_device_from_collection_device(self):
        """
        实时预测复用数据采集的设备连接状态。

        也就是说：
            数据采集连接成功的 device_handle，
            实时预测也直接使用同一个 handle。
        """
        if getattr(self, "device_connected", False) and self.device_handle is not None:
            self.online_device_connected = True
            self.online_device_handle = self.device_handle
            return True

        if getattr(self, "device_connecting", False):
            self.online_device_connected = False
            self.online_device_handle = None
            return False

        self.online_device_connected = False
        self.online_device_handle = None
        return False

    def _connect_online_device(self):
        """
        实时预测连接设备。

        不再单独写一套连接逻辑，
        而是完全复用数据采集的 _connect_device()。

        好处：
            1. 后台线程连接，不会卡 UI；
            2. 连接超时逻辑一致；
            3. wait_for_data_block 检查一致；
            4. 采集和实时预测使用同一个 device_handle。
        """

        # 如果数据采集那套设备已经连接成功，直接复用
        if self._sync_online_device_from_collection_device():
            self.status_text = "实时预测设备连接成功"
            return

        # 如果正在连接，就不要重复点
        if getattr(self, "device_connecting", False):
            self.status_text = "正在连接设备，请稍候..."
            return

        # 否则调用数据采集同一套连接逻辑
        self.status_text = "正在连接实时预测设备..."
        self._connect_device()

    def _can_start_online_prediction(self):
        """
        开始实时预测前必须满足：
            1. 设备已经连接
            2. 已经选择被试模型
            3. build_pages_func 和 paradigm_func 已设置
        """

        # 先同步一次，确保实时预测复用采集设备
        self._sync_online_device_from_collection_device()

        if not self.online_device_connected or self.online_device_handle is None:
            self.status_text = "请先连接实时预测设备"
            print("[Online] device is not connected")
            return False

        if self.selected_online_subject_name is None:
            self.status_text = "请先选择被试模型"
            return False

        if self.selected_online_model_paths is None:
            self.status_text = "无模型参数，请先前往模型训练"
            return False

        if self.build_pages_func is None:
            self.status_text = "build_pages_func 未设置"
            return False

        if self.paradigm_func is None:
            self.status_text = "paradigm_func 未设置"
            return False

        return True

    def _draw_online(self, win, clicked, mouse_pos):
        """
        实时预测配置界面。

        布局：
            1. 大标题
            2. 连接设备
            3. 选择被试模型
            4. 开始实时预测
            5. 返回主界面
        """
        self._check_device_connect_timeout()
        self._sync_online_device_from_collection_device()

        self._draw_text(
            win,
            "实时预测",
            pos=(0, 270),
            height=52,
            color=(1, 1, 1),
            bold=True,
        )

        btn_width = 360
        btn_height = 70

        connect_btn_pos = (0, 150)
        model_btn_pos = (0, 50)
        start_btn_pos = (0, -50)
        back_btn_pos = (0, -150)

        # ------------------------------------------------------------
        # 1. 连接设备按钮
        # ------------------------------------------------------------
        if getattr(self, "device_connecting", False):
            connect_btn_text = "正在连接..."
        elif self.online_device_connected or self.device_connected:
            connect_btn_text = "重新连接设备"
        else:
            connect_btn_text = "连接设备"

        btn_connect = self._make_button(
            win,
            connect_btn_text,
            pos=connect_btn_pos,
            size=(btn_width, btn_height),
        )

        self._draw_button(btn_connect)

        if getattr(self, "device_connecting", False):
            device_text = "设备状态：正在连接..."
            device_color = (1, 0.8, -0.2)

        elif self.online_device_connected or self.device_connected:
            device_text = "设备状态：已连接"
            device_color = (-0.3, 1, -0.3)

        else:
            device_text = "设备状态：未连接"
            device_color = (1, -0.35, -0.35)

        status_x = connect_btn_pos[0] + btn_width / 2 + 15

        device_status = visual.TextStim(
            win=win,
            text=device_text,
            pos=(status_x, connect_btn_pos[1]),
            units="pix",
            height=24,
            color=device_color,
            font="Microsoft YaHei",
            bold=True,
            alignText="left",
            anchorHoriz="left",
            anchorVert="center",
        )
        device_status.draw()

        # ------------------------------------------------------------
        # 2. 选择被试模型按钮
        # ------------------------------------------------------------
        btn_model = self._make_button(
            win,
            "选择被试模型",
            pos=model_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_model)

        if self.selected_online_subject_name is None:
            model_text = "未选择"
        else:
            mode_text = ""
            if isinstance(self.selected_online_model_paths, dict):
                mode = self.selected_online_model_paths.get("mode", "")
                if mode == "two":
                    mode_text = ""
                elif mode == "four":
                    mode_text = ""

            model_text = f"{self.selected_online_subject_name}{mode_text}"

        model_status = visual.TextStim(
            win=win,
            text=f"当前模型：{model_text}",
            pos=(status_x, model_btn_pos[1]),
            units="pix",
            height=24,
            color=(0.95, 0.95, 0.95),
            font="Microsoft YaHei",
            bold=False,
            alignText="left",
            anchorHoriz="left",
            anchorVert="center",
        )
        model_status.draw()

        # ------------------------------------------------------------
        # 3. 开始实时预测
        # ------------------------------------------------------------
        btn_start = self._make_button(
            win,
            "开始实时预测",
            pos=start_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_start)

        # ------------------------------------------------------------
        # 4. 返回主界面
        # ------------------------------------------------------------
        btn_back = self._make_button(
            win,
            "返回主界面",
            pos=back_btn_pos,
            size=(btn_width, btn_height),
        )
        self._draw_button(btn_back)

        # ------------------------------------------------------------
        # 5. 底部状态栏
        # ------------------------------------------------------------
        if (
                ("请先" in str(self.status_text))
                or ("失败" in str(self.status_text))
                or ("成功" in str(self.status_text))
                or ("无模型参数" in str(self.status_text))
                or ("实时预测" in str(self.status_text))
        ):
            self._draw_status_bar(win)

        # ------------------------------------------------------------
        # 6. 点击逻辑
        # ------------------------------------------------------------
        if self._button_clicked(btn_connect, clicked, mouse_pos):
            self._connect_online_device()

        elif self._button_clicked(btn_model, clicked, mouse_pos):
            self.state = self.STATE_ONLINE_SUBJECT_SELECT
            self.online_model_select_offset = 0
            self.status_text = ""

        elif self._button_clicked(btn_start, clicked, mouse_pos):
            self._start_online_prediction(win)

        elif self._button_clicked(btn_back, clicked, mouse_pos):
            # self.state = self.STATE_HOME
            self._return_home_safely()

            self.status_text = "Ready"

    def _draw_online_subject_select(self, win, clicked, mouse_pos):
        """
        实时预测阶段选择被试名称。

        用户只选择被试名。
        程序自动检查该被试目录下是否存在模型参数。
        """

        subjects = self._scan_online_subject_folders()

        selected_name, self.online_model_select_offset, back_clicked = self._draw_scroll_list(
            win=win,
            items=subjects,
            title="选择被试模型",
            clicked=clicked,
            mouse_pos=mouse_pos,
            offset=self.online_model_select_offset,
            visible_count=self.visible_list_count,
        )

        if selected_name is not None:
            model_paths = self._find_online_model_set(selected_name)

            if model_paths is None:
                self.selected_online_subject_name = None
                self.selected_online_model_paths = None
                self.state = self.STATE_ONLINE
                self.status_text = "无模型参数，请先前往模型训练"
                return

            self.selected_online_subject_name = selected_name
            self.selected_online_model_paths = model_paths
            self.state = self.STATE_ONLINE
            self.status_text = "被试模型选择成功"
            return

        if back_clicked:
            self.state = self.STATE_ONLINE
            self.status_text = ""

    def _start_online_prediction(self, win):
        """
        启动实时预测。

        这里进入 P300 实时诱发界面。
        真正 EEG 在线解码后续由 brainflow 侧完成，
        解码结果通过 online_result_receiver 传回 brainstim。
        """

        if not self._can_start_online_prediction():
            return

        self.status_text = "即将开始实时预测，请注视目标命令"

        self._draw_status_bar(win, self.status_text)
        win.flip()
        core.wait(0.5)

        main_error = None

        try:
            smart_home_pages = self.build_pages_func(win)

            if self.before_online_callback is not None:
                self.before_online_callback(
                    subject_name=str(self.selected_online_subject_name),
                    model_paths=self.selected_online_model_paths,
                    device_handle=self.online_device_handle,
                )

            params = dict(self.collection_params)

            self.paradigm_func(
                VSObject=smart_home_pages,
                win=win,
                bg_color=np.array([0, 0, 0]),

                display_time=params.get("display_time", 1.0),
                index_time=params.get("index_time", 1.0),
                rest_time=params.get("rest_time", 0.5),
                response_time=params.get("response_time", 2.0),
                port_addr=params.get("port_addr", None),
                nrep=params.get("nrep", 1),
                pdim="smart_home_p300",
                lsl_source_id=params.get("lsl_source_id", None),

                # 注意：实时预测这里 online=True
                online=True,
                device_type=self.device_type,
                page_order=self.page_order,
                save_root=None,
                page_break_time=params.get("page_break_time", 1.0),
                shuffle_each_trial=params.get("shuffle_each_trial", True),

                marker_source_id=params.get("marker_source_id", None),
                run_id="online",

                # 新增实时控制参数
                online_control=True,
                online_subject_name=str(self.selected_online_subject_name),
                online_model_paths=self.selected_online_model_paths,
                online_result_receiver=self.online_result_receiver,
                initial_page="main",
            )

        except Exception as e:
            main_error = e

        finally:
            if self.after_online_callback is not None:
                try:
                    self.after_online_callback(
                        subject_name=str(self.selected_online_subject_name),
                        model_paths=self.selected_online_model_paths,
                        device_handle=self.online_device_handle,
                    )
                except Exception as stop_error:
                    if main_error is None:
                        main_error = stop_error
                    else:
                        print("停止实时预测时也发生错误：", repr(stop_error))

        if main_error is not None:
            self.status_text = f"实时预测出错：{main_error}"
            self.state = self.STATE_ONLINE
        else:
            self.status_text = "实时预测结束"
            self.state = self.STATE_ONLINE

    def run(self):
        """
        运行脑控智能家居系统主界面。

        系统流程：
            1. 初始化 MetaBCI / PsychoPy 实验环境
            2. 创建 PsychoPy 窗口
            3. 显示主界面
            4. 根据当前 state 切换不同页面
            5. 支持 Q / ESC 安全退出
        """

        # 初始化实验事件。
        # 这里沿用 MetaBCI 原本 Experiment 的初始化逻辑。
        self.initEvent()
        try:
            event.globalKeys.clear()
        except Exception:
            pass

        # 显示 MetaBCI 原有的 warmup 页面。
        # 如果你后面不想显示 warmup，也可以再单独改掉。
        # self.warmup()

        # 获取 PsychoPy Window。
        # 后续所有主界面、采集界面、训练界面、实时控制界面
        # 都在同一个 win 上绘制，不额外创建新窗口。
        win = self.get_window()

        # 创建鼠标对象，用于检测按钮点击。
        self.mouse = event.Mouse(win=win)

        # 主界面需要显示鼠标，否则用户无法点击按钮。
        self.mouse.setVisible(True)

        try:
            self.kb = keyboard.Keyboard()
            self.kb.clearEvents()
        except Exception:
            # 如果当前环境不支持新版 Keyboard，就退回 event.getKeys()
            self.kb = None

        # 清空之前残留的键盘事件。
        # 这样可以避免启动前按过的键影响主循环。
        event.clearEvents(eventType="keyboard")

        # 注册全局快捷键。
        # 有些情况下普通 event.getKeys() 可能因为焦点问题不稳定，
        # globalKeys 可以作为一个额外保险。
        # try:
        #     event.globalKeys.add(
        #         key="q",
        #         func=self._request_exit,
        #         name="smart_home_quit_q",
        #     )
        #
        #     event.globalKeys.add(
        #         key="escape",
        #         func=self._request_exit,
        #         name="smart_home_quit_escape",
        #     )
        #
        # except Exception:
        #     # 某些 PsychoPy 版本可能不支持 globalKeys 的某些参数。
        #     # 即使这里失败，下面的 _check_exit_key() 仍然可以检测 Q / ESC。
        #     pass

        try:
            # 主循环。
            # 只要没有请求退出，系统就持续刷新当前页面。
            while not self._exit_requested:

                # ------------------------------------------------------------
                # 1. 读取当前帧的键盘输入
                # ------------------------------------------------------------
                # 这里不指定 keyList，是因为：
                #   1. 需要检测 q / escape 退出系统
                #   2. 还需要把普通字符传给被试名称输入框
                keys = self._read_keyboard_keys()

                # ------------------------------------------------------------
                # 2. 优先检查退出键
                # ------------------------------------------------------------
                # 如果用户按下 Q 或 ESC，就跳出主循环，
                # 进入 finally 中安全关闭 PsychoPy 窗口。
                if self._check_exit_key(keys):
                    break

                # 处理被试名称输入。
                # 只有 state == STATE_COLLECTION 时，这个函数才会真正修改 subject_name。
                self._handle_subject_input(keys)

                # ------------------------------------------------------------
                # 3. 检测鼠标点击
                # ------------------------------------------------------------
                # getPressed()[0] 表示鼠标左键是否处于按下状态。
                pressed = self.mouse.getPressed()[0]

                # clicked 表示“刚刚按下”的瞬间。
                # 这样可以避免鼠标按住不放时，一个按钮被连续触发很多次。
                clicked = pressed and not self._last_mouse_pressed

                # 获取鼠标当前位置。
                mouse_pos = self.mouse.getPos()

                # 记录本帧鼠标状态，下一帧用于判断是否是新的点击。
                self._last_mouse_pressed = pressed

                # ------------------------------------------------------------
                # 4. 设置背景颜色
                # ------------------------------------------------------------
                # PsychoPy 默认颜色范围通常是：
                #   -1 = 黑色
                #    0 = 灰色
                #    1 = 白色
                # 所以这里用 [-1, -1, -1] 表示黑色背景。
                # win.color = np.array([-1, -1, -1])

                # ------------------------------------------------------------
                # 5. 根据当前状态绘制对应页面
                # ------------------------------------------------------------
                if self.state == self.STATE_HOME:
                    # 主界面：标题 + 数据采集 / 模型训练 / 实时控制按钮
                    self._draw_home(win, clicked, mouse_pos)

                elif self.state == self.STATE_COLLECTION:
                    # 数据采集设置界面：
                    # 连接设备、输入被试名称、开始采集、返回主界面
                    self._draw_collection(win, clicked, mouse_pos)


                elif self.state == self.STATE_TRAIN:

                    self._draw_train(win, clicked, mouse_pos)


                elif self.state == self.STATE_MODEL_SELECT:

                    self._draw_model_select(win, clicked, mouse_pos)


                elif self.state == self.STATE_DATA_SELECT:

                    self._draw_data_select(win, clicked, mouse_pos)

                elif self.state == self.STATE_ONLINE:
                    self._draw_online(win, clicked, mouse_pos)

                elif self.state == self.STATE_ONLINE_SUBJECT_SELECT:
                    self._draw_online_subject_select(win, clicked, mouse_pos)

                # ------------------------------------------------------------
                # 6. 刷新窗口
                # ------------------------------------------------------------
                # 所有 draw() 都只是把内容放进缓冲区，
                # 只有 win.flip() 之后才真正显示到屏幕上。
                win.flip()

        except Exception as e:
            # 捕获主循环异常，方便你在控制台看到真实错误。
            print("Error Info:", e)
            raise e

        finally:
            # ------------------------------------------------------------
            # 7. 安全退出
            # ------------------------------------------------------------

            # 如果开启了记录帧间隔，则保存 PsychoPy 帧间隔日志。
            if self.record_frames:
                win.saveFrameIntervals("logLastFrameIntervals.log")

                # 清理 PsychoPy 全局快捷键
            try:
                event.globalKeys.clear()
            except Exception:
                pass

                # 关闭窗口
            try:
                win.close()
            except Exception:
                pass
