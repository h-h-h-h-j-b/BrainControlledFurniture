# -*- coding: utf-8 -*-
import math

# load in basic modules
import os
import os.path as op
import string
import numpy as np
from math import pi
from psychopy import data, visual, event
from psychopy.visual.circle import Circle
from pylsl import StreamInlet, resolve_byprop  # type: ignore
from .utils import NeuroScanPort, NeuraclePort, _check_array_like, create_trigger_port
import threading
from copy import copy
import random
from scipy import signal
from PIL import Image
# csv 用于保存 trial_order.csv 和 event_log.csv
import csv

# json 用于保存 session_config.json 和 page_config.json
import json

# Path 用于跨平台管理路径
from pathlib import Path

# datetime 用于记录采集时间、session 名称和事件时间戳
from datetime import datetime

# prefunctions


def sinusoidal_sample(freqs, phases, srate, frames, stim_color):
    """
    Sinusoidal approximate sampling method.

    author: Qiaoyi Wu

    Created on: 2022-06-20

    update log:
        2022-06-26 by Jianhang Wu

        2022-08-10 by Wei Zhao

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        freqs: list of float
            Frequencies of each stimulus.
        phases: list of float
            Phases of each stimulus.
        srate: int or float
            Refresh rate of screen.
        frames: int
            Flashing frames.
        stim_color: list
            Color of stimu.

    Returns
    ----------
        color: ndarray
            shape(frames, len(fre), 3)

    """

    time = np.linspace(0, (frames - 1) / srate, frames)
    color = np.zeros((frames, len(freqs), 3))
    for ne, (freq, phase) in enumerate(zip(freqs, phases)):
        sinw = np.sin(2 * pi * freq * time + pi * phase) + 1
        color[:, ne, :] = np.vstack(
            (sinw * stim_color[0], sinw * stim_color[1], sinw * stim_color[2])
        ).T
        if stim_color == [-1, -1, -1]:
            pass
        else:
            if stim_color[0] == -1:
                color[:, ne, 0] = -1
            if stim_color[1] == -1:
                color[:, ne, 1] = -1
            if stim_color[2] == -1:
                color[:, ne, 2] = -1

    return color


def wave_new(stim_num, type):
    """determine the color of each offset dot according to "type".

    author: Jieyu Wu

    Created on: 2022-12-14

    update log:
        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        stim_num: int
            Number of stimuli dots of each target.
        type: int
            avep code.

    Returns
    ----------
        point: ndarray
            (stim_num, 3)

    """
    point = [[-1, -1, -1] for i in range(stim_num)]
    if type == 0:
        pass
    else:
        point[type - 1] = [1, 1, 1]
    point = np.array(point)
    return point


def pix2height(win_size, pix_num):
    height_num = pix_num / win_size[1]
    return height_num


def height2pix(win_size, height_num):
    pix_num = height_num * win_size[1]
    return pix_num


def code_sequence_generate(basic_code, sequences):
    """Quickly generate coding sequences for sub-stimuli using basic endcoding units and encoding sequences.

    author: Jieyu Wu

    Created on: 2023-09-18

    update log:
        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        basic_code: list
            Each basic encoding unit in the encoding sequence.
        sequences: list of array
            Encoding sequences for basic_code.

    Returns
    ----------
        code: ndarray
            coding sequences for sub-stimuli.

    """

    code = []
    for seq_i in range(len(sequences)):
        code_list = []
        seq_length = len(sequences[seq_i])
        for code_i in range(seq_length):
            code_list.append(basic_code[sequences[seq_i][code_i]])
        code.append(code_list)
    code = np.array(code)
    return code


# create interface for VEP-BCI-Speller


class KeyboardInterface(object):
    """Create the interface to the stimulus interface and initialize the window parameters.

    author: Qiaoyi Wu

    Created on: 2022-06-20

    update log:
        2022-06-26 by Jianhang Wu

        2022-08-10 by Wei Zhao

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        colorspace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.

    Attributes
    ----------
        win:
            The window object.
        win_size: ndarray, shape(width, high)
            The size of the window in pixels.
        stim_length: int
            The length of the stimulus block in pixels.
        stim_width: int
            The width of the stimulus block in pixels.
        n_elements: int
            Number of stimulus blocks.
        stim_pos: ndarray, shape([x, y],...)
            Customize the position of the stimulus blocks with an array length
            that corresponds to the number of stimulus blocks.
        stim_sizes: ndarray, shape([length, width],...)
            The size of the stimulus block, the length of which corresponds to the number of stimulus blocks.
        symbols: str
            Stimulate the text of characters in the block.
        text_stimuli:
            Configuration information required for paradigm characters.
        rect_response:
            Configuration information required for the rectangular feedback box.
        res_text_pos: tuple, shape (x, y)
            The character position of the online response.
        symbol_height: int
            The height of the feedback character.
        symbol_text: str
            The character text of the online response.
        text_response:
            Configuration information for the feedback character.

    """

    def __init__(self, win, colorSpace="rgb", allowGUI=True):
        self.win = win
        win.colorSpace = colorSpace
        win.allowGUI = allowGUI
        win_size = win.size
        self.win_size = np.array(win_size)  # e.g. [1920,1080]

    def config_pos(
        self,
        n_elements=40,
        rows=5,
        columns=8,
        stim_pos=None,
        stim_length=150,
        stim_width=150,
    ):
        """Set the number, position, and size parameters of the stimulus block.

        update log:
            2022-06-26 by Jianhang Wu

            2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

        Parameters
        ----------
            n_elements: int
                Number of stimulus blocks, default is 40.
            rows: int
                Sets the number of stimulus block rows.
            columns: int
                Set the number of stimulus block columns.
           stim_pos: ndarray, shape(x,y)
                Customize the position of the stimulus block, if None then it will be arranged in a rectangular array.
            stim_length: int
                Length of stimulus.
            stim_width: int
                Width of stimulus.

        Raises
        ----------
            Exception: Inconsistent numbers of stimuli and positions

        """

        self.stim_length = stim_length
        self.stim_width = stim_width
        self.n_elements = n_elements
        # highly customizable position matrix
        if (stim_pos is not None) and (self.n_elements == stim_pos.shape[0]):
            # note that the origin point of the coordinate axis should be the center of your screen
            # (so the upper left corner is in Quadrant 2nd), and the larger the coordinate value,
            # the farther the actual position is from the center
            self.stim_pos = stim_pos
        # conventional design method
        elif (stim_pos is None) and (rows * columns >= self.n_elements):
            # according to the given rows of columns, coordinates will be
            # automatically converted
            stim_pos = np.zeros((self.n_elements, 2))
            # divide the whole screen into rows*columns' blocks, and pick the
            # center of each block
            first_pos = (
                np.array([self.win_size[0] / columns, self.win_size[1] / rows]) / 2
            )
            if (first_pos[0] < stim_length /
                    2) or (first_pos[1] < stim_width / 2):
                raise Exception(
                    "Too much blocks or too big the stimulus region!")
            for i in range(columns):
                for j in range(rows):
                    stim_pos[i * rows + j] = first_pos + [i, j] * first_pos * 2
            # note that those coordinates are still not the real ones that
            # need to be set on the screen
            stim_pos -= self.win_size / 2  # from Quadrant 1st to 3rd
            stim_pos[:, 1] *= -1  # invert the y-axis
            self.stim_pos = stim_pos
        else:
            raise Exception("Incorrect number of stimulus!")

        # check size of stimuli
        stim_sizes = np.zeros((self.n_elements, 2))
        stim_sizes[:] = np.array([stim_length, stim_width])
        self.stim_sizes = stim_sizes
        self.stim_width = stim_width
        self.columns = columns
        self.rows = rows

    def config_text(
        self, unit="pix", symbols=None, symbol_height=0, tex_color=[1, 1, 1]
    ):
        """Sets the characters within the stimulus block.

        update log:
            2022-06-26 by Jianhang Wu

            2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

        Parameters
        ----------
            symbols: str
                Edit character text.
            symbol_height: int
                The height of the character in pixels.
            tex_color: list, shape(red, green, blue)
                Set the character color, the value is between -1.0 and 1.0.

        Raises
        ----------
            Exception: Insufficient characters

        """

        # check number of symbols
        if (symbols is not None) and (len(symbols) >= self.n_elements):
            self.symbols = symbols
        elif self.n_elements <= 40:
            self.symbols = "".join([string.ascii_uppercase, "1234567890+-*/"])
        else:
            raise Exception("Please input correct symbol list!")

        # add text targets onto interface
        if symbol_height == 0:
            symbol_height = self.stim_width / 2
        self.text_stimuli = []
        for symbol, pos in zip(self.symbols, self.stim_pos):
            self.text_stimuli.append(
                visual.TextStim(
                    win=self.win,
                    text=symbol,
                    font="Times New Roman",
                    pos=pos,
                    color=tex_color,
                    units=unit,
                    height=symbol_height,
                    bold=True,
                    name=symbol,
                    autoLog=False,
                )
            )

    def config_response(
        self,
        symbol_text="Speller:  ",
        symbol_height=0,
        symbol_color=(1, 1, 1),
        bg_color=[-1, -1, -1],
    ):
        """Sets the character of the online response.

        update log:
            2022-08-10 by Wei Zhao

            2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

        Parameters
        ----------
            symbol_text: str
                Online response string.
            symbol_height: int
                Height of response symbol.
            symbol_color: tuple, shape (red, green, blue)
                The character color of the online response, the value is between -1.0 and 1.0.
            bg_color: list
                Color of background symbol.

        Raises
        ----------
            Exception: Insufficient characters
        """

        brige_length = self.win_size[0] / 2 + \
            self.stim_pos[0][0] - self.stim_length / 2
        brige_width = self.win_size[1] / 2 - \
            self.stim_pos[0][1] - self.stim_width / 2

        self.rect_response = visual.Rect(
            win=self.win,
            units="pix",
            width=self.win_size[0] - brige_length,
            height=brige_width * 3 / 3,
            pos=(0, self.win_size[1] / 2 - brige_width / 2),
            fillColor=bg_color,
            lineColor=[1, 1, 1],
        )

        self.res_text_pos = (
            -self.win_size[0] / 2 + brige_length * 3 / 2,
            self.win_size[1] / 2 - brige_width / 2,
        )
        self.reset_res_pos = (
            -self.win_size[0] / 2 + brige_length * 3 / 2,
            self.win_size[1] / 2 - brige_width / 2,
        )
        self.reset_res_text = ">:  "
        if symbol_height == 0:
            self.symbol_height = brige_width
        self.symbol_text = symbol_text
        self.text_response = visual.TextStim(
            win=self.win,
            text=symbol_text,
            font="Times New Roman",
            pos=self.res_text_pos,
            color=symbol_color,
            units="pix",
            height=self.symbol_height,
            bold=True,
        )


# config visual stimuli


class VisualStim(KeyboardInterface):
    """Create various visual stimuli.

    The subclass VisualStim inherits from the parent class KeyboardInterface, duplicate properties are not listed.

    author: Qiaoyi Wu

    Created on: 2022-06-20

    update log:
        2022-06-26 by Jianhang Wu

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        colorspace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.

    Attributes
    ----------
        index_stimuli:
            Configuration information for the target prompt.

    """

    def __init__(self, win, colorSpace="rgb", allowGUI=True):
        super().__init__(win=win, colorSpace=colorSpace, allowGUI=allowGUI)
        self._exit = threading.Event()

    def config_index(self, index_height=0, units="pix"):
        """Config index stimuli: downward triangle (Unicode: \u2BC6)

        Parameters
        ----------
            index_height: int
                The height of the cue symbol, which defaults to half the height of the stimulus block.

        """

        # add index onto interface, with positions to be confirmed.
        if index_height == 0:
            index_height = copy(self.stim_width / 3 * 2)
        self.index_stimuli = visual.TextStim(
            win=self.win,
            text="\u2BC6",
            font="Arial",
            color=[1.0, -1.0, -1.0],
            colorSpace="rgb",
            units=units,
            height=index_height,
            bold=True,
            autoLog=False,
        )


# standard SSVEP paradigm


class SemiCircle(Circle):
    """
    A SemiCircle class inherited from Circle.
    """

    def _calcVertices(self):
        # only draw half of a circle
        d = np.pi / self.edges
        self.vertices = np.asarray(
            [
                np.asarray((np.sin(e * d), np.cos(e * d))) * self.radius
                for e in range(int(round(self.edges) + 1))
            ]
        )


# standard SSVEP paradigm


class SSVEP(VisualStim):
    """Create SSVEP stimuli.

    The subclass SSVEP inherits from the parent class VisualStim, and duplicate properties are not listed.

    author: Qiaoyi Wu

    Created on: 2022-06-20

    update log:
        2022-06-26 by Jianhang Wu

        2022-08-10 by Wei Zhao

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        colorspace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.

    Attributes
    ----------
        refresh_rate: int
            Screen refresh rate.
        stim_time: float
            Time of stimulus flash
        stim_color: list, shape(red, green, blue)
            The color of the stimulus block, taking values between -1.0 and 1.0.
        stim_opacities: float
            Opacity, default opaque.
        stim_frames: int
            The number of frames contained in a single-trial stimulus.
        stim_oris: ndarray
            Orientation of the stimulus block.
        stim_sfs: ndarray
            Spatial frequency of the stimulus block.
        stim_contrs: ndarray
            Stimulus block contrast.
        freqs: list, shape(fre, …)
            Stimulus block flicker frequency, length consistent with the number of stimulus blocks.
        phases: list, shape(phase, …)
             Stimulus block flicker phase, length consistent with the number of stimulus blocks.
        stim_colors: list, shape(red, green, blue)
            The color configuration required for the stimulus block flashing.
        flash_stimuli:
            The configuration information required for the flashing of the stimulus block.

    Tip
    ----
     .. code-block:: python
        :caption: An example of creating SSVEP stimuli.

        from psychopy import monitors
        import numpy as np
        from brainstim.framework import Experiment
        from brainstim.paradigm import SSVEP,paradigm

        win = ex.get_window()

        # press q to exit paradigm interface
        n_elements, rows, columns = 20, 4, 5
        stim_length, stim_width = 150, 150
        stim_color, tex_color = [1,1,1], [1,1,1]
        fps = 120                                                   # screen refresh rate
        stim_time = 2                                               # stimulus duration
        stim_opacities = 1                                          # stimulus contrast
        freqs = np.arange(8, 16, 0.4)                               # Frequency of instruction
        phases = np.array([i*0.35%2 for i in range(n_elements)])    # Phase of the instruction
        basic_ssvep = SSVEP(win=win)
        basic_ssvep.config_pos(n_elements=n_elements, rows=rows, columns=columns,
            stim_length=stim_length, stim_width=stim_width)
        basic_ssvep.config_text(tex_color=tex_color)
        basic_ssvep.config_color(refresh_rate=fps, stim_time=stim_time, stimtype='sinusoid',
            stim_color=stim_color, stim_opacities=stim_opacities, freqs=freqs, phases=phases)
        basic_ssvep.config_index()
        basic_ssvep.config_response()
        bg_color = np.array([-1, -1, -1])                           # background color
        display_time = 1
        index_time = 0.5
        rest_time = 0.5
        response_time = 1
        port_addr = None 			                                 # Collect host ports
        nrep = 1
        lsl_source_id = None
        online = False
        ex.register_paradigm('basic SSVEP', paradigm, VSObject=basic_ssvep, bg_color=bg_color,
            display_time=display_time,  index_time=index_time, rest_time=rest_time, response_time=response_time,
            port_addr=port_addr, nrep=nrep,  pdim='ssvep', lsl_source_id=lsl_source_id, online=online)

    """

    def __init__(self, win, colorSpace="rgb", allowGUI=True):
        """Item class from VisualStim.

        Args:

        """
        super().__init__(win=win, colorSpace=colorSpace, allowGUI=allowGUI)

    def config_color(
        self,
        refresh_rate,
        stim_time,
        stim_color,
        stimtype="sinusoid",
        stim_opacities=1,
        **kwargs
    ):
        """Config color of stimuli.

        Parameters
        ----------
            refresh_rate: int
                Refresh rate of screen.
            stim_time: float
                Time of each stimulus.
            stim_color: int
                The color of the stimulus block.
            stimtype: str
                Stimulation flicker mode, default to sine sampling flicker.
            stim_opacities: float
                Opacity, default to opaque.
            freqs: list, shape(fre, …)
                Stimulus block flicker frequency, length consistent with the number of stimulus blocks.
            phases: list, shape(phase, …)
                Stimulus block flicker phase, length consistent with the number of stimulus blocks.

        Raises
        ----------
            Exception: Inconsistent frames and color matrices

        """

        # initialize extra inputs
        self.refresh_rate = refresh_rate
        self.stim_time = stim_time
        self.stim_color = stim_color
        self.stim_opacities = stim_opacities
        self.stim_frames = int(stim_time * self.refresh_rate)

        if refresh_rate == 0:
            self.refresh_rate = np.floor(
                self.win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20)
            )

        self.stim_oris = np.zeros((self.n_elements,))  # orientation
        self.stim_sfs = np.zeros((self.n_elements,))  # spatial frequency
        self.stim_contrs = np.ones((self.n_elements,))  # contrast

        # check extra inputs
        if "stim_oris" in kwargs.keys():
            self.stim_oris = kwargs["stim_oris"]
        if "stim_sfs" in kwargs.keys():
            self.stim_sfs = kwargs["stim_sfs"]
        if "stim_contrs" in kwargs.keys():
            self.stim_contrs = kwargs["stim_contrs"]
        if "freqs" in kwargs.keys():
            self.freqs = kwargs["freqs"]
        if "phases" in kwargs.keys():
            self.phases = kwargs["phases"]

        # check consistency
        if stimtype == "sinusoid":
            self.stim_colors = (
                sinusoidal_sample(
                    freqs=self.freqs,
                    phases=self.phases,
                    srate=self.refresh_rate,
                    frames=self.stim_frames,
                    stim_color=stim_color,
                )
                - 1
            )
            if self.stim_colors[0].shape[0] != self.n_elements:
                raise Exception("Please input correct num of stims!")

        incorrect_frame = self.stim_colors.shape[0] != self.stim_frames
        incorrect_number = self.stim_colors.shape[1] != self.n_elements
        if incorrect_frame or incorrect_number:
            raise Exception("Incorrect color matrix or flash frames!")

        # add flashing targets onto interface
        self.flash_stimuli = []
        for sf in range(self.stim_frames):
            self.flash_stimuli.append(
                visual.ElementArrayStim(
                    win=self.win,
                    units="pix",
                    nElements=self.n_elements,
                    sizes=self.stim_sizes,
                    xys=self.stim_pos,
                    colors=self.stim_colors[sf, ...],
                    opacities=self.stim_opacities,
                    oris=self.stim_oris,
                    sfs=self.stim_sfs,
                    contrs=self.stim_contrs,
                    elementTex=np.ones((64, 64)),
                    elementMask=None,
                    texRes=48,
                )
            )


# standard P300 paradigm


class P300(VisualStim):
    """Create P300 stimuli.

    The subclass P300 inherits from the parent class VisualStim, and duplicate properties are no longer listed.

    author: Shengfu Wen

    Created on: 2022-07-04

    update log:
        2022-08-10 by Wei Zhao

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        colorspace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.

    Attributes
    ----------
        stim_duration: float
            Flashing time interval between rows and columns.
        refresh_rate: int
            Screen refresh rate.
        stim_frames: int
            Total stimulation frames.
        order_index: ndarray
            Row and column labels.
        stim_colors: list, (red, green, blue)
            The color of the stimulus block, ranging from -1.0 to 1.0.
        flash_stimuli: int
            The configuration information required for a trial stimulus.

    Tip
    ----
    .. code-block:: python
        :caption: An example of creating P300 stimuli.

        from psychopy import monitors
        import numpy as np
        from brainstim.framework import Experiment
        from brainstim.paradigm import P300,paradigm

        win = ex.get_window()

        # press q to exit paradigm interface
        n_elements, rows, columns = 20, 4, 5
        tex_color = [1,1,1]                                         # color of text
        fps = 120                                                   # screen refresh rate
        stim_duration = 0.5
        basic_P300 = P300(win=win)
        basic_P300.config_pos(n_elements=n_elements, rows=rows, columns=columns)
        basic_P300.config_text(tex_color=tex_color)
        basic_P300.config_color(refresh_rate=fps, stim_duration=stim_duration)
        basic_P300.config_index()
        basic_P300.config_response(bg_color=[0,0,0])
        bg_color = np.array([0, 0, 0])                              # background color
        display_time = 1
        index_time = 0.5
        response_time = 2
        rest_time = 0.5
        port_addr = None
        nrep = 1                                                    # Number of blocks
        lsl_source_id = None
        online = False
        ex.register_paradigm('basic P300', paradigm, VSObject=basic_P300, bg_color=bg_color, display_time=display_time,
            index_time=index_time, rest_time=rest_time, response_time=response_time, port_addr=port_addr, nrep=nrep,
            pdim='p300', lsl_source_id=lsl_source_id, online=online)

    """

    def __init__(self, win, colorSpace="rgb", allowGUI=True):
        super().__init__(win=win, colorSpace=colorSpace, allowGUI=allowGUI)

    def config_color(
        self, refresh_rate=0, stim_duration=0.1, stim_ISI=0.025, stim_round=1
    ):
        """Configure P300 paradigm interface parameters, including screen refresh rate
        and row to column transition time interval.

        Parameters
        ----------
            refresh_rate: int
                Refresh rate of screen.
            stim_ duration: float
                The time interval for row and column transformation.

        """
        self.stim_duration = stim_duration
        self.stim_ISI = stim_ISI
        self.stim_round = stim_round
        self.refresh_rate = refresh_rate
        if refresh_rate == 0:
            self.refresh_rate = np.floor(
                self.win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20)
            )

        # highlight one row/ column onto interface
        row_pos = np.unique(self.stim_pos[:, 0])
        col_pos = np.unique(self.stim_pos[:, 1])
        [row_num, col_num] = [len(col_pos), len(row_pos)]
        # complete single trial
        self.stim_frames = int(
            (row_num * (stim_duration + stim_ISI) * refresh_rate)
        ) + int((col_num * (stim_duration + stim_ISI) * refresh_rate))

        # back png
        self.back = os.path.join(
            os.path.abspath(os.path.dirname(os.path.abspath(__file__))),
            "textures" + os.sep + "back.png",
        )
        self.back_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.back,
            elementMask=None,
            texRes=2,
            nElements=1,
            sizes=[self.win_size],
            xys=np.array([[0, 0]]),
            oris=[0],
            opacities=[1],
            contrs=[-1],
        )

        # start
        self.flash_stimuli = []
        self.order_index = np.zeros(
            [int((row_num + col_num) * self.stim_round)])
        for round_num in range(self.stim_round):
            row_order_index = list(range(0, row_num))
            np.random.shuffle(row_order_index)
            col_order_index = list(range(0, col_num))
            np.random.shuffle(col_order_index)
            # reset event label
            l_row_order_index = [x + 1 for x in row_order_index]
            l_col_order_index = [x + row_num + 1 for x in col_order_index]

            order_row_col = np.array(l_row_order_index + l_col_order_index)
            # print(order_row_col.shape)
            self.order_index[
                (round_num * (row_num + col_num)): (
                    (round_num + 1) * (row_num + col_num)
                )
            ] = order_row_col[
                :
            ]  # event label
            # print(self.order_index)

            # Determine row and column char status
            stim_colors_row = np.zeros(
                [
                    (row_num * col_num),
                    int(row_num * refresh_rate * (stim_duration + stim_ISI)),
                    3,
                ]
            )
            stim_colors_col = np.zeros(
                [
                    (row_num * col_num),
                    int(col_num * refresh_rate * (stim_duration + stim_ISI)),
                    3,
                ]
            )  #
            row_label = np.zeros(
                [int(row_num * refresh_rate * (stim_duration + stim_ISI))]
            )
            col_label = np.zeros(
                [int(col_num * refresh_rate * (stim_duration + stim_ISI))]
            )

            tmp = 0
            for col_i in col_order_index:
                stim_colors_col[
                    (col_i * row_num): ((col_i + 1) * row_num),
                    int(tmp * refresh_rate * (stim_duration + stim_ISI)): int(
                        tmp * refresh_rate * (stim_duration + stim_ISI)
                        + refresh_rate * (stim_duration)
                    ),
                ] = [-1, -1, -1]
                col_label[int(tmp * refresh_rate *
                              (stim_duration + stim_ISI))] = 1
                tmp += 1

            tmp = 0
            for row_i in row_order_index:
                for col_i in range(col_num):
                    stim_colors_row[
                        (row_i + row_num * col_i),
                        int(tmp * refresh_rate * (stim_duration + stim_ISI)): int(
                            tmp * refresh_rate * (stim_duration + stim_ISI)
                            + refresh_rate * stim_duration
                        ),
                    ] = [-1, -1, -1]
                    row_label[int(tmp * refresh_rate *
                                  (stim_duration + stim_ISI))] = 1
                tmp += 1

            stim_colors = np.concatenate(
                (stim_colors_row, stim_colors_col), axis=1)
            self.roworcol_label = np.concatenate(
                (row_label, col_label), axis=0
            )  # each round is the same
            self.stim_colors = np.transpose(stim_colors, [1, 0, 2])

            # add flashing targets onto interface
            for sf in range(self.stim_frames):
                self.flash_stimuli.append(
                    visual.ElementArrayStim(
                        win=self.win,
                        units="pix",
                        nElements=self.n_elements,
                        opacities=np.ones((self.n_elements,)) * 0.7,
                        sizes=self.stim_sizes,
                        xys=self.stim_pos,
                        colors=self.stim_colors[sf, ...],
                        elementTex=np.ones((64, 64)),
                        elementMask=None,
                        texRes=48,
                    )
                )


# standard MI paradigm


class MI(VisualStim):
    """
    Create MI stimuli.

    The subclass MI inherits from the parent class VisualStim, and duplicate properties are no longer listed.

    author: Wei Zhao

    Created on: 2022-06-30

    update log:
        2022-08-10 by Wei Zhao

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        colorspace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.

    Attributes
    ----------
        tex_left: str
            Obtain the image path for left hand stimulation.
        tex_right: str
            Obtain the image path for right hand stimulation.
        left_pos: list, shape(x, y)
            The position of left hand stimulation. Only exists in config_color().
        right_pos: list, shape(x, y)
            The position of right hand stimulation. Only exists in config_color().
        tex_left: str
            Obtain the image path for left hand stimulation. Only exists in config_color().
        refresh_rate: int
            The refresh rate of the screen. Only exists in config_color().
        text_stimulus: object
            Stimulus text, display "start" on the screen. Only exists in config_color().
        image_left_stimuli: object
            Left hand stimulation image, with colors indicating or starting to imagine.
            Only exists in config_color().
        image_right_stimuli: object
            Stimulate the image with the right hand, with colors indicating or starting to imagine.
            Only exists in config_color().
        normal_left_stimuli: object
            Left hand stimulation image, default color. Only exists in config_color().
        normal_right_stimuli: object
            Right hand stimulation image, default color. Only exists in config_color().
        response_left_stimuli: object
            Left hand stimulation image, color for online feedback. Only exists in config_color().
        response_right_stimuli: object
            Right hand stimulation image, color for online feedback. Only exists in config_color().

    Tip
    ----
    .. code-block:: python
        :caption: An example of creating MI stimuli.

        from psychopy import monitors
        import numpy as np
        from brainstim.framework import Experiment
        from brainstim.paradigm import MI,paradigm

        win = ex.get_window()

        # press q to exit paradigm interface
        fps = 120                                                   # Screen refresh rate
        text_pos = (0.0, 0.0)                                       # Prompt text position
        left_pos = [[-480, 0.0]]                                    # Left hand position
        right_pos = [[480, 0.0]]                                    # Right hand position
        tex_color = 2*np.array([179, 45, 0])/255-1                  # Prompt text color
        normal_color = [[-0.8,-0.8,-0.8]]                           # Default color
        image_color = [[1,1,1]]
        symbol_height = 100
        n_Elements = 1                                              # One on each hand
        stim_length = 288                                           # Length
        stim_width = 288                                            # Width
        basic_MI = MI(win=win)
        basic_MI.config_color(refresh_rate=fps, text_pos=text_pos, left_pos=left_pos, right_pos=right_pos, .
            tex_color=tex_color, normal_color=normal_color, image_color=image_color, symbol_height=symbol_height,
            n_Elements=n_Elements, stim_length=stim_length, stim_width=stim_width)
        basic_MI.config_response()
        bg_color = np.array([-1, -1, -1])                           # Background color
        display_time = 1
        index_time = 1
        rest_time = 1
        image_time = 4
        response_time = 2
        port_addr = None
        nrep = 10
        lsl_source_id =  None
        online = False
        ex.register_paradigm('basic MI', paradigm, VSObject=basic_MI, bg_color=bg_color, display_time=display_time,
            index_time=index_time, rest_time=rest_time, response_time=response_time, port_addr=port_addr,
            nrep=nrep, image_time=image_time, pdim='mi',lsl_source_id=lsl_source_id, online=online)

    """

    def __init__(self, win, colorSpace="rgb", allowGUI=True):
        super().__init__(win=win, colorSpace=colorSpace, allowGUI=allowGUI)

        self.tex_left = os.path.join(
            os.path.abspath(os.path.dirname(os.path.abspath(__file__))),
            "textures" + os.sep + "left_hand.png",
        )
        self.tex_right = os.path.join(
            os.path.abspath(os.path.dirname(os.path.abspath(__file__))),
            "textures" + os.sep + "right_hand.png",
        )

    def config_color(
        self,
        refresh_rate=60,
        text_pos=(0.0, 0.0),
        left_pos=[[-480, 0.0]],
        right_pos=[[480, 0.0]],
        tex_color=(1, -1, -1),
        normal_color=[[-0.8, -0.8, 0.8]],
        image_color=[[1, 1, 1]],
        symbol_height=100,
        n_Elements=1,
        stim_length=288,
        stim_width=162,
    ):
        """Config color of stimuli.

        Parameters
        ----------
            refresh_rate: int
                Refresh rate of screen.
            text_pos: ndarray, shape(x, y)
                The position of the prompt text ("start").
            left_pos: ndarray, shape(x, y)
                The position of left hand stimulation.
            right _pos: ndarray, shape(x, y)
                The position of right hand stimulation.
            tex_color: ndarray, shape(red, green, blue)
               The color of the stimulating text, ranging from -1.0 to 1.0.
            normal_color: ndarray, shape(red, green, blue)
                The stimulating color during rest.
            image_color: ndarray, shape(red, green, blue)
                The stimulating color during imaging.
            symbol_height: float
                The height of the prompt text.
            n_Elements: int
                The number of left and right hand stimuli.
            stim_length: float
                The length of left and right hand stimulation
            stim_width=162: float
                The width of left and right hand stimulation.

        """

        self.n_Elements = n_Elements
        self.stim_length = stim_length
        self.stim_width = stim_width
        self.left_pos = left_pos
        self.right_pos = right_pos
        self.refresh_rate = refresh_rate
        if refresh_rate == 0:
            refresh_rate = np.floor(
                self.win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20)
            )

        if symbol_height == 0:
            symbol_height = int(self.win_size[1] / 6)
        self.text_stimulus = visual.TextStim(
            self.win,
            text="start",
            font="Times New Roman",
            pos=text_pos,
            color=tex_color,
            units="pix",
            height=symbol_height,
            bold=True,
        )

        self.image_left_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.tex_left,
            elementMask=None,
            texRes=2,
            nElements=n_Elements,
            sizes=[[stim_length, stim_width]],
            xys=np.array(left_pos),
            oris=[0],
            colors=np.array(image_color),
            opacities=[1],
            contrs=[-1],
        )
        self.image_right_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.tex_right,
            elementMask=None,
            texRes=2,
            nElements=n_Elements,
            sizes=[[stim_length, stim_width]],
            xys=np.array(right_pos),
            oris=[0],
            colors=np.array(image_color),
            opacities=[1],
            contrs=[-1],
        )

        self.normal_left_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.tex_left,
            elementMask=None,
            texRes=2,
            nElements=n_Elements,
            sizes=[[stim_length, stim_width]],
            xys=np.array(left_pos),
            oris=[0],
            colors=np.array(normal_color),
            opacities=[1],
            contrs=[-1],
        )
        self.normal_right_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.tex_right,
            elementMask=None,
            texRes=2,
            nElements=n_Elements,
            sizes=[[stim_length, stim_width]],
            xys=np.array(right_pos),
            oris=[0],
            colors=np.array(normal_color),
            opacities=[1],
            contrs=[-1],
        )

    def config_response(self, response_color=[[-0.5, 0.9, 0.5]]):
        self.response_left_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.tex_left,
            elementMask=None,
            texRes=2,
            nElements=self.n_Elements,
            sizes=[[self.stim_length, self.stim_width]],
            xys=np.array(self.left_pos),
            oris=[0],
            colors=np.array(response_color),
            opacities=[1],
            contrs=[-1],
        )
        self.response_right_stimuli = visual.ElementArrayStim(
            self.win,
            units="pix",
            elementTex=self.tex_right,
            elementMask=None,
            texRes=2,
            nElements=self.n_Elements,
            sizes=[[self.stim_length, self.stim_width]],
            xys=np.array(self.right_pos),
            oris=[0],
            colors=np.array(response_color),
            opacities=[1],
            contrs=[-1],
        )


# standard AVEP paradigm


class AVEP(VisualStim):
    """Create AVEP stimuli.

    The subclass AVEP inherits from the parent class VisualStim, and duplicate attributes are no longer listed.

    author: Jieyu Wu

    Created on: 2022-12-14

    update log:
        2022-12-17 by Jieyu Wu

        2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        dot_shape: str
            The shape of the stimulus point can be set to 'circle' - circular, 'sqr' - rectangular,
            'cluster' - cluster of dots, etc.
        n_rep: int
            repetitions of stimulation.
        duty: float
            PWM of a single flicker.
        cluster_num: int
            The number of individual stimuli in cluster stimuli
        colorSpace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.
        cluster_number: int
            Number of dots in cluster of stimuli.

    Attributes
    ----------
        refresh_rate: int
            Screen refresh rate.
        stim_time: float
            Time of stimulus flicker.
        stim_color: list, shape(red, green, blue)
            The color of the stimulus block, ranging from -1.0 to 1.0.
        stim_opacities: float
            Opacity, default to opaque.
        stim_frames: int
            The number of frames included in a single trial stimulus.
        stim_oris: ndarray
            The direction of the stimulus block.
        stim_sfs: ndarray
            The spatial frequency of the stimulus block.
        stim_contrs: ndarray
            The contrast of the stimulus block.
        freqs: list, shape(fre, …)
            Stimulus block flicker frequency, length consistent with the number of stimulus blocks.
        stim_colors: list, shape(red, green, blue)
            The color configuration required for the stimulus block flashing.
        flash_stimuli:
            The configuration information required for the flashing of the stimulus block.
        stim_ary:
            Stimulus flicker sequences generated based on encoding.
        stim_dot_pos:
            The location of all stimulation points.

    Tip
    ----
    .. code-block:: python

        from psychopy import monitors
        import numpy as np
        from brainstim.framework import Experiment
        from brainstim.paradigm import AVEP,paradigm

        win = ex.get_window()

        # press q to exit paradigm interface
        n_elements, rows, columns = 32, 4, 8  # n_elements number of instructions
        stim_length, stim_width = 3, 3                               # the size of AVEP stimulation points
        tex_height = 40											# size of the AVEP instruction
        stim_color, tex_color = [0.7, 0.7, 0.7], [1, 1, 1]      # AVEP stimulus and text color
        fps = 60													# screen refresh rate
        stim_time = 1  											# stimulus duration
        stim_opacities = 1  										# stimulus contrast
        freqs = np.ones((n_elements)) * 10 							# frequency of instructions
        stim_num = 2												# number of stimulation points
        avep = AVEP(win=win,dot_shape='cluster')
        sequence = [avep.num2bin_ary(i,5) for i in range(n_elements)] # stimulus sequence
        if len(sequence) != n_elements:
            raise Exception('Incorrect spatial code amount!')
        avep.tex_height = tex_height
        avep.config_pos(n_elements=n_elements, rows=rows, columns=columns, stim_length=stim_length,
        stim_width=stim_width)
        avep.config_color(refresh_rate=fps, stim_time=stim_time, stimtype='sinusoid',
                    stim_color=stim_color,sequence=sequence,
                    stim_opacities=stim_opacities, freqs=freqs, stim_num=stim_num)

        avep.config_text(symbol_height = tex_height, tex_color=tex_color)
        avep.config_index(index_height=40)
        avep.config_response()
        bg_color = np.array([-1, -1, -1])						# background color
        display_time = 1									# Paradigm start 1s of warm duration
        index_time = 0.5										# cue length, distraction
        rest_time = 0.5										# length of rest after cueing
        response_time = 1										# online Feedback
        port_addr = None #  0xdefc								# capture host port
        nrep = 1												# number of blocks
        lsl_source_id = 'meta_online_worker'					# source id
        online = False # True									# sign of online experiments
        ex.register_paradigm('avep', paradigm, VSObject=avep, bg_color=bg_color, display_time=display_time,
            index_time=index_time, rest_time=rest_time, response_time=response_time, port_addr=port_addr,
            nrep=nrep, pdim='avep', lsl_source_id=lsl_source_id, online=online)

    """

    def __init__(
        self,
        win,
        dot_shape="circle",
        n_rep=5,
        duty=0.5,
        cluster_num=1,
        colorSpace="rgb",
        allowGUI=True,
    ):
        """Item class from VisualStim.

        Args:

        """
        self.dot_shape = dot_shape
        self.n_rep = n_rep
        if dot_shape == "cluster" and cluster_num == 1:
            self.cluster_num = 6
            dot_shape == "circle"
        elif dot_shape == "cluster":
            self.cluster_num = cluster_num
            dot_shape == "circle"
        else:
            self.cluster_num = cluster_num

        self.duty = duty
        super().__init__(win=win, colorSpace=colorSpace, allowGUI=allowGUI)

    def config_array(self, frequencies=None):
        """Config the dot array according to the code sequences.

        Parameters
        ----------
            frequencies: array
                frequencies of each target.

        """
        stim_time = self.stim_time
        stim_frames = self.stim_frames
        n_element = self.n_elements
        sequence = self.sequence
        if frequencies is None:
            frequencies = 10 * np.ones((n_element, 1))
        t = np.linspace(0, stim_time, stim_frames, endpoint=False)
        stim_ary = [[] for i in range(n_element)]
        for target_i in range(n_element):
            tar_fre = frequencies[target_i]
            avep_num = int(tar_fre * stim_time)
            fold_num = int(np.ceil(avep_num / len(sequence[target_i])))
            tar_seq = np.tile(sequence[target_i], fold_num)[0:avep_num]
            sample = (
                signal.square(
                    2 * pi * tar_fre * t,
                    duty=self.duty) + 1) / 2
            sample = sample.astype(int)
            a = np.append(0, sample)
            b = np.diff(a)
            c = np.where(b == 1)
            c = np.append(c, sample.shape[0])
            d = np.array([], "int")
            for avep_i in range(avep_num):
                d = np.append(
                    d, sample[c[avep_i]: c[avep_i + 1]] * tar_seq[avep_i])
            stim_ary[target_i] = d
        self.stim_ary = []
        for clu_i in range(self.cluster_num):
            self.stim_ary.extend(stim_ary)

    def config_dot_pos(self, offset=None):
        """Config the position of each single dot.

        Parameters
        ----------
            offset: list
                offset distance between stimulus point and target center.

        """
        if offset is None and self.stim_num == 2:
            offset = [[-20, -20], [20, -20]]
        elif offset is None and self.stim_num == 4:
            offset = [[20, 20], [-20, 20], [-20, -20], [20, -20]]
        elif offset is None and self.stim_num == 8:
            offset = [
                [20, 20],
                [0, 20],
                [-20, 20],
                [-20, 0],
                [-20, -20],
                [0, -20],
                [20, -20],
                [20, 0],
            ]
        elif len(offset) == self.stim_num:
            pass
        else:
            raise Exception("Please confirm the offset position list!")
        dot_pos = np.zeros((self.n_elements, self.stim_num, 2))
        for dot_i in range(self.stim_num):
            dot_pos[:, dot_i, :] = self.stim_pos
            dot_pos[:, dot_i, 0] = dot_pos[:, dot_i, 0] + offset[dot_i][0]
            dot_pos[:, dot_i, 1] = dot_pos[:, dot_i, 1] + offset[dot_i][1]
        if self.cluster_num == 1:
            self.stim_dot_pos = np.tile(
                dot_pos[np.newaxis, ...], (self.stim_frames, 1, 1, 1)
            )
        else:
            self.stim_dot_pos = np.zeros(
                (self.stim_frames, self.cluster_num * self.n_elements, self.stim_num, 2))
            for stim_i in range(self.stim_frames):
                for clu_i in range(self.cluster_num):
                    width_rand = random.randint(-3, 3)
                    height_rand = random.randint(-3, 3)
                    self.stim_dot_pos[
                        stim_i,
                        clu_i * self.n_elements: (clu_i + 1) * self.n_elements,
                        :,
                        0,
                    ] = (
                        dot_pos[..., 0] + width_rand
                    )
                    self.stim_dot_pos[
                        stim_i,
                        clu_i * self.n_elements: (clu_i + 1) * self.n_elements,
                        :,
                        1,
                    ] = (
                        dot_pos[..., 1] + height_rand
                    )

    def config_dot_color(self):
        """Config color array according to dot array."""
        stim_num = self.stim_num
        stim_ary = self.stim_ary
        stim_colors = np.zeros(
            (self.stim_frames, self.n_elements * self.cluster_num, stim_num, 3)
        )
        for tar_i in range(self.n_elements * self.cluster_num):
            for frame_i in range(self.stim_frames):
                dot_type = stim_ary[tar_i][frame_i]
                stim_colors[frame_i, tar_i, :, :] = wave_new(
                    stim_num=stim_num, type=dot_type
                )
        self.stim_colors = stim_colors

    def config_color(
            self,
            refresh_rate,
            stim_time,
            stim_color,
            sequence,
            stim_opacities=1,
            **kwargs):
        """Set AVEP paradigm interface parameters, including screen refresh rate, stimulus time, and stimulus color.

        Parameters
        ----------
            refresh_rate: int
                Refresh rate of screen.
            stim_time: float
                Time of each stimulus.
            stim_color: int
                The color of the stimulus point.
            sequence: list
                The encoding sequence that stimulates flickering, with a length consistent with
                the number of instructions.
            stim_opacities: float
                Opacities of each stimulus, default to opaque.
            freqs: list, shape(fre, …)
                The flicker frequency of the stimulus point, with length consistent with the number of instructions.
            stim_num: int
                The number of stimulus points around characters.

        Raises
        ----------
            Exception: Inconsistent frames and color matrices

        """

        # initialize extra inputs
        all_shapes = [
            "sin",
            "sqr",
            "saw",
            "tri",
            "sinXsin",
            "sqrXsqr",
            "circle",
            "gauss",
            "cross",
        ]
        self.refresh_rate = refresh_rate
        self.stim_time = stim_time
        self.stim_color = stim_color
        self.stim_opacities = stim_opacities
        self.stim_frames = int(stim_time * self.refresh_rate)
        self.sequence = sequence

        if refresh_rate == 0:
            self.refresh_rate = np.floor(
                self.win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20)
            )

        self.stim_oris = np.zeros((self.n_elements,))  # orientation
        self.stim_sfs = np.zeros((self.n_elements,))  # spatial frequency
        self.stim_contrs = np.ones((self.n_elements,))  # contrast

        # check extra inputs
        if "stim_oris" in kwargs.keys():
            self.stim_oris = kwargs["stim_oris"]
        if "stim_sfs" in kwargs.keys():
            self.stim_sfs = kwargs["stim_sfs"]
        if "stim_contrs" in kwargs.keys():
            self.stim_contrs = kwargs["stim_contrs"]
        if "freqs" in kwargs.keys():
            self.freqs = kwargs["freqs"]
        if "phases" in kwargs.keys():
            self.phases = kwargs["phases"]
        if "stim_num" in kwargs.keys():
            self.stim_num = kwargs["stim_num"]
        # config the location of each dot
        self.config_dot_pos()
        # create the coding array according to the input spatial codes
        self.config_array(frequencies=self.freqs)
        # generate the color array according to coding array of each stimulus
        self.config_dot_color()
        # the dot number equal to number of targets multiplied by the number of stimuli of avep
        # and the number of cluster dots
        all_dot_num = self.n_elements * self.stim_num * self.cluster_num
        stim_colors = np.concatenate(
            [self.stim_colors[:, :, i, :] for i in range(self.stim_num)], axis=1
        )
        stim_dot_pos = np.concatenate(
            [self.stim_dot_pos[:, :, i, :] for i in range(self.stim_num)], axis=1
        )
        stim_size = np.concatenate([self.stim_sizes for i in range(
            self.stim_num * self.cluster_num)], axis=0)
        stim_oris = np.concatenate([self.stim_oris for i in range(
            self.stim_num * self.cluster_num)], axis=0)
        stim_sfs = np.concatenate([self.stim_sfs for i in range(
            self.stim_num * self.cluster_num)], axis=0)
        stim_contrs = np.concatenate(
            [self.stim_contrs for i in range(self.stim_num * self.cluster_num)], axis=0
        )
        if self.dot_shape == "cluster":
            dot_shape = "circle"
        elif self.dot_shape == "square":
            dot_shape = None
        elif self.dot_shape in all_shapes:
            dot_shape = self.dot_shape
        else:
            raise Exception("Please input the correct shape!")

        incorrect_frame = stim_colors.shape[0] != self.stim_frames
        incorrect_number = stim_colors.shape[1] != all_dot_num
        if incorrect_frame or incorrect_number:
            raise Exception("Incorrect color matrix or flash frames!")
        # add flashing targets onto interface
        self.flash_stimuli = []
        for sf in range(self.stim_frames):
            self.flash_stimuli.append(
                visual.ElementArrayStim(
                    win=self.win,
                    units="pix",
                    nElements=all_dot_num,
                    sizes=stim_size,
                    xys=stim_dot_pos[sf, ...],
                    colors=stim_colors[sf, ...],
                    opacities=self.stim_opacities,
                    oris=stim_oris,
                    sfs=stim_sfs,
                    contrs=stim_contrs,
                    elementTex=np.ones((64, 64)),
                    elementMask=dot_shape,
                    texRes=48,
                )
            )

    def num2bin_ary(self, num, n_elements, type="0-1"):
        """Converts a decimal number to a binary sequence of specified bit.
        The byte-codes of the binary sequence are 1 and 2

        author: Jieyu Wu

        Created on: 2022-12-16

        update log:
            2023-3-27 by Shihang Yu

            2023-12-09 by Simiao Li <lsm_sim@tju.edu.cn> Add code annotation

        Parameters
        ----------
            num : int
                A decimal number.
            n_elements : int
                Num of stimulus.
            type : int
                if type is '0-1',convert each '0' to '1-2' and each '1' to '2-1'.
                else convert each '0' to '1' and each '1' to '2'.

        Returns
        -------
            bin_ary2: list
                (stim_num, 3)

        """
        bit = int(math.ceil(math.log(n_elements) / math.log(2)))
        bin_ary = np.zeros(bit, "int")
        quo = num
        i = -1
        while quo != 0:
            (quo, mod) = divmod(quo, 2)
            bin_ary[i] = mod
            i -= 1
        if type == "0-1":
            bin_ary2 = np.zeros(bit * 2, "int")
            elements = np.array([[0, 1], [1, 0]])
            for j in range(bit):
                bin_ary2[j * 2: (j + 1) * 2] = elements[int(bin_ary[j])]
        else:
            bin_ary2 = bin_ary

        return list(bin_ary2 + 1)


# standard SSaVEP paradigm


class SSAVEP(VisualStim):
    """
    Create SSAVEP stimuli.

    The subclass SSVEP is inherited from the parent class VisualStim, and the repeated attributes are no longer listed.

    author: Jieyu Wu

    Created on: 2023-09-11

    update log:
        2023-12-09 by Lixia Lin <1582063370@qq.com> Add code annotation

    Parameters
    ----------
        win:
            The window object.
        n_elements: int
            The number of unique stimuli.
        n_members: int
            The number of sub-stimuli in an individual command.
        colorspace: str
            The color space, default to rgb.
        allowGUI: bool
            Defaults to True, which allows frame-by-frame drawing and key-exit.

    Attributes
    ----------
        refresh_rate: int
            Screen refresh rate.
        stim_time: float
            Stimulate the time of flicker.
        stim_color: list, shape(red, green, blue)
            The color of the stimulus block was between-1.0 and 1.0.
        stim_opacities: float
            Opacity, the default opacity.
        stim_frames: int
            The number of frames contained in a single trial stimulus.
        stim_oris: ndarray
            The direction of the stimulus block.
        stim_sfs: ndarray
            The spatial frequency of the stimulus block.
        stim_contrs: ndarray
            Contrast of the stimulator block.
        freqs: list, shape(fre, …)
            The blinking frequency and length of the stimulus block are consistent
            with the number of stimulus blocks.
        phases: list, shape(phase, …)
            The stimulus block flashed phase, and the length was consistent with
            the number of stimulus blocks.
        stim_colors: list, shape(red, green, blue)
            The color configuration required for the flicker of the stimulus block.
        flash_stimuli:
            The configuration information required for the stimulus block flicker.

    Tip
    ----
    .. code-block:: python
       :caption: An example of using SSVEP Paradigm.

        from psychopy import monitors
        import numpy as np
        from brainstim.framework import Experiment
        from brainstim.paradigm import SSAVEP,paradigm

        # ex:Examples in the above, no longer repeat
        win = ex.get_window()

        # q:Quit paradigm interface
        n_elements, rows, columns = 20, 4, 5
        stim_length, stim_width = 150, 150
        stim_color, tex_color = [1,1,1], [1,1,1]
        fps = 120                  # screen refresh rate
        stim_time = 2              # stimulation duration
        stim_opacities = 1         # stimulation contrast
        freqs = np.arange(8, 16, 0.4) # the frequency of the instruction
        phases = np.array([i*0.35%2 for i in range(n_elements)]) # the phase of the instruction
        basic_ssvep = SSVEP(win=win)
        basic_ssvep.config_pos(n_elements=n_elements, rows=rows, columns=columns,
        stim_length=stim_length, stim_width=stim_width)
        basic_ssvep.config_text(tex_color=tex_color)
        basic_ssvep.config_color(refresh_rate=fps, stim_time=stim_time, stimtype='si
        nusoid', stim_color=stim_color, stim_opacities=stim_opacities, freqs=freqs,
        phases=phases)
        basic_ssvep.config_index()
        basic_ssvep.config_response()
        bg_color = np.array([-1, -1, -1])     # background color
        display_time = 1
        index_time = 0.5
        rest_time = 0.5
        response_time = 1
        port_addr = None           # acquisition host port
        nrep = 1
        lsl_source_id = None
        online = False
        ex.register_paradigm('basic SSVEP', paradigm, VSObject=basic_ssvep, bg_color
        =bg_color, display_time=display_time, index_time=index_time, rest_time=rest
        _time, response_time=response_time, port_addr=port_addr, nrep=nrep, pdim='s
        svep', lsl_source_id=lsl_source_id, online=online)

    """

    def __init__(
        self, win, n_elements=20, n_members=8, colorSpace="rgb", allowGUI=True
    ):
        self.n_members = n_members
        self.n_elements = n_elements
        self.n_groups = self.n_members * self.n_elements
        super().__init__(win, colorSpace, allowGUI)

    def config_member_pos(
        self,
        win,
        radius=0.1,
        angles=[0],
        outter_deg=4,
        inner_deg=1.5,
        tex_pix=128,
        sep_line_pix=16,
    ):
        """
        Config color of stimuli.

        Parameters
        ----------
            win: psychopy.visual.Window
                window this shape is being drawn to.
            radius: float
                related to sizes of stimulus.
            angles: list of float
                initial rotation angle of each sub-stimulus.
            outter_deg: float
                the ratio determining the size of two circles, used in self.generate_octants.
            inner_deg: float
                the ratio determining the size of two circles, used in self.generate_octants.
            tex_pix: int
                size of sub-stimulus, used in self.generate_octants

        """
        win_size = np.array(win.size)
        lpad, rpad = int(0.15 * win_size[1]), int(0.15 * win_size[1])
        upad, dpad = int(0.1 * win_size[1]), int(0.1 * win_size[1])
        x_stride = (win_size[0] - lpad - rpad) // (self.columns - 1)
        y_stride = (win_size[1] - upad - dpad) // (self.rows - 1)
        positions = np.array(
            [
                (
                    (lpad + (i % self.columns) * x_stride - win_size[0] / 2)
                    / win_size[1],
                    (win_size[1] / 2 - upad - (i // self.columns) * y_stride)
                    / win_size[1],
                )
                for i in range(self.n_elements)
            ]
        )
        self.positions_rad = positions
        self.stim_pos = self.positions_rad
        self.element_mask = np.zeros(
            (self.n_groups, self.n_members), dtype=np.bool)
        self.radius = radius
        self.angles = angles
        self.angles = np.tile(
            np.reshape(
                self.angles, (-1, 1)), (1, self.n_members))
        self.stim_pos = np.array(self.stim_pos)
        self.positions = np.tile(positions, (1, self.n_members))
        self.member_angles = np.append(
            360 / self.n_members * np.arange(1, self.n_members), 0
        )
        # 计算每个圆环的位置
        oris = self.angles + self.member_angles.reshape((1, -1))
        oris = np.reshape(oris, (-1))
        self.oris = oris
        thetas = np.radians(oris)
        rotate_mat = np.array(
            [[np.cos(thetas), np.sin(thetas)], [-np.sin(thetas), np.cos(thetas)]]
        )
        self.member_positions = np.tensordot(
            rotate_mat, np.array([-0.5, 0.5]) * self.radius, axes=((1), (0))
        ).T
        self.member_positions = np.reshape(
            self.member_positions, (self.n_elements, -1))
        xys = self.positions + self.member_positions
        xys = np.reshape(xys, (-1, 2))
        self.element_pos = xys
        self.outter_deg = outter_deg
        self.inner_deg = inner_deg
        self.tex_pix = tex_pix
        self.sep_line_pix = sep_line_pix

    def config_stim(
        self,
        win,
        sizes=[[0.1, 0.1]],
        stim_color=[[1.0, 1.0, 1.0]],
        stim_opacities=[1],
        member_degree=None,
    ):
        """
        Config color of stimuli.

        Parameters
        ----------
            win: psychopy.visual.Window
                window this shape is being drawn to.
            sizes: list of float
                sizes of the state stimuli.
            stim_color: list of float
                rgb value of the state stimuli.
            stim_opacities: list of float
                opacities of the state stimuli.
            member_degree: list of float
                rotation angle of each sub-stimulus

        """
        self.generate_octants(
            win,
            outter_deg=self.outter_deg,
            inner_deg=self.inner_deg,
            member_degree=member_degree,
        )
        self.elementTex = "adaptive_octants.png"
        self.stim_oris = np.zeros((self.n_elements,))  # orientation
        self.stim_sfs = np.zeros((self.n_elements,))  # spatial frequency
        self.stim_contrs = [1]  # contrast
        self.stim_opacities = stim_opacities
        colors = np.tile(stim_color, (1, self.n_groups, 1))

        self.state_stim = self.create_elements(
            win,
            units="height",
            elementTex=self.elementTex,
            elementMask=None,
            nElements=self.n_groups,
            frames=1,
            sizes=sizes,
            xys=self.element_pos,
            oris=self.oris,
            colors=colors,
            opacities=[1],
            contrs=[1],
            texRes=2,
        )

    def config_ring(
        self, win, sizes=[[0.3, 0.3]], ring_colors=[1, 1, 1], opacities=[1.0]
    ):
        """
        Config color of rings around the stimuli.

        Parameters
        ----------
            win: psychopy.visual.Window
                window this shape is being drawn to.
            sizes: list of float
                sizes of each ring.
            ring_colors: list of float
                rgb value of rings.
            opacities: list of float
                opacities of center target.

        """
        _TEX = op.join(
            op.abspath(
                op.dirname(
                    op.abspath(__file__))),
            "textures",
            "ring.png")

        sizes = sizes
        ring_colors1 = np.tile(ring_colors, (1, self.n_elements, 1))
        self.ring = self.create_elements(
            win,
            units="height",
            elementTex=_TEX,
            elementMask=None,
            nElements=self.n_elements,
            frames=1,
            sizes=sizes,
            xys=self.positions_rad,
            colors=ring_colors1,
            opacities=opacities,
            contrs=[1],
            texRes=2,
        )

    def config_target(
        self, win, sizes=[[0.2, 0.2]], target_colors=[1, 0, 0], opacities=[1.0]
    ):
        """
        Config color of targets at the center of each stimulus.

        Parameters
        ----------
            win: psychopy.visual.Window
                window this shape is being drawn to.
            sizes: list of float
                sizes of each center target.
            target_colors: list of float
                rgb value of center targets.
            opacities: list of float
                opacities of center targets.

        """
        _TEX = op.join(
            op.abspath(
                op.dirname(
                    op.abspath(__file__))),
            "textures",
            "centroid.png")
        target_colors1 = np.tile(target_colors, (1, self.n_elements, 1))
        self.center_target = self.create_elements(
            win,
            units="height",
            elementTex=_TEX,
            elementMask=None,
            nElements=self.n_elements,
            frames=1,
            sizes=sizes,
            xys=self.positions_rad,
            oris=[45],
            colors=target_colors1,
            opacities=opacities,
            contrs=[1],
            texRes=2,
        )

    def config_flash_array(
        self,
        refresh_rate=60,
        freqs=[15],
        phases=[0],
        codes=[[0], [1], [2], [3]],
        stim_time_member=0.5,
        stim_color=[1, 1, 1],
        stimtype="sinusoid",
    ):
        """
        Config flash sequence array of stimuli.

        Parameters
        ----------
            refresh_rate: int or float
                Refresh rate of screen.
            freqs: list of float
                Frequencies of each stimulus.
            phases: list of float
                Phases of each stimulus.
            codes: list of list
                code sequences of each stimulus.
            stim_time_member: float
                Time of each sub-stimulus.
            stim_color: list of float
                Maximum rgb value during stimuli flicker.
            stimtype: str
                flashing mode of stimuli.

        """
        self.codes = np.array(codes)
        self.freqs = np.array(freqs)
        self.freqs = np.reshape(
            np.tile(np.reshape(self.freqs, (-1, 1)), (1, self.n_members)),
            (self.freqs.size * self.n_members, 1),
        )
        self.phases = np.array(phases)
        self.phases = np.reshape(
            np.tile(np.reshape(self.phases, (-1, 1)), (1, self.n_members)),
            (self.phases.size * self.n_members, 1),
        )
        self.refresh_rate = refresh_rate
        self.stim_frames_member = int(stim_time_member * self.refresh_rate)
        self.stim_time_member = stim_time_member
        self.stimtype = stimtype
        if stimtype == "sinusoid":
            self.stim_colors_member = (
                sinusoidal_sample(
                    freqs=self.freqs,
                    phases=self.phases,
                    srate=self.refresh_rate,
                    frames=self.stim_frames_member,
                    stim_color=stim_color,
                )
                - 1
            )
        self.n_sequence = np.shape(self.codes)[1]
        self.stim_time = self.stim_time_member * self.n_sequence
        self.stim_frames = self.stim_frames_member * self.n_sequence
        self.stim_colors1 = np.ones(
            (self.stim_frames_member, self.n_groups, self.n_sequence, 3)
        )
        for tar_idx in range(self.n_elements):
            tar_codes = self.codes[tar_idx]
            for seq_idx in range(self.n_sequence):
                for seq_group_idx in range(len(tar_codes[seq_idx])):
                    self.stim_colors1[:,
                                      tar_idx * self.n_members + tar_codes[seq_idx][seq_group_idx],
                                      seq_idx,
                                      :,
                                      ] = self.stim_colors_member[:,
                                                                  tar_idx * self.n_members + tar_codes[seq_idx][seq_group_idx],
                                                                  :,
                                                                  ]
        self.stim_colors = np.concatenate(
            [self.stim_colors1[:, :, i, :] for i in range(self.n_sequence)], axis=0
        )

    def config_color(
        self,
        win,
        refresh_rate=60,
        freqs=[15],
        phases=[0],
        codes=[[0], [1], [2], [3]],
        stim_time_member=0.5,
        stim_color=[1.0, 1.0, 1.0],
        stimtype="sinusoid",
        sizes=[0.1, 0.1],
    ):
        """
        Config color of stimuli.

        Parameters
        ----------
            refresh_rate: int or float
                Refresh rate of screen.
            freqs: list of float
                Frequencies of each stimulus.
            phases: list of float
                Phases of each stimulus.
            codes: list of list
                code sequences of each stimulus.
            stim_time_member: float
                Time of each sub-stimulus.
            stim_color: list of float
                Maximum rgb value during stimuli flicker.
            stimtype: str
                flashing mode of stimuli .
            sizes: list of float
                sizes of each sub-stimulus.

        """
        self.config_flash_array(
            refresh_rate,
            freqs,
            phases,
            codes,
            stim_time_member,
            stim_color,
            stimtype)
        self.flash_stimuli = self.create_elements(
            win,
            units="height",
            elementTex=self.elementTex,
            elementMask=None,
            nElements=self.n_groups,
            frames=self.stim_frames,
            sizes=sizes,
            xys=self.element_pos,
            oris=self.oris,
            colors=self.stim_colors,
            opacities=self.stim_opacities,
            contrs=self.stim_contrs,
            texRes=2,
        )

    def generate_octants(
            self,
            win,
            outter_deg=4,
            inner_deg=2,
            member_degree=None):
        """
        Generate the sub-stimulus and save the .png file.

        Parameters
        ----------
            win: psychopy.visual.Window
                window this shape is being drawn to.
            radius: float
                related to sizes of stimulus.
            angles: list of float
                initial rotation angle of each sub-stimulus.
            outter_deg: float
                the ratio determining the size of two circles, used in self.generate_octants.
            inner_deg: float
                the ratio determining the size of two circles, used in self.generate_octants.
            member_degree: list of float
                rotation angle of differen sub-stimuli in a single stimulus.

        """
        if member_degree is None:
            member_degree = self.member_angles[0]
        win_size = win.size
        win_size = [1600, 900]
        win.color = [-1, -1, -1]
        radius = self.tex_pix / win_size[1]
        sep_line_height = self.sep_line_pix / win_size[1]
        ratio = np.tan(np.radians(inner_deg)) / np.tan(np.radians(outter_deg))
        edges = 256
        outter_circle = visual.Circle(
            win,
            units="height",
            radius=radius,
            edges=edges,
            fillColor="white",
            lineColor="white",
        )
        inner_circle = visual.Circle(
            win,
            units="height",
            radius=radius * ratio,
            edges=edges,
            fillColor="black",
            lineColor="black",
        )
        h_line = visual.Rect(
            win,
            units="height",
            size=(win_size[0] / win_size[1], sep_line_height),
            fillColor="black",
            lineColor=None,
            ori=0,
        )
        v_line = visual.Rect(
            win,
            units="height",
            size=(win_size[0] / win_size[1], sep_line_height),
            fillColor="black",
            lineColor=None,
            ori=90,
        )
        diag_line1 = visual.Rect(
            win,
            units="height",
            size=(win_size[0] / win_size[1], sep_line_height),
            fillColor="black",
            lineColor=None,
            ori=90 - member_degree + 0.001,
        )
        diag_line2 = visual.Rect(
            win,
            units="height",
            size=(win_size[0] / win_size[1], sep_line_height),
            fillColor="black",
            lineColor=None,
            ori=-90 + member_degree - 0.001,
        )
        semi_circle1 = SemiCircle(
            win,
            units="height",
            radius=radius * 1.2,
            edges=edges,
            fillColor="black",
            lineColor="black",
            ori=180 - member_degree,
        )
        semi_circle2 = SemiCircle(
            win,
            units="height",
            radius=radius * 1.2,
            edges=edges,
            fillColor="black",
            lineColor="black",
            ori=0,
        )
        stims = [
            outter_circle,
            inner_circle,
            h_line,
            v_line,
            diag_line1,
            diag_line2,
            semi_circle1,
            semi_circle2,
        ]
        # stims = [
        #     outter_circle, inner_circle
        # ]
        rect = [-2 * radius * win_size[1] / win_size[0], 0, 0, -2 * radius]
        screenshot = visual.BufferImageStim(
            win, stim=stims, buffer="back", rect=rect)
        image = Image.fromarray(np.array(screenshot.image), mode="RGB")
        image.putalpha(image.convert("L"))
        image.save("adaptive_octants.png")
        win.clearBuffer()

    def create_elements(
        self,
        win,
        units="pix",
        elementTex=None,
        elementMask=None,
        nElements=1,
        frames=1,
        sizes=[[0.1, 0.1]],
        xys=[[0, 0]],
        oris=[0],
        colors=[[1, 1, 1]],
        contrs=[1],
        opacities=[1],
        texRes=48,
    ):
        """
        create the specific elements.

        Parameters
        ----------
            win: psychopy.visual.Window
                window this shape is being drawn to.
            units: str
                units to use when drawing.
            elementTex: object
                texture data of the elements.
            nElements: int
                number of the elements.
            frames: int
                number of frames drawn.
            sizes: list of float
                size of the elements.
            xys: list of float
                position of the elements.
            oris: list of float
                rotation angle of the elements.
            colors: list of float
                colors of the elements.
            contrs: list of float
                contrast ratio of the elements.
            opacities: list of float
                opacities ratio of the elements.
            texRes: int
                the resolution of the texture

        """
        sizes = (np.repeat(sizes, nElements, axis=0)
                 if len(sizes) == 1 else np.array(sizes))
        xys = np.repeat(xys, nElements, axis=0) if len(
            xys) == 1 else np.array(xys)
        oris = np.repeat(oris, nElements, axis=0) if len(
            oris) == 1 else np.array(oris)

        contrs = (
            np.repeat(contrs, nElements, axis=0)
            if len(contrs) == 1
            else np.array(contrs)
        )
        opacities = (
            np.repeat(opacities, nElements, axis=0)
            if len(opacities) == 1
            else np.array(opacities)
        )
        stim = []
        for frame_i in range(frames):
            stim.append(
                visual.ElementArrayStim(
                    win,
                    units=units,
                    elementTex=elementTex,
                    elementMask=elementMask,
                    texRes=texRes,
                    nElements=nElements,
                    sizes=sizes,
                    xys=xys,
                    oris=oris,
                    colors=colors[frame_i, ...],
                    opacities=opacities,
                    contrs=contrs,
                )
            )

        return stim


class GetPlabel_MyTherad:
    """
    Open the sub-thread to obtain the online feedback label,
    which is used in the ' con-ssvep ' paradigm. In the traditional
    BCI online experiment, the feedback result is blocked after the
    single trial stimulation, and then the next trial stimulation is started.
    However, the continuous control paradigm does not need to wait for the online
    result, so the sub-thread is opened to receive the online feedback result.

    author: Wei Zhao

    Created on: 2022-07-30

    update log:
        2022-08-10 by Wei Zhao

        2023-12-09 by Lixia Lin <1582063370@qq.com> Add code annotation

    Parameters
    ----------
        inlet:
            Stream data online.

    Attributes
    ----------
        inlet:
            pylsl: The data flow realizes the communication between the online
            processing program and the stimulus presentation program.
        _exit:
            Make a thread wait for the notification of other threads.
        online_text_pos: ndarray
            The corresponding position of online prediction results in Speller.
        online_symbol_text:
            The corresponding letter in Speller for online prediction results.
        samples: list, shape(label)
            Online processing of predictive labels passed to stimulus programs.
        predict_id: int
            Online prediction labels.

    Tip
    ----
    .. code-block:: python
       :caption: An example of Opening the sub-thread to receive online feedback results

        MyTherad = GetPlabel_MyTherad(inlet)
        MyTherad.feedbackThread()
        MyTherad.stop_feedbackThread()

    """

    def __init__(self, inlet):
        self.inlet = inlet
        self._exit = threading.Event()

    def feedbackThread(self):
        """Start the thread."""
        self._t_loop = threading.Thread(
            target=self._inner_loop, name="get_predict_id_loop"
        )
        self._t_loop.start()

    def _inner_loop(self):
        """The inner loop in the thread."""
        self._exit.clear()
        global online_text_pos, online_symbol_text
        online_text_pos = copy(self.res_text_pos)
        online_symbol_text = copy(self.symbol_text)
        while not self._exit.is_set():
            try:
                samples, _ = self.inlet.pull_sample()
                if samples:
                    # online predict id
                    predict_id = int(samples[0]) - 1
                    online_text_pos = (
                        online_text_pos[0] + self.symbol_height / 3,
                        online_text_pos[1],
                    )
                    online_symbol_text = online_symbol_text + \
                        self.symbols[predict_id]
            except Exception:
                pass

    def stop_feedbackThread(self):
        """Stop the thread."""
        self._exit.set()
        self._t_loop.join()


# basic experiment control

# 单个页面的P300刺激对象

class SmartHomeP300(VisualStim):
    """
    智能家居 P300 页面类。

    这个类直接继承 VisualStim，而不是继承原来的 P300。

    原因：
    1. 原 P300 更偏向标准字符矩阵；
    2. 我们的系统有 4 个不同页面；
    3. 不同页面的行列数不同：
        main : 3 x 3
        ac   : 3 x 3
        phone: 5 x 3
        tv   : 5 x 3
    4. 不同页面有不同的 target trigger 偏移量；
    5. 所以我们重新定义一个更适合智能家居的 P300 页面类。

    这个类只负责“单个页面”的显示、布局、闪烁序列和 trigger 映射。
    连续采集 4 个页面的逻辑放在 paradigm(..., pdim="smart_home_p300") 中。
    """

    def __init__(self, win, page_name, page_config, colorSpace="rgb", allowGUI=True):
        """
        初始化一个智能家居 P300 页面。

        参数
        ----
        win : psychopy.visual.Window
            PsychoPy 显示窗口，由 MetaBCI Experiment 创建。

        page_name : str
            页面名称，例如：
                "main"
                "phone"
                "tv"
                "ac"

        page_config : dict
            页面配置，包含布局、trigger 编码、页面描述等信息。

        colorSpace : str
            颜色空间，默认使用 MetaBCI 常用的 "rgb"。

        allowGUI : bool
            是否允许 PsychoPy GUI。
        """

        # 调用 VisualStim 的初始化函数
        super().__init__(win=win, colorSpace=colorSpace, allowGUI=allowGUI)

        # 页面名称，例如 main / phone / tv / ac
        self.page_name = page_name

        # 保存页面完整配置，后续会写入 page_config.json
        self.page_config = page_config

        # 页面布局，二维列表
        # 例如 main 页面是 3 x 3
        self.layout = page_config["layout"]
        self.icon_layout = page_config.get("icon_layout", None)
        self.icon_base_dir = page_config.get("icon_base_dir", None)

        # 页面行数和列数
        self.rows = int(page_config.get("rows", len(self.layout)))
        self.columns = int(page_config.get("columns", len(self.layout[0])))

        # 页面元素总数
        self.n_elements = self.rows * self.columns

        # 页面描述，用于提示文字和日志
        self.description = page_config.get("description", page_name)

        # target trigger 偏移量
        # 例如：
        # main  offset=100，所以 target 0-8 对应 100-108
        # ac    offset=200，所以 target 0-8 对应 200-208
        # phone offset=300，所以 target 0-14 对应 300-314
        # tv    offset=400，所以 target 0-14 对应 400-414
        self.target_offset = int(page_config.get("target_offset", 0))

        # 当前页面允许作为目标的 target id
        # 默认是 0 到 n_elements-1
        self.target_ids = page_config.get("target_ids", list(range(self.n_elements)))

        # 页面开始和结束 trigger
        # 用于标记当前 EEG 数据属于哪个页面
        self.page_start_code = page_config.get("page_start_code", None)
        self.page_end_code = page_config.get("page_end_code", None)

        # row-major 顺序的人类可读符号
        # 例如：
        # layout = [
        #   ["Food", "Water", "Toilet"],
        #   ["Sleep", "Light", "Phone"],
        #   ["TV", "AC", "SOS"],
        # ]
        # symbols_row_major = [
        #   "Food", "Water", "Toilet",
        #   "Sleep", "Light", "Phone",
        #   "TV", "AC", "SOS"
        # ]
        self.symbols_row_major = [
            str(self.layout[row][col])
            for row in range(self.rows)
            for col in range(self.columns)
        ]

        # MetaBCI 的 config_pos() 内部是 column-major 排列位置。
        # 也就是说，它的位置顺序更接近：
        #   第 1 列从上到下
        #   第 2 列从上到下
        #   第 3 列从上到下
        #
        # 所以这里要把符号也转换成 column-major，
        # 保证文字显示的位置和实际位置一致。
        self.symbols_by_position = [
            str(self.layout[row][col])
            for col in range(self.columns)
            for row in range(self.rows)
        ]
        # 加图标顺序转换
        self.icon_paths_by_position = None
        if self.icon_layout is not None:
            self.icon_paths_by_position = [
                self.icon_layout[row][col]
                for col in range(self.columns)
                for row in range(self.rows)
            ]

        self.icon_stimuli = []
        self.icon_valid_mask = [False] * self.n_elements

        # 保存 config_color 的参数。
        # 后面每个 trial 前可以重新随机生成行列闪烁顺序。
        self._color_params = None



    def row_major_to_position_index(self, target_id):
        """
        将 row-major target_id 转换为 MetaBCI column-major 位置索引。

        为什么需要这个函数？
        ----------------
        我们习惯用 row-major 编号：
            0 1 2
            3 4 5
            6 7 8

        但是 MetaBCI 的 config_pos() 生成位置时是 column-major：
            0 3 6
            1 4 7
            2 5 8

        因此，在设置目标提示箭头位置时，需要做一次转换。
        """

        row = int(target_id) // self.columns
        col = int(target_id) % self.columns

        # column-major index
        return col * self.rows + row

    def get_target_symbol(self, target_id):
        """
        根据 target_id 返回当前目标对应的文字/符号。
        """

        row = int(target_id) // self.columns
        col = int(target_id) % self.columns

        return str(self.layout[row][col])

    def get_target_code(self, target_id):
        """
        根据 target_id 计算 target trigger 编码。

        例如 main 页面：
            target_offset = 100
            target_id = 3
            target_code = 103
        """

        return int(self.target_offset + int(target_id))

    # 判断当前闪烁的行 / 列是否包含目标
    def is_target_flash(self, target_id, flash_code):
        row = int(target_id) // self.columns
        col = int(target_id) % self.columns

        target_col_code = col + 1
        target_row_code = self.columns + row + 1

        return int(flash_code) in [target_row_code, target_col_code]

    def _resolve_icon_path(self, icon_path):
        if icon_path is None:
            return None

        icon_path = str(icon_path).strip()
        if icon_path == "":
            return None

        icon_path_obj = Path(icon_path)
        candidates = []

        if icon_path_obj.is_absolute():
            candidates.append(icon_path_obj)
        else:
            if self.icon_base_dir:
                candidates.append(Path(self.icon_base_dir) / icon_path_obj)
            candidates.append(Path.cwd() / icon_path_obj)

        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        return None

    def config_icons(self, icon_scale=0.58):
        self.icon_stimuli = [None] * self.n_elements
        self.icon_valid_mask = [False] * self.n_elements

        if not self.icon_paths_by_position:
            return

        icon_size = (
            self.stim_length * icon_scale,
            self.stim_width * icon_scale,
        )

        for idx, icon_path in enumerate(self.icon_paths_by_position):
            resolved = self._resolve_icon_path(icon_path)

            if resolved is None:
                if icon_path not in [None, ""]:
                    print("[SmartHomeP300] icon not found, fallback to text:", icon_path)
                continue

            self.icon_stimuli[idx] = visual.ImageStim(
                win=self.win,
                image=str(resolved),
                pos=self.stim_pos[idx],
                size=icon_size,
                units="pix",
                interpolate=False,
                autoLog=False,
            )

            self.icon_valid_mask[idx] = True

    def draw_symbols_or_icons(self):
        for idx in range(self.n_elements):
            if (
                    idx < len(self.icon_valid_mask)
                    and self.icon_valid_mask[idx]
                    and self.icon_stimuli[idx] is not None
            ):
                self.icon_stimuli[idx].draw()
            else:
                # self.text_stimuli[idx].draw()
                symbol = ""
                if idx < len(self.symbols_by_position):
                    symbol = str(self.symbols_by_position[idx]).strip()

                if symbol:
                    self.text_stimuli[idx].draw()

    def config_page(
        self,
        stim_length=220,
        stim_width=145,
        symbol_height=34,
        tex_color=(1, 1, 1),
        refresh_rate=60,
        stim_duration=0.10,
        stim_ISI=0.075,
        stim_round=5,
        normal_color=(-0.35, -0.35, -0.35),
        flash_color=(1, 1, 1),
        stim_opacity=0.65,
        index_height=42,
        response_bg_color=(0, 0, 0),
        font="Microsoft YaHei",
        icon_scale=0.58,
    ):
        """
        配置当前页面的所有视觉刺激。

        这个函数相当于一个总配置入口，依次配置：
        1. 元素位置；
        2. 元素文字；
        3. 行列闪烁颜色；
        4. 目标提示箭头；
        5. 在线反馈区域。
        """

        # 配置每个元素的位置和大小
        self.config_pos(
            n_elements=self.n_elements,
            rows=self.rows,
            columns=self.columns,
            stim_length=stim_length,
            stim_width=stim_width,
        )

        # 配置每个元素显示的文字
        # 注意这里传入的是 symbols_by_position，而不是 symbols_row_major
        self.config_text(
            symbols=self.symbols_by_position,
            symbol_height=symbol_height,
            tex_color=tex_color,
        )

        # 设置字体
        # 中文建议用 Microsoft YaHei；
        # 如果后续用英文，也可以换成 Arial。
        for text_stimulus in self.text_stimuli:
            text_stimulus.font = font

        self.config_icons(icon_scale=icon_scale)

        # 配置 P300 行列闪烁序列
        '''
        order_index：保存每一轮中行/列闪烁的 trigger 顺序。
        roworcol_label：标记哪些帧是一个新 flash 的开始。只有这些帧需要发 trigger。
        flash_stimuli：保存每一帧应该显示什么颜色的刺激矩阵。
        stim_frames：一轮行列闪烁总帧数。
        stim_round：一个 trial 中重复几轮。
        '''
        self.config_color(
            refresh_rate=refresh_rate,
            stim_duration=stim_duration,
            stim_ISI=stim_ISI,
            stim_round=stim_round,
            normal_color=normal_color,
            flash_color=flash_color,
            stim_opacity=stim_opacity,
        )

        # 配置目标提示箭头
        self.config_index(index_height=index_height)

        # 配置在线反馈区域
        # 第一版采集校准时 online=False，可以暂时不用。
        self.config_response(bg_color=response_bg_color)

    def config_color(
        self,
        refresh_rate=60,
        stim_duration=0.10,
        stim_ISI=0.075,
        stim_round=5,
        normal_color=(-0.35, -0.35, -0.35),
        flash_color=(1, 1, 1),
        stim_opacity=0.65,
    ):
        """
        生成当前页面的 P300 行列闪烁序列。

        这个函数是 SmartHomeP300 的核心之一。

        它完成：
        1. 生成背景刺激；
        2. 随机生成每轮的行列闪烁顺序；
        3. 根据行列闪烁顺序生成每一帧的 flash_stimuli；
        4. 保存 order_index，用于后续发送 flash trigger。

        trigger 编码规则：
        ----------------
        对 rows x columns 页面：
            行 trigger: 1 到 rows
            列 trigger: rows+1 到 rows+columns

        例如 3 x 3 页面：
            行 trigger: 1, 2, 3
            列 trigger: 4, 5, 6

        例如 5 x 3 页面：
            行 trigger: 1, 2, 3, 4, 5
            列 trigger: 6, 7, 8
        """

        # 保存刷新率
        self.refresh_rate = refresh_rate

        # 如果 refresh_rate 为 0，则自动从当前屏幕估计真实刷新率
        if refresh_rate == 0:
            self.refresh_rate = np.floor(
                self.win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20)
            )

        # 单次闪烁持续时间
        self.stim_duration = stim_duration

        # 闪烁间隔
        self.stim_ISI = stim_ISI

        # 每个 trial 内部重复多少轮行列闪烁
        self.stim_round = int(stim_round)

        # 普通状态颜色
        self.normal_color = np.array(normal_color)

        # 闪烁状态颜色
        self.flash_color = np.array(flash_color)

        # 元素透明度
        self.stim_opacity = stim_opacity

        # 保存当前参数，后续 refresh_flash_sequence() 会用
        self._color_params = dict(
            refresh_rate=self.refresh_rate,
            stim_duration=stim_duration,
            stim_ISI=stim_ISI,
            stim_round=stim_round,
            normal_color=normal_color,
            flash_color=flash_color,
            stim_opacity=stim_opacity,
        )

        # 每个行/列 flash 单元总帧数：
        # flash 持续时间 + ISI 时间
        frames_per_unit = max(
            1,
            int(self.refresh_rate * (self.stim_duration + self.stim_ISI)),
        )

        # 每个行/列真正亮起的帧数
        flash_frames = max(1, int(self.refresh_rate * self.stim_duration))

        self.frames_per_unit = frames_per_unit
        self.flash_frames = flash_frames

        # 一轮包括 rows + columns 次闪烁
        # stim_frames 是“一轮”的总帧数
        self.stim_frames = int((self.rows + self.columns) * frames_per_unit)

        # 背景刺激，也就是所有元素的普通状态
        self.back_stimuli = visual.ElementArrayStim(
            win=self.win,
            units="pix",
            nElements=self.n_elements,
            opacities=np.ones((self.n_elements,)) * self.stim_opacity,
            sizes=self.stim_sizes,
            xys=self.stim_pos,
            colors=np.tile(self.normal_color, (self.n_elements, 1)),
            elementTex=np.ones((64, 64)),
            elementMask=None,
            texRes=48,
        )

        # flash_stimuli 保存每一帧对应的视觉刺激
        self.flash_stimuli = []

        # order_index 保存所有轮次的行列闪烁 trigger 顺序
        # 长度 = (rows + columns) * stim_round
        self.order_index = np.zeros(
            int((self.rows + self.columns) * self.stim_round)
        )

        # roworcol_label 用来标记一轮中哪些帧是一个新 flash 的开始帧
        # 在这些帧上需要发送 trigger
        self.roworcol_label = np.zeros(self.stim_frames)

        # 每个行/列单元的第一帧标记为 1，表示需要发 trigger
        for unit_i in range(self.rows + self.columns):
            self.roworcol_label[unit_i * frames_per_unit] = 1

        # 为每一轮生成随机行列闪烁顺序
        for round_num in range(self.stim_round):
            # 当前页面的所有行索引
            row_order = list(range(self.rows))

            # 当前页面的所有列索引
            col_order = list(range(self.columns))

            # 行顺序随机
            np.random.shuffle(row_order)

            # 列顺序随机
            np.random.shuffle(col_order)

            # 列 trigger 编码：1 到 columns
            # 行 trigger 编码：columns+1 到 columns+rows
            label_sequence = [col + 1 for col in col_order] + [
                self.columns + row + 1 for row in row_order
            ]

            # 将当前轮的 trigger 顺序写入 order_index
            start = round_num * (self.rows + self.columns)
            end = (round_num + 1) * (self.rows + self.columns)
            self.order_index[start:end] = np.array(label_sequence)

            # 根据当前轮的行列顺序，逐帧创建 flash stimulus
            for sf in range(self.stim_frames):
                # 默认所有元素都是普通颜色
                colors = np.tile(self.normal_color, (self.n_elements, 1))

                # 当前帧属于第几个行/列 flash 单元
                unit_i = sf // frames_per_unit

                # 当前帧在这个 flash 单元内部的位置
                frame_in_unit = sf % frames_per_unit

                # 只有前 flash_frames 帧显示闪烁颜色
                # 后面的帧是 ISI，保持普通颜色
                if frame_in_unit < flash_frames:
                    label = label_sequence[unit_i]

                    if label <= self.columns:
                        # 列
                        col_i = label - 1
                        indices = [
                            col_i * self.rows + row_i
                            for row_i in range(self.rows)
                        ]
                    else:
                        # 行
                        row_i = label - self.columns - 1
                        indices = [
                            col_i * self.rows + row_i
                            for col_i in range(self.columns)
                        ]

                    # 将当前行/列对应元素设置为闪烁颜色
                    colors[indices, :] = self.flash_color

                # 保存当前帧对应的 ElementArrayStim
                self.flash_stimuli.append(
                    visual.ElementArrayStim(
                        win=self.win,
                        units="pix",
                        nElements=self.n_elements,
                        opacities=np.ones((self.n_elements,)) * self.stim_opacity,
                        sizes=self.stim_sizes,
                        xys=self.stim_pos,
                        colors=colors,
                        elementTex=np.ones((64, 64)),
                        elementMask=None,
                        texRes=48,
                    )
                )

    def refresh_flash_sequence(self):
        """
        每个 trial 前重新生成一套随机行列闪烁顺序。

        如果不调用这个函数，那么每个 trial 的行列闪烁顺序会相同。
        P300 采集时通常希望每个 trial 的行列顺序随机，所以建议开启。
        """

        if self._color_params is not None:
            self.config_color(**self._color_params)

    def draw_static(self, online=False):
        """
        绘制当前页面的静态状态。

        包括：
        1. 背景矩形；
        2. 文字；
        3. 如果 online=True，则额外绘制在线反馈区域。
        """

        # 绘制所有元素的背景块
        self.back_stimuli.draw()

        # 绘制所有文字
        # for text_stimulus in self.text_stimuli:
        #     text_stimulus.draw()
        # 绘制图片
        self.draw_symbols_or_icons()

        # 在线模式下绘制预测反馈区域
        if online:
            self.rect_response.draw()
            self.text_response.draw()

# def _draw_online_prediction_box(win, text):
#     """
#     实时预测结果提示。
#
#     注意：
#     1. 不要画大矩形背景，否则会遮挡 P300 刺激物；
#     2. 这个函数只建议在“刺激结束后的反馈阶段”调用；
#     3. 不建议在闪烁阶段调用，否则会形成额外视觉干扰。
#     """
#
#     label = visual.TextStim(
#         win=win,
#         text=text,
#
#         # 放到屏幕最上方，尽量远离刺激矩阵
#         pos=(0, 500),
#         units="pix",
#
#         height=28,
#         color=(1, 1, 1),
#         font="Microsoft YaHei",
#         bold=True,
#
#         alignText="center",
#         anchorHoriz="center",
#         anchorVert="center",
#         wrapWidth=1200,
#     )
#
#     label.draw()

def _draw_online_prediction_box(win, text):
    """
    实时预测结果显示。
    只显示文字，不画大矩形框，避免遮挡刺激物。
    """

    label = visual.TextStim(
        win=win,
        text=text,
        pos=(0, 500),
        units="pix",
        height=32,
        color=(1, 1, 1),
        font="Microsoft YaHei",
        bold=True,
        alignText="center",
        anchorHoriz="center",
        anchorVert="center",
        wrapWidth=1200,
    )
    label.draw()

def _show_online_feedback(win, VSPage, text, seconds=1.0):
    """
    在一轮预测结束后，单独显示预测结果。
    不在刺激闪烁过程中显示，避免干扰 P300。
    """

    fps = int(round(VSPage.refresh_rate))
    n_frames = int(fps * seconds)

    for _ in range(n_frames):
        keys = event.getKeys(["q", "escape"])
        if "q" in keys or "escape" in keys:
            return False

        VSPage.draw_static(online=False)
        _draw_online_prediction_box(win, text)
        win.flip()

    return True


def _get_prediction_target_id(result):
    """
    从在线预测结果中取 target_id。

    兼容字段：
        target_id
        target_index
        pred
        predict_id
    """

    if result is None:
        return None

    for key in ["target_id", "target_index", "pred", "predict_id"]:
        if key in result:
            try:
                return int(result[key])
            except Exception:
                return None

    return None

def _default_next_page(page_name, target_id, target_symbol):
    """
    根据当前页面和预测目标，决定是否跳转页面。

    主界面布局：
        0 meal    1 water   2 toilet
        3 sleep   4 light   5 phone
        6 tv      7 ac      8 sos

    所以：
        target_id=5 -> phone
        target_id=6 -> tv
        target_id=7 -> ac

    子页面中，预测到 home 则返回 main。
    """

    page_name = str(page_name).lower()
    symbol = str(target_symbol).lower()

    if page_name == "main":
        if int(target_id) == 5:
            return "phone"
        if int(target_id) == 6:
            return "tv"
        if int(target_id) == 7:
            return "ac"

        return "main"

    if symbol == "home":
        return "main"

    return page_name

def _call_online_result_receiver(
        receiver,
        page_name,
        model_paths,
        timeout=0.01,
):
    """
    调用在线预测结果接收函数。

    推荐 receiver 返回：
        {
            "page": "main",
            "target_id": 7,
            "command_text": "ac",
            "confidence": 0.82,
            "next_page": "ac"
        }

    如果没有新结果，返回 None。
    """

    if receiver is None:
        return None

    try:
        return receiver(
            page_name=page_name,
            model_paths=model_paths,
            timeout=timeout,
        )
    except TypeError:
        try:
            return receiver(
                page_name=page_name,
                timeout=timeout,
            )
        except TypeError:
            return receiver()


def _run_smart_home_online_control(
        VSObject,
        win,
        port=None,
        port_frame=2,
        online_result_receiver=None,
        online_model_paths=None,
        initial_page="main",
        display_time=1.0,
        rest_time=0.5,
        response_time=2.0,
        shuffle_each_trial=True,
):
    """
    智能家居 P300 实时预测模式。

    当前版本先实现：
        1. 进入实时预测范式；
        2. 页面顶部显示预测结果框；
        3. 当前页面反复进行 P300 闪烁；
        4. 尝试从 online_result_receiver 获取预测结果；
        5. 根据结果进行页面跳转；
        6. 按 q 或 esc 退出。
    """

    current_page = str(initial_page).lower()
    last_prediction_text = "预测结果：等待输入..."

    if port:
        try:
            port.setData(0)
        except Exception:
            pass

    while True:
        keys = event.getKeys(["q", "escape"])
        if "q" in keys or "escape" in keys:
            break

        if current_page not in VSObject:
            current_page = "main"

        VSPage = VSObject[current_page]
        fps = int(round(VSPage.refresh_rate))

        # ------------------------------------------------------------
        # 1. 静态展示当前页面
        # ------------------------------------------------------------
        for _ in range(int(fps * display_time)):
            keys = event.getKeys(["q", "escape"])
            if "q" in keys or "escape" in keys:
                return

            VSPage.draw_static(online=False)
            # _draw_online_prediction_box(win, last_prediction_text)
            win.flip()

        # ------------------------------------------------------------
        # 2. 休息阶段
        # ------------------------------------------------------------
        for _ in range(int(fps * rest_time)):
            keys = event.getKeys(["q", "escape"])
            if "q" in keys or "escape" in keys:
                return

            VSPage.draw_static(online=False)
            # _draw_online_prediction_box(win, last_prediction_text)
            win.flip()

        # ------------------------------------------------------------
        # 3. 刷新闪烁顺序
        # ------------------------------------------------------------
        if shuffle_each_trial and hasattr(VSPage, "refresh_flash_sequence"):
            VSPage.refresh_flash_sequence()

        # ------------------------------------------------------------
        # 4. P300 闪烁阶段
        # ------------------------------------------------------------
        for round_num in range(VSPage.stim_round):
            seq_i = 0
            last_marker_frame = -100000

            for sf in range(VSPage.stim_frames):
                keys = event.getKeys(["q", "escape"])
                if "q" in keys or "escape" in keys:
                    return

                if VSPage.roworcol_label[sf] > 0:
                    order_index = round_num * (VSPage.rows + VSPage.columns) + seq_i
                    flash_code = int(VSPage.order_index[order_index])

                    if port:
                        try:
                            win.callOnFlip(port.setData, flash_code)
                        except Exception:
                            pass

                    last_marker_frame = sf
                    seq_i += 1

                if port and (sf - last_marker_frame) > port_frame:
                    try:
                        port.setData(0)
                    except Exception:
                        pass

                VSPage.flash_stimuli[
                    round_num * VSPage.stim_frames + sf
                    ].draw()

                VSPage.draw_symbols_or_icons()
                # _draw_online_prediction_box(win, last_prediction_text)

                win.flip()

        if port:
            try:
                port.setData(0)
            except Exception:
                pass

        # ------------------------------------------------------------
        # 5. 等待在线预测结果
        # ------------------------------------------------------------
        result = None
        wait_frames = int(fps * response_time)

        for _ in range(wait_frames):
            keys = event.getKeys(["q", "escape"])
            if "q" in keys or "escape" in keys:
                return

            if online_result_receiver is not None:
                try:
                    result = online_result_receiver(
                        page_name=current_page,
                        model_paths=online_model_paths,
                        timeout=0.01,
                    )
                except TypeError:
                    try:
                        result = online_result_receiver(
                            page_name=current_page,
                            timeout=0.01,
                        )
                    except TypeError:
                        result = online_result_receiver()

            if result is not None:
                break

            VSPage.draw_static(online=False)
            # _draw_online_prediction_box(win, last_prediction_text)
            win.flip()

        # ------------------------------------------------------------
        # 6. 没有预测结果，继续当前页面
        # ------------------------------------------------------------
        if result is None:
            last_prediction_text = "预测结果：暂无结果，继续当前页面"

            ok = _show_online_feedback(
                win=win,
                VSPage=VSPage,
                text=last_prediction_text,
                seconds=0.8,
            )

            if not ok:
                return

            continue

        # ------------------------------------------------------------
        # 7. 解析预测结果
        # ------------------------------------------------------------
        target_id = None

        for key in ["target_id", "target_index", "pred", "predict_id"]:
            if isinstance(result, dict) and key in result:
                try:
                    target_id = int(result[key])
                except Exception:
                    target_id = None
                break

        if target_id is None:
            last_prediction_text = "预测结果格式错误：缺少 target_id"
            continue

        try:
            target_symbol = VSPage.get_target_symbol(target_id)
        except Exception:
            target_symbol = str(target_id)

        command_text = result.get("command_text", target_symbol)

        confidence = result.get("confidence", None)

        if confidence is None:
            last_prediction_text = f"预测结果：{command_text}"
        else:
            try:
                last_prediction_text = (
                    f"预测结果：{command_text}    置信度：{float(confidence):.3f}"
                )
            except Exception:
                last_prediction_text = f"预测结果：{command_text}"

        ok = _show_online_feedback(
            win=win,
            VSPage=VSPage,
            text=last_prediction_text,
            seconds=1.0,
        )

        if not ok:
            return
        # ------------------------------------------------------------
        # 8. 页面跳转逻辑
        # ------------------------------------------------------------
        next_page = result.get("next_page", None)

        if next_page is None:
            page_name = str(current_page).lower()
            symbol = str(target_symbol).lower()

            if page_name == "main":
                # main 页面默认：
                # 5 -> phone
                # 6 -> tv
                # 7 -> ac
                if target_id == 5:
                    next_page = "phone"
                elif target_id == 6:
                    next_page = "tv"
                elif target_id == 7:
                    next_page = "ac"
                else:
                    next_page = "main"
            else:
                # 子页面预测到 home 则返回主界面
                if symbol == "home":
                    next_page = "main"
                else:
                    next_page = current_page

        next_page = str(next_page).lower()

        # ------------------------------------------------------------
        # 9. 反馈显示阶段
        # ------------------------------------------------------------
        # 注意：这里已经完成了一整轮 P300 闪烁，
        # 所以此时显示预测结果不会干扰当前 trial 的视觉诱发。
        feedback_frames = int(fps * 0.8)

        for _ in range(feedback_frames):
            keys = event.getKeys(["q", "escape"])
            if "q" in keys or "escape" in keys:
                return

            VSPage.draw_static(online=False)
            # _draw_online_prediction_box(win, last_prediction_text)
            win.flip()

        # ------------------------------------------------------------
        # 10. 页面跳转
        # ------------------------------------------------------------
        if next_page in VSObject:
            current_page = next_page

# 真正跑范式的地方
def paradigm(
    VSObject,
    win,
    bg_color,
    display_time=1.0,
    index_time=1.0,
    rest_time=0.5,
    response_time=2,
    image_time=2,
    port_addr=9045,
    nrep=1,
    pdim="ssvep",
    lsl_source_id=None,
    online=None,
    device_type="NeuroScan",

    # 四个页面的采集顺序
    page_order=None,

    # 数据保存根目录
    save_root=None,

    # 每个页面采集结束后的休息时间
    page_break_time=2.0,

    # 是否每个 trial 重新随机行列闪烁顺序
    shuffle_each_trial=True,

    marker_source_id=None,

    run_id=None,

    # 实时预测控制参数
    online_control=False,
    online_subject_name=None,
    online_model_paths=None,
    online_result_receiver=None,
    initial_page="main",
):
    """
    The classical paradigm is implemented, the task flow is defined, the ' q '
    exit paradigm is clicked, and the start selection interface is returned.

    author: Wei Zhao

    Created on: 2022-07-30

    update log:

        2022-08-10 by Wei Zhao

        2022-08-03 by Shengfu Wen

        2022-12-05 by Jie Mei

        2023-12-09 by Lixia Lin <1582063370@qq.com> Add code annotation

    Parameters
    ----------
        VSObject:
            Examples of the three paradigms.
        win:
            window.
        bg_color: ndarray
            Background color.
        fps: int
            Display refresh rate.
        display_time: float
            Keyboard display time before 1st index.
        index_time: float
            Indicator display time.
        rest_time: float, optional
            SSVEP and P300 paradigm: the time interval between the target cue and the start of the stimulus.
            MI paradigm: the time interval between the end of stimulus presentation and the target cue.
        respond_time: float, optional
            Feedback time during online experiment.
        image_time: float, optional,
            MI paradigm: Image time.
        port_addr:
             Computer port , hexadecimal or decimal.
        nrep: int
            Num of blocks.
        pdim: str
            One of the three paradigms can be 'ssvep ', ' p300 ', ' mi ' and ' con-ssvep '.
        mi_flag: bool
            Flag of MI paradigm.
        lsl_source_id: str
            The id of communication with the online processing program needs to be consistent between the two parties.
        online: bool
            Flag of online experiment.
        device_type: str
            See support device list in brainstim README file

    """

    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not _check_array_like(bg_color, 3):
        raise ValueError("bg_color should be 3 elements array-like object.")
    win.color = bg_color

    # smart_home_p300 传入的是四个页面组成的 dict：
    # {
    #     "main": SmartHomeP300(...),
    #     "phone": SmartHomeP300(...),
    #     "tv": SmartHomeP300(...),
    #     "ac": SmartHomeP300(...),
    # }
    if pdim == "smart_home_p300":
        SMART_HOME_PAGE_DIRS = {
            "main": "Main",
            "phone": "Phone",
            "tv": "TV",
            "ac": "AC",
        }
        if page_order is None:
            page_order = ["main", "phone", "tv", "ac"]

        if not isinstance(VSObject, dict):
            raise TypeError(
                'When pdim="smart_home_p300", VSObject must be a dict of SmartHomeP300 pages.'
            )

        missing_pages = [page_name for page_name in page_order if page_name not in VSObject]
        if missing_pages:
            raise KeyError("Missing pages in VSObject: {}".format(missing_pages))

        first_page = VSObject[page_order[0]]

        if not hasattr(first_page, "refresh_rate"):
            raise TypeError(
                "VSObject['{}'] has no refresh_rate. "
                "Please pass smart_home_pages = build_pages(win), not PAGE_CONFIGS.".format(
                    page_order[0]
                )
            )

        fps = int(round(first_page.refresh_rate))

    else:
        fps = int(round(VSObject.refresh_rate))

    # if device_type == "NeuroScan":
    #     port = NeuroScanPort(port_addr, use_serial=True) if port_addr else None
    # elif device_type == "Neuracle":
    #     port = NeuraclePort(port_addr) if port_addr else None
    # else:
    #     raise KeyError(
    #         "Unknown device type: {}, please check your input".format(device_type))
    if pdim == "smart_home_p300":
        # 如果没有指定页面顺序，则默认按 main -> phone -> tv -> ac
        if page_order is None:
            page_order = ["main", "phone", "tv", "ac"]

        # 取第一个页面的刷新率作为默认 fps
        first_page = VSObject[page_order[0]]
        fps = first_page.refresh_rate

    else:
        # 其他范式仍然使用原来的写法
        fps = VSObject.refresh_rate

        # 统一创建 trigger 发送端口
        # 这里兼容 NeuroScan、Neuracle、LSL、BrainControlledFurniture 和 None
    # 实例化trigger端口
    port = create_trigger_port(
        device_type=device_type,
        port_addr=port_addr,
        source_id=marker_source_id,
    )
    port_frame = int(0.05 * fps)

    inlet = False
    if online:
        if (
            pdim == "ssvep"
            or pdim == "p300"
            or pdim == "con-ssvep"
            or pdim == "avep"
            or pdim == "ssavep"
        ):
            VSObject.text_response.text = copy(VSObject.reset_res_text)
            VSObject.text_response.pos = copy(VSObject.reset_res_pos)
            VSObject.res_text_pos = copy(VSObject.reset_res_pos)
            VSObject.symbol_text = copy(VSObject.reset_res_text)
            res_text_pos = VSObject.reset_res_pos
        if lsl_source_id:
            inlet = True
            streams = resolve_byprop(
                "source_id", lsl_source_id, timeout=5
            )  # Resolve all streams by source_id
            if not streams:
                return
            inlet = StreamInlet(streams[0])  # receive stream data

    if pdim == "ssvep":
        # config experiment settings
        conditions = [{"id": i} for i in range(VSObject.n_elements)]
        trials = data.TrialHandler(
            conditions,
            nrep,
            name="experiment",
            method="random")

        # start routine
        # episode 1: display speller interface
        iframe = 0
        while iframe < int(fps * display_time):
            if online:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
            for text_stimulus in VSObject.text_stimuli:
                text_stimulus.draw()
            iframe += 1
            win.flip()

        # episode 2: begin to flash
        if port:
            port.setData(0)
        for trial in trials:
            # quit demo
            keys = event.getKeys(["q"])
            if "q" in keys:
                break

            # initialise index position
            id = int(trial["id"])
            position = VSObject.stim_pos[id] + \
                np.array([0, VSObject.stim_width / 2])
            VSObject.index_stimuli.setPos(position)

            # phase I: speller & index (eye shifting)
            iframe = 0
            while iframe < int(fps * index_time):
                if online:
                    VSObject.rect_response.draw()
                    VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                VSObject.index_stimuli.draw()
                iframe += 1
                win.flip()

            # phase II: rest state
            if rest_time != 0:
                iframe = 0
                while iframe < int(fps * rest_time):
                    if online:
                        VSObject.rect_response.draw()
                        VSObject.text_response.draw()
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    iframe += 1
                    win.flip()

            # phase III: target stimulating
            for sf in range(VSObject.stim_frames):
                if sf == 0 and port and online:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                elif sf == 0 and port:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                if sf == port_frame and port:
                    port.setData(0)
                VSObject.flash_stimuli[sf].draw()
                win.flip()

            # phase IV: respond
            if inlet:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                win.flip()
                samples, timestamp = inlet.pull_sample()
                predict_id = int(samples[0]) - 1  # online predict id
                VSObject.symbol_text = (
                    VSObject.symbol_text + VSObject.symbols[predict_id]
                )
                res_text_pos = (
                    res_text_pos[0] + VSObject.symbol_height / 3,
                    res_text_pos[1],
                )
                iframe = 0
                while iframe < int(fps * response_time):
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    VSObject.rect_response.draw()
                    VSObject.text_response.text = VSObject.symbol_text
                    VSObject.text_response.pos = res_text_pos
                    VSObject.text_response.draw()
                    iframe += 1
                    win.flip()

    elif pdim == "avep":
        # config experiment settings
        conditions = [{"id": i} for i in range(VSObject.n_elements)]
        trials = data.TrialHandler(
            conditions,
            nrep,
            name="experiment",
            method="random")
        # start routine
        # episode 1: display speller interface
        iframe = 0
        while iframe < int(fps * display_time):
            if online:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
            for text_stimulus in VSObject.text_stimuli:
                text_stimulus.draw()
            iframe += 1
            win.flip()
        # episode 2: begin to flash
        if port:
            port.setData(0)
        for trial in trials:
            # quit demo
            keys = event.getKeys(["q"])
            if "q" in keys:
                break
            # initialise index position
            id = int(trial["id"])
            position = VSObject.stim_pos[id] + \
                np.array([0, VSObject.tex_height / 2])
            VSObject.index_stimuli.setPos(position)

            # phase I: speller & index (eye shifting)
            iframe = 0
            while iframe < int(fps * index_time):
                if online:
                    VSObject.rect_response.draw()
                    VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                VSObject.index_stimuli.draw()
                iframe += 1
                win.flip()

            for round_i in range(VSObject.n_rep):
                # phase II: rest state
                if rest_time != 0:
                    iframe = 0
                    while iframe < int(fps * rest_time):
                        if iframe == 0 and port and online and round_i == 0:
                            VSObject.win.callOnFlip(port.setData, 2)
                        elif iframe == 0 and port and round_i == 0:
                            VSObject.win.callOnFlip(port.setData, id + 1)
                            print(id + 1)
                        if iframe == port_frame and port and round_i == 0:
                            port.setData(0)

                        if online:
                            VSObject.rect_response.draw()
                            VSObject.text_response.draw()
                        for text_stimulus in VSObject.text_stimuli:
                            text_stimulus.draw()
                        iframe += 1
                        win.flip()

                # phase III: target stimulating
                for sf in range(VSObject.stim_frames):
                    if sf == 0 and port and online:
                        VSObject.win.callOnFlip(port.setData, 2)
                    elif sf == 0 and port:
                        VSObject.win.callOnFlip(port.setData, round_i + 1)
                    if sf == port_frame and port:
                        port.setData(0)
                    VSObject.flash_stimuli[sf].draw()
                    if online:
                        VSObject.rect_response.draw()
                        VSObject.text_response.draw()
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    win.flip()

            # phase IV: respond
            if inlet:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                win.flip()
                samples, timestamp = inlet.pull_sample()
                predict_id = int(samples[0]) - 1  # online predict id
                VSObject.symbol_text = (
                    VSObject.symbol_text + VSObject.symbols[predict_id]
                )
                res_text_pos = (
                    res_text_pos[0] + VSObject.symbol_height / 3,
                    res_text_pos[1],
                )
                iframe = 0
                while iframe < int(fps * response_time):
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    VSObject.rect_response.draw()
                    VSObject.text_response.text = VSObject.symbol_text
                    VSObject.text_response.pos = res_text_pos
                    VSObject.text_response.draw()
                    iframe += 1
                    win.flip()

    elif pdim == "p300":
        # config experiment settings
        conditions = [{"id": i} for i in range(VSObject.n_elements)]
        trials = data.TrialHandler(
            conditions,
            nrep,
            name="experiment",
            method="random")

        # start routine
        # episode 1: display speller interface
        iframe = 0
        while iframe < int(fps * display_time):
            if online:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
            VSObject.back_stimuli.draw()
            iframe += 1
            win.flip()

        # episode 2: begin to flash
        if port:
            port.setData(0)
        for trial in trials:
            # quit demo
            keys = event.getKeys(["q"])
            if "q" in keys:
                break

            # initialise index position
            id = int(trial["id"])
            position = VSObject.stim_pos[id] + \
                np.array([0, VSObject.stim_width / 2])
            VSObject.index_stimuli.setPos(position)

            # phase I: speller & index (eye shifting)
            iframe = 0
            while iframe < int(fps * index_time):
                if iframe == 0 and port and online:
                    VSObject.win.callOnFlip(port.setData, id + 21)
                elif iframe == 0 and port:
                    VSObject.win.callOnFlip(port.setData, id + 21)
                if iframe == port_frame and port:
                    port.setData(0)
                VSObject.back_stimuli.draw()
                if online:
                    VSObject.rect_response.draw()
                    VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                VSObject.index_stimuli.draw()
                iframe += 1
                win.flip()

            # phase II: rest state
            if rest_time != 0:
                iframe = 0
                while iframe < int(fps * rest_time):
                    VSObject.back_stimuli.draw()
                    if online:
                        VSObject.rect_response.draw()
                        VSObject.text_response.draw()
                    iframe += 1
                    win.flip()

            # phase III: target stimulating

            tmp = 0
            nonzeros_label = 0
            for round_num in range(VSObject.stim_round):
                for sf in range(VSObject.stim_frames):
                    if VSObject.roworcol_label[sf] > 0 and port:
                        VSObject.win.callOnFlip(
                            port.setData,
                            VSObject.order_index[tmp],
                        )
                        nonzeros_label = sf
                        tmp += 1

                        # time_recrod.append(time.time())
                        # T = time_recrod[-1] - time_recrod[-2]
                        # print('P3:%s毫秒' % ((T)*1000))
                    if (sf - nonzeros_label) > port_frame and port:
                        port.setData(0)

                    # for text_stimulus in VSObject.text_stimuli:
                    #     text_stimulus.draw()
                    VSObject.back_stimuli.draw()
                    VSObject.flash_stimuli[
                        round(round_num * VSObject.stim_frames + sf)
                    ].draw()
                    if online:
                        VSObject.rect_response.draw()
                        VSObject.text_response.draw()
                    win.flip()

            # phase IV: respond
            if inlet:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                win.flip()
                samples, timestamp = inlet.pull_sample()
                predict_id = int(samples[0]) - 1  # online predict id
                VSObject.symbol_text = (
                    VSObject.symbol_text + VSObject.symbols[predict_id]
                )
                res_text_pos = (
                    res_text_pos[0] + VSObject.symbol_height / 3,
                    res_text_pos[1],
                )
                iframe = 0
                while iframe < int(fps * response_time):
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    VSObject.rect_response.draw()
                    VSObject.text_response.text = VSObject.symbol_text
                    VSObject.text_response.pos = res_text_pos
                    VSObject.text_response.draw()
                    iframe += 1
                    win.flip()

    elif pdim == "mi":
        # config experiment settings
        conditions = [
            {"id": 0, "name": "left_hand"},
            {"id": 1, "name": "right_hand"},
            # {"id": 2, "name": "both_hands"},
        ]
        trials = data.TrialHandler(
            conditions,
            nrep,
            name="experiment",
            method="random")

        # start routine
        # episode 1: display speller interface
        iframe = 0
        while iframe < int(fps * display_time):
            VSObject.normal_left_stimuli.draw()
            VSObject.normal_right_stimuli.draw()
            iframe += 1
            win.flip()

        # episode 2: begin to flash
        if port:
            port.setData(0)
        for trial in trials:
            # quit demo
            keys = event.getKeys(["q"])
            if "q" in keys:
                break

            # initialise index position
            id = int(trial["id"])
            if id == 0:
                image_stimuli = [VSObject.image_left_stimuli]
                normal_stimuli = [VSObject.normal_right_stimuli]
            elif id == 1:
                image_stimuli = [VSObject.image_right_stimuli]
                normal_stimuli = [VSObject.normal_left_stimuli]
            else:
                image_stimuli = [
                    VSObject.image_left_stimuli,
                    VSObject.image_right_stimuli,
                ]
                normal_stimuli = []

            # phase I: rest state
            if rest_time != 0:
                iframe = 0
                while iframe < int(fps * rest_time):
                    VSObject.normal_left_stimuli.draw()
                    VSObject.normal_right_stimuli.draw()
                    iframe += 1
                    win.flip()

            # phase II: speller & index (eye shifting)
            iframe = 0
            while iframe < int(fps * index_time):
                for _image_stimuli in image_stimuli:
                    _image_stimuli.draw()
                if normal_stimuli:
                    for _normal_stimuli in normal_stimuli:
                        _normal_stimuli.draw()
                iframe += 1
                win.flip()

            # phase III: target stimulating
            iframe = 0
            while iframe < int(fps * image_time):
                if iframe == 0 and port and online:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                elif iframe == 0 and port:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                if iframe == port_frame and port:
                    port.setData(0)
                VSObject.text_stimulus.draw()
                for _image_stimuli in image_stimuli:
                    _image_stimuli.draw()
                if normal_stimuli:
                    for _normal_stimuli in normal_stimuli:
                        _normal_stimuli.draw()
                iframe += 1
                win.flip()

            # phase IV: respond
            if inlet:
                VSObject.normal_left_stimuli.draw()
                VSObject.normal_right_stimuli.draw()
                win.flip()

                samples, timestamp = inlet.pull_sample()
                predict_id = int(samples[0]) - 1  # online predict id

                if predict_id == 0:
                    response_stimuli = [VSObject.response_left_stimuli]
                    normal_stimuli = [VSObject.normal_right_stimuli]
                elif predict_id == 1:
                    response_stimuli = [VSObject.response_right_stimuli]
                    normal_stimuli = [VSObject.normal_left_stimuli]
                else:
                    response_stimuli = [
                        VSObject.response_left_stimuli,
                        VSObject.response_right_stimuli,
                    ]
                    normal_stimuli = []

                iframe = 0
                while iframe < int(fps * response_time):
                    for _response_stimuli in response_stimuli:
                        _response_stimuli.draw()
                    if normal_stimuli:
                        for _normal_stimuli in normal_stimuli:
                            _normal_stimuli.draw()
                    iframe += 1
                    win.flip()

    elif pdim == "con-ssvep":
        # Initialize global variables before using them
        global online_text_pos, online_symbol_text
        online_text_pos = VSObject.reset_res_pos
        online_symbol_text = VSObject.reset_res_text

        if inlet:
            MyTherad = GetPlabel_MyTherad(inlet)
            # Pass necessary attributes to MyTherad instance
            MyTherad.res_text_pos = VSObject.reset_res_pos
            MyTherad.symbol_text = VSObject.reset_res_text
            MyTherad.symbols = VSObject.symbols
            MyTherad.symbol_height = VSObject.symbol_height
            MyTherad.feedbackThread()

        # config experiment settings
        conditions = [{"id": i} for i in range(VSObject.n_elements)]
        trials = data.TrialHandler(
            conditions,
            nrep,
            name="experiment",
            method="random")

        # start routine
        # episode 1: display speller interface
        iframe = 0
        while iframe < int(fps * display_time):
            if online:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
            for text_stimulus in VSObject.text_stimuli:
                text_stimulus.draw()
            iframe += 1
            win.flip()

        # episode 2: begin to flash
        if port:
            port.setData(0)
        for trial in trials:
            # quit demo
            keys = event.getKeys(["q"])
            if "q" in keys:
                MyTherad.stop_feedbackThread()
                break

            # initialise index position
            id = int(trial["id"])
            position = VSObject.stim_pos[id] + \
                np.array([0, VSObject.stim_width / 2])
            VSObject.index_stimuli.setPos(position)

            # phase I: speller & index (eye shifting)
            iframe = 0
            while iframe < int(fps * index_time):
                if online:
                    VSObject.rect_response.draw()
                    VSObject.text_response.text = online_symbol_text
                    VSObject.text_response.pos = online_text_pos
                    VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                VSObject.index_stimuli.draw()
                iframe += 1
                win.flip()

            # phase II: rest state
            if rest_time != 0:
                iframe = 0
                while iframe < int(fps * rest_time):
                    if online:
                        VSObject.rect_response.draw()
                        VSObject.text_response.text = online_symbol_text
                        VSObject.text_response.pos = online_text_pos
                        VSObject.text_response.draw()
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    iframe += 1
                    win.flip()

            # phase III: target stimulating
            for sf in range(VSObject.stim_frames):
                if sf == 0 and port and online:
                    VSObject.win.callOnFlip(port.setData, 1)
                elif sf == 0 and port:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                if sf == port_frame and port:
                    port.setData(0)
                VSObject.flash_stimuli[sf].draw()
                if online:
                    VSObject.rect_response.draw()
                    VSObject.text_response.text = online_symbol_text
                    VSObject.text_response.pos = online_text_pos
                    VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                win.flip()

        if inlet:
            MyTherad.stop_feedbackThread()

    elif pdim == "ssavep":
        conditions = [{"id": i} for i in range(VSObject.n_elements)]
        trials = data.TrialHandler(
            conditions,
            nrep,
            name="experiment",
            method="random")

        # start routine
        # episode 1: display speller interface
        iframe = 0
        while iframe < int(fps * display_time):
            VSObject.ring[0].draw()
            VSObject.state_stim[0].draw()
            if online:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
            for text_stimulus in VSObject.text_stimuli:
                text_stimulus.draw()
            VSObject.ring[0].draw()
            VSObject.state_stim[0].draw()
            # VSObject.center_target[0].draw()
            iframe += 1
            win.flip()

        # episode 2: begin to flash
        if port:
            port.setData(0)
        for trial in trials:
            # quit demo
            keys = event.getKeys(["q"])
            if "q" in keys:
                break

            # initialise index position
            id = int(trial["id"])
            position = VSObject.stim_pos[id] + \
                np.array([0, VSObject.stim_width / 2])
            VSObject.index_stimuli.setPos(position)

            # phase I: speller & index (eye shifting)
            iframe = 0
            while iframe < int(fps * index_time):
                if online:
                    VSObject.rect_response.draw()
                    VSObject.text_response.draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                VSObject.ring[0].draw()
                VSObject.state_stim[0].draw()
                VSObject.index_stimuli.draw()
                iframe += 1
                win.flip()

            # phase II: rest state
            if rest_time != 0:
                iframe = 0
                while iframe < int(fps * rest_time):
                    if online:
                        VSObject.rect_response.draw()
                        VSObject.text_response.draw()
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    VSObject.ring[0].draw()
                    VSObject.state_stim[0].draw()
                    iframe += 1
                    win.flip()

            # phase III: target stimulating
            for sf in range(VSObject.stim_frames):
                if sf == 0 and port and online:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                elif sf == 0 and port:
                    VSObject.win.callOnFlip(port.setData, id + 1)
                if sf == port_frame and port:
                    port.setData(0)
                VSObject.flash_stimuli[sf].draw()
                VSObject.ring[0].draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                win.flip()

            # phase IV: respond
            if inlet:
                VSObject.rect_response.draw()
                VSObject.text_response.draw()
                VSObject.ring[0].draw()
                VSObject.state_stim[0].draw()
                for text_stimulus in VSObject.text_stimuli:
                    text_stimulus.draw()
                win.flip()
                samples, timestamp = inlet.pull_sample()
                predict_id = int(samples[0]) - 1  # online predict id
                VSObject.symbol_text = (
                    VSObject.symbol_text + VSObject.symbols[predict_id]
                )
                res_text_pos = (
                    res_text_pos[0] + VSObject.symbol_height / 3,
                    res_text_pos[1],
                )
                iframe = 0
                while iframe < int(fps * response_time):
                    for text_stimulus in VSObject.text_stimuli:
                        text_stimulus.draw()
                    VSObject.rect_response.draw()
                    VSObject.text_response.text = VSObject.symbol_text
                    VSObject.text_response.pos = res_text_pos
                    VSObject.text_response.draw()
                    iframe += 1
                    win.flip()

    elif pdim == "smart_home_p300":

        # ------------------------------------------------------------
        # 实时预测模式：
        # 不再按四个页面顺序采集训练数据，
        # 而是进入在线控制循环。
        # ------------------------------------------------------------
        if online and online_control:
            _run_smart_home_online_control(
                VSObject=VSObject,
                win=win,
                port=port,
                port_frame=port_frame,
                online_result_receiver=online_result_receiver,
                online_model_paths=online_model_paths,
                initial_page=initial_page,
                display_time=display_time,
                rest_time=rest_time,
                response_time=response_time,
                shuffle_each_trial=shuffle_each_trial,
            )
            return

        # 如果没有指定保存路径，则使用默认路径
        if save_root is None:
            save_root = "BrainControlledFurniture/data/raw/sub-001/ses-001"

        # 创建保存根目录
        save_root = Path(save_root)
        save_root.mkdir(parents=True, exist_ok=True)

        # 保存整个 session 的基本配置
        session_config = {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "page_order": list(page_order),
            "nrep": int(nrep),
            "display_time": display_time,
            "index_time": index_time,
            "rest_time": rest_time,
            "page_break_time": page_break_time,
            "device_type": device_type,
            "port_addr": port_addr,
            "online": bool(online),
        }

        # 写入 session_config.json
        with open(save_root / "session_config.json", "w", encoding="utf-8") as f:
            json.dump(session_config, f, ensure_ascii=False, indent=2)

        # 如果有 trigger 端口，先发送 0 复位
        if port:
            port.setData(0)

        # 页面提示文字
        # 用于显示“当前采集哪个页面”和“页面采集结束”
        page_message = visual.TextStim(
            win=win,
            text="",
            font="Microsoft YaHei",
            pos=(0, 0),
            color=(1, 1, 1),
            units="pix",
            height=48,
            bold=True,
        )

        # 按顺序连续采集四个页面
        for page_name in page_order:
            # 当前页面对象
            VSPage = VSObject[page_name]

            # 当前页面刷新率
            fps = VSPage.refresh_rate

            # 当前页面保存目录
            page_dir = save_root / SMART_HOME_PAGE_DIRS.get(page_name, page_name)
            page_dir.mkdir(parents=True, exist_ok=True)

            # 保存当前页面配置
            with open(page_dir / "page_config.json", "w", encoding="utf-8") as f:
                json.dump(
                    VSPage.page_config,
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            # event_log 保存每个 target 和 flash 事件
            event_log = []

            # trial_order 保存每个 trial 的目标顺序
            trial_order = []

            # =========================
            # 1. 页面开始提示
            # =========================

            page_message.text = (
                "Current page: {}".format(VSPage.description)
            )

            iframe = 0
            while iframe < int(fps * display_time):
                # 页面开始第一帧发送 page_start trigger(90\92\94\96)
                if iframe == 0 and port and VSPage.page_start_code is not None:
                    win.callOnFlip(port.setData, int(VSPage.page_start_code))

                # 50 ms 后复位 trigger
                if iframe == port_frame and port:
                    port.setData(0)

                # 绘制页面提示文字
                page_message.draw()

                iframe += 1
                win.flip()

            # =========================
            # 2. 生成当前页面 trial 顺序
            # =========================

            #1. 根据 target_ids 生成当前页面所有目标
            conditions = [{"id": int(i)} for i in VSPage.target_ids]

            # 2. 用 TrialHandler 随机打乱 trial 顺序
            trials = data.TrialHandler(
                conditions,
                nrep,
                name="smart_home_p300_{}".format(page_name),
                method="random",
            )

            # =========================
            # 3. 当前页面逐 trial 采集
            # =========================

            for trial_index, trial in enumerate(trials):
                # 允许按 q 或 esc 提前退出
                keys = event.getKeys(["q", "escape"])
                if "q" in keys or "escape" in keys:
                    break

                # 当前 trial 的目标编号
                target_id = int(trial["id"])

                # 当前目标对应文字(AC/Main/Phone/TV)
                target_symbol = VSPage.get_target_symbol(target_id)

                # 当前目标对应 target trigger(107/108/...)
                target_code = VSPage.get_target_code(target_id)

                # 目标在 MetaBCI column-major 坐标中的位置
                position_index = VSPage.row_major_to_position_index(target_id)

                # 记录 trial 顺序
                trial_order.append(
                    {
                        "page": page_name,
                        "trial_index": trial_index,
                        "target_id": target_id,
                        "target_symbol": target_symbol,
                        "target_code": target_code,
                    }
                )

                # =========================
                # 3.1 目标提示阶段
                # =========================

                # 将目标提示箭头放在目标元素上方
                VSPage.index_stimuli.setPos(
                    VSPage.stim_pos[position_index]
                    + np.array([0, VSPage.stim_width / 2])
                )

                iframe = 0
                while iframe < int(fps * index_time):
                    # 目标提示第一帧发送 target trigger
                    if iframe == 0 and port:
                        win.callOnFlip(port.setData, target_code)

                    # 50 ms 后复位 trigger
                    if iframe == port_frame and port:
                        port.setData(0)

                    # 绘制页面静态内容
                    VSPage.draw_static(online=online)

                    # 绘制目标提示箭头
                    VSPage.index_stimuli.draw()

                    iframe += 1
                    win.flip()

                # 记录 target 事件
                event_log.append(
                    {
                        "page": page_name,
                        "trial_index": trial_index,
                        "target_id": target_id,
                        "target_symbol": target_symbol,
                        "event_type": "target",
                        "event_code": target_code,
                        "round_index": "",
                        "flash_index": "",
                        "is_target": True,
                        "local_time": datetime.now().isoformat(timespec="milliseconds"),
                    }
                )

                # =========================
                # 3.2 休息阶段
                # =========================

                if rest_time != 0:
                    iframe = 0
                    while iframe < int(fps * rest_time):
                        VSPage.draw_static(online=online)

                        iframe += 1
                        win.flip()

                # =========================
                # 3.3 行列闪烁阶段
                # =========================

                # 每个 trial 前重新随机生成行列闪烁顺序
                if shuffle_each_trial:
                    VSPage.refresh_flash_sequence()

                # 每个 trial 内包含 stim_round 轮行列闪烁
                for round_num in range(VSPage.stim_round):
                    # seq_i 是当前轮中的第几个行/列 flash
                    seq_i = 0

                    # 用于判断什么时候发送 0 复位
                    last_marker_frame = -100000

                    # 遍历当前轮的每一帧
                    for sf in range(VSPage.stim_frames):
                        # roworcol_label[sf] > 0 表示这一帧是一个新 flash 的开始
                        if VSPage.roworcol_label[sf] > 0:
                            # 当前 flash 在 order_index 中的位置
                            order_index = round_num * (
                                    VSPage.rows + VSPage.columns
                            ) + seq_i

                            # 当前 flash 的 trigger 编码
                            # 例如：
                            # 3x3 页面中：
                            #   1-3 表示行
                            #   4-6 表示列
                            flash_code = int(VSPage.order_index[order_index])

                            # 发送 flash trigger
                            if port:
                                win.callOnFlip(port.setData, flash_code)

                            # 记录 flash 事件
                            event_log.append(
                                {
                                    "page": page_name,
                                    "trial_index": trial_index,
                                    "target_id": target_id,
                                    "target_symbol": target_symbol,
                                    "event_type": "flash",
                                    "event_code": flash_code,
                                    "round_index": round_num,
                                    "flash_index": seq_i,

                                    # 标记当前 flash 是否包含目标
                                    # 后续 brainda 训练时可以根据这个字段构造 target/non-target 标签
                                    "is_target": VSPage.is_target_flash(
                                        target_id,
                                        flash_code,
                                    ),
                                    "local_time": datetime.now().isoformat(
                                        timespec="milliseconds"
                                    ),
                                }
                            )

                            last_marker_frame = sf
                            seq_i += 1

                        # 50 ms 后 trigger 复位
                        if (sf - last_marker_frame) > port_frame and port:
                            port.setData(0)

                        # 绘制当前帧的 flash 刺激
                        VSPage.flash_stimuli[
                            round_num * VSPage.stim_frames + sf
                            ].draw()

                        # 在闪烁块上方绘制文字
                        # 否则闪烁时可能只看到方块，看不到文字
                        # for text_stimulus in VSPage.text_stimuli:
                        #     text_stimulus.draw()
                        # 绘制图
                        VSPage.draw_symbols_or_icons()
                        # 在线模式下绘制预测反馈区域
                        if online:
                            VSPage.rect_response.draw()
                            VSPage.text_response.draw()

                        win.flip()

                # =========================
                # 3.4 页面结束前额外保留一段 EEG
                # =========================
                # P300 训练通常要截 flash trigger 后 0~1s 的数据。
                # 如果最后一个 flash 后立刻发送 page_end_code，
                # 那么按 page_start/page_end 切页面时，会丢掉最后一个 flash 后面的诱发数据。
                post_page_tail = 1.0
                tail_frames = int(round(float(fps) * post_page_tail))

                for _ in range(tail_frames):
                    keys = event.getKeys(["q", "escape"])
                    if "q" in keys or "escape" in keys:
                        return

                    VSPage.draw_static(online=online)
                    win.flip()

            # =========================
            # 4. 当前页面保存日志
            # =========================

            # 保存 trial 顺序
            with open(
                    page_dir / f"trial_order_{run_id}.csv",
                    "w",
                    encoding="utf-8",
                    newline="",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "page",
                        "trial_index",
                        "target_id",
                        "target_symbol",
                        "target_code",
                    ],
                )
                writer.writeheader()
                writer.writerows(trial_order)

            # 保存所有 target / flash 事件
            with open(
                    page_dir / f"event_log_{run_id}.csv",
                    "w",
                    encoding="utf-8",
                    newline="",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "page",
                        "trial_index",
                        "target_id",
                        "target_symbol",
                        "event_type",
                        "event_code",
                        "round_index",
                        "flash_index",
                        "is_target",
                        "local_time",
                    ],
                )
                writer.writeheader()
                writer.writerows(event_log)

            # =========================
            # 5. 当前页面结束提示
            # =========================

            iframe = 0
            while iframe < int(fps * page_break_time):
                # 页面结束第一帧发送 page_end trigger
                if iframe == 0 and port and VSPage.page_end_code is not None:
                    win.callOnFlip(port.setData, int(VSPage.page_end_code))

                # 50 ms 后 trigger 复位
                if iframe == port_frame and port:
                    port.setData(0)

                page_message.text = "Page {} finished.\n\nPlease have a short rest.".format(
                    VSPage.description
                )
                page_message.draw()

                iframe += 1
                win.flip()

            # 页面结束后再次复位
            if port:
                port.setData(0)



