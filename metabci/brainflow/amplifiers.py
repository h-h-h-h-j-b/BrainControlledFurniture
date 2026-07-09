# -*- coding: utf-8 -*-
"""
Amplifiers.

"""
import socket
import struct
import threading
import time
from abc import abstractmethod
from collections import deque
from typing import List, Optional, Tuple, Dict, Any
import json
import re
import csv

import numpy as np
import pylsl
import queue
import datetime

from .logger import get_logger
from .workers import ProcessWorker
from pathlib import Path
logger_amp = get_logger("amplifier")
logger_marker = get_logger("marker")


class RingBuffer(deque):
    """Online data RingBuffer.
    -author: Lichao Xu
    -Created on: 2021-04-01
    -update log:
        None
    Parameters
    ----------
        size: int,
            Size of the RingBuffer.
    """

    def __init__(self, size=1024, segment=None):
        """Ring buffer object based on python deque data
        structure to store data.

        Parameters
        ----------
        size : int, optional
            maximum buffer size, by default 1024
        """
        super(RingBuffer, self).__init__(maxlen=size)
        self.max_size = size
        self.segment = segment

    def isfull(self):
        """Whether current buffer is full or not.

        Returns
        ----------
        boolean
        """
        return len(self) == self.max_size

    def get_all(self):
        """Access all current buffer value.

        Returns
        ----------
        list
            the list of current buffer
        """
        return list(self)


class Marker(RingBuffer):
    """Intercept online data.
    -author: Lichao Xu
    -Created on: 2021-04-01
    -update log:
        2022-08-10 by Wei Zhao
    -update log:
        2024-09-01 by Duan Shunguo<dsg@tju.edu.cn>
    Parameters
    ----------
        interval: list,
            Time Window.
        srate: int,
            Amplifier setting sample rate.
        events: list,
            Event label.
        patch_size: int,
            Online data patch delivered everytime
    """

    def __init__(
        self, interval: list, srate: float, events: Optional[List[int]] = None,
        patch_size: Optional[int] = None
    ):
        self.events = events
        if events is not None:
            self.interval = [int(i * srate) for i in interval]
            self.latency = 0 if self.interval[1] <= 0 else self.interval[1]
            max_tlim = max(0, self.interval[0], self.interval[1])
            min_tlim = min(0, self.interval[0], self.interval[1])
            size = max_tlim - min_tlim
            if min_tlim >= 0:
                self.epoch_ind = [self.interval[0], self.interval[1]]
            else:
                self.epoch_ind = [
                    self.interval[0] - min_tlim,
                    self.interval[1] - min_tlim,
                ]
        else:
            # continous mode
            self.interval = [int(i * srate) for i in interval]
            self.latency = self.interval[1] - self.interval[0]
            size = self.latency
            self.epoch_ind = [0, size]

        self.patch_size = patch_size
        self.threshold = (
            self.epoch_ind[1] - self.epoch_ind[0]
            if patch_size is not None
            else 0
        )
        self.threshold_ind = (
            self.epoch_ind[1] - patch_size
            if patch_size is not None
            else 0
        )

        self.countdowns: Dict[str, int] = {}
        self.is_rising = True
        super().__init__(size=size)

    def __call__(self, event: int):
        """Record label position.
        Parameters
        ----------
            event: int,
                Online real-time data tagging.
        """
        # add new countdown items
        if self.events is not None:
            event = int(event)
            if event != 0 and self.is_rising:
                if event in self.events:
                    # new_key = hashlib.md5(''.join(
                    # [str(event), str(datetime.datetime.now())])
                    # .encode()).hexdigest()
                    new_key = "".join(
                        [
                            str(event),
                            # datetime.datetime.now().strftime("%Y-%m-%d \
                            #     -%H-%M-%S"),
                        ]
                    )
                    self.countdowns[new_key] = self.latency + 1
                    logger_marker.info("find new event {}".format(new_key))
                self.is_rising = False
            elif event == 0:
                self.is_rising = True
        else:
            if "fixed" not in self.countdowns:
                self.countdowns["fixed"] = self.latency

        drop_items = []
        # update countdowns
        for key, value in self.countdowns.items():
            value = value - 1
            if isinstance(self.patch_size, int) and 0 < value < self.threshold:
                if value % self.patch_size == 0:
                    self.countdowns[key] = value
                    return True
            if value == 0:
                drop_items.append(key)
                logger_marker.info("trigger epoch for event {}".format(key))
            self.countdowns[key] = value

        for key in drop_items:
            del self.countdowns[key]
        if drop_items and self.isfull():
            return True
        return False

    def get_epoch(self):
        """
        Fetch data from buffer.
        If the self.patch_size is not None, the data will be instantly sent even though buffer is not full.
        """
        data = super().get_all()
        if isinstance(self.patch_size, int) and self.threshold_ind > 0:
            return data[self.threshold_ind: self.epoch_ind[1]]
        return data[self.epoch_ind[0]: self.epoch_ind[1]]


class BaseAmplifier:
    """Base Ampifier class.
    -author: Lichao Xu
    -Created on: 2021-04-01
    -update log:
        2022-08-10 by Wei Zhao
    """

    def __init__(self):
        self._markers = {}
        self._workers = {}
        self._exit = threading.Event()

    @abstractmethod
    def recv(self):
        """the minimal recv data function, usually a package."""
        pass

    def start(self):
        """start the loop."""
        for work_name in self._workers:
            logger_amp.info("clear marker buffer")
            self._markers[work_name].clear()
        logger_amp.info("start the loop")
        self._t_loop = threading.Thread(target=self._inner_loop,
                                        name="main_loop")
        self._t_loop.start()

    def _inner_loop(self):
        """Inner loop in the threading."""
        self._exit.clear()
        logger_amp.info("enter the inner loop")
        while not self._exit.is_set():
            try:
                samples = self.recv()
                if samples:
                    self._detect_event(samples)
            except Exception:
                pass
        logger_amp.info("exit the inner loop")

    def stop(self):
        """stop the loop."""
        logger_amp.info("stop the loop")
        self._exit.set()
        logger_amp.info("waiting the child thread exit")
        self._t_loop.join()
        self.clear()

    def _detect_event(self, samples):
        """detect event label"""
        for work_name in self._workers:
            logger_amp.info("process worker-{}".format(work_name))
            marker = self._markers[work_name]
            worker = self._workers[work_name]
            for sample in samples:
                marker.append(sample)
                if marker(sample[-1]) and worker.is_alive():
                    worker.put(marker.get_epoch())

    def up_worker(self, name):
        logger_amp.info("up worker-{}".format(name))
        self._workers['feedback_worker'].start()

    def down_worker(self, name):
        logger_amp.info("down worker-{}".format(name))
        self._workers[name].stop()
        self._workers[name].clear_queue()

    def register_worker(self, name: str,
                        worker: ProcessWorker,
                        marker: Marker):
        logger_amp.info("register worker-{}".format(name))
        self._workers[name] = worker
        self._markers[name] = marker

    def unregister_worker(self, name: str):
        logger_amp.info("unregister worker-{}".format(name))
        del self._markers[name]
        del self._workers[name]

    def clear(self):
        logger_amp.info("clear all workers")
        worker_names = list(self._workers.keys())
        for name in worker_names:
            self._markers[name].clear()
            self.down_worker(name)
            self.unregister_worker(name)


class NeuroScan(BaseAmplifier):
    """An amplifier implementation for NeuroScan device.
    Intercept online data.
    -author: Lichao Xu
    -Created on: 2021-04-01
    -update log:
        2022-08-10 by Wei Zhao
    """

    _COMMANDS = {
        "stop_connect": b"CTRL\x00\x01\x00\x02\x00\x00\x00\x00",
        "start_acq": b"CTRL\x00\x02\x00\x01\x00\x00\x00\x00",
        "stop_acq": b"CTRL\x00\x02\x00\x02\x00\x00\x00\x00",
        "start_trans": b"CTRL\x00\x03\x00\x03\x00\x00\x00\x00",
        "stop_trans": b"CTRL\x00\x03\x00\x04\x00\x00\x00\x00",
        "show_ver": b"CTRL\x00\x01\x00\x01\x00\x00\x00\x00",
        "show_edf": b"CTRL\x00\x03\x00\x01\x00\x00\x00\x00",
        "start_imp": b"CTRL\x00\x02\x00\x03\x00\x00\x00\x00",
        "req_version": b"CTRL\x00\x01\x00\x01\x00\x00\x00\x00",
        "correct_dc": b"CTRL\x00\x02\x00\x05\x00\x00\x00\x00",
        "change_setup": b"CTRL\x00\x02\x00\x04\x00\x00\x00\x00",
    }

    def __init__(
        self,
        device_address: Tuple[str, int] = ("127.0.0.1", 4000),
        srate: float = 1000,
        num_chans: int = 68,
    ):
        super().__init__()
        self.device_address = device_address
        self.srate = srate
        self.num_chans = num_chans
        self.neuro_link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # the size of a package in neuroscan data is
        # srate/25*(num_chans+1)*4 bytes
        self.pkg_size = srate / 25 * (num_chans + 1) * 4
        self.timeout = 2 * 25 / self.srate

    def _unpack_header(self, b_header):
        ch_id = struct.unpack(">4s", b_header[:4])
        w_code = struct.unpack(">H", b_header[4:6])
        w_request = struct.unpack(">H", b_header[6:8])
        pkg_size = struct.unpack(">I", b_header[8:])
        return (ch_id[0].decode("utf-8"), w_code[0], w_request[0], pkg_size[0])

    def _unpack_data(self, num_chans, b_data):
        fmt = ">" + str((num_chans + 1) * 4) + "B"
        samples = (
            np.array(list(struct.iter_unpack(fmt, b_data)), dtype=np.uint8)
            .view(np.int32)
            .astype(np.float64)
        )
        samples[:, -1] = samples[:, -1] - 65280
        samples[:, :-1] = samples[:, :-1] * 0.0298 * 1e-6
        return samples.tolist()

    def _recv(self, num_bytes):
        fragments = []
        b_count = 0
        while b_count < num_bytes:
            try:
                chunk = self.neuro_link.recv(num_bytes - b_count)
            except socket.timeout as e:
                raise e
            b_count += len(chunk)
            fragments.append(chunk)

        b_data = b"".join(fragments)
        return b_data

    def recv(self):
        b_header = self._recv(12)
        header = self._unpack_header(b_header)
        samples = None
        if header[-1] != 0:
            b_data = self._recv(header[-1])
            samples = self._unpack_data(self.num_chans, b_data)
        return samples

    def send(self, message):
        self.neuro_link.sendall(message)

    def set_timeout(self, timeout):
        if self.neuro_link:
            self.neuro_link.settimeout(timeout)

    def command(self, method):
        if method == "connect":
            self.neuro_link.connect(self.device_address)
        elif method == "start_acquire":
            self.send(self._COMMANDS["start_acq"])
            self.set_timeout(None)
            self.recv()
            self.recv()
            self.set_timeout(self.timeout)
        elif method == "stop_acquire":
            self.set_timeout(None)
            self.send(self._COMMANDS["stop_acq"])
            self.recv()
            self.recv()
            self.set_timeout(self.timeout)
        elif method == "start_transport":
            self.send(self._COMMANDS["start_trans"])
            time.sleep(1e-2)
            self.start()
        elif method == "stop_transport":
            self.send(self._COMMANDS["stop_trans"])
            self.stop()
        elif method == "disconnect":
            self.send(self._COMMANDS["stop_connect"])
            if self.neuro_link:
                self.neuro_link.close()
                self.neuro_link = None

    def connect_tcp(self):
        self.neuro_link.connect(self.device_address)

    def start_acq(self):
        self.send(self._COMMANDS["start_acq"])
        self.set_timeout(None)
        self.recv()
        self.recv()
        self.set_timeout(self.timeout)

    def stop_acq(self):
        self.set_timeout(None)
        self.send(self._COMMANDS["stop_acq"])
        self.recv()
        self.recv()
        self.set_timeout(self.timeout)

    def start_trans(self):
        self.send(self._COMMANDS["start_trans"])
        time.sleep(1e-2)
        self.start()

    def stop_trans(self):
        self.send(self._COMMANDS["stop_trans"])
        self.stop()

    def close_connection(self):
        self.send(self._COMMANDS["stop_connect"])
        if self.neuro_link:
            self.neuro_link.close()
            self.neuro_link = None


class Curry8(BaseAmplifier):
    """An amplifier implementation for Curry8.
    Intercept online data.
    -author: Ziyu Zhou
    -Created on: 2023-07-07
    """

    def __init__(
            self,
            device_address: Tuple[str, int] = ("127.0.0.1", 4000),
            srate: float = 1000,
            num_chans: int = 68,
    ):
        super().__init__()
        self.device_address = device_address
        self.srate = srate
        self.num_chans = num_chans
        self.neuro_link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # the size of a package in neuroscan data is
        # srate/25*(num_chans+1)*4 bytes
        self.pkg_size = srate / 25 * (num_chans + 1) * 4
        self.timeout = 2 * 25 / self.srate

    def _unpack_header(self, b_header):
        ch_id = b_header[:4].decode()
        w_code = struct.unpack(">H", b_header[4:6])
        w_request = struct.unpack(">H", b_header[6:8])
        startSample = struct.unpack(">I", b_header[8:12])
        pkg_size = struct.unpack(">I", b_header[12:16])
        return (ch_id, w_code[0], w_request[0], startSample[0], pkg_size[0])

    def _unpack_data(self, num_chans, b_data):
        samples = np.frombuffer(b_data,
                                dtype=np.float32).reshape(-1,
                                                          num_chans).astype(np.float64)
        samples[:, -1] = samples[:, -1] - 65280
        return samples

    def _recv(self, num_bytes):
        fragments = b""
        b_count = 0
        while b_count < num_bytes:
            try:
                chunk = self.neuro_link.recv(num_bytes - b_count)
            except socket.timeout as e:
                raise e
            b_count += len(chunk)
            fragments += chunk

        b_data = fragments
        return b_data

    def recv(self):
        b_header = self._recv(20)
        header = self._unpack_header(b_header)
        if header[-1] != 0:
            b_data = self._recv(header[-1])
            if header[0] == "DATA":
                if header[1] == self.dataType(
                        "Data_Eeg") and header[2] == self.blockType("DataTypeFloat32bit"):
                    samples = self._unpack_data(self.num_chans, b_data)
                    return samples.tolist()
        return []

    def send(self, message):
        self.neuro_link.sendall(message)

    def set_timeout(self, timeout):
        if self.neuro_link:
            self.neuro_link.settimeout(timeout)

    def connect_tcp(self):
        self.neuro_link.connect(self.device_address)

    def start_acq(self):
        self.send(self.command_code("RequestAmpConnect"))
        self.set_timeout(None)

        b_header = self._recv(20)
        header = self._unpack_header(b_header)
        print("start_acq", header)

        self.set_timeout(self.timeout)

    def stop_acq(self):
        self.set_timeout(None)
        self.send(self.command_code("RequestAmpDisonnect"))

        b_header = self._recv(20)
        header = self._unpack_header(b_header)
        print("stop_acq", header)

        self.set_timeout(self.timeout)

    def start_trans(self):  # send data
        self.send(self.command_code("RequestStreamingStart"))
        time.sleep(1e-2)

        b_header = self._recv(20)
        header = self._unpack_header(b_header)
        print("start_trans", header)

        self.start()

    def stop_trans(self):
        self.send(self.command_code("RequestStreamingStop"))
        self.stop()

    def close_connection(self):
        if self.neuro_link:
            self.neuro_link.close()
            self.neuro_link = None

    def update_basic_info(self):
        status, basicInfo, header = self.getBasicInfo()
        if status:
            self.srate = basicInfo["srate"]
            self.num_chans = basicInfo["num_chans"]
            self.basicInfo = basicInfo
            return True
        else:
            return False

    def update_channel_info(self):
        status, channelInfo, header = self.getChannelInfoList()
        if status:
            self.chanelNameList = [x["chanLabel"] for x in channelInfo]
            self.channelInfo = channelInfo
            return True
        else:
            return False

    def getBasicInfo(self):
        maxChans = 300

        # sendCommand
        self.send(self.command_code('RequestBasicInfoAcq'))

        b_header = self._recv(20)
        header = self._unpack_header(b_header)

        if header[0] != 'DATA' \
                or header[1] != self.dataType("Data_Info") \
                or header[2] != self.infoType("InfoType_BasicInfo"):
            return 0, None, header

        # read basicInfo
        b_data = self._recv(header[-1])
        basicInfo = {
            'size': struct.unpack('<I', b_data[0:4])[0],
            'num_chans': struct.unpack('<I', b_data[4:8])[0],
            'srate': struct.unpack('<I', b_data[8:12])[0],
            'dataSize': struct.unpack('<I', b_data[12:16])[0],
            'allowClientToControlAmp': struct.unpack('<I', b_data[16:20])[0],
            'allowClientToControlRec': struct.unpack('<I', b_data[20:24])[0]
        }

        if basicInfo['num_chans'] > 0 and basicInfo['num_chans'] < maxChans and basicInfo['srate'] > 0 and (
                basicInfo['dataSize'] == 2 or basicInfo['dataSize'] == 4):
            status = 1
        else:
            status = 0

        return status, basicInfo, header

    def getChannelInfoList(self):
        numChannels = self.num_chans

        self.send(self.command_code("RequestChannelInfo"))

        b_header = self._recv(20)
        header = self._unpack_header(b_header)

        if header[0] != 'DATA' \
                or header[1] != self.dataType("Data_Info") \
                or header[2] != self.infoType("InfoType_ChannelInfo"):
            status = 0
            infoList = None
            return status, infoList, header
        infoListRaw = self._recv(header[-1])

        offset_channelId = 0
        offset_chanLabel = offset_channelId + 4
        offset_chanType = offset_chanLabel + 80
        offset_deviceType = offset_chanType + 4
        offset_eegGroup = offset_deviceType + 4
        offset_posX = offset_eegGroup + 4
        offset_posY = offset_posX + 8
        offset_posZ = offset_posY + 8
        offset_posStatus = offset_posZ + 8
        offset_bipolarRef = offset_posStatus + 4
        offset_addScale = offset_bipolarRef + 4
        offset_isDropDown = offset_addScale + 4
        offset_isNoFilter = offset_isDropDown + 4

        chanInfoLen = offset_isNoFilter + 4
        chanInfoLen = round(chanInfoLen / 8) * 8

        infoList = []

        for i in range(numChannels):
            j = chanInfoLen * i
            chanInfo = {
                'id': struct.unpack('<I', infoListRaw[j + offset_channelId: j + offset_chanLabel])[0],
                'chanLabel': infoListRaw[j + offset_chanLabel: j + offset_chanType].replace(b'\x00', b'').decode(
                    'utf-8'),
                'chanType': struct.unpack('<I', infoListRaw[j + offset_chanType: j + offset_deviceType])[0],
                'deviceType': struct.unpack('<I', infoListRaw[j + offset_deviceType: j + offset_eegGroup])[0],
                'eegGroup': struct.unpack('<I', infoListRaw[j + offset_eegGroup: j + offset_posX])[0],
                'posX': struct.unpack('<d', infoListRaw[j + offset_posX: j + offset_posY])[0],
                'posY': struct.unpack('<d', infoListRaw[j + offset_posY: j + offset_posZ])[0],
                'posZ': struct.unpack('<d', infoListRaw[j + offset_posZ: j + offset_posStatus])[0],
                'posStatus': struct.unpack('<I', infoListRaw[j + offset_posStatus: j + offset_bipolarRef])[0],
                'bipolarRef': struct.unpack('<I', infoListRaw[j + offset_bipolarRef: j + offset_addScale])[0],
                'addScale': struct.unpack('<f', infoListRaw[j + offset_addScale: j + offset_isDropDown])[0],
                'isDropDown': struct.unpack('<I', infoListRaw[j + offset_isDropDown: j + offset_isNoFilter])[0],
                'isNoFilter': struct.unpack('<II', infoListRaw[j + offset_isNoFilter: j + chanInfoLen])
            }
            infoList.append(chanInfo)
        status = 1

        return status, infoList, header

    def get_server_version(self):
        self.send(self.command_code('RequestVersion'))

        b_header = self._recv(20)
        header = self._unpack_header(b_header)
        print("get_server_version", header)

        b_data = self._recv(header[-1])
        version = struct.unpack("<I", b_data)[0]
        return version

    def controlCode(self, type):
        if type == 'CTRL_FromServer':
            return 1
        elif type == 'CTRL_FromClient':
            return 2
        else:
            return -1

    def receiveType(self, code):
        if code == 1:
            return "StartAmplifier"
        elif code == 2:
            return "StopAmplifier"

    def requestType(self, type):
        if type == 'RequestVersion':
            return 1
        elif type == 'RequestChannelInfo':
            return 3
        elif type == 'RequestBasicInfoAcq':
            return 6
        elif type == 'RequestStreamingStart':
            return 8
        elif type == 'RequestStreamingStop':
            return 9
        elif type == 'RequestAmpConnect':
            return 10
        elif type == 'RequestAmpDisconnect':
            return 11
        elif type == 'RequestDelay':
            return 16
        else:
            return -1

    def dataType(self, type):
        if type == 'Data_Info':
            return 1
        elif type == 'Data_Eeg':
            return 2
        elif type == 'Data_Events':
            return 3
        elif type == 'Data_Impedance':
            return 4
        else:
            return -1

    def infoType(self, type):
        if type == 'InfoType_Version':
            return 1
        elif type == 'InfoType_BasicInfo':
            return 2
        elif type == 'InfoType_ChannelInfo':
            return 4
        elif type == 'InfoType_StatusAmp':
            return 7
        elif type == 'InfoType_Time':
            return 9
        else:
            return -1

    def blockType(self, t):
        d = -1
        if t == 'DataTypeFloat32bit':
            d = 1
        elif t == 'DataTypeFloat32bitZIP':
            d = 2
        elif t == 'DataTypeEventList':
            d = 3
        return d

    def command_code(self, method):
        c_chID = b"CTRL"
        w_Code = struct.pack('>H', self.controlCode('CTRL_FromClient'))
        w_Request = struct.pack('>H', self.requestType(method))
        un_Sample = struct.pack('>I', 0)
        un_Size = struct.pack('>I', 0)
        un_SizeUn = struct.pack('>I', 0)

        header = c_chID + w_Code + w_Request + un_Sample + un_Size + un_SizeUn
        return header

    def __del__(self):
        print("The session has been disconnected!")
        self.close_connection()


class Neuracle(BaseAmplifier):
    """ An amplifier implementation for neuracle devices.
    -author: Jie Mei
    -Created on: 2022-12-04

    Brief introduction:
    This class is a class for get package data from Neuracle device. To use
    this class, you must start the Neusen W software first, and then click
    the DataService icons on the right part and set parameter. The default
    port is 8712, and you do not need to modifiy it.
    (warning, this class was developed under Newsen W 2.0.1 version, we are
    not sure if it supports the newer version. You could ask for support
    from the Neuracle company.)

    Args:
        device_address: (ip, port)
        srate: sample rate of device, the default value of Neuracle is 1000
        num_chans: channel of data, for Neuracle, including data
                    channel and trigger channel
    """

    def __init__(self,
                 device_address: Tuple[str, int] = ('127.0.0.1', 8712),
                 srate=1000,
                 num_chans=9):
        super().__init__()
        self.device_address = device_address
        self.srate = srate
        self.num_chans = num_chans
        self.tcp_link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._update_time = 0.04
        self.pkg_size = int(
            self._update_time *
            4 *
            self.num_chans *
            self.srate)

    def set_timeout(self, timeout):
        if self.tcp_link:
            self.tcp_link.settimeout(timeout)

    def recv(self):
        # wait for the socket available
        data = None
        # rs, _, _ = select.select([self.tcp_link], [], [], 9)
        try:
            raw_data = self.tcp_link.recv(self.pkg_size)
        except Exception:
            self.tcp_link.close()
            print("Can not receive data from socket")
        else:
            data, evt = self._unpack_data(raw_data)
            data = data.reshape(len(data) // self.num_chans, self.num_chans)
        return data.tolist()

    def _unpack_data(self, raw):
        len_raw = len(raw)
        event, hex_data = [], []
        # unpack hex_data in row
        hex_data = raw[:len_raw - np.mod(len_raw, 4 * self.num_chans)]
        n_item = int(len(hex_data) / 4 / self.num_chans)
        format_str = '<' + (str(self.num_chans) + 'f') * n_item
        unpack_data = struct.unpack(format_str, hex_data)

        return np.asarray(unpack_data), event

    def connect_tcp(self):
        self.tcp_link.connect(self.device_address)

    def start_trans(self):
        time.sleep(1e-2)
        self.start()

    def stop_trans(self):
        self.stop()

    def close_connection(self):
        if self.tcp_link:
            self.tcp_link.close()
            self.tcp_link = None


class LSLInlet:
    """Base class for a intlet"""

    def __init__(self, info: pylsl.StreamInfo) -> None:
        self.inlet = pylsl.StreamInlet(
            info, max_buflen=3,
            processing_flags=pylsl.proc_clocksync | pylsl.proc_dejitter)

        self.name = info.name()
        self.channel_count = info.channel_count()

    def stream_action(self):
        pass


class DataInlet(LSLInlet):
    dtypes = [[], np.float32, np.float64, None,
              np.int32, np.int16, np.int8, np.int64]

    def __init__(self, info: pylsl.StreamInfo) -> None:
        super().__init__(info)
        # Define two queue for storage the data retrieved from device
        # and their timestamp range.
        self.data_queue: queue.Queue[Any] = queue.Queue(3)

    def stream_action(self):
        samples, ts = self.inlet.pull_chunk(
            timeout=0.0, max_samples=40)
        if ts:
            samples = np.asarray(samples)
            ts = np.asarray(ts)
            pack_data = np.hstack((samples, ts.reshape((-1, 1))))
            self.data_queue.put(pack_data)

    def get_data(self):
        if self.data_queue.full():
            data = self.data_queue.get()
            return data
        else:
            return np.asarray([0])


class MarkerInlet(LSLInlet):
    def __init__(self, info: pylsl.StreamInfo) -> None:
        super().__init__(info)

    def stream_action(self):
        marker_value, marker_ts = self.inlet.pull_sample(0.0)
        if marker_ts:
            # cache = []
            # for content, ts in zip(marker_value, marker_ts):
            try:
                int_label = int(marker_value[0])
            except Exception:
                raise ValueError(
                    "The marker value: {} can not be \
                        typed into int".format(marker_value))
                # cache.append([int_label, ts])
            return [int_label, marker_ts]
        else:
            return []


class LSLapps():
    """An amplifier implementation for Lab streaming layer (LSL) apps.
    LSL ref as: https://github.com/sccn/labstreaminglayer
    The LSL provides many builded apps for communiacting with varities
    of devices, and some of the are EEG acquiring device, like EGI, g.tec,
    DSI and so on. For metabci, here we just provide a pathway for reading
    lsl data streams, which means as long as the the LSL providing the app,
    the metabci could support its online application. Considering the
    differences among different devices for transfering the event trigger.
    YOU MUST BE VERY CAREFUL to determine wethher the data stream reading
    from the LSL apps contains a event channel. For example, the neuroscan
    synamp II will append a extra event channel to the raw data channel.
    Because we do not have chance to test each device that LSL supported, so
    please modify this class before using with your own condition.
    """

    def __init__(self, ):
        super().__init__()
        self.marker_inlet = None
        self.data_inlet = None
        self.device_data = None
        self.marker_data = None
        self.marker_cache = list()
        self.marker_count = 0
        self.streams_count = 0
        self.pending_stream = []
        self.data_response = np.zeros(1)
        self.bg_stream_checker = pylsl.ContinuousResolver()
        time.sleep(1.5)
        self.stream_checker_threading = threading.Thread(
            target=self.stream_checker, name="stream_checker")
        self.stream_checker_threading.start()

    def stream_checker(self):
        while True:
            streams = self.bg_stream_checker.results()
            if len(streams) != self.streams_count:
                self.streams_count = len(streams)
                for info in streams:
                    if info.type() == 'Markers':
                        if info.nominal_srate() != pylsl.IRREGULAR_RATE \
                                or info.channel_format() != pylsl.cf_string:
                            print('Invalid marker stream ' + info.name())
                        print('Adding marker inlet: ' + info.name())
                        self.marker_inlet = MarkerInlet(info)
                    elif info.nominal_srate() != pylsl.IRREGULAR_RATE \
                            and info.channel_format() != pylsl.cf_string:
                        print('Adding data inlet: ' + info.name())
                        self.data_inlet = DataInlet(info)
                    else:
                        print('Don\'t know what to do \
                                with stream ' + info.name())
            time.sleep(0.5)

    def recv(self):
        if self.marker_inlet is not None:
            self.marker_data = self.marker_inlet.stream_action()
        # Check if there are markers retriving from the stream.
        if self.marker_data:
            self.marker_cache.append(self.marker_data)
            # print("Catch a trigger, content is: {}".format(self.marker_data))
        if self.data_inlet is not None:
            self.data_inlet.stream_action()
            self.data_response = self.data_inlet.get_data()
        # Check if there are devices data from the stream. Because we kept
        # a buffer, so the data will be delay about 80points. In case we
        # miss the labels
        if self.data_response.any():
            device_data = self.data_response
            epoch_length = device_data.shape[0]
            # Create a zero vector as label line
            label_line = np.zeros(epoch_length)
            # Find the label position
            for label in self.marker_cache:
                position = device_data[:, -1].searchsorted(label[-1])
                # The smaller index in the marker cache means a earlier label
                if position >= epoch_length:
                    # IF larger than the epoch max index, we say the timestamp
                    # is out of the range of current device epoch.
                    break
                else:
                    label_line[position] = int(label[0])
                    # print("The trigger position has been \
                    #       assigned to {}".format(position))
                    # print("LSL clock delta: \
                    #         {}".format(label[-1]-device_data[position, -1]))
                    # POP out the current index
                    self.marker_cache.remove(label)
            # Replaced the last column of device_data as the trigger column
            device_data[:, -1] = label_line
            return device_data.tolist()
        else:
            return []

    def start_trans(self):
        time.sleep(1e-2)
        self.start()

    def stop_trans(self):
        self.stop()


class HTOnlineSystem(BaseAmplifier):
    """
    An amplifier implementation for digital electroencephalograph device. It will analog amplify the collected
    EEG signals, analog filter them and convert them into digital signals. Then it is transmitted to the host
    computer EEG acquisition software through Ethernet for data display and storage.

    author: Wei Zhao <vivian@tju.edu.cn>

    Created on: 2023-12-4

    update log:


    Parameters
    ----------
    device_address : Tuple[ip : str, port : int]
        ip : IP address of the collection host computer.
        port : The port number.
    srate : float
        Sampling Rate, default is 1000.
    packet_samples: float
        The number of sampling points contained in each data packet, default is 100.
    num_chans: int
        Number of channels, default is 32.

    Attributes
    ----------
    tcp_link : socket object
        Socket object used for TCP connections.
    packet_points : int
        The number of sample points for all channels contained in the data packet.
    pkg_size : int
        The number of bytes occupied by the data packet.
    timeout: float
        Overtime time.

    Raises
    ----------
    ValueError
        Srate mismatch.
        Samples for each package mismatch.
        Num of chans mismatch.

    """

    _COMMANDS = {
        "start_acq": bytes([165, 16, 1, 90]),
        "stop_acq": bytes([165, 16, 2, 90]),
        "get_srate": bytes([165, 1, 1, 90]),
        "get_samples": bytes([165, 1, 2, 90]),
        "get_num_chs": bytes([165, 1, 3, 90]),
        "get_name_chs": bytes([165, 1, 4, 90])
    }

    def __init__(
        self,
        device_address: Tuple[str, int] = ("127.0.0.1", 4000),
        srate: float = 1000,
        packet_samples: float = 100,
        num_chans: int = 32
    ):
        super().__init__()
        self.device_address = device_address
        self.srate = srate
        self.packet_samples = packet_samples
        self.tcp_link = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.num_chans = num_chans
        self.packet_points = (num_chans + 1) * packet_samples
        self.pkg_size = self.packet_points * 4
        self.timeout = 2 * 25 / self.srate

    def _unpack_header(self, b_header):
        """
        Unpack header.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------
        b_header: bytes
            Frame header to be unpacked.

        Returns
        ----------
        upack_header :  cell(header : int, attribute_id : int, attribute_num : int, pkg_size : int)
        header : int
            Frame header.
        attribute_id : int
            The attribute id.
        attribute_num : int
            Number of attribute values.
        pkg_size : int
            Number of bytes in all attribute values

        """

        header = struct.unpack("<B", b_header[:1])
        attribute_id = struct.unpack("<B", b_header[1:2])
        attribute_num = struct.unpack("<H", b_header[2:4])
        pkg_size = struct.unpack("<I", b_header[4:])
        return (header[0], attribute_id[0], attribute_num[0], pkg_size[0])

    def _unpack_data(self, b_data):
        """
        Unpack data.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------
        b_data: bytes
            Data to be unpacked.

        Returns
        ----------
        samples :  list
            Unpacked data.

        """

        fmt = "<" + str(self.packet_points) + "f"
        samples = np.array(struct.unpack(fmt, b_data))  # 解开包
        samples = samples.reshape(-1, self.num_chans + 1)
        return samples.tolist()

    def _recv(self, num_bytes):
        """
        Receive the specified bytes of data.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------
        num_bytes: int
            Number of bytes to accept.

        Returns
        ----------
        b_data:  bytes
            Received data of specified byte size.

        """

        fragments = []
        b_count = 0
        while b_count < num_bytes:
            try:
                chunk = self.tcp_link.recv(num_bytes - b_count)
            except socket.timeout as e:
                raise e
            b_count += len(chunk)
            fragments.append(chunk)

        b_data = b"".join(fragments)
        return b_data

    def recv(self):
        """
        The minimal recv data function, usually a package.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------
        samples:  bytes
            An unpacked data packet.

        """

        samples = None
        try:
            b_header = self._recv(8)
            header = self._unpack_header(b_header)
            if header[-1] == self.pkg_size:
                raw_data = self._recv(self.pkg_size)
                self._recv(1)

        except Exception:
            self.tcp_link.close()
            print("Can not receive data from socket")
        else:
            samples = self._unpack_data(raw_data)
        return samples

    def send(self, message):
        """
        Send command.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------
        samples: bytes
            The command bytes needed to be sent.

        Returns
        ----------

        """

        self.tcp_link.sendall(message)

    def get_srate(self):
        """
        Get the sampling rate of the device.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------
        srate : int
            The sampling rate of the device.

        """

        self.tcp_link.sendall(self._COMMANDS["get_srate"])
        b_data = self._recv(13)
        srate = int.from_bytes(b_data[8:10], "little")
        return srate

    def get_samples(self):
        """
        Get the number of sample points contained in each data packet of the device.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:


        Parameters
        ----------

        Returns
        ----------
        num_samples : int
            The number of sample points contained in each data packet.

        """

        self.tcp_link.sendall(self._COMMANDS["get_samples"])
        b_data = self._recv(13)
        num_samples = int.from_bytes(b_data[8:10], "little")
        return num_samples

    def get_num_chs(self):
        """
        Get the number of channels of the device.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------
        num_chs : int
            The number of channels of the device.

        """

        self.tcp_link.sendall(self._COMMANDS["get_num_chs"])
        b_data = self._recv(13)
        num_chs = int.from_bytes(b_data[8:10], "little")
        return num_chs

    def get_name_chans(self):
        """
        Get the channels used by the devices.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------
        chs_list : str
            The channels used by the devices.

        """

        self.tcp_link.sendall(self._COMMANDS["get_name_chs"])
        b_header = self._recv(8)
        header = self._unpack_header(b_header)
        samples = None
        attr_nums = (self.num_chans + 1) * 8
        if header[-1] == attr_nums:
            b_data = self._recv(attr_nums)
            samples = struct.unpack("<" + str(attr_nums) + "B", b_data)
            self._recv(1)  # 帧尾
        chs_list = []
        ch = ""
        for sample in samples:
            if chr(sample) == "\t":
                chs_list.append(ch)
                ch = ""
            elif chr(sample) != " ":
                ch += chr(sample)
        return chs_list

    def set_timeout(self, timeout):
        """
        Set timeout.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------
        timeout: float
            Overtime time.

        Returns
        ----------

        """

        if self.tcp_link:
            self.tcp_link.settimeout(timeout)

    def connect_tcp(self):
        """
        Establish tcp connection.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------

        """

        self.tcp_link.connect(self.device_address)
        if self.get_srate() != self.srate:
            raise ValueError("Srate mismatch.")
        if self.get_samples() != self.packet_samples:
            raise ValueError("Samples for each package mismatch.")
        if self.get_num_chs() != self.num_chans + 1:
            raise ValueError("Num of chans mismatch.")

    def close_connection(self):
        """
        Close tcp connection.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------

        """
        if self.tcp_link:
            self.tcp_link.close()
            self.tcp_link = None

    def start_acq(self):
        """
        Start acquiring data.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------

        """
        self.send(self._COMMANDS["start_acq"])
        time.sleep(1e-2)
        self.start()

    def stop_acq(self):
        """
        Stop acquiring data.

        author: Wei Zhao <vivian@tju.edu.cn>

        Created on: 2023-12-4

        update log:

        Parameters
        ----------

        Returns
        ----------

        """
        self.send(self._COMMANDS["stop_acq"])
        self.stop()

class BrainVisionRDARecorder:
    """
    BrainVision RDA 采集器。

    第一阶段用途：
    1. 连接 BrainVision Recorder RDA TCP；
    2. 后台读取 EEG 数据；
    3. 后台读取 SmartHomeP300 LSL marker；
    4. 采集结束后保存 eeg / stim / marker / meta。
    """

    def __init__(
        self,
        host="localhost",
        port=51244,
        marker_source_id="brain_controlled_furniture_marker",
        timeout=5.0,
    ):
        self.host = host
        self.port = port
        self.marker_source_id = marker_source_id
        self.timeout = timeout

        self.sock = None
        self.connected = False

        self.channel_count = None
        self.sampling_interval = None
        self.srate = None
        self.resolutions = None
        self.channel_names = None

        self._stop_event = threading.Event()
        self._reader_thread = None
        self._marker_thread = None
        self._lock = threading.Lock()

        self._eeg_blocks = []
        self._time_blocks = []
        self._markers = []

        self._sample_count = 0
        self.save_root = None

        self._reader_error = None
        self._first_block_event = threading.Event()

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect((self.host, self.port))

        # 读取 RDA Start 消息，拿到通道数、采样率、通道名
        while True:
            msg_type, rawdata = self._read_message()

            if msg_type == 1:
                (
                    self.channel_count,
                    self.sampling_interval,
                    self.resolutions,
                    self.channel_names,
                ) = self._parse_properties(rawdata)

                # BrainVision RDA samplingInterval 单位通常是 microseconds
                self.srate = 1e6 / float(self.sampling_interval)

                self.connected = True
                return self

            if msg_type == 3:
                raise RuntimeError("BrainVision RDA stopped before start.")

    def wait_for_data_block(self, timeout=2.0):
        """
        检查连接后是否真的收到 EEG 数据。
        超过 timeout 秒没有收到 msg_type=4，就返回 False。
        """
        if self.sock is None:
            return False

        deadline = time.time() + timeout
        old_timeout = self.sock.gettimeout()

        try:
            while time.time() < deadline:
                remain = deadline - time.time()

                if remain <= 0:
                    return False

                self.sock.settimeout(min(0.5, remain))

                try:
                    msg_type, rawdata = self._read_message()
                except socket.timeout:
                    continue

                if msg_type == 1:
                    (
                        self.channel_count,
                        self.sampling_interval,
                        self.resolutions,
                        self.channel_names,
                    ) = self._parse_properties(rawdata)

                    self.srate = 1e6 / float(self.sampling_interval)
                    self.connected = True

                elif msg_type == 4:
                    block_id, points, data, rda_markers = self._parse_data(rawdata)

                    if points > 0 and data is not None and data.size > 0:
                        return True

                elif msg_type == 3:
                    return False

            return False

        except Exception as e:
            print("[RDA] wait_for_data_block failed:", repr(e))
            return False

        finally:
            try:
                self.sock.settimeout(old_timeout)
            except Exception:
                pass

    # 同时发生的两条线程
    def start_recording(self, save_root):
        if not self.connected:
            raise RuntimeError("RDA device is not connected.")

        self.save_root = Path(save_root)
        self.save_root.mkdir(parents=True, exist_ok=True)

        self._stop_event.clear()

        self._eeg_blocks = []
        self._time_blocks = []
        self._markers = []
        self._sample_count = 0

        # 新增：清空上一轮采集的错误状态
        self._reader_error = None

        # 新增：清空“是否已经收到第一个 EEG 数据块”的标志
        self._first_block_event.clear()

        self._reader_thread = threading.Thread(
            target=self._reader_loop,       # 线程函数
            name="BrainVisionRDAReader",
            daemon=True,
        )
        self._reader_thread.start()

        self._marker_thread = threading.Thread(
            target=self._marker_loop,
            name="SmartHomeMarkerReader",
            daemon=True,
        )
        self._marker_thread.start()

    # 采集结束后
    def stop_recording(self, run_id=None, **kwargs):
        self._stop_event.set()

        if self._reader_thread is not None:
            self._reader_thread.join(timeout=3.0)

        if self._marker_thread is not None:
            self._marker_thread.join(timeout=3.0)

        with self._lock:
            has_data = len(self._eeg_blocks) > 0

        if not has_data:
            if self._reader_error is not None:
                raise RuntimeError(f"没有采集到 EEG 数据，采集线程错误：{self._reader_error}")

            raise RuntimeError(
                "没有采集到 EEG 数据。说明 RDA 连接成功，但采集期间没有收到 msg_type=4 数据块。"
            )


        self._save()    #数据保存

    def get_snapshot(self):
        """
        在线实时预测用：读取当前 EEG 缓存和 marker 缓存。

        返回：
            eeg_ch_time: channels × samples
            sample_times: samples
            markers: list[dict]
            channel_names: list[str]
        """

        with self._lock:
            if len(self._eeg_blocks) == 0:
                return None, None, [], self.channel_names

            # self._eeg_blocks 里面是 samples × channels
            eeg_samples_ch = np.concatenate(self._eeg_blocks, axis=0)
            sample_times = np.concatenate(self._time_blocks, axis=0)

            markers = [dict(m) for m in self._markers]

        eeg_ch_time = eeg_samples_ch.T

        # 把 LSL marker 的时间戳换成 EEG sample 点
        for marker in markers:
            if marker.get("sample") is None:
                marker_time = float(marker["time"])
                marker["sample"] = int(np.searchsorted(sample_times, marker_time))

        return eeg_ch_time, sample_times, markers, self.channel_names

    def close(self):
        try:
            self._stop_event.set()
            if self.sock is not None:
                self.sock.close()
        finally:
            self.connected = False

    def _reader_loop(self):
        while not self._stop_event.is_set():
            try:
                msg_type, rawdata = self._read_message()

            except socket.timeout as e:
                self._reader_error = RuntimeError(
                    "RDA 读取超时：已经连接到设备，但没有收到 EEG 数据块。"
                    "请检查 BrainVision Recorder 是否处于 Monitoring/Recording 状态，"
                    "以及 RDA TCP 数据输出是否开启。"
                )
                break

            except Exception as e:
                self._reader_error = e
                break

            if msg_type == 1:
                (
                    self.channel_count,
                    self.sampling_interval,
                    self.resolutions,
                    self.channel_names,
                ) = self._parse_properties(rawdata)

                self.srate = 1e6 / float(self.sampling_interval)
                # 连接阶段可以 timeout，但正式采集阶段不要因为短暂无数据直接断掉
                self.sock.settimeout(None)

                self.connected = True
                return self

            # EEG 数据块
            elif msg_type == 4:
                block_id, points, data, rda_markers = self._parse_data(rawdata)
                # print('data.shape:', data.shape)  #(5,32)

                if points <= 0:
                    continue

                # 生成每个 sample 对应的 LSL 时间
                block_end_time = pylsl.local_clock()
                sample_times = (
                        block_end_time
                        - np.arange(points - 1, -1, -1, dtype=float) / self.srate
                )

                with self._lock:
                    block_start_sample = self._sample_count
                    self._sample_count += points
                    # print('sample_times', sample_times)
                    self._time_blocks.append(sample_times)  # 缓存每个sample 对应的 LSL 时间
                    self._eeg_blocks.append(data)           # 缓存EEG data


                self._first_block_event.set()

            elif msg_type == 3:
                self._reader_error = RuntimeError("RDA 收到 Stop 消息，Recorder 停止输出数据。")
                break

    # marker 读取线程
    def _marker_loop(self):
        inlet = None

        while not self._stop_event.is_set():
            try:
                if inlet is None:
                    streams = pylsl.resolve_byprop(
                        "source_id",
                        self.marker_source_id,
                        timeout=0.2,
                    )

                    if not streams:
                        continue

                    inlet = pylsl.StreamInlet(streams[0])

                sample, timestamp = inlet.pull_sample(timeout=0.0)

                if sample is None:
                    continue

                code = int(sample[0])

                if code == 0:
                    continue

                with self._lock:
                    print('code:', code)    # trigger
                    self._markers.append(
                        {
                            "code": code,
                            "time": float(timestamp),
                            "sample": None,
                            "source": "lsl",
                            "description": "",
                        }
                    )

            except Exception:
                inlet = None

    def _save(self, run_id=None):
        if run_id is None:
            run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        with self._lock:
            if len(self._eeg_blocks) == 0:
                raise RuntimeError("No EEG data collected.")

            # eeg: samples × channels
            eeg = np.concatenate(self._eeg_blocks, axis=0)

            # sample_times: samples
            sample_times = np.concatenate(self._time_blocks, axis=0)

            markers = list(self._markers)

        # 转成 channels × samples
        eeg_ch_time = eeg.T

        # stim_full 里面保留所有 trigger，包括 90-97 页面开始/结束 trigger（建 trigger 通道）
        stim_full = np.zeros(sample_times.shape[0], dtype=np.int32)

        marker_rows = []

        for marker in markers:
            code = int(marker["code"])

            if marker["sample"] is not None:
                sample_index = int(marker["sample"])
            else:
                sample_index = int(np.searchsorted(sample_times, marker["time"]))

            # 根据 LSL marker 时间戳，在 EEG sample_times 里找到最接近的位置，然后把 trigger code 写到 stim_full 的对应 sample 点上。
            if 0 <= sample_index < len(stim_full):
                stim_full[sample_index] = code

            marker_rows.append(
                {
                    "code": code,
                    "time": marker.get("time"),
                    "sample": sample_index,
                    "source": marker.get("source", ""),
                    "description": marker.get("description", ""),
                }
            )

        # 用 stim_full 定位页面边界
        page_config = {
            "Main": {
                "start_code": 90,
                "end_code": 91,
            },
            "Phone": {
                "start_code": 92,
                "end_code": 93,
            },
            "TV": {
                "start_code": 94,
                "end_code": 95,
            },
            "AC": {
                "start_code": 96,
                "end_code": 97,
            },
        }

        # 训练用 stim：去掉 90-97 页面开始/结束 trigger
        # 很重要：否则旧 read_data 可能把 90 当成一个 sequence 的开始，导致 true_by 错乱。
        stim_train = stim_full.copy()
        stim_train[(stim_train >= 90) & (stim_train <= 97)] = 0

        # 33 × samples
        raw_33 = np.vstack(
            [
                eeg_ch_time,
                stim_train[None, :],
            ]
        )

        save_root = Path(self.save_root)
        save_root.mkdir(parents=True, exist_ok=True)

        # 可选：保存整段完整数据，方便排查问题
        np.save(save_root / f"{run_id}_raw33_all_pages.npy", raw_33)
        np.save(save_root / f"{run_id}_stim_full.npy", stim_full)
        np.save(save_root / f"{run_id}_sample_times.npy", sample_times)

        # 按页面切分
        for page_name, cfg in page_config.items():
            page_dir = save_root / page_name
            page_dir.mkdir(parents=True, exist_ok=True)

            start_positions = np.where(stim_full == cfg["start_code"])[0]
            end_positions = np.where(stim_full == cfg["end_code"])[0]

            if len(start_positions) == 0:
                print(f"[WARN] {page_name}: 没有找到 page_start trigger {cfg['start_code']}")
                continue

            if len(end_positions) == 0:
                print(f"[WARN] {page_name}: 没有找到 page_end trigger {cfg['end_code']}")
                continue

            # 正常情况下每个页面一次采集只有一个 start 和一个 end
            start_sample = int(start_positions[0])

            valid_ends = end_positions[end_positions > start_sample]

            if len(valid_ends) == 0:
                print(f"[WARN] {page_name}: 没有找到 start 之后的 page_end trigger")
                continue

            end_sample = int(valid_ends[0])

            # 加 1 是为了包含 end_sample 当前点
            page_raw_33 = raw_33[:, start_sample:end_sample + 1]

            file_name = f"{run_id}_P300_Speller_Block.npy"
            np.save(page_dir / file_name, page_raw_33)

            # 每个页面单独保存 stim，方便调试
            np.save(page_dir / f"{run_id}_stim.npy", page_raw_33[-1, :])

            print(
                f"[SAVE] {page_name}: {page_raw_33.shape} -> {page_dir / file_name}"
            )

        # 保存 marker 表
        with open(save_root / f"{run_id}_markers.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["code", "time", "sample", "source", "description"],
            )
            writer.writeheader()
            writer.writerows(marker_rows)

        meta = {
            "run_id": run_id,
            "format": "33 x samples",
            "eeg_channels": int(eeg_ch_time.shape[0]),
            "stim_channel": "last row",
            "total_samples": int(raw_33.shape[1]),
            "srate": self.srate,
            "channel_names": self.channel_names,
            "page_dirs": ["Main", "Phone", "TV", "AC"],
            "note": "Saved page npy files use 33 channels. The last row is trigger. Page start/end triggers 90-97 are removed from training stim channel.",
        }

        with open(save_root / f"{run_id}_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def _read_message(self):
        raw_header = self._recv_all(24)
        _, _, _, _, msg_size, msg_type = struct.unpack("<llllLL", raw_header)
        rawdata = self._recv_all(msg_size - 24)
        return msg_type, rawdata

    def _recv_all(self, size):
        data = b""
        while len(data) < size:
            chunk = self.sock.recv(size - len(data))
            if not chunk:
                raise RuntimeError("RDA connection broken.")
            data += chunk
        return data

    def _parse_properties(self, rawdata):
        channel_count, sampling_interval = struct.unpack("<Ld", rawdata[:12])

        resolutions = []
        for ch_i in range(channel_count):
            start = 12 + ch_i * 8
            resolutions.append(struct.unpack("<d", rawdata[start:start + 8])[0])

        channel_names_raw = rawdata[12 + 8 * channel_count:]
        channel_names = self._split_zero_strings(channel_names_raw)

        return channel_count, sampling_interval, resolutions, channel_names

    def _parse_data(self, rawdata):
        block_id, points, marker_count = struct.unpack("<LLL", rawdata[:12])

        data_start = 12
        data_end = data_start + 4 * points * self.channel_count

        data = np.frombuffer(
            rawdata[data_start:data_end],
            dtype="<f4",
        ).reshape(points, self.channel_count)

        markers = []
        index = data_end

        for _ in range(marker_count):
            marker_size = struct.unpack("<L", rawdata[index:index + 4])[0]

            position, points_m, channel = struct.unpack(
                "<LLl",
                rawdata[index + 4:index + 16],
            )

            typedesc = self._split_zero_strings(rawdata[index + 16:index + marker_size])

            marker_type = typedesc[0] if len(typedesc) > 0 else ""
            description = typedesc[1] if len(typedesc) > 1 else ""

            markers.append(
                {
                    "position": position,
                    "points": points_m,
                    "channel": channel,
                    "type": marker_type,
                    "description": description,
                }
            )

            index += marker_size

        return block_id, points, data, markers

    def _split_zero_strings(self, raw):
        strings = []
        current = b""

        for value in raw:
            if value != 0:
                current += bytes([value])
            else:
                if current:
                    strings.append(current.decode("utf-8", errors="ignore"))
                    current = b""

        if current:
            strings.append(current.decode("utf-8", errors="ignore"))

        return strings

    def _marker_desc_to_int(self, description):
        if description is None:
            return None

        text = str(description).strip()

        # 兼容 BrainVision 常见 marker，例如 "S  1"、"R 12"、"100"
        match = re.search(r"(\d+)$", text)

        if match is None:
            return None

        return int(match.group(1))