# SPDX-License-Identifier: GPL-3.0-only
"""Watch local emulator transports and publish verified preview connections."""
from dataclasses import dataclass, field
import subprocess
import threading
import time

from .android import (AdbDevice, InputGate, NO_WINDOW, emulator_selection, find_adb,
                      loopback_port, supported_serial)
from .mumu import MuMuInstance


@dataclass(frozen=True)
class DeviceChoice:
    adb: str
    serial: str
    instance: str
    mumu: MuMuInstance | None = field(default=None, compare=False)
    transport_id: str | None = field(default=None, compare=False)
    gate: InputGate = field(default_factory=InputGate, compare=False)
    framework: tuple[bytes, int] | None = field(default=None, compare=False)

    def framework_restarted_since(self, previous):
        return (self == previous and self.framework is not None and previous.framework is not None
                and self.framework[0] == previous.framework[0] and self.framework[1] != previous.framework[1])

    @property
    def name(self):
        return "MuMu" if loopback_port(self.serial) is not None else self.instance


def snapshots(stream):
    # adb prefixes each list (including an empty list) with four hex digits.
    # Text mode undoes the Windows CLI's CRLF expansion. Latin-1 keeps byte counts.
    while header := stream.read(4):
        if len(header) != 4:
            raise OSError("ADB 设备列表不完整")
        size = int(header, 16)
        payload = stream.read(size)
        if len(payload) != size:
            raise OSError("ADB 设备列表不完整")
        online = {}
        for line in payload.splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[1] == "device" and supported_serial(fields[0]):
                transport = next((v.removeprefix("transport_id:") for v in fields[2:]
                                  if v.startswith("transport_id:")), "")
                online[fields[0]] = transport if transport.isdecimal() else None
        yield online


class ConnectionMonitor:
    def __init__(self, adb, serial, results):
        self.adb, self.serial, self.results = adb, serial, results
        self.stop = threading.Event()
        self.changed = threading.Event()
        self.lock = threading.Lock()
        self.process = None
        self.online = None
        self.error = "正在监听模拟器"
        self.choice = self.last_report = None
        self.previous_choice = None
        self.reopen_gate = InputGate()  # Only authorizes the verified MuMu process to relaunch.
        self.mumu = None
        self.next_reopen = self.next_connect = 0.

    def start(self):
        threading.Thread(target=self.run, name="toolbox-connect", daemon=True).start()

    def close(self):
        self.stop.set()
        self.reopen_gate.disconnect()
        with self.lock:
            if self.choice:
                self.choice.gate.disconnect()
            if self.process:
                self.process.terminate()
        self.changed.set()

    def update(self, online, error=""):
        with self.lock:
            if self.choice and (online is None or self.choice.serial not in online
                                or online[self.choice.serial] != self.choice.transport_id):
                self.choice.gate.disconnect()
            self.online, self.error = online, error
        self.changed.set()

    def track(self):
        long_list = True
        while not self.stop.is_set():
            received = False
            try:
                with self.lock:
                    if self.stop.is_set():
                        return
                    command = [self.adb, "track-devices"] + (["-l"] if long_list else [])
                    self.process = process = subprocess.Popen(
                        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                        encoding="latin-1", creationflags=NO_WINDOW)
                with process:
                    try:
                        for online in snapshots(process.stdout):
                            received = True
                            self.update(online)
                    finally:
                        if process.poll() is None:
                            process.terminate()
                if not received and process.returncode:
                    long_list = False  # Older vendor clients may only support the short format.
                self.update(None, "ADB 监听已断开，正在重新连接")
            except (OSError, ValueError) as exc:
                self.update(None, f"正在重试 ADB 监听 · {exc}")
            finally:
                with self.lock:
                    self.process = None
            self.stop.wait(2)

    def report(self, options, choice, message):
        report = (tuple(options), id(choice), message)
        if report != self.last_report:
            self.last_report = report
            self.results.put((self, self.adb, report[0], choice, message))

    def reconcile(self):
        choice = self.choice
        if choice and choice.framework and not choice.gate.disconnected:
            device = AdbDevice(choice.adb, choice.serial, choice.gate, transport_id=choice.transport_id)
            try:
                framework = device.framework_process()
            except OSError:
                return  # A transport error revokes the gate; reconcile it on the next pass.
            if framework != choice.framework:
                choice.gate.disconnect()
        with self.lock:
            online, error = self.online, self.error
            choice = self.choice
            if choice and choice.gate.disconnected:
                self.previous_choice = choice
                self.choice = None
                self.next_reopen = time.monotonic() + 3
                self.report(online or {}, None, "模拟器连接中断，正在等待重连")
        if online is None:
            self.report((), None, error)
            return
        if self.choice:
            self.report(online, self.choice, "")
            return

        serial = self.serial
        if port := loopback_port(serial):
            serial = next((s for s in online if loopback_port(s) == port), serial)
        elif not serial and len(online) == 1:
            serial = next(iter(online))
        if serial not in online:
            message = (f"等待 {serial} 上线，正在自动重连" if serial else
                       "多台模拟器在线，请选择目标并连接" if online else "正在监听，等待模拟器上线")
            self.report(online, None, message)
            now = time.monotonic()
            if self.mumu and self.reopen_gate.enabled and now >= self.next_reopen:
                self.next_reopen = now + 15
                self.mumu.reopen_if_stopped(self.reopen_gate)
            if port and now >= self.next_connect and not self.stop.is_set():
                self.next_connect = now + 3
                AdbDevice(self.adb, serial).connect_tcp()
            return

        transport_id = online[serial]
        device = AdbDevice(self.adb, serial, transport_id=transport_id)
        if device.run("shell", "getprop", "sys.boot_completed").strip() != b"1":
            self.report(online, None, f"等待 {serial} 完成安卓启动")
            return
        instance = device.instance_name()
        framework = device.framework_process()
        previous = self.previous_choice
        if (framework is None and self.reopen_gate.enabled and previous and previous.framework
                and previous.instance == instance):
            self.report(online, None, f"等待 {serial} 的安卓系统服务就绪")
            return
        mumu = MuMuInstance.find(device) if device.tcp else None
        choice = DeviceChoice(device.adb, serial, instance, mumu, transport_id, framework=framework)
        if previous and choice.framework_restarted_since(previous) and self.reopen_gate.enabled:
            # The PID appears before the window and package services are ready for the workers.
            device.dimensions()
            device.resolve_activity("HOME")
        with self.lock:
            if self.stop.is_set() or self.online is not online:
                return
            self.serial, self.choice, self.mumu = serial, choice, mumu
            self.reopen_gate.set(False)
            self.report(self.online, choice, "")

    def run(self):
        try:
            self.serial = emulator_selection(self.serial)
            self.adb = self.adb or find_adb()
        except (OSError, ValueError) as exc:
            self.report((), None, str(exc))
            return
        threading.Thread(target=self.track, name="toolbox-adb-listener", daemon=True).start()
        while not self.stop.is_set():
            self.changed.clear()
            try:
                self.reconcile()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.report(self.online or {}, None, f"等待模拟器就绪，正在重试 · {exc}")
            self.changed.wait(2)
