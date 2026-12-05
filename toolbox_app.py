# SPDX-License-Identifier: GPL-3.0-only
"""One Windows window for the four emulator assistants."""
from copy import deepcopy
import ctypes
from datetime import datetime
import os
import queue
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from toolbox.android import AdbDevice, emulator_selection, find_adb, loopback_port, saved_adb_path
from toolbox.desktop_lock import SingleInstance
from toolbox.local import DATA, DEFAULTS, load_settings, setting_values, write_json, write_png
from toolbox.modes import Coordinator, DeviceChoice, MODES
from toolbox.mumu import MuMuInstance
from toolbox.windows import enable_dpi_awareness


TITLE = "塔塔冒险队工具箱"
FIELDS = {
    "fish": (("max_casts", "最多抛竿次数"), ("latency", "点击延迟（毫秒）"),
             ("video_delay", "画面延迟（毫秒）"), ("bait_below", "打窝等级低于（1～99）"),
             ("min_cast_luck", "抛竿最低幸运等级（1～99）")),
    "ruins": (("budget", "火把预算"), ("retreat_below", "无 S 宝物撤退胜率（%）"),
              ("s_retreat_below", "有 S 宝物撤退胜率（%）")),
    "hunt": (("budget", "200 倍总预算（金猎币）"), ("room_cap", "200 倍单房换房额度"),
             ("stock", "目标锁定库存")),
}


class App:
    def __init__(self, root, data=DATA, key_state=None):
        self.root, self.data = root, data
        self.coordinator = Coordinator(data)
        self.device = None
        self.connection_results = queue.SimpleQueue()
        self.connect_token = None
        self.closing = False
        self.frame = self.photo = None
        self.key_state = key_state or ctypes.windll.user32.GetAsyncKeyState
        self.keys = {code: bool(self.key_state(code) & 0x8000) for code in (0x77, 0x78)}
        try:
            self.settings, notices = load_settings(data)
            self.settings_ready = True
        except (OSError, ValueError) as exc:
            self.settings, notices = deepcopy(DEFAULTS), [f"读取本机设置失败 · {exc}"]
            self.settings_ready = False
        device = self.settings["device"]
        self.adb = tk.StringVar(value=saved_adb_path(device["adb"]))
        self.serial = tk.StringVar(value=device["serial"])
        self.observe = tk.BooleanVar(value=True)
        self.connection = tk.StringVar(value="正在查找模拟器")
        self.phase = tk.StringVar(value="仅观察")
        self.reason = tk.StringVar()
        self.counts = tk.StringVar()
        self.detail = tk.StringVar()
        self.import_note = "\n".join(notices)
        self.note = tk.StringVar(value=self.import_note)

        root.title(TITLE)
        root.minsize(790, 730)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TLabel", font=("Microsoft YaHei UI", 10))
        style.configure("TButton", padding=(9, 5))
        style.configure("TNotebook.Tab", font=("Microsoft YaHei UI", 10), padding=(10, 6))
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Phase.TLabel", font=("Microsoft YaHei UI", 12, "bold"),
                        foreground="#17574f")

        page = ttk.Frame(root, padding=14)
        page.pack(fill="both", expand=True)
        ttk.Label(page, text=TITLE, style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 9))
        files = ttk.Frame(page)
        files.grid(row=0, column=1, sticky="e", pady=(0, 9))
        ttk.Button(files, text="保存画面", command=self.save_frame).pack(side="left")
        ttk.Button(files, text="打开截图目录", command=lambda: self.open_directory("captures")).pack(
            side="left", padx=5)
        ttk.Button(files, text="打开日志目录", command=lambda: self.open_directory("logs")).pack(side="left")
        connection = ttk.Frame(page)
        connection.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 9))
        ttk.Label(connection, text="ADB").pack(side="left", padx=(0, 5))
        ttk.Entry(connection, textvariable=self.adb, width=12).pack(side="left", fill="x", expand=True)
        ttk.Button(connection, text="选择", command=self.pick_adb).pack(side="left", padx=5)
        ttk.Label(connection, text="模拟器 / 端口").pack(side="left", padx=(0, 5))
        self.serials = ttk.Combobox(connection, textvariable=self.serial, width=19)
        self.serials.pack(side="left", padx=(0, 5))
        self.serials.bind("<Return>", lambda _: self.connect())
        ttk.Button(connection, text="连接或重载", command=self.connect).pack(side="left")
        ttk.Label(page, textvariable=self.connection).grid(row=2, column=0, columnspan=2,
                                                           sticky="w", pady=(0, 8))

        self.preview = tk.Canvas(page, width=270, height=600, bg="#1c2630", highlightthickness=0)
        self.preview.grid(row=3, column=0, sticky="n")
        self.preview_item = self.preview.create_image(135, 300, anchor="center")
        self.placeholder = self.preview.create_text(135, 300, fill="#d0dbe4",
                                                     text="连接后显示模拟器画面")
        panel = ttk.Frame(page, padding=(14, 0, 0, 0))
        panel.grid(row=3, column=1, sticky="nsew")
        page.columnconfigure(1, weight=1)
        self.tabs = ttk.Notebook(panel)
        self.tabs.pack(fill="x")
        self.tab_modes = {}
        self.inputs = {}
        for mode, label in MODES.items():
            tab = ttk.Frame(self.tabs, padding=(11, 8))
            self.tabs.add(tab, text=label)
            self.tab_modes[str(tab)] = mode
            self.add_options(tab, mode)
        self.tabs.bind("<<NotebookTabChanged>>", self.change_mode)

        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=12)
        ttk.Checkbutton(controls, text="仅观察", variable=self.observe,
                        command=self.change_mode).pack(side="left", padx=(0, 10))
        self.start_button = ttk.Button(controls, text="开始或继续  F8", command=self.start)
        self.start_button.pack(side="left")
        ttk.Button(controls, text="暂停  F9", command=self.pause).pack(side="left", padx=5)
        self.new_button = ttk.Button(controls, text="新一轮", command=self.new_round)
        self.new_button.pack(side="left")
        ttk.Separator(panel).pack(fill="x", pady=(0, 2))
        for var, label_style in ((self.phase, "Phase.TLabel"), (self.counts, "TLabel"),
                                 (self.detail, "TLabel"), (self.reason, "TLabel"),
                                 (self.note, "TLabel")):
            ttk.Label(panel, textvariable=var, style=label_style, wraplength=435,
                      justify="left").pack(fill="x", anchor="w", pady=(9, 0))
        self.connect()
        root.after(45, self.poll)

    def add_options(self, tab, mode):
        if mode == "rally":
            ttk.Label(tab, text="按 F8 可从游戏主页进入夺金并切到势力频道。").pack(anchor="w")
            return
        values = self.settings[mode]
        self.inputs[mode] = inputs = {}
        options = FIELDS[mode]
        for row, (key, label) in enumerate(options):
            value = DEFAULTS[mode][key] if values[key] is None else values[key]
            inputs[key] = variable = tk.StringVar(value=str(value))
            ttk.Label(tab, text=label).grid(row=row, column=0, sticky="w", pady=3)
            entry = ttk.Entry(tab, textvariable=variable, width=12)
            entry.grid(row=row, column=1, padx=10)
            if key in ("bait_below", "min_cast_luck"):
                flag, text = ("auto_bait", "自动打窝") if key == "bait_below" else ("require_cast_luck", "低于此等级不抛竿")
                inputs[flag] = tk.BooleanVar(value=values[flag])
                ttk.Checkbutton(tab, text=text, variable=inputs[flag]).grid(row=row, column=2, sticky="w")
            if mode == "hunt" and key == "budget":
                budget_entry = entry
                inputs["unlimited"] = unlimited = tk.BooleanVar(value=values[key] is None)

                def toggle_budget():
                    budget_entry.state(["disabled"] if unlimited.get() else ["!disabled"])

                ttk.Checkbutton(tab, text="总预算无上限", variable=unlimited, command=toggle_budget).grid(
                    row=row, column=2, sticky="w")
                toggle_budget()
        if mode == "fish":
            inputs["continuous"] = variable = tk.BooleanVar(value=values["continuous"])
            ttk.Checkbutton(tab, text="持续钓鱼", variable=variable).grid(
                row=len(options), column=0, columnspan=2, sticky="w", pady=3)
        elif mode == "ruins":
            inputs["unlimited"] = variable = tk.BooleanVar(value=values["budget"] is None)
            ttk.Checkbutton(tab, text="无限火把预算", variable=variable).grid(
                row=len(options), column=0, columnspan=2, sticky="w", pady=3)

    @property
    def mode(self):
        return self.tab_modes.get(self.tabs.select(), "fish")

    def values(self):
        mode = self.mode
        if mode == "rally":
            return {}
        widgets = self.inputs[mode]
        values = {}
        for key, label in FIELDS[mode]:
            if key == "budget" and widgets["unlimited"].get():
                values[key] = None
                continue
            try:
                values[key] = int(widgets[key].get())
            except ValueError:
                raise ValueError(f"「{label}」须填写整数。") from None
        if mode == "fish":
            values["continuous"] = widgets["continuous"].get()
            values["auto_bait"] = widgets["auto_bait"].get()
            values["require_cast_luck"] = widgets["require_cast_luck"].get()
            if not 1 <= values["bait_below"] <= 99 or not 1 <= values["min_cast_luck"] <= 99:
                raise ValueError("打窝和抛竿的幸运等级须为 1～99 的整数。")
        if mode == "ruins" and any(not 0 <= values[key] <= 100 for key in ("retreat_below", "s_retreat_below")):
            raise ValueError("撤退胜率须为 0～100 的整数。")
        if values != setting_values(mode, values):
            raise ValueError("设置超出范围，请核对预算、次数和延迟。")
        return values

    def save(self):
        if not self.settings_ready:
            raise OSError("本机设置需要修复。保存原记录后重开工具箱。")
        if self.mode in self.inputs:
            self.settings[self.mode] = self.values()
        write_json(self.data / "settings.json", self.settings)

    def save_frame(self):
        if self.frame is None:
            self.note.set("等待画面后再保存。")
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = self.data / "captures" / f"{self.mode}-{stamp}.png"
        try:
            write_png(path, self.frame)
            self.note.set(f"画面已保存在本机 · {path}")
        except OSError as exc:
            self.note.set(f"画面保存失败 · {exc}")

    def open_directory(self, name):
        path = self.data / name
        try:
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(path)
        except OSError as exc:
            self.note.set(f"无法打开目录 · {path} · {exc}")

    def pick_adb(self):
        path = filedialog.askopenfilename(title="选择 adb.exe 或 MuMu 自带的 adb_server.exe",
                                         filetypes=[("Android Debug Bridge", ("adb.exe", "adb_server.exe"))])
        if path:
            self.adb.set(path)
            self.connect()

    def connect(self):
        self.device = None
        self.coordinator.select(self.mode, None, self.observe.get(), force=True)
        adb, serial = self.adb.get().strip(), self.serial.get().strip()
        token = object()
        self.connect_token = token
        self.connection.set("正在连接模拟器")
        self.note.set(self.import_note)

        def discover():
            path, options = adb, []
            try:
                selected = emulator_selection(serial)
                path = path or find_adb()
                options = AdbDevice.devices(path)
                if (port := loopback_port(selected)) is not None and selected not in options:
                    selected = next((serial for serial in options if loopback_port(serial) == port), selected)
                    if selected not in options:
                        AdbDevice(path, selected).connect_tcp()
                        options = AdbDevice.devices(path)
                    if selected not in options:
                        raise OSError(f"MuMu 端口 {port} 未上线，请核对实例和 ADB 端口。")
                if not selected and len(options) == 1:
                    selected = options[0]
                if selected not in options:
                    self.connection_results.put((token, path, options, None,
                                                 "请选择模拟器，或输入 MuMu 的 ADB 端口。"))
                    return
                found = AdbDevice(path, selected)
                instance = found.instance_name()
                mumu = MuMuInstance.find(found) if found.tcp else None
                choice = DeviceChoice(found.adb, found.serial, instance, mumu)
                self.connection_results.put((token, found.adb, options, choice, ""))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.connection_results.put((token, path, options, None, f"连接失败 · {exc}"))

        threading.Thread(target=discover, name="toolbox-connect", daemon=True).start()

    def change_mode(self, event=None):
        if self.closing:
            return
        self.coordinator.select(self.mode, self.device, self.observe.get())
        self.note.set(self.import_note)

    def start(self):
        if self.closing:
            return
        try:
            values = self.values()
            self.save()
            self.note.set(self.coordinator.start(values))
        except (ValueError, OSError) as exc:
            self.note.set(str(exc))

    def pause(self):
        self.coordinator.pause()
        self.note.set("")

    def new_round(self):
        current = self.coordinator.current
        if not current or current.status().running or self.mode == "rally":
            return
        prompt = ("清空围猎本轮全部记录，包括本房消耗、待确认扣费和上房记录？清空后保持暂停。"
                  if self.mode == "hunt" else "开始新一轮并重置本功能的本轮计数？")
        if not messagebox.askyesno(TITLE, prompt, parent=self.root):
            return
        try:
            values = self.values()
            self.save()
            self.note.set(current.new_round(values))
        except (ValueError, OSError) as exc:
            self.note.set(str(exc))

    def apply_connections(self):
        while not self.connection_results.empty():
            token, adb, options, device, error = self.connection_results.get_nowait()
            if token is not self.connect_token:
                continue
            self.adb.set(adb)
            self.serials.configure(values=options)
            if error:
                self.connection.set(error)
                continue
            self.device = device
            self.serial.set(device.serial)
            self.connection.set(f"{device.name} · {device.serial}")
            self.settings["device"] = {"adb": saved_adb_path(device.adb), "serial": device.serial}
            self.change_mode()
            if self.settings_ready:
                try:
                    write_json(self.data / "settings.json", self.settings)
                except OSError as exc:
                    self.note.set(f"本机设置保存失败 · {exc}")

    def hotkeys(self):
        for key in (0x78, 0x77):
            pressed = bool(self.key_state(key) & 0x8000)
            if pressed and not self.keys[key]:
                if key == 0x78:
                    self.pause()
                elif not self.keys[0x78]:
                    self.start()
            self.keys[key] = pressed

    def poll(self):
        if self.closing:
            if not self.coordinator.retiring or not self.coordinator.retiring.thread.is_alive():
                self.root.destroy()
                return
        else:
            self.apply_connections()
            self.hotkeys()
            try:
                self.draw(self.coordinator.poll(self.settings))
            except (OSError, ValueError) as exc:
                self.reason.set(str(exc))
        self.root.after(45, self.poll)

    def draw(self, status):
        mode = ("仅观察" if self.observe.get() else "运行中" if status.running else "已暂停")
        self.phase.set(f"{mode} · {status.phase}")
        self.counts.set(status.counts)
        self.detail.set(status.detail)
        self.reason.set(status.reason)
        current = self.coordinator.current
        ready = current is not None and current.thread.is_alive()
        if ready and self.mode == "hunt" and current.runtime.resetting:
            ready = False
        self.start_button.configure(state="normal" if ready and not status.running else "disabled")
        self.new_button.configure(state="normal" if ready and not status.running and self.mode != "rally"
                                  else "disabled")
        if status.frame is not self.frame:
            self.frame = status.frame
            if self.frame is None:
                self.photo = None
            else:
                image = Image.fromarray(self.frame[:, :, ::-1])
                image.thumbnail((270, 600))
                self.photo = ImageTk.PhotoImage(image)
            self.preview.itemconfigure(self.preview_item, image=self.photo or "")
            self.preview.itemconfigure(self.placeholder, state="hidden" if self.photo else "normal")

    def close(self):
        self.closing = True
        self.coordinator.select(self.mode, None, True, force=True)


def main():
    enable_dpi_awareness()
    with SingleInstance() as first:
        root = tk.Tk()
        if not first:
            root.withdraw()
            messagebox.showinfo(TITLE, "另一个塔塔助手正在占用模拟器。关闭旧窗口后可打开工具箱。",
                                parent=root)
            root.destroy()
            return
        App(root)
        root.mainloop()


if __name__ == "__main__":
    main()
