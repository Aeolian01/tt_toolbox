# SPDX-License-Identifier: GPL-3.0-only
"""One Windows window for the emulator assistants."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import ctypes
from datetime import datetime
import os
from pathlib import Path
import queue
import re
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

import cv2
from PIL import Image, ImageTk

from hunt import HUNT_MULTIPLIERS
from toolbox.android import saved_adb_path
from toolbox.backup_dialog import t2_icon
from toolbox.connections import ConnectionMonitor
from toolbox.desktop_lock import SingleInstance
from toolbox.local import (BUNDLED_HUNT, DATA, DEFAULTS, MAINLINE_CLEAR_DIRECTORY, install_bundled_hunt,
                           install_mainline_cache, load_settings, parse_exit_seconds, parse_mvp_uids,
                           setting_values, write_json, write_png)
from toolbox.modes import Coordinator, MODES
from toolbox.mvp import SETTLEMENT_TEXT
from toolbox.wave import SCHEDULE_TEXT
from toolbox.windows import enable_dpi_awareness


TITLE = "塔塔冒险队工具箱"
VERSION_PATTERN = re.compile(r"v[0-9]{1,4}(?:\.[0-9]{1,2}){2}(?:\.[0-9]{1,9})?")
FIELDS = {
    "fish": (("max_casts", "最多抛竿次数"), ("latency", "点击延迟（毫秒）"),
             ("video_delay", "画面延迟（毫秒）"), ("bait_below", "打窝等级低于（1～99）"),
             ("min_cast_luck", "抛竿最低幸运等级（1～99）")),
    "ruins": (("budget", "火把预算"), ("retreat_below", "无 S 宝物撤退胜率（%）"),
              ("s_retreat_below", "有 S 宝物撤退胜率（%）")),
    "hunt": (("multiplier", "围猎倍率"), ("budget", "本轮总预算（金猎币）"), ("stock", "目标锁定库存"),
             ("exit_seconds", "每个目标计时（秒）")),
}


def preview_image(frame, width=270, height=600):
    rows, cols = frame.shape[:2]
    scale = min(width / cols, height / rows)
    if scale < 1:
        size = max(1, round(cols * scale)), max(1, round(rows * scale))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def channel_label(version):
    if os.environ.get("TATA_TOOLBOX_TEST_CHANNEL") != "1":
        return ""
    install = os.environ.get("TATA_TOOLBOX_INSTALL_KEY", "")
    tag, _, build = install.partition("-")
    if tag == version and re.fullmatch(r"[1-9]\d{0,8}\.[1-9]\d{0,8}", build):
        return f"测试构建 {build}"
    return "测试"


def install_resources(mode, data):
    if mode == "mainline":
        install_mainline_cache(data / "mainline-cache")
        return "主线资源已就绪。"
    notice = install_bundled_hunt(data, BUNDLED_HUNT)
    if not (data / "hunt/profile.json").is_file():
        raise OSError(notice)
    return notice


class App:
    def __init__(self, root, data=DATA, key_state=None):
        self.root, self.data = root, data
        self.coordinator = Coordinator(data)
        self.device = None
        self.connection_results = queue.SimpleQueue()
        self.monitor = None
        self.closing = False
        self.update_launcher = os.environ.get("TATA_TOOLBOX_LAUNCHER")
        self.update_version = os.environ.get("TATA_TOOLBOX_VERSION")
        if not self.update_version:
            try:
                version = Path(__file__).with_name("version.txt").read_text(encoding="ascii").strip()
                if VERSION_PATTERN.fullmatch(version):
                    self.update_version = version
            except (OSError, UnicodeError):
                pass
        self.update_process = None
        self.release_notes_window = None
        self.resource_processes = {}
        self.resource_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="resource-install")
        self.resource_jobs = {}
        self.resource_failed = set()
        self.resources_ready = set()
        self.backup_dialog = None
        self.frame = self.photo = None
        self.key_state = key_state or ctypes.windll.user32.GetAsyncKeyState
        self.keys = {code: bool(self.key_state(code) & 0x8000) for code in (0x77, 0x78)}
        try:
            self.settings, notices = load_settings(data, bundled_hunt=None if self.update_launcher else BUNDLED_HUNT)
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

        self.build_label = channel_label(self.update_version)
        title = f"{TITLE}（{self.build_label}）" if self.build_label else TITLE
        root.title(f"{title} {self.update_version}" if self.update_version else title)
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
        if self.update_launcher:
            ttk.Button(files, text="检查更新", command=self.check_update).pack(side="left", padx=(0, 5))
        ttk.Button(files, text="更新日志", command=self.show_release_notes).pack(side="left", padx=(0, 5))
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
        if not self.update_launcher:
            self.begin_install("mainline")
        self.connect()
        if self.update_launcher:
            root.after(1500, self.check_update, "automatic")
        root.update_idletasks()
        root.minsize(max(790, root.winfo_reqwidth()), 730)
        root.after(45, self.poll)

    def add_options(self, tab, mode):
        if mode == "mvp":
            ttk.Label(tab, text="夺金 MVP 红包仅为测试版，请在游戏内核对领取结果。",
                      foreground="#935000", wraplength=440, justify="left").pack(anchor="w", pady=(0, 6))
            ttk.Label(tab, text="玩家 UID（换行、空格或逗号分隔）").pack(anchor="w")
            uids = tk.Text(tab, height=4, width=32, wrap="word", insertofftime=0,
                           font=("Microsoft YaHei UI", 10))
            uids.insert("1.0", "\n".join(self.settings["mvp"]["uids"]))
            uids.pack(fill="x", pady=(4, 6))
            self.inputs[mode] = uids
            ttk.Label(tab, text=f"按 F8 等待结算（{SETTLEMENT_TEXT}）。",
                      wraplength=440, justify="left").pack(anchor="w")
            return
        if mode == "wave":
            ttk.Label(tab, text=f"北京时间 {SCHEDULE_TEXT}。\n"
                                "按 F8 等待开场。每场以难度 1 自动匹配一次，最晚延迟 5 分钟。",
                      wraplength=440, justify="left").pack(anchor="w")
            self.wave_now_button = ttk.Button(tab, text="马上挂机一把", command=self.start_wave_now,
                                              state="disabled")
            self.wave_now_button.pack(anchor="w", pady=(6, 0))
            return
        if mode == "rally":
            ttk.Label(tab, text="按 F8 可从游戏主页进入夺金并切到势力频道。").pack(anchor="w")
            flag = tk.BooleanVar(value=self.settings["rally"]["wave"])
            self.inputs["rally"] = {"wave": flag}
            ttk.Checkbutton(tab, text="总攻时也去臭潮挂机", variable=flag,
                            command=self.update_rally_wave).pack(anchor="w", pady=(4, 0))
            self.rally_wave_now_button = ttk.Button(tab, text="马上挂机一把", command=self.start_wave_now,
                                                    state="disabled")
            self.rally_wave_now_button.pack(anchor="w", pady=(6, 0))
            return
        if mode == "mainline":
            ttk.Label(tab, text="开始前请先卸下物品。塔塔建议使用 T1 或 T2 外观，方便识别。\n"
                                "在主线地图或上阵页按 F8。先用当前阵容，战败后依次试塔塔鱼、万冬日和 Clash of Critters 的阵容。",
                      wraplength=440, justify="left").pack(anchor="w")
            self.guide_url = ""
            actions = ttk.Frame(tab)
            actions.pack(anchor="w", pady=(6, 0))
            self.guide_button = ttk.Button(actions, text="打开攻略", state="disabled",
                                           command=lambda: webbrowser.open(self.guide_url))
            self.guide_button.pack(side="left")
            ttk.Button(actions, text="打开主线图标文件夹", command=lambda: self.open_directory("mainline-cache/sprites")).pack(
                side="left", padx=(5, 0))
            clear_actions = ttk.Frame(tab)
            clear_actions.pack(anchor="w", pady=(5, 0))
            self.save_clear_screenshots = tk.BooleanVar(value=self.settings[mode]["save_clear_screenshots"])
            ttk.Checkbutton(clear_actions, text="保存通关阵容截图", variable=self.save_clear_screenshots,
                            command=self.update_clear_screenshots).pack(side="left")
            ttk.Button(clear_actions, text="选择保存文件夹", command=self.choose_clear_screenshot_folder).pack(
                side="left", padx=(5, 0))
            ttk.Button(clear_actions, text="打开保存文件夹",
                       command=lambda: self.open_directory(self.clear_screenshot_path)).pack(side="left", padx=(5, 0))
            self.clear_screenshot_folder = tk.StringVar(value=str(self.clear_screenshot_path))
            ttk.Label(tab, textvariable=self.clear_screenshot_folder, wraplength=440).pack(anchor="w")
            report_actions = ttk.Frame(tab)
            report_actions.pack(anchor="w", pady=(5, 0))
            self.battle_report = None
            self.battle_report_window = None
            self.report_button = ttk.Button(report_actions, text="查看战报", state="disabled",
                                            command=self.show_battle_report)
            self.report_button.pack(side="left")
            self.report_label = ttk.Label(report_actions)
            self.report_label.pack(side="left", padx=(8, 0))
            self.missing_rows = ()
            self.missing_images = []
            self.missing_panel = ttk.Frame(tab)
            self.missing_table = ttk.Treeview(self.missing_panel, columns=("entry", "cell"), height=3)
            for column, heading, width in (("#0", "未识别塔塔（T2 参考图）", 198),
                                           ("entry", "攻略条目", 85), ("cell", "站位", 95)):
                self.missing_table.heading(column, text=heading, anchor="w")
                self.missing_table.column(column, width=width, minwidth=60, anchor="w")
            scroll = ttk.Scrollbar(self.missing_panel, command=self.missing_table.yview)
            self.missing_table.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right", fill="y")
            self.missing_table.pack(fill="x", expand=True)
            return
        values = self.settings[mode]
        self.inputs[mode] = inputs = {}
        options = FIELDS[mode]
        for row, (key, label) in enumerate(options):
            value = DEFAULTS[mode][key] if values[key] is None else values[key]
            inputs[key] = variable = tk.StringVar(value=str(value))
            ttk.Label(tab, text=label).grid(row=row, column=0, sticky="w", pady=3)
            if key == "multiplier":
                choices = ttk.Frame(tab)
                choices.grid(row=row, column=1, columnspan=2, sticky="w", padx=10)
                self.hunt_choices = []
                for multiplier in HUNT_MULTIPLIERS:
                    button = ttk.Radiobutton(choices, text=f"{multiplier} 倍场", value=str(multiplier),
                                             variable=variable, command=self.update_hunt_multiplier)
                    button.pack(side="left", padx=(0, 16))
                    self.hunt_choices.append(button)
                continue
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
        if mode == "hunt":
            ttk.Label(tab, text="1 倍场攒够锁定后进入所选场次。200 倍场每发 200 币，500 倍场每发 500 币。"
                                "按 F9 暂停后可切换倍率，累计消耗不清零。",
                      wraplength=440, justify="left").grid(row=len(options), column=0, columnspan=3, sticky="w", pady=5)
        elif mode == "fish":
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
        if mode == "mvp":
            return {"uids": parse_mvp_uids(self.inputs[mode].get("1.0", "end-1c"))}
        if mode == "rally":
            return {"wave": self.inputs["rally"]["wave"].get()}
        if mode == "mainline":
            return self.settings[mode]
        if mode == "wave":
            return {}
        widgets = self.inputs[mode]
        values = {}
        for key, label in FIELDS[mode]:
            if key == "budget" and widgets["unlimited"].get():
                values[key] = None
                continue
            if key == "exit_seconds":
                values[key] = parse_exit_seconds(widgets[key].get())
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

    def save(self, values=None):
        if not self.settings_ready:
            raise OSError("本机设置需要修复。保存原记录后重开工具箱。")
        if self.mode in self.inputs:
            self.settings[self.mode] = self.values() if values is None else values
        write_json(self.data / "settings.json", self.settings)

    def update_rally_wave(self):
        previous = self.settings["rally"]["wave"]
        try:
            self.save()
            current = self.coordinator.current
            if current and current.mode == "rally":
                current.runtime.wave.configure(self.settings["rally"]["wave"])
        except OSError as exc:
            self.settings["rally"]["wave"] = previous
            self.inputs["rally"]["wave"].set(previous)
            self.note.set(str(exc))

    def update_hunt_multiplier(self):
        previous = self.settings["hunt"]
        try:
            # Choosing a room should not commit an unfinished budget or timer edit.
            multiplier = int(self.inputs["hunt"]["multiplier"].get())
            if multiplier not in HUNT_MULTIPLIERS:
                raise ValueError("围猎倍率只能选择 200 倍或 500 倍。")
            self.save({**previous, "multiplier": multiplier})
        except (ValueError, OSError) as exc:
            self.settings["hunt"] = previous
            self.inputs["hunt"]["multiplier"].set(str(previous["multiplier"]))
            self.note.set(str(exc))

    @property
    def clear_screenshot_path(self):
        folder = self.settings["mainline"]["clear_screenshot_folder"]
        return Path(folder) if folder else self.data / MAINLINE_CLEAR_DIRECTORY

    def choose_clear_screenshot_folder(self):
        folder = self.clear_screenshot_path
        chosen = filedialog.askdirectory(parent=self.root, title="选择通关阵容截图保存文件夹",
                                         initialdir=str(folder if folder.is_dir() else self.data))
        if chosen:
            self.update_clear_screenshots(folder=str(Path(chosen)))

    def update_clear_screenshots(self, *, folder=None):
        previous = self.settings["mainline"]
        enabled = self.save_clear_screenshots.get()
        if folder is None:
            folder = previous["clear_screenshot_folder"]
        self.settings["mainline"] = previous | {"save_clear_screenshots": enabled, "clear_screenshot_folder": folder}
        try:
            self.save()
        except OSError as exc:
            self.settings["mainline"] = previous
            self.save_clear_screenshots.set(previous["save_clear_screenshots"])
            self.note.set(str(exc))
            return
        self.clear_screenshot_folder.set(str(self.clear_screenshot_path))
        current = self.coordinator.current
        if current and current.mode == "mainline":
            current.runtime.configure_clear_screenshots(enabled, folder)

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

    def show_battle_report(self):
        report = self.battle_report
        if report is None:
            return
        window = self.battle_report_window
        if window is None or not window.winfo_exists():
            window = self.battle_report_window = tk.Toplevel(self.root)
            window.transient(self.root)
            window.bind("<Escape>", lambda _: window.destroy())
            window.preview = ttk.Label(window)
            window.preview.pack(padx=8, pady=8)
        window.title(f"失败战报 · {report.label}")
        image = preview_image(report.frame, 432, max(300, self.root.winfo_screenheight() - 140))
        window.photo = ImageTk.PhotoImage(image, master=window)
        window.preview.configure(image=window.photo)
        window.lift()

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
        if self.monitor:
            self.monitor.close()
        self.device = None
        self.coordinator.select(self.mode, None, self.observe.get(), force=True)
        self.monitor = ConnectionMonitor(self.adb.get().strip(), self.serial.get().strip(),
                                         self.connection_results)
        self.connection.set("正在监听模拟器")
        self.note.set(self.import_note)
        self.monitor.start()

    def change_mode(self, event=None):
        if self.closing:
            return
        self.monitor.reopen_gate.set(False)
        self.note.set(self.import_note)
        self.resource_failed.discard(self.mode)
        self.select_mode()

    def check_update(self, trigger="manual"):
        if self.closing or not self.update_launcher:
            return
        if self.update_process is not None and self.update_process.poll() is None:
            if trigger == "manual":
                self.note.set("正在检查或下载更新。")
            return
        try:
            self.update_process = subprocess.Popen([self.update_launcher, "--check", trigger])
        except OSError as exc:
            if trigger == "manual":
                self.note.set(f"未能打开更新器 · {exc}")

    def show_release_notes(self):
        if self.release_notes_window is not None and self.release_notes_window.winfo_exists():
            self.release_notes_window.lift()
            return
        directory = Path(__file__).with_name("release-notes")
        versions = {file.stem: file for file in directory.glob("*.md") if VERSION_PATTERN.fullmatch(file.stem)}
        current = self.update_version
        if current and VERSION_PATTERN.fullmatch(current):
            versions.setdefault(current, directory / f"{current}.md")
        ordered = sorted(versions, key=lambda version: tuple(map(int, version[1:].split("."))), reverse=True)

        window = self.release_notes_window = tk.Toplevel(self.root)
        window.title("更新日志")
        window.geometry("580x430")
        window.transient(self.root)
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)
        if current:
            label = "当前热更版本" if self.update_launcher else "当前版本"
            heading = " · ".join(filter(None, (f"{label} {current}", self.build_label)))
            ttk.Label(frame, text=heading).pack(anchor="w", pady=(0, 6))
        selected = tk.StringVar(window, value=current if current in versions else next(iter(ordered), ""))
        picker = ttk.Combobox(frame, textvariable=selected, values=ordered, state="readonly")
        picker.pack(fill="x", pady=(0, 6))
        if self.update_launcher:
            ttk.Button(frame, text="清理所有缓存", command=self.reset_update_cache).pack(
                side="bottom", anchor="e", pady=(8, 0))
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True)
        view = tk.Text(body, wrap="word", font=("Microsoft YaHei UI", 10), padx=8, pady=8)
        scrollbar = ttk.Scrollbar(body, command=view.yview)
        view.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        view.pack(side="left", fill="both", expand=True)

        def display(_event=None):
            file = versions.get(selected.get())
            try:
                note = file.read_text(encoding="utf-8-sig").strip() if file else ""
            except (OSError, UnicodeError):
                note = ""
            note = re.sub(r"^#{1,6} +", "", note, flags=re.MULTILINE).replace("**", "")
            view.configure(state="normal")
            view.delete("1.0", "end")
            view.insert("1.0", note or "此版本暂无更新日志。")
            view.configure(state="disabled")

        picker.bind("<<ComboboxSelected>>", display)
        window.bind("<Escape>", lambda _event: window.destroy())
        display()

    def reset_update_cache(self):
        if self.closing or not self.update_launcher:
            return
        parent = self.release_notes_window
        if self.resource_jobs or self.resource_processes or (self.update_process and self.update_process.poll() is None):
            messagebox.showinfo("清理所有缓存", "请等更新或资源下载结束后再清理。", parent=parent)
            return
        if not messagebox.askokcancel(
            "清理所有缓存",
            "工具箱将退出，并删除本地热更新安装和下载缓存。下次启动需要联网重装。\n"
            "设置、围猎校准、截图和日志会保留。",
            parent=parent,
        ):
            return
        try:
            subprocess.Popen([self.update_launcher, "--reset-update", str(os.getpid())])
        except OSError as exc:
            messagebox.showerror("清理所有缓存", f"无法启动缓存清理 · {exc}", parent=parent)
            return
        self.close()

    def select_mode(self):
        mode = self.mode
        ready = self.ensure_resources(mode)
        device = self.device if ready else None
        self.coordinator.select(mode, device, self.observe.get())
        return ready

    def ensure_resources(self, mode):
        if mode not in {"mainline", "hunt"} or (mode == "hunt" and not self.update_launcher):
            return True
        if mode in self.resources_ready or (mode == "hunt" and (self.data / "hunt/profile.json").is_file()):
            return True
        if mode in self.resource_failed:
            return False
        if mode in self.resource_jobs:
            self.note.set("正在安装主线识别图标…" if mode == "mainline" else "正在安装围猎校准…")
            return False
        if not self.update_launcher:
            self.begin_install(mode)
        elif mode not in self.resource_processes:
            try:
                install_key = os.environ.get("TATA_TOOLBOX_INSTALL_KEY", self.update_version)
                process = subprocess.Popen([self.update_launcher, "--resource", install_key, mode])
            except OSError as exc:
                self.resource_failed.add(mode)
                self.note.set(f"未能启动资源下载 · {exc}")
                return False
            self.resource_processes[mode] = process
            self.root.after(100, self.finish_download, mode)
        self.note.set("正在准备主线攻略与识别图标…" if mode == "mainline" else "正在准备围猎校准…")
        return False

    def finish_download(self, mode):
        if self.closing:
            return
        result = self.resource_processes[mode].poll()
        if result is None:
            self.root.after(100, self.finish_download, mode)
            return
        del self.resource_processes[mode]
        if result:
            self.resource_failed.add(mode)
            if mode == self.mode:
                self.note.set("资源下载失败，请检查网络后重试。")
            return
        self.begin_install(mode)

    def begin_install(self, mode):
        # Only the Tk thread touches widgets and decides whether the user is still on this tab.
        self.resource_jobs[mode] = self.resource_pool.submit(install_resources, mode, self.data)
        self.root.after(50, self.finish_resources, mode)

    def finish_resources(self, mode):
        if self.closing:
            return
        if not self.resource_jobs[mode].done():
            self.root.after(50, self.finish_resources, mode)
            return
        try:
            notice = self.resource_jobs.pop(mode).result()
            self.resources_ready.add(mode)
        except (OSError, ValueError) as exc:
            self.resource_failed.add(mode)
            if mode == self.mode:
                self.note.set(f"资源安装失败，请按 F8 重试 · {exc}")
            return
        if mode == self.mode:
            self.select_mode()
            self.note.set(notice)

    def start(self):
        if self.closing or (self.mode == "mainline" and self.backup_dialog is not None):
            return
        self.resource_failed.discard(self.mode)
        if not self.ensure_resources(self.mode):
            return
        if not self.device or self.device.gate.disconnected:
            self.note.set("等待模拟器上线，连接后请重新按 F8。")
            return
        try:
            values = self.values()
            self.save(values)
            self.note.set(self.coordinator.start(values))
            if self.coordinator.current:
                self.monitor.reopen_gate.set(self.coordinator.current.gate.enabled)
        except (ValueError, OSError) as exc:
            self.note.set(str(exc))

    def pause(self):
        self.monitor.reopen_gate.set(False)
        self.coordinator.pause()
        self.note.set("")

    def start_wave_now(self):
        if not self.closing:
            self.note.set(self.coordinator.start_wave_now())

    def new_round(self):
        current = self.coordinator.current
        if not current or current.status().running or self.mode in {"rally", "mainline", "wave", "mvp"}:
            return
        prompt = ("清空围猎本轮全部记录，包括累计消耗和待确认扣费？清空后保持暂停。"
                  if self.mode == "hunt" else "开始新一轮并重置本功能的本轮计数？")
        if not messagebox.askyesno(TITLE, prompt, parent=self.root):
            return
        try:
            values = self.values()
            self.save(values)
            self.note.set(current.new_round(values))
            self.monitor.reopen_gate.set(False)
        except (ValueError, OSError) as exc:
            self.note.set(str(exc))

    def apply_connections(self):
        while not self.connection_results.empty():
            monitor, adb, options, device, message = self.connection_results.get_nowait()
            if monitor is not self.monitor:
                continue
            self.serials.configure(values=options)
            if device is None:
                self.connection.set(message)
                if self.device is not None:
                    self.device = None
                    self.coordinator.connection_lost()
                    self.note.set("正在重连并核对安卓系统进程。" if self.coordinator.resume_from
                                  else "任务已暂停，重连后请按 F8 继续。")
                continue
            if device is self.device or device.gate.disconnected:
                continue
            self.device = device
            self.adb.set(adb)
            self.serial.set(device.serial)
            self.connection.set(f"{device.name} · {device.serial}")
            if self.select_mode():
                hint = "取消「仅观察」后按 F8 开始任务。" if self.observe.get() else "按 F8 开始或继续任务。"
                if self.coordinator.resume_from:
                    self.monitor.reopen_gate.set(True)
                    hint = "安卓系统进程已重启，正在恢复原任务。按 F9 可取消。"
                else:
                    hint = "当前仅预览。" + hint
                self.note.set("\n".join(filter(None, (self.import_note, hint))))
            self.settings["device"] = {"adb": saved_adb_path(device.adb), "serial": device.serial}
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

    def show_unrecognized(self, rows):
        if rows == self.missing_rows:
            return
        self.missing_rows = rows
        self.missing_table.delete(*self.missing_table.get_children())
        self.missing_images.clear()
        if not rows:
            self.missing_panel.pack_forget()
            return
        self.missing_panel.pack(fill="x", pady=(6, 0))
        for item in rows:
            unit = item.unit
            options = {}
            photo = t2_icon(self.root, self.data, unit.family, 20)
            if photo is not None:
                self.missing_images.append(photo)
                options["image"] = photo
            row, column = divmod(item.cell, 5)
            self.missing_table.insert("", "end", text=unit.name,
                                      values=(item.entry, f"{row + 1} 行 {column + 1} 列"), **options)

    def draw(self, status):
        mode = ("仅观察" if self.observe.get() else "运行中" if status.running else "已暂停")
        self.phase.set(f"{mode} · {status.phase}")
        self.counts.set(status.counts)
        self.detail.set(status.detail)
        self.reason.set(status.reason)
        current = self.coordinator.current
        ready = current is not None and not current.gate.disconnected and current.thread.is_alive()
        if self.mode == "hunt":
            resetting = current is not None and current.mode == "hunt" and current.runtime.resetting
            ready = ready and not resetting
            for button in self.hunt_choices:
                button.state(["disabled"] if status.running or resetting else ["!disabled"])
        if ready and self.mode in {"mainline", "mvp"} and not status.running:
            self.monitor.reopen_gate.set(False)
        self.start_button.configure(state="normal" if ready and not status.running else "disabled")
        self.new_button.configure(state="normal" if ready and not status.running
                                  and self.mode not in {"rally", "mainline", "wave", "mvp"} else "disabled")
        uids = self.inputs["mvp"]
        uid_state = "disabled" if self.mode == "mvp" and status.running else "normal"
        if uids.cget("state") != uid_state:
            uids.configure(state=uid_state)
        if self.mode in {"wave", "rally"}:
            button = self.wave_now_button if self.mode == "wave" else self.rally_wave_now_button
            ready_now = ready and current.mode == self.mode and current.can_start_wave_now()
            button.configure(state="normal" if ready_now else "disabled")
        self.guide_url = status.guide_url if self.mode == "mainline" else ""
        self.guide_button.configure(state="normal" if self.guide_url else "disabled")
        if self.mode == "mainline" and self.battle_report is not status.battle_report:
            self.battle_report = status.battle_report
            self.report_label.configure(text=self.battle_report.label if self.battle_report else "")
            self.report_button.configure(state="normal" if self.battle_report else "disabled")
        self.show_unrecognized(status.unrecognized if self.mode == "mainline" else ())
        if status.frame is not self.frame:
            self.frame = status.frame
            if self.frame is None:
                self.photo = None
            else:
                self.photo = ImageTk.PhotoImage(preview_image(self.frame))
            self.preview.itemconfigure(self.preview_item, image=self.photo or "")
            self.preview.itemconfigure(self.placeholder, state="hidden" if self.photo else "normal")

    def close(self):
        self.closing = True
        self.resource_pool.shutdown(wait=False)
        self.monitor.close()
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
        if ready := os.environ.get("TATA_TOOLBOX_READY"):
            root.after_idle(lambda: Path(ready).touch())
        root.mainloop()


if __name__ == "__main__":
    main()
