# SPDX-License-Identifier: GPL-3.0-only
"""Edit a private copy of the mainline backup formation until Save succeeds."""
from copy import deepcopy
from functools import cache
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from .local import DEFAULTS
from .mainline_catalog import (BACKUP_POOL, CORE_CELLS, FRONT_ROW, REAR_ROW, YELLOW_CELLS,
                               YELLOW_GROUP_BY_CELL, backup_catalog, backup_limit, backup_name, backup_template,
                               normalize_backup_priority, replace_backup_core, validate_backup_candidates, validate_backup_core,
                               validate_backup_rows, yellow_vacancies)
from .mainline_guides import family_by_sprite, sprite_tiers
from .mainline_lanes import family_roles


ELEMENTS = {"Fire": "火", "Grass": "草", "Rock": "岩", "Lightning": "电", "Water": "水"}
COLORS = {"红": ("#fce5e5", "#9e3338"), "蓝": ("#e0eeff", "#215b99"), "黄": ("#fff1c8", "#805800")}
RESIZE_SETTLE_MS = 160
RULES = {
    "红": "自动布阵时，塔塔和位置都固定。",
    "蓝": "只和同一行的另一只蓝框塔塔换位。",
    "黄": "填入必上阵，可在同组黄格换位。将头像拖回候选区可清空。",
}


@cache
def t2_sprites():
    tiers = sprite_tiers()
    return {family: sprite for sprite, family in family_by_sprite().items()
            if tiers[sprite] == 2 and not sprite.endswith("-glitter")}


def t2_icon(master, data, family, size):
    sprite = t2_sprites().get(family)
    if sprite:
        try:
            with Image.open(data / "mainline-cache" / "sprites" / (sprite + ".png")) as icon:
                icon.thumbnail((size, size), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(icon.convert("RGBA"), master=master)
        except OSError:
            pass
    return None


class TileGrid(tk.Canvas):
    """Scroll rows of tiles without moving the rest of the editor."""

    def __init__(self, parent, columns, width, height):
        super().__init__(parent, width=width, height=height, highlightthickness=0, bg="#eeeff1")
        self.columns = columns
        self.body = tk.Frame(self, bg=self["bg"])
        self.body.columnconfigure(tuple(range(columns)), weight=1, uniform="tile")
        self.window = self.create_window(0, 0, anchor="nw", window=self.body)
        self.pending_width = None
        self.resize_job = None
        self.scroll_height = None
        self.bind("<Configure>", self.resize_body)
        self.body.bind("<Configure>", self.update_scrollregion)
        scroll = ttk.Scrollbar(parent, command=self.yview)
        self.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.pack(fill="both", expand=True)

    def resize_body(self, event):
        if event.width == self.pending_width:
            return
        self.pending_width = event.width
        if self.resize_job is not None:
            self.after_cancel(self.resize_job)
        self.resize_job = self.after(RESIZE_SETTLE_MS, self.apply_width)

    def apply_width(self):
        self.resize_job = None
        self.itemconfigure(self.window, width=self.pending_width)

    def update_scrollregion(self, event):
        if event.height != self.scroll_height:
            self.scroll_height = event.height
            self.configure(scrollregion=(0, 0, 0, event.height))

    def destroy(self):
        if self.resize_job is not None:
            self.after_cancel(self.resize_job)
        super().destroy()

    def show_tile(self, tile, index):
        row, column = divmod(index, self.columns)
        tile.grid(row=row, column=column, sticky="nsew", padx=2, pady=2)


class BackupDialog(tk.Toplevel):
    TITLE = "通用阵容设置"

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title(self.TITLE)
        self.transient(app.root)
        self.draft = deepcopy(app.settings["mainline"])
        self.history = []
        self.target = self.drag = None
        self.search = tk.StringVar(self)
        self.element = tk.StringVar(self, "全部属性")
        self.order = sorted(dict.fromkeys((*BACKUP_POOL, *backup_catalog())),
                            key=lambda family: (family in self.core, family in self.chosen))
        size = self.winfo_pixels("24p")
        self.icons = {family: t2_icon(self, app.data, family, size) for family in self.order}
        self.columnconfigure(0, weight=2)
        self.columnconfigure(1, weight=3)
        self.rowconfigure(0, weight=1)
        catalog = ttk.Frame(self)
        catalog.grid(row=0, column=0, sticky="nsew", padx=(14, 12), pady=(12, 0))
        self.make_catalog(catalog)
        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew", padx=(0, 14), pady=(12, 0))
        self.make_board(right)
        self.make_pool(right)
        self.make_footer()
        self.ghost = tk.Label(self, bg="white", relief="solid", bd=1, compound="top")
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", self.escape)
        self.bind("<Control-z>", lambda _: self.undo())
        self.bind("<Control-f>", self.focus_search)
        self.bind("<MouseWheel>", self.scroll_tiles)
        self.traces = [(var, var.trace_add("write", self.refresh_catalog)) for var in (self.search, self.element)]
        self.refresh()

    @property
    def chosen(self):
        return self.draft["backup_candidates"]

    @property
    def preferred(self):
        return self.draft["backup_priority"]

    @property
    def core(self):
        return self.draft["backup_core"]

    def show(self):
        self.update_idletasks()
        width, height = self.winfo_reqwidth(), self.winfo_reqheight()
        height = min(height, self.winfo_screenheight() - 90)
        self.minsize(width, height)
        parent = self.master
        x = parent.winfo_rootx() + (parent.winfo_width() - width) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - height) // 2
        y = max(0, min(y, self.winfo_screenheight() - height - 80))
        self.geometry(f"{width}x{height}+{max(0, x)}+{y}")
        if not self.winfo_viewable():
            self.wait_visibility()
        self.grab_set()
        self.entry.focus_set()

    def make_catalog(self, panel):
        ttk.Label(panel, text="塔塔图鉴 · T2", style="Phase.TLabel").pack(anchor="w")
        ttk.Label(panel, text="拖到右侧换人，单击头像可加入或移除候选。").pack(anchor="w", pady=(2, 6))
        filters = ttk.Frame(panel)
        filters.pack(fill="x", pady=(0, 7))
        self.entry = ttk.Entry(filters, textvariable=self.search, width=12)
        self.entry.pack(side="left", expand=True, fill="x")
        self.entry.bind("<Return>", self.choose_result)
        ttk.Combobox(filters, textvariable=self.element, values=("全部属性", *ELEMENTS.values()),
                     state="readonly", width=9).pack(side="left", padx=4)
        ttk.Button(filters, text="重置", width=5, command=self.reset_filters).pack(side="left")
        self.catalog = TileGrid(panel, 4, self.winfo_pixels("267p"), 1)
        self.tiles = {}
        self.results = []
        for family in self.order:
            tile = self.tile(self.catalog.body, lambda f=family: self.pick(f))
            self.bind_drag(tile, lambda f=family: f)
            self.tiles[family] = tile
        self.no_results = tk.Label(self.catalog.body, text="没有匹配的塔塔", pady=18, bg="white")

    def tile(self, parent, command):
        return tk.Button(parent, command=command, compound="top", cursor="hand2",
                         font=("Microsoft YaHei UI", 9), padx=0, pady=2, relief="flat", bd=1)

    def make_board(self, parent):
        self.target_label = ttk.Label(parent, foreground="#17574f")
        self.target_label.pack(anchor="w", pady=(2, 5))
        grid = ttk.Frame(parent)
        grid.pack(fill="x")
        self.slots = {}
        self.destinations = {}
        self.clear_buttons = {}
        for i in range(5):
            grid.columnconfigure(i, weight=1, uniform="column", minsize=self.winfo_pixels("70p"))
            grid.rowconfigure(i, weight=1, uniform="row", minsize=self.winfo_pixels("44p"))
        for cell in range(25):
            row, column = divmod(cell, 5)
            if cell in CORE_CELLS:
                widget = self.tile(grid, lambda c=cell: self.select_cell(c))
                self.slots[cell] = widget
                self.destinations[widget] = cell
                self.bind_drag(widget, lambda c=cell: self.core[CORE_CELLS.index(c)])
                if cell in YELLOW_CELLS:
                    self.clear_buttons[cell] = tk.Button(
                        grid, text="×", command=lambda c=cell: self.drop(None, c),
                        bg=COLORS["黄"][0], fg="#96322b", cursor="hand2", relief="flat", bd=0,
                        padx=3, pady=0, font=("Microsoft YaHei UI", 10, "bold"))
            else:
                widget = tk.Frame(grid, bg="#eeeff1")
            widget.grid(row=row, column=column, sticky="nsew", padx=2, pady=2)

    def make_pool(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill="x", pady=(5, 3))
        self.pool_title = ttk.Label(top, foreground=COLORS["黄"][1])
        self.pool_title.pack(side="left")
        ttk.Button(top, text="清空候选", command=self.clear_pool, width=9).pack(side="right")
        ttk.Label(parent, text="克制效果相同时，优先补入已勾选的候选。").pack(anchor="w", pady=(0, 3))
        self.pool = ttk.Frame(parent)
        self.pool.pack(fill="both", expand=True)
        self.candidates = TileGrid(self.pool, 5, 1, self.winfo_pixels("129p"))
        self.lines = {}
        self.empty = tk.Label(self.candidates.body, text="拖入塔塔，或单击图鉴头像加入候选。", bg="white", pady=20)

    def scroll_tiles(self, event):
        for area in (self.catalog, self.candidates):
            if str(event.widget).startswith(str(area)) and area.yview() != (0., 1.):
                area.yview_scroll(-1 if event.delta > 0 else 1, "units")
                break

    def make_footer(self):
        legend = ttk.Frame(self)
        legend.grid(row=1, column=0, columnspan=2, sticky="ew", padx=14, pady=(10, 0))
        legend.columnconfigure((0, 1), weight=1, uniform="rule")
        for index, (color, rule) in enumerate(RULES.items()):
            bg, fg = COLORS[color]
            ttk.Label(legend, text=f"{color}框  ·  {rule}", background=bg, foreground=fg, padding=(8, 3)).grid(
                row=index // 2, column=index % 2, columnspan=2 if color == "黄" else 1,
                sticky="ew", padx=(0, 2), pady=1)
        footer = ttk.Frame(self)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=(10, 13))
        self.summary = ttk.Label(footer, foreground="#17574f")
        self.summary.pack(side="left")
        self.save_button = ttk.Button(footer, text="保存", command=self.save)
        self.save_button.pack(side="right")
        ttk.Button(footer, text="取消", command=self.destroy).pack(side="right", padx=5)
        ttk.Button(footer, text="恢复默认", command=self.restore).pack(side="right")
        self.undo_button = ttk.Button(footer, text="撤销", command=self.undo)
        self.undo_button.pack(side="right", padx=5)

    def focus_search(self, _=None):
        self.entry.focus_set()
        self.entry.selection_range(0, "end")
        return "break"

    def reset_filters(self):
        self.search.set("")
        self.element.set("全部属性")
        self.focus_search()

    def choose_result(self, _):
        if len(self.results) == 1:
            self.pick(self.results[0])
        elif self.results:
            self.tiles[self.results[0]].focus_set()

    def bind_drag(self, widget, family):
        def press(event):
            self.drag = (family(), event.x_root, event.y_root)
            return "break"

        def release(event):
            if self.drag is None:
                return "break"
            family, x, y = self.drag
            self.cancel_drag()
            hit = self.winfo_containing(event.x_root, event.y_root)
            if max(abs(event.x_root - x), abs(event.y_root - y)) < 5:
                if hit == widget:
                    widget.invoke()
            elif family is None:
                return "break"
            elif hit in self.destinations:
                self.drop(family, self.destinations[hit])
            elif hit and str(hit).startswith(str(self.pool)):
                self.drop(family, None)
            else:
                for cell, clear in self.clear_buttons.items():
                    if hit is clear:
                        self.drop(family, cell)
                        break
            return "break"

        widget.bind("<ButtonPress-1>", press)
        widget.bind("<B1-Motion>", self.move_drag)
        widget.bind("<ButtonRelease-1>", release)

    def move_drag(self, event):
        if self.drag is None:
            return
        family, x, y = self.drag
        if family is not None and max(abs(event.x_root - x), abs(event.y_root - y)) >= 5:
            self.ghost.configure(text=backup_name(family), image=self.icons[family] or "")
            self.ghost.place(x=event.x_root - self.winfo_rootx() + 12, y=event.y_root - self.winfo_rooty() + 10)
            self.ghost.lift()
        return "break"

    def cancel_drag(self):
        self.drag = None
        self.ghost.place_forget()

    def escape(self, _):
        if self.drag is not None:
            self.cancel_drag()
        elif self.target is not None:
            self.select_cell(self.target)
        else:
            self.destroy()

    def refresh_catalog(self, *filters):
        query = self.search.get().strip().casefold()
        element = self.element.get()
        previous = {family: index for index, family in enumerate(self.results)}
        self.results = []
        self.no_results.grid_remove()
        for family, tile in self.tiles.items():
            attribute = ELEMENTS[family_roles()[family][0]]
            if (element not in ("全部属性", attribute)
                    or (query not in family and not any(query in alias for alias in backup_catalog()[family]))):
                if family in previous:
                    tile.grid_remove()
                continue
            if family in self.core:
                status, bg, fg = " · 在阵", "#e1f3ea", "#17574f"
            elif family in self.chosen:
                status, bg, fg = " · 候选", *COLORS["黄"]
            else:
                status, bg, fg = "", "white", "#263642"
            text = f"{backup_name(family)}\n{attribute}{status}"
            if tile.cget("text") != text:
                tile.configure(text=text, image=self.icons[family] or "", bg=bg, fg=fg, activebackground="#dce9f5")
            if previous.get(family) != len(self.results):
                self.catalog.show_tile(tile, len(self.results))
            self.results.append(family)
        if not self.results:
            self.no_results.grid(row=0, column=0, columnspan=self.catalog.columns, sticky="ew")
        if filters:
            self.catalog.yview_moveto(0)

    def select_cell(self, cell):
        self.target = None if self.target == cell else cell
        self.refresh_board()

    def refresh_board(self):
        self.target_label.configure(text="前排黄格在第 1、2 行，后排黄格在第 3 行。留空自动选人，填入必上阵。",
                                    foreground="#17574f")
        for widget, cell in self.destinations.items():
            row, column = divmod(cell, 5)
            family = self.core[CORE_CELLS.index(cell)]
            color = "黄" if cell in YELLOW_CELLS else "红" if column == 2 else "蓝"
            if family:
                name, icon = backup_name(family), self.icons[family]
            else:
                name, icon = "自动选人", None
            bg, fg = COLORS[color]
            if self.target == cell:
                group = {FRONT_ROW: " · 前排五格", REAR_ROW: " · 后排三格"}.get(YELLOW_GROUP_BY_CELL.get(cell), "")
                self.target_label.configure(text=f"{color}框 {row + 1}行{column + 1}列{group} · {name}  |  {RULES[color]}",
                                            foreground=fg)
                bg, fg = fg, "white"
            widget.configure(text=name, image=icon or "", bg=bg, fg=fg, activebackground=bg, activeforeground=fg)
            clear = self.clear_buttons.get(cell)
            if clear is not None:
                if family and not clear.winfo_manager():
                    # Keep the clear control above the tile as a separate window.
                    clear.place(in_=widget, relx=1, anchor="ne", x=-2, y=2)
                    clear.lift()
                elif not family and clear.winfo_manager():
                    clear.place_forget()

    def make_line(self, family):
        bg, fg = COLORS["黄"]
        line = tk.Frame(self.candidates.body, bg=bg)
        tile = self.tile(line, lambda: self.pick(family) if self.target is not None else None)
        tile.configure(text=backup_name(family), image=self.icons[family] or "", bg=bg, fg=fg, activebackground=bg,
                       pady=0, bd=0)
        tile.pack(fill="x")
        self.bind_drag(tile, lambda: family)
        line.remove = tk.Button(line, text="×", command=lambda: self.remove(family), bg=bg, fg="#96322b",
                                cursor="hand2", relief="flat", bd=0, padx=3, pady=0,
                                font=("Microsoft YaHei UI", 10, "bold"))
        line.remove.place(relx=1, anchor="ne")
        line.position = ttk.Combobox(line, width=5, state="readonly", values=("不限", "前排", "后排"))
        line.position.pack()
        line.position.bind("<<ComboboxSelected>>",
                           lambda _: self.set_row(family, (0, FRONT_ROW, REAR_ROW)[line.position.current()]))
        line.position.bind("<MouseWheel>", lambda e: self.scroll_tiles(e) or "break")
        line.preferred = tk.BooleanVar(line)
        line.priority = tk.Checkbutton(line, text="优先选择", variable=line.preferred, bg=bg, fg=fg,
                                       activebackground=bg, activeforeground=fg, padx=0, pady=0,
                                       font=("Microsoft YaHei UI", 9),
                                       command=lambda: self.set_priority(family, line.preferred.get()))
        line.priority.pack()
        return line

    def refresh_pool(self):
        if self.chosen:
            self.empty.grid_remove()
        else:
            self.empty.grid(row=0, columnspan=self.candidates.columns, sticky="ew")
        for family in self.lines.keys() - set(self.chosen):
            self.lines[family].grid_remove()
        for index, family in enumerate(self.chosen):
            if family not in self.lines:
                self.lines[family] = self.make_line(family)
            line = self.lines[family]
            self.candidates.show_tile(line, index)
            row = self.draft["backup_rows"].get(family)
            line.position.current((None, FRONT_ROW, REAR_ROW).index(row))
            line.preferred.set(family in self.preferred)

    def validated(self):
        core = validate_backup_core(self.core)
        candidates = validate_backup_candidates(self.chosen, core)
        rows = validate_backup_rows(candidates, self.draft["backup_rows"], core)
        return dict(backup_core=core, backup_candidates=candidates, backup_rows=rows,
                    backup_priority=normalize_backup_priority(candidates, self.preferred))

    def refresh_summary(self):
        front, rear = yellow_vacancies(backup_template(self.core))
        self.pool_title.configure(text=f"黄框候选 {len(self.chosen)} 只  ·  待补前排 {front} 只、后排 {rear} 只")
        self.undo_button.configure(state="normal" if self.history else "disabled")
        try:
            self.validated()
        except ValueError as exc:
            self.summary.configure(text=str(exc), foreground="#a32126")
            self.save_button.configure(state="disabled")
        else:
            self.summary.configure(text=f"已选 {len(self.chosen)} 只  ·  每关最多试 {backup_limit(self.chosen)} 次",
                                   foreground="#17574f")
            self.save_button.configure(state="normal")

    def refresh(self):
        self.refresh_board()
        self.refresh_pool()
        self.refresh_catalog()
        self.refresh_summary()

    def remember(self):
        self.history.append(deepcopy(self.draft))

    def pick(self, family):
        if self.target is not None:
            self.drop(family, self.target)
        elif family in self.core:
            self.select_cell(CORE_CELLS[self.core.index(family)])
        elif family in self.chosen:
            self.remove(family)
        else:
            self.drop(family, None)

    def drop(self, family, cell):
        added = False
        if cell in CORE_CELLS:
            try:
                core = replace_backup_core(self.core, cell, family)
            except ValueError as exc:
                self.target_label.configure(text=str(exc), foreground="#a32126")
                return
            if core != self.core:
                self.remember()
                self.draft["backup_core"] = core
                if family in self.chosen:
                    self.remove_candidate(family)
        elif cell is None and family is not None:
            source = CORE_CELLS[self.core.index(family)] if family in self.core else None
            if source is not None and source not in YELLOW_CELLS:
                self.target_label.configure(text="红、蓝格不能留空，请先替换这只塔塔。", foreground="#a32126")
                return
            added = family not in self.chosen
            if added:
                self.remember()
                if source is not None:
                    self.draft["backup_core"] = replace_backup_core(self.core, source, None)
                self.chosen.append(family)
        else:
            return
        self.target = None
        self.refresh()
        if added:
            self.update_idletasks()
            self.candidates.yview_moveto(1)

    def remove(self, family):
        self.remember()
        self.remove_candidate(family)
        self.refresh()

    def remove_candidate(self, family):
        self.chosen.remove(family)
        self.draft["backup_rows"].pop(family, None)
        if family in self.preferred:
            self.preferred.remove(family)

    def set_row(self, family, row):
        rows = self.draft["backup_rows"]
        if (rows.get(family) or 0) == row:
            return
        self.remember()
        if row:
            rows[family] = row
        else:
            rows.pop(family, None)
        self.refresh_summary()

    def set_priority(self, family, enabled):
        if enabled == (family in self.preferred):
            return
        self.remember()
        if enabled:
            self.preferred.append(family)
        else:
            self.preferred.remove(family)
        self.refresh_summary()

    def clear_pool(self):
        if self.chosen:
            self.remember()
            self.chosen.clear()
            self.draft["backup_rows"].clear()
            self.preferred.clear()
            self.refresh()

    def undo(self):
        if self.history:
            self.draft = self.history.pop()
            self.refresh()
        return "break"

    def restore(self):
        if self.draft != DEFAULTS["mainline"]:
            self.remember()
            self.draft = deepcopy(DEFAULTS["mainline"])
        self.target = None
        self.reset_filters()
        self.refresh()
        self.candidates.yview_moveto(0)
        self.catalog.yview_moveto(0)

    def save(self):
        previous = self.app.settings["mainline"]
        try:
            settings = self.validated()
            self.app.settings["mainline"] = previous | settings
            self.app.save()
        except (OSError, ValueError) as exc:
            self.app.settings["mainline"] = previous
            messagebox.showerror(self.title(), str(exc), parent=self)
            return
        current = self.app.coordinator.current
        if current and current.mode == "mainline":
            current.runtime.configure_backup(**settings)
        self.app.note.set(f"已保存通用阵容，黄框候选 {len(self.chosen)} 只，下次按 F8 生效。")
        self.destroy()

    def destroy(self):
        # Tcl variable traces otherwise keep the dialog and all 66 PhotoImages alive.
        for variable, trace in self.traces:
            variable.trace_remove("write", trace)
        self.app.backup_dialog = None
        super().destroy()
        self.icons.clear()
