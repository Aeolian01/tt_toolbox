# SPDX-License-Identifier: GPL-3.0-only
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

from toolbox.backup_dialog import BackupDialog, COLORS, RULES, t2_sprites
from toolbox.local import DEFAULTS, load_settings
from toolbox.mainline_catalog import CORE_CELLS, DEFAULT_BACKUP_CORE, backup_catalog, replace_backup_core
from toolbox_app import App


class BackupSlotTests(unittest.TestCase):
    def test_swap_checks_both_ends_and_preserves_original(self):
        core = replace_backup_core(DEFAULT_BACKUP_CORE, 5, "rubblet")
        before = core.copy()
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            replace_backup_core(core, 5, "zappur")
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            replace_backup_core(core, 2, "rubblet")
        swapped = replace_backup_core(core, 6, "rubblet")
        self.assertEqual(swapped[CORE_CELLS.index(5)], "pyropup")
        self.assertEqual(swapped[CORE_CELLS.index(6)], "rubblet")
        self.assertEqual(core, before)
        self.assertEqual(set(swapped), set(core))

    def test_all_families_have_a_t2_reference(self):
        self.assertLessEqual(backup_catalog().keys(), t2_sprites().keys())


class BackupDialogTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk unavailable: {exc}")
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.addCleanup(self.root.update_idletasks)
        data = TemporaryDirectory()
        self.addCleanup(data.cleanup)
        app = self.app = App.__new__(App)
        app.root, app.data = self.root, Path(data.name)
        app.settings_ready, app.settings = True, deepcopy(DEFAULTS)
        app.inputs, app.tabs, app.note = {}, Mock(), Mock()
        app.tab_modes = {app.tabs.select.return_value: "mainline"}
        app.coordinator = Mock(resume_from=None)
        app.coordinator.current.mode = "mainline"
        app.coordinator.current.status.return_value.running = False
        self.dialog = app.backup_dialog = BackupDialog(app)

    def test_filter_choose_row_and_save_without_cached_icons(self):
        dialog = self.dialog
        dialog.search.set("摸鱼熊")
        self.assertEqual(dialog.results, ["snowcub"])
        dialog.element.set("火")
        self.assertEqual(dialog.results, [])
        dialog.element.set("全部属性")
        dialog.choose_result(None)
        self.assertIn("snowcub", dialog.chosen)
        self.assertIn("5 次", dialog.summary["text"])
        line = dialog.lines["snowcub"]
        line.position.set("后排")
        line.position.event_generate("<<ComboboxSelected>>")
        dialog.reset_filters()
        self.assertIs(line, dialog.lines["snowcub"])
        dialog.save_button.invoke()
        self.assertIsNone(self.app.backup_dialog)
        self.assertEqual(dialog.search.trace_info(), [])
        self.assertEqual(dialog.element.trace_info(), [])
        saved = load_settings(self.app.data, self.app.data)[0]["mainline"]
        self.assertEqual(saved["backup_rows"], {"snowcub": 3})
        self.app.coordinator.current.runtime.configure_backup.assert_called_once_with(**saved)

    def test_invalid_pool_disables_save_and_undo_recovers_rows(self):
        dialog = self.dialog
        dialog.clear_pool()
        self.assertTrue(dialog.save_button.instate(["disabled"]))
        dialog.pick("rubblet")
        dialog.pick("snowcub")
        self.assertTrue(dialog.save_button.instate(["disabled"]))
        dialog.pick("buddi")
        self.assertTrue(dialog.save_button.instate(["!disabled"]))
        self.assertFalse(hasattr(dialog.lines["rubblet"], "position"))
        dialog.set_row("snowcub", 2)
        self.assertTrue(dialog.save_button.instate(["disabled"]))
        self.assertIn("后排 2 只", dialog.summary["text"])
        dialog.undo_button.invoke()
        self.assertTrue(dialog.save_button.instate(["!disabled"]))
        self.assertEqual(dialog.lines["snowcub"].position.get(), "不限")
        dialog.restore()
        self.assertEqual(dialog.draft, DEFAULTS["mainline"])
        dialog.undo_button.invoke()
        self.assertEqual(dialog.chosen, ["rubblet", "snowcub", "buddi"])
        dialog.destroy()
        self.assertEqual(self.app.settings, DEFAULTS)
        self.assertFalse((self.app.data / "settings.json").exists())

    def test_drag_to_yellow_slots_remove_and_undo(self):
        dialog = self.dialog
        center = next(widget for widget, cell in dialog.destinations.items() if cell == 12)
        self.assertEqual(center["bg"], COLORS["黄"][0])
        self.assertEqual(center["text"], "自动选人")
        self.assertEqual(dialog.slots[10]["text"], "火财喵")
        for family in ("sparkit", "buddi"):
            self.assertEqual(dialog.lines[family].position.get(), "不限")
        center.invoke()
        dialog.pick("snowcub")
        self.assertEqual(center["text"], "盖世英熊")
        self.assertNotIn("snowcub", dialog.chosen)
        dialog.drop("snowcub", 9)
        self.assertEqual(center["text"], "自动选人")
        self.assertEqual(dialog.slots[9]["text"], "盖世英熊")
        dialog.drop("snowcub", 14)
        self.assertEqual(dialog.slots[9]["text"], "自动选人")
        self.assertEqual(dialog.slots[14]["text"], "盖世英熊")
        dialog.clear_buttons[14].invoke()
        self.assertEqual(dialog.slots[14]["text"], "自动选人")
        self.assertNotIn("snowcub", dialog.chosen)
        dialog.undo()
        self.assertEqual(dialog.slots[14]["text"], "盖世英熊")
        dialog.drop("snowcub", None)
        self.assertEqual(dialog.slots[14]["text"], "自动选人")
        self.assertEqual(dialog.lines["snowcub"].position.get(), "不限")
        dialog.lines["snowcub"].remove.invoke()
        self.assertNotIn("snowcub", dialog.chosen)
        before = deepcopy(dialog.draft)
        dialog.drop("rubblet", 14)
        dialog.drop("rubblet", 12)
        dialog.drop("zappur", None)
        dialog.drop("budboo", 0)
        self.assertEqual(dialog.draft, before)

    def test_yellow_slots_can_be_all_blank_or_all_filled_and_save(self):
        dialog = self.dialog
        yellow = {cell for cell, tile in dialog.slots.items() if tile["bg"] == COLORS["黄"][0]}
        self.assertEqual(yellow, {5, 9, 10, 12, 14})
        for cell in (5, 10):
            dialog.clear_buttons[cell].invoke()
        self.assertIn("待补前排 2 只、后排 3 只", dialog.pool_title["text"])
        self.assertEqual(dialog.validated()["backup_core"].count(None), 5)
        dialog.drop("pyropup", 5)
        self.assertIn("必须填入", dialog.target_label["text"])
        self.assertEqual(dialog.slots[6]["text"], "火柴柴")
        for cell, family in ((5, "manteeny"), (9, "rubblet"), (10, "flameow"), (12, "sparkit"), (14, "buddi")):
            dialog.drop(family, cell)
            self.assertNotIn(family, dialog.chosen)
        dialog.clear_pool()
        self.assertTrue(dialog.save_button.instate(["!disabled"]))
        self.assertIn("1 次", dialog.summary["text"])
        saved = dialog.validated()
        dialog.save_button.invoke()
        self.assertEqual(load_settings(self.app.data, self.app.data)[0]["mainline"], saved)

    def test_mouse_drag_swaps_board_without_changing_colours_and_escape_cancels(self):
        dialog = self.dialog
        # Tk only dispatches pointer events to mapped windows.
        self.root.attributes("-alpha", 0)
        dialog.attributes("-alpha", 0)
        self.root.deiconify()
        dialog.deiconify()
        self.root.update()
        first, second = dialog.slots[2], dialog.slots[6]
        colors = first["bg"], second["bg"]
        with patch.object(dialog, "winfo_containing", return_value=second):
            first.event_generate("<ButtonPress-1>", x=1, y=1)
            first.event_generate("<B1-Motion>", x=80, y=80)
            first.event_generate("<ButtonRelease-1>", x=80, y=80)
            self.assertEqual((dialog.core[0], dialog.core[2]), ("pyropup", "zappur"))
            self.assertEqual((first["bg"], second["bg"]), colors)
            first.event_generate("<ButtonPress-1>", x=1, y=1)
            dialog.escape(None)
            first.event_generate("<ButtonRelease-1>", x=80, y=80)
            self.assertEqual((dialog.core[0], dialog.core[2]), ("pyropup", "zappur"))
        dialog.undo()
        self.assertEqual(dialog.draft, DEFAULTS["mainline"])

    def test_core_swap_candidate_transfer_and_undo(self):
        dialog = self.dialog
        self.assertEqual(set(dialog.slots), set(CORE_CELLS))
        for cell, color in ((2, "红"), (5, "黄"), (6, "蓝")):
            dialog.slots[cell].invoke()
            self.assertIn(RULES[color], dialog.target_label["text"])
        dialog.pick("manteeny")
        self.assertEqual(dialog.core[CORE_CELLS.index(5)], "pyropup")
        self.assertEqual(dialog.core[CORE_CELLS.index(6)], "manteeny")
        dialog.drop("rubblet", 6)
        self.assertNotIn("rubblet", dialog.chosen)
        dialog.drop("zappur", 6)
        self.assertEqual(dialog.core[CORE_CELLS.index(6)], "rubblet")
        dialog.undo()
        self.assertIn("rubblet", dialog.chosen)
        self.assertEqual(dialog.core[CORE_CELLS.index(6)], "manteeny")

    @patch("toolbox.backup_dialog.messagebox.showerror")
    def test_failed_save_keeps_draft_and_previous_settings(self, error):
        self.dialog.pick("snowcub")
        self.app.settings_ready = False
        self.dialog.save_button.invoke()
        error.assert_called_once()
        self.assertIs(self.app.backup_dialog, self.dialog)
        self.assertIn("snowcub", self.dialog.chosen)
        self.assertEqual(self.app.settings, DEFAULTS)
        self.app.coordinator.current.runtime.configure_backup.assert_not_called()

    def test_pending_recovery_blocks_editing_and_dialog_blocks_f8(self):
        self.app.closing = False
        self.app.start()
        self.app.coordinator.start.assert_not_called()
        self.dialog.destroy()
        self.app.coordinator.resume_from = object()
        with patch("toolbox_app.BackupDialog") as create:
            self.app.edit_backup_candidates()
            create.assert_not_called()
        self.assertIn("F9", self.app.note.set.call_args.args[0])
