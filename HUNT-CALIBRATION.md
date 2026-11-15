# 围猎臭臭实机校准

需要当前国服画面的模板。校准数据、设备设置、截图和运行记录保存在本机 `%LOCALAPPDATA%\TataToolbox\hunt`。程序启动后可先看实时预览，缺少有效校准时始终保持仅观察。按官方预告，本期围猎安排在 11 月 17–19 日。 [国服活动预告](https://www.taptap.cn/moment/867466302514531057?group_id=1274012)

1. 手动打开围猎大厅、1 倍场、200 倍场和领奖画面。用下方命令保存原图，裁剪稳定且唯一的图标或按钮。坐标均为原始截图的 `x y w h`，从左上角开始。
2. 建立 `%LOCALAPPDATA%\TataToolbox\hunt\profile.json`，设 `verified` 为 `false`。回放已保存的画面，检查页面、倍率、金猎币余额、库存、目标和按钮坐标。也要回放其他首领、通用锁定标记、200 倍未解锁、奖励遮挡和退场画面。
3. 手动单击两种倍率的正常开火按钮，确认每次只发一发且实际扣费与配置一致。检查使用手动狂暴时的样式，确保费用或开火方式变化时旧的单发模板会失配。在 200 倍场确认锁定标记确实指向萨满才配置 `lock_on_shaman`。如果画面辨认不了目标，可以省略该条，200 倍场会显示等待原因。
4. 核对后将 `verified` 改为 `true`，点击「连接或重载」。继续保持仅观察，核对实际控件。确认后由操作者设置小额总预算，取消仅观察并按 F8，检查实际扣费与计数。

以下命令中的 `python` 使用已安装依赖的环境。命令只读取或处理本地截图。

```powershell
python calibrate.py capture captures/arena-200.png
python calibrate.py crop captures/arena-200.png templates/arena-200.png 40 80 32 20
python calibrate.py check captures/arena-200.png
python -m unittest discover -s tests -v
```

### 校准配置

顶层字段为 `size`、`verified`、`templates` 和 `screens`。`templates` 的键是自定名称。每项填写相对 围猎数据目录 的 `file` 和原图内的搜索 `region`，可选 `threshold`，默认 0.93。缩小搜索范围，避开同类图标和动态数字。裁剪按钮时让模板中心落在可点击范围内。

每个 `screens` 项至少有两条画面专属的 `anchors`。画面遮挡时用互斥的模板区分领奖与原场景。两种画面同时匹配时助手会等待。以下示例展示 200 倍场的字段结构，模板名和坐标须按实机填写。

```json
{
  "screen": "arena",
  "multiplier": 200,
  "anchors": ["arena_hud", "badge_200"],
  "controls": {"shot": "single_shot", "lock": "lock_button", "exit": "arena_exit"},
  "signals": {
    "shaman": "shaman_nameplate",
    "shaman_killed": "shaman_killed_notice",
    "shaman_left": "shaman_left_notice",
    "lock_active": "lock_effect_active",
    "lock_inactive": "lock_effect_inactive",
    "lock_on_shaman": "shaman_specific_lock"
  },
  "fields": {
    "coins": {"anchor": "coin_icon", "region": [30, 20, 100, 26]},
    "locks": {"anchor": "lock_icon", "region": [30, 55, 40, 26]},
    "cost": {"anchor": "single_shot", "region": [30, 88, 55, 26], "expected": 200},
    "multiplier": {"anchor": "badge_200", "region": [32, 122, 55, 26], "expected": 200}
  }
}
```

另外配置 1 倍的 `arena`、围猎大厅 `lobby` 和围猎奖励 `reward`：

- 1 倍场使用本场的 `multiplier`、`exit` 与 `shot`，以及同样四个数字区。数字区只含数字和千位分隔符。单发费用经实测等于当前倍率时，`cost` 与 `multiplier` 可以引用同一数字区。
- 大厅配置 `enter_1`、`enter_200` 和独立的 `room_200_locked` 信号。若大厅有库存数字，可配置 `locks`。进入 200 倍场必须匹配实际可进入控件。
- 每类奖励单独配置 `reward` 按钮和准确的 `multiplier`。奖励画面还显示余额时，可配置 `coins` 来确认遮挡期间的扣费。萨满击杀与离场只采用两种独立的明确证据。检测不到萨满时继续等待。
