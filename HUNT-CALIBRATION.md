# 围猎臭臭实机校准

新版 Windows 便携版（ZIP 和 EXE）内置 **1080×2400 的 r3 校准**。首次打开时，工具箱会将 `profile.json` 和 37 张模板自动复制到 `%LOCALAPPDATA%\TataToolbox\hunt\`。已有配置优先，包括从旧助手导入的配置。升级后可继续使用或编辑该目录中的配置和模板。内置校准只适用于相同尺寸的 ADB 原始截图。

先保持「仅观察」，核对大厅、倍率和金猎币。若原始截图尺寸不同，或游戏改版后这些项目识别有误，可按下面的步骤自行校准。缺少有效校准时，围猎保持仅观察。

1. 手动打开围猎大厅、1 倍场、200 倍场和奖励页。需要 500 倍时，另采集 500 倍大厅和场内原图。用下方命令保存原图，裁剪稳定且唯一的图标或按钮。坐标均为原始截图的 `x y w h`，从左上角开始。
2. 建立 `%LOCALAPPDATA%\TataToolbox\hunt\profile.json`，初次将 `verified_1x` 和 `verified` 都设为 `false`。回放已保存的画面，检查页面、倍率、金猎币余额、库存、目标和按钮坐标。奖励页只识别，等待玩家手动关闭。
3. 实机核对 1 倍场的瞄准位置和锁定库存。工具箱持续按住射击，按最新画面转向。达到锁定库存目标后先松手，再退场。F9、画面失焦或识别不到可靠目标时会松手。扫射时用第二个触点尝试点击狂暴，两次点击至少间隔 20 秒。1 倍消耗不计入本轮总预算。
4. 1 倍实测通过后将 `verified_1x` 设为 `true`，点击「连接或重载」。取消仅观察并按 F8 可开始围猎。未完成 200 倍校准时，攒到目标锁定库存就会退出到大厅等待。
5. 在 200 倍场核对萨满边缘头像、30 万飘分、自动开火后的萨满锁定标记和金猎币读数。以实际扣费和退场延迟校准 `auto_stop_margin`，覆盖从上次余额采样到退场停止射击的额外扣费。可在实测确认「万」余额精确到百位后，在场内和退场大厅的 `coins` 字段配置 `"display_step": 100`。每发 200 金猎币，同一种显示精度下可按差额记账。完成校准后将 `verified` 设为 `true` 并重载，再用小额预算验证实机。

在便携版目录执行时，将下列命令中的 `python` 换为 `.\runtime\python.exe`。源码用户使用已安装依赖的环境。命令只读取或处理本地截图。

```powershell
python calibrate.py capture captures/arena-200.png
python calibrate.py crop captures/arena-200.png templates/arena-200.png 40 80 32 20
python calibrate.py check captures/arena-200.png
python -m unittest discover -s tests -v
```

工具箱自带 `hunt/hunt-touch.jar`，首次扫射时由 ADB 加载到模拟器。修改 `hunt/TataHuntTouch.java` 后，用 JDK 及 Android SDK 重新打包。将 `javac --release 8 -cp <android.jar>` 编译出的 `TataHuntTouch.class` 交给 `d8 --min-api 24 --lib <android.jar> --output hunt/hunt-touch.jar`。

### 校准配置

顶层字段为 `size`、`verified`、`templates` 和 `screens`。`templates` 的键是自定名称。每项填写相对 围猎数据目录 的 `file` 和原图内的搜索 `region`，可选 `threshold`，默认 0.93。缩小搜索范围，避开同类图标和动态数字。裁剪按钮时让模板中心落在可点击范围内。

每个 `screens` 项至少有两条画面专属的 `anchors`。可以用 `blocked_by` 列出规则弹窗等遮挡模板。两种画面同时匹配时助手会等待。以下示例展示 200 倍场的字段结构，模板、坐标和退场余量须按实机填写。

```json
{
  "screen": "arena",
  "multiplier": 200,
  "anchors": ["arena_hud", "badge_200"],
  "controls": {"lock": "lock_button", "exit": "arena_exit"},
  "auto_stop_margin": 600,
  "signals": {
    "shaman": "shaman_in_field",
    "shaman_edge": "shaman_portrait_at_edge",
    "shaman_score_self": "yellow_300000_popup",
    "shaman_score_other": "gray_300000_popup",
    "shaman_left": "shaman_left_notice",
    "lock_active": "lock_effect_active",
    "lock_inactive": "lock_effect_inactive",
    "lock_on_shaman": "shaman_specific_lock"
  },
  "fields": {
    "coins": {"anchor": "coin_icon", "region": [30, 20, 100, 26]},
    "locks": {"anchor": "lock_icon", "region": [30, 55, 40, 26]},
    "multiplier": {"anchor": "badge_200", "region": [32, 122, 55, 26], "expected": 200}
  }
}
```

根据实机配置 1 倍的 `arena`、围猎大厅 `lobby` 和奖励页 `reward`。

- `shaman_edge` 使用场地边缘的萨满头像模板。可用 `shaman_edge_left` 补充左侧裁剪变体。裁图保留木面具和一段头像圆框。`shaman_body` 和 `shaman_hit` 匹配场内萨满的平时外观和受击画面。`shaman_locked` 可使用准星与萨满同时出现的模板核对锁定对象。换房前检查场内和边缘画面。
- 配置 `target_reticle` 后，用准星判断是否脱锁。开锁时记录边缘头像和场上可见的萨满本体，再用连续画面确认游戏实际锁中了哪一只。只有确认准星转到别处后，才按脱锁处理。按实测速度配置 `auto_spend_rate`，用于估算总预算和余额需要预留的未入账扣费。退场余量使用 `auto_total_margin`，省略时使用 `auto_stop_margin`。
- 在 `shaman_score_self` 和 `shaman_score_other` 分别使用完整的黄色和灰色 30 万飘分模板。视频核对每个数字。右边缘的灰色飘分截断时，可配置 `gray_edge_kill` 中的 `avatar`、`hit` 和 `popup` 三个模板。用同一片段截取萨满头像、受击萨满和前四个字符「+300」。脚本要求同一位置依次出现头像、受击、截断飘分和击杀烟雾。只有尾部若干个 0 时继续观察。
- 黄色飘分截断时匹配 `shaman_score_edge` 并核对己方积分跳升。最近 2.5 秒内已确认锁中萨满时，也可用己方积分跳升判定。`player_score_region` 是己方积分栏。已有的 `shaman_killed` 击杀提示模板仍可使用。
- 1 倍场配置 `locks`、`exit` 和 `sweep`。`sweep.anchor` 填写围猎场内稳定的控件模板。`sweep.floor` 指向一张与原截图等比例的空场 RGBA PNG。把可瞄准区域设为不透明，炮台、操作区和场外设为透明。脚本优先选择能覆盖更多臭臭的弹道，按相邻帧的移动方向提前瞄准。画面锚点能确认 1 倍场时，视频负责移动已经按住的触点，原图 OCR 继续核对锁定库存。只有 `sweep.targets` 的旧配置仍可追踪其脸部模板。自动狂暴只需配置 `rage` 按钮模板，库存数字不参与识别。读「×1」这样的锁定库存时，在字段配置中加上 `"prefixed_count": true`。
- 倍率轮播大厅为 1、2、5、10、20、50、100、200 倍分别配置画面锚点。用 `select_lower` 和 `select_higher` 定位可用的左右箭头，在 1 倍和已解锁的 200 倍分别匹配 `enter_1` 和 `enter_200`。200 倍未解锁时用独立的 `room_200_locked` 信号确认。
- 1080×2400 的完整 r3 配置加载时会自动补充 500 倍大厅和场内模板，原配置文件保持不变。500 与 200 倍场的徽标很相似，分别用大厅数字和场内倍率模板核对，保留规则弹窗遮挡检测。不要降低 200 倍模板阈值。
- 自定义校准要支持 500 倍，先完成上述 1～200 倍轮播和 200 倍场校准。给 200 倍大厅补上 `select_higher`，给 500 倍大厅配置 `select_lower` 和 `enter_500`，未解锁提示可用 `room_500_locked`。只配置 `select_lower` 时仍能向左切换，但不能启动 500 倍围猎。
- 500 倍场内使用独立的倍率锚点，库存也跟随该锚点。配置 `exit`、`lock`、`coins`、`locks`、锁定生效和未生效模板、萨满边缘头像、本体、锁中萨满标记及 `target_reticle`。200 倍场的 30 万飘分和积分区域仅用于 200 倍。500 倍实测每发 500 金猎币，r3 按每秒 3 发估算，`auto_spend_rate` 为 1500，`auto_stop_margin` 为 1500，`auto_total_margin` 为 6500。其他设备需复核实际扣费和退场延迟。
- 奖励页用独立的画面锚点识别，可以省略倍率。200 倍和 500 倍场开启锁定后由游戏自动开火。用库存变化、沙漏和准星分别核对开锁回显、锁定效果和当前目标。准星短暂消失时继续复核。锁定按钮仍在倒计时时不重复点击。
- 每次开锁重新计时，默认 8 秒。到时、确认脱锁或击杀后检查其他萨满。排除当前目标附近的重复头像。原目标的跟踪记录失效后，仍用画面中的准星区分远处的新头像。有另一只时留场，没有则退场。锁定库存耗尽且效果结束后回 1 倍场。
- 配置 `target_reticle` 和 `shaman_body` 后，锁定仍生效时可点击另一只萨满的本体。`shaman_body` 应保留面具轮廓，按 432 像素预览宽度折算后长宽至少 30 像素。受击变红时用红色通道核对，金色区域较小时要求轮廓更吻合。点击前在新帧中复核位置。
- 实测点击边缘头像会锁到头像下方的普通怪。头像只用于判断萨满是否在场，不作为点击位置。点击本体后，连续两次确认准星落在新本体附近，从第二次确认时重新计时。原锁的扣费估算继续累计。锁定结束后先核对头像、按钮、库存和余额，再开锁。
- 两个场次共用本轮预算。按开锁时的场次核对余额差，差额须为该场单发费用的整数倍。换锁和切换倍率都保留待核实的末笔扣费。预算或余额达到退场预留时优先退场。F9 只停工具箱输入，已经启动的游戏自动开火需要等效果结束或手动退场。
