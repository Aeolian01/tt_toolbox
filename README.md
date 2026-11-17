# 塔塔冒险队工具箱

一个 Windows 窗口连接一台 Android Studio 或 MuMu 模拟器，手动切换自动钓鱼、遗迹探险、夺金总攻和围猎臭臭。四个功能共用 ADB、预览、快捷键和本机设置。目标客户端是《塔塔冒险队》国服。

## 安装和运行

使用 Windows、Python 3.13 和 Android SDK Platform Tools。也可选择 MuMu 附带的 ADB。遗迹、总攻和围猎识别使用 Windows 的英文和简体中文 OCR。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start-toolbox.bat
```

在已有钓鱼助手的工作区，可以直接运行 `start-toolbox.bat` 使用相邻的 Python 环境。本机也可双击桌面「塔塔冒险队工具箱」。如果另一款塔塔助手已打开，先关闭旧窗口，再打开工具箱。

1. 打开国服游戏。在工具箱选择 ADB 和模拟器，再打开对应功能标签。
2. 工具箱默认仅观察。按 **F8** 查看识别或开始当前功能，按 **F9** 暂停。准备自动操作时，取消仅观察并再次按 F8。
3. 切换功能会暂停上一项。等新画面出现后按 F8 继续。同一模拟器在工具箱内切回时保留原计数。选择「新一轮」可明确重置当前有预算的任务。
4. 可从游戏主页开始。总攻从底栏进入夺金，其他活动从糖果机右侧进入。工具箱会等对应活动画面确认后再执行该模式。 [官方活动入口说明](https://www.taptap.cn/moment/846445543147177753)

### 连接 MuMu

1. 启动需要连接的 MuMu 实例。在 MuMu 的故障诊断或多开器中查看该实例的 ADB 端口。端口因实例而异。 [MuMu 官方说明](https://www.mumuplayer.com/help/win/fix-network-error.html)
2. 在工具箱的「模拟器 / 端口」框输入端口数字或 `127.0.0.1:端口`，点击「连接或重载」。如果未找到 ADB，可点击「选择」定位 Platform Tools 的 `adb.exe` 或 MuMu 附带的 `adb_server.exe`。 [MuMu ADB 手册](https://www.mumuplayer.com/help/win/developers-essentials-manual.html)
3. 建议把安卓画面设为 **1080×2400** 或 **720×1600** 竖屏。遗迹和总攻使用 9:20 的画面比例，围猎的截图分辨率须与实机校准一致。 [MuMu 分辨率设置](https://www.mumuplayer.com/help/win/synchronizer-guide.html)

取消「仅观察」并按 F8 后，如果工具箱已识别 MuMu 实例且实例进程退出，工具箱会尝试重新打开原实例。四个模式运行时发现游戏退出到安卓桌面，会重开游戏并回到当前模式。按 F9 可暂停自动重启和导航。

| 功能 | 控制和状态 |
| --- | --- |
| 自动钓鱼 | 抛竿次数、持续钓鱼、点击与画面延迟、匹配度 |
| 遗迹探险 | 火把预算、无限预算、撤退阈值和含好友助力的胜率 |
| 夺金总攻 | 势力聊天、总攻识别和已确认的申请次数 |
| 围猎臭臭 | 锁定库存、单房和整轮预算、待确认扣费及萨满锁定。初次启用需要[校准](HUNT-CALIBRATION.md) |

## 设置和续跑

首次启动从相邻的旧脚本导入已有设置、围猎校准和围猎账本，之后使用 `%LOCALAPPDATA%\TataToolbox`。其他三项的本轮计数保留到工具箱退出。围猎每发在发送前写入账本，重开后核对记录和原模拟器，再按 F8 继续。围猎续跑统一使用工具箱里的账本。

「保存画面」将当前预览保存在本机 `captures`。截图、配置、账本和 OCR 都只在本机处理。

夺金总攻的日志位于 `%LOCALAPPDATA%\TataToolbox\logs\rally.jsonl`。可按时间或匿名场次编号查看申请回显、跳过原因、连接状态和模拟器像素尺寸变化。日志按约 1 MB 轮转，保留两份历史。

围猎日志位于 `%LOCALAPPDATA%\TataToolbox\logs\hunt.jsonl`。开锁受限时记录预算、已扣、剩余和预留。退场指令和大厅结算分别记录，方便核对触发原因、当时扣费和最终实扣。工具箱也会显示上一房的退场原因和实扣。暂停后确认「新一轮」可清零本轮累计，留在原房时保留本房计数。待确认扣费须先结算。

## 测试

```powershell
python -B -m unittest discover -s tests -v
```

[GPL-3.0-only](LICENSE) [版权与来源](NOTICE.md)
