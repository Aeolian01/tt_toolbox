# 版权与来源

Copyright (C) 2026 zz11-m and contributors.

工具箱整合了 `tt_fish` 的 Android Studio 适配版及 `tt_ruins`、`tt_rally` 和 `tt_hunt`。修改包括统一窗口、模式切换、本地迁移和共享的 ADB、视频、OCR、设置及输入许可。保留原作者与贡献者的版权和许可声明。 [钓鱼上游项目](https://github.com/zz11-m/tt_fish)

项目源码和原创文档使用 GPL-3.0-only。NumPy、OpenCV、Pillow、PyAV 及 FFmpeg 等依赖遵循各自的许可证。识别模板和测试中的游戏界面局部属于各自权利人。 [许可证](LICENSE)

夺金 MVP 红包的礼盒标记和领取控件模板取自国服游戏实况中的界面局部。[鲁莽的火车王 · 哔哩哔哩](https://www.bilibili.com/video/BV17jhx6jEbF/)

钓鱼大赛入口的鱼头模板和回归测试图片分别截自两段游戏实况。[傑佬哥的钓鱼大赛实况](https://www.bilibili.com/video/BV176Yn6GE9F/) · [一瓶矿泉水oO 的钓鱼活动实况](https://www.bilibili.com/video/BV1BvyfzbErZ/)

## 随附的 Windows ADB

`vendor/adb/` 中的 `adb.exe`、`AdbWinApi.dll`、`AdbWinUsbApi.dll` 和 `NOTICE.txt` 均从 Google 发布的 Windows SDK Platform-Tools 37.0.3 原样提取。ADB 报告的构建版本为 `37.0.3-16887417`。官方 ZIP 的 SHA-256 为 `89d108360a3bf2924d3bea837239edaccc22fd6ff5befd3787c4348a9fe4f09d`。[官方 ZIP](https://dl.google.com/android/repository/platform-tools_r37.0.3-win.zip) · [版本说明](https://developer.android.com/tools/releases/platform-tools)

AOSP 的 ADB 主程序采用 Apache-2.0，第三方组件按各自的许可分发。随附目录保留了上游原始版权和许可声明。[ADB 源码及许可](https://android.googlesource.com/platform/packages/modules/adb/+/refs/heads/main/Android.bp) · [Windows USB 库源码](https://android.googlesource.com/platform/development/+/refs/heads/main/host/windows/usb/) · [完整上游声明](vendor/adb/NOTICE.txt)

## 主线攻略和图标

主线阵容数据来自[塔塔鱼主线合集](https://space.bilibili.com/3707003878771563/channel/collectiondetail?sid=9067038)、[万冬日主线合集](https://www.douyin.com/collection/7697064933187389490/1)和 [Clash of Critters 的公开玩家布阵](https://clashofcritters.cc/stages/)。塔塔识别图标来自 [Critter Formations](https://critterformations.com/) 及其[参考配阵工具](https://jeremycanlas.github.io/clash-of-critters-horde-planner/)。

## 便携版 Python 和依赖

Release 的 `runtime/` 使用 Python Software Foundation 发布的 CPython 3.13.17 Windows x64 运行文件，包含标准库、Tcl/Tk 和配套 DLL。Python 许可见包内 `runtime/LICENSE.txt`。原始 ZIP 的 SHA-256 为 `b26ca4b4ee51e157836049934d2b8eabd55939be296f3130254251b6df96ec2f`。[官方运行包](https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.zip) · [上游源码](https://github.com/python/cpython/tree/v3.13.17)

NumPy、opencv-python-headless、Pillow 和 PyAV 取自 PyPI 的 Windows x64 wheel，版本由 `requirements.txt` 固定。包内保留各 wheel 的许可文件、第三方声明和随附的原生库，位于 `runtime/Lib/site-packages/`。[NumPy](https://pypi.org/project/numpy/2.3.5/) · [OpenCV](https://pypi.org/project/opencv-python-headless/4.13.0.92/) · [Pillow](https://pypi.org/project/pillow/12.3.0/) · [PyAV](https://pypi.org/project/av/16.1.0/)
