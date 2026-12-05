# 版权与来源

Copyright (C) 2026 zz11-m and contributors.

工具箱整合了 `tt_fish` 的 Android Studio 适配版及 `tt_ruins`、`tt_rally` 和 `tt_hunt`。修改包括统一窗口、模式切换、本地迁移和共享的 ADB、视频、OCR、设置及输入许可。保留原作者与贡献者的版权和许可声明。 [钓鱼上游项目](https://github.com/zz11-m/tt_fish)

项目源码和原创文档使用 GPL-3.0-only。NumPy、OpenCV、Pillow、PyAV 及 FFmpeg 等依赖遵循各自的许可证。识别模板和测试中的游戏界面局部属于各自权利人。 [许可证](LICENSE)

## 随附的 Windows ADB

`vendor/adb/` 中的 `adb.exe`、`AdbWinApi.dll`、`AdbWinUsbApi.dll` 和 `NOTICE.txt` 均从 Google 发布的 Windows SDK Platform-Tools 37.0.3 原样提取。ADB 报告的构建版本为 `37.0.3-16887417`。官方 ZIP 的 SHA-256 为 `89d108360a3bf2924d3bea837239edaccc22fd6ff5befd3787c4348a9fe4f09d`。[官方 ZIP](https://dl.google.com/android/repository/platform-tools_r37.0.3-win.zip) · [版本说明](https://developer.android.com/tools/releases/platform-tools)

AOSP 的 ADB 主程序采用 Apache-2.0，第三方组件按各自的许可分发。随附目录保留了上游原始版权和许可声明。[ADB 源码及许可](https://android.googlesource.com/platform/packages/modules/adb/+/refs/heads/main/Android.bp) · [Windows USB 库源码](https://android.googlesource.com/platform/development/+/refs/heads/main/host/windows/usb/) · [完整上游声明](vendor/adb/NOTICE.txt)
