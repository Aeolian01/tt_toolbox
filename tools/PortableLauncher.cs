// SPDX-License-Identifier: GPL-3.0-only
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;

internal static class PortableLauncher
{
    private const string Title = "塔塔冒险队工具箱";

    [STAThread]
    private static int Main(string[] args)
    {
        string local = Environment.GetEnvironmentVariable("LOCALAPPDATA")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        try
        {
            Application.EnableVisualStyles();
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            var feed = new UpdateFeed();
            if (feed.IsTestChannel) local = Path.Combine(local, "TataToolboxTest");
            var store = new UpdateStore(local, feed);
            if (args.Length == 2 && args[0] == "--check" && (args[1] == "manual" || args[1] == "automatic"))
                Check(feed, store, args[1] == "manual");
            else if (args.Length == 3 && args[0] == "--resource")
            {
                using (store.Lock()) store.InstallResource(args[1], args[2]);
            }
            else if (args.Length == 1 && args[0] == "--stage-fixture" && feed.IsFixture)
            {
                using (store.Lock())
                {
                    var update = feed.Latest(null);
                    store.Stage(update, delegate { });
                    store.SetState("pending", feed.InstallKey(update));
                }
            }
            else if (args.Length == 2 && args[0] == "--reset-update")
                Reset(feed, store, args[1]);
            else if (args.Length == 0)
                Launch(feed, store, local);
            else
                return 2;
            return 0;
        }
        catch (Exception error)
        {
            Log(local, error.Message);
            if (args.Length == 0 || (args.Length == 2 && (args[1] == "manual" || args[0] == "--reset-update")))
                MessageBox.Show(error.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    private static void Log(string local, string message)
    {
        string logs = Path.Combine(local, "TataToolbox", "logs");
        try
        {
            Directory.CreateDirectory(logs);
            File.AppendAllText(Path.Combine(logs, "update.log"), DateTime.Now + " " + message + Environment.NewLine);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    private static bool AppIsRunning()
    {
        Mutex mutex;
        if (!Mutex.TryOpenExisting(@"Local\tt-fish-android-studio", out mutex)) return false;
        mutex.Dispose();
        return true;
    }

    private static void Reset(UpdateFeed feed, UpdateStore store, string processId)
    {
        int pid;
        if (!Int32.TryParse(processId, out pid) || pid <= 0 || pid == Process.GetCurrentProcess().Id)
            throw new ArgumentException("无法确认工具箱进程。");
        try
        {
            using (var app = Process.GetProcessById(pid))
                if (!app.WaitForExit(60000)) throw new IOException("工具箱尚未退出，清理已取消。");
        }
        catch (ArgumentException) { } // The app may have already exited.
        using (store.Lock())
        {
            if (!feed.IsFixture && AppIsRunning()) throw new IOException("请先退出工具箱。");
            store.Reset();
        }
    }

    private static void Launch(UpdateFeed feed, UpdateStore store, string local)
    {
        // Avoid competing with the installed toolbox or an old portable copy.
        using (store.Lock())
        {
            if (!feed.IsFixture && AppIsRunning()) return;
            if (store.ResetPending) store.Reset();
            string current = store.ReadState("current");
            string pending = store.ReadState("pending");
            if (pending == null && current == null)
            {
                WithProgress("首次安装", progress =>
                {
                    progress("正在连接更新源…");
                    var update = feed.Latest(null);
                    store.Stage(update, progress);
                    pending = feed.InstallKey(update);
                    store.SetState("pending", pending);
                });
            }
            if (pending != null && (current == null || feed.CompareInstalls(pending, current) > 0))
            {
                try
                {
                    StartInstalled(feed, store, pending);
                }
                catch (Exception error)
                {
                    store.SetState("rejected", pending);
                    store.SetState("pending", null);
                    if (current == null) throw;
                    StartInstalled(feed, store, current);
                    if (!feed.IsFixture)
                        MessageBox.Show("新版启动失败，已打开上一版本。\r\n" + error.Message,
                            Title, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                store.SetState("previous", current);
                store.SetState("current", pending);
                store.SetState("pending", null);
                try { store.Prune(); }
                catch (Exception error)
                {
                    if (!UpdateFeed.Recoverable(error) && !(error is UnauthorizedAccessException)) throw;
                    Log(local, "跳过自动清理：" + error.Message);
                }
                return;
            }
            StartInstalled(feed, store, current);
        }
    }

    private static void Check(UpdateFeed feed, UpdateStore store, bool manual)
    {
        if (store.ResetPending) return;
        string current = store.ReadState("current");
        if (current == null) return;
        var update = feed.Latest(current);
        string version = update.Manifest.version;
        string install = feed.InstallKey(update);
        string pending = store.ReadState("pending");
        if (pending != null && feed.CompareInstalls(pending, install) >= 0)
        {
            if (manual) MessageBox.Show("已准备好 " + store.ReadInstalled(pending).Manifest.version + "，下次启动时更新。", Title);
            return;
        }
        bool newer = feed.CompareInstalls(install, current) > 0;
        if (!newer || install == store.ReadState("rejected"))
        {
            if (manual)
                MessageBox.Show(!newer ? "当前已是最新版本。"
                    : "该新版曾启动失败，现继续使用当前版本。", Title);
            return;
        }
        string introduction = feed.IsTestChannel ? "发现测试更新 " : "发现新版 ";
        if (MessageBox.Show(introduction + version + "。现在下载并在下次启动时切换？",
            Title, MessageBoxButtons.YesNo, MessageBoxIcon.Information) != DialogResult.Yes) return;
        WithProgress("下载更新", progress =>
        {
            using (store.Lock())
            {
                string alreadyPending = store.ReadState("pending");
                if (alreadyPending != null && feed.CompareInstalls(alreadyPending, install) >= 0)
                    return;
                if (store.ResetPending) throw new IOException("请先重新打开启动器，完成缓存清理。");
                store.Stage(update, progress);
                store.SetState("pending", install);
            }
        });
        MessageBox.Show("已下载 " + version + "，下次启动时更新。", Title);
    }

    private static void StartInstalled(UpdateFeed feed, UpdateStore store, string install)
    {
        string version = store.ReadInstalled(install).Manifest.version;
        string directory = store.ReleasePath(install);
        string ready = Path.Combine(directory, ".launch-" + Guid.NewGuid().ToString("N"));
        var start = new ProcessStartInfo(Path.Combine(directory, "runtime", "pythonw.exe"), "-B toolbox_app.py");
        start.WorkingDirectory = directory;
        start.UseShellExecute = false;
        start.EnvironmentVariables["TCL_LIBRARY"] = Path.Combine(directory, "runtime", "tcl", "tcl8.6");
        start.EnvironmentVariables["TK_LIBRARY"] = Path.Combine(directory, "runtime", "tcl", "tk8.6");
        start.EnvironmentVariables["TATA_TOOLBOX_LAUNCHER"] = Assembly.GetExecutingAssembly().Location;
        start.EnvironmentVariables["TATA_TOOLBOX_VERSION"] = version;
        start.EnvironmentVariables["TATA_TOOLBOX_TEST_CHANNEL"] = feed.IsTestChannel ? "1" : "0";
        start.EnvironmentVariables["TATA_TOOLBOX_INSTALL_KEY"] = install;
        start.EnvironmentVariables["TATA_TOOLBOX_READY"] = ready;
        try
        {
            using (var app = Process.Start(start))
            {
                var timer = Stopwatch.StartNew();
                while (!File.Exists(ready))
                {
                    if (app.HasExited) throw new IOException("新版未能打开工具箱窗口。");
                    if (timer.ElapsedMilliseconds > 30000)
                    {
                        app.Kill();
                        app.WaitForExit();
                        throw new IOException("等待工具箱启动超时。");
                    }
                    Thread.Sleep(100);
                }
            }
        }
        finally { File.Delete(ready); }
    }

    private static void WithProgress(string title, Action<Action<string>> work)
    {
        using (var form = new Form { Text = title, Width = 420, Height = 110, ControlBox = false,
            StartPosition = FormStartPosition.CenterScreen, FormBorderStyle = FormBorderStyle.FixedDialog })
        using (var label = new Label { Dock = DockStyle.Fill, TextAlign = System.Drawing.ContentAlignment.MiddleCenter })
        using (var worker = new BackgroundWorker { WorkerReportsProgress = true })
        {
            Exception failure = null;
            form.Controls.Add(label);
            worker.DoWork += delegate { work(message => worker.ReportProgress(0, message)); };
            worker.ProgressChanged += (sender, args) => label.Text = (string)args.UserState;
            worker.RunWorkerCompleted += (sender, args) => { failure = args.Error; form.Close(); };
            form.Shown += delegate { worker.RunWorkerAsync(); };
            form.ShowDialog();
            if (failure != null) throw new IOException(failure.Message, failure);
        }
    }
}
