// SPDX-License-Identifier: GPL-3.0-only
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Windows.Forms;

internal static class PortableLauncher
{
    private const string Stamp = ".portable-sha256";

    private static bool Ready(string root, string digest)
    {
        return File.Exists(Path.Combine(root, Stamp))
            && File.ReadAllText(Path.Combine(root, Stamp)) == digest
            && File.Exists(Path.Combine(root, "runtime", "pythonw.exe"))
            && File.Exists(Path.Combine(root, "vendor", "adb", "adb.exe"))
            && File.Exists(Path.Combine(root, "toolbox_app.py"));
    }

    private static void Install(string root, string digest)
    {
        if (Ready(root, digest)) return;

        string parent = Path.GetDirectoryName(root);
        Directory.CreateDirectory(parent);
        string stage = Path.Combine(parent, ".install-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(stage);
        try
        {
            string zip = Path.Combine(stage, "payload.zip");
            using (Stream source = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
            using (FileStream file = File.Create(zip))
            using (SHA256 sha = SHA256.Create())
            {
                source.CopyTo(file);
                file.Position = 0;
                if (BitConverter.ToString(sha.ComputeHash(file)).Replace("-", "") != digest)
                    throw new InvalidDataException("内置 ZIP 校验失败，请重新下载 EXE。");
            }
            ZipFile.ExtractToDirectory(zip, stage);
            string unpacked = Path.Combine(stage, "tt_toolbox");
            File.WriteAllText(Path.Combine(unpacked, Stamp), digest);
            if (!Ready(unpacked, digest))
                throw new InvalidDataException("便携包缺少启动文件。");
            try
            {
                Directory.Move(unpacked, root);
            }
            catch (IOException)
            {
                // A second launch can finish installing the same payload first.
                if (!Ready(root, digest))
                {
                    if (Directory.Exists(root))
                        throw new IOException("版本目录与此 EXE 不匹配。请关闭工具箱，将下列目录改名后重试：" + Environment.NewLine + root);
                    throw;
                }
            }
        }
        finally
        {
            Directory.Delete(stage, true);
        }
    }

    [STAThread]
    private static int Main(string[] args)
    {
        bool extractOnly = args.Length == 1 && args[0] == "--extract-only";
        try
        {
            string version, digest;
            using (var metadata = new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("release")))
            {
                version = metadata.ReadLine();
                digest = metadata.ReadLine();
            }
            string local = Environment.GetEnvironmentVariable("LOCALAPPDATA")
                ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string root = Path.GetFullPath(Path.Combine(local, "TataToolbox", "app", version));
            Install(root, digest);
            if (!extractOnly)
            {
                var start = new ProcessStartInfo(Path.Combine(root, "runtime", "pythonw.exe"), "-B toolbox_app.py");
                start.WorkingDirectory = root;
                start.UseShellExecute = false;
                start.EnvironmentVariables["TCL_LIBRARY"] = Path.Combine(root, "runtime", "tcl", "tcl8.6");
                start.EnvironmentVariables["TK_LIBRARY"] = Path.Combine(root, "runtime", "tcl", "tk8.6");
                using (Process app = Process.Start(start)) { }
            }
            return 0;
        }
        catch (Exception error)
        {
            if (extractOnly)
                Console.Error.WriteLine(error.Message);
            else
                MessageBox.Show(error.Message, "塔塔冒险队工具箱", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
