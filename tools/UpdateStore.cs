// SPDX-License-Identifier: GPL-3.0-only
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Threading;
using System.Text.RegularExpressions;

internal sealed class UpdateStore
{
    private static readonly string[] StateNames = { "current", "previous", "pending", "rejected" };
    private readonly string root;
    private readonly UpdateFeed feed;

    internal UpdateStore(string local, UpdateFeed feed)
    {
        root = Path.Combine(local, "TataToolbox", "update");
        Directory.CreateDirectory(root);
        this.feed = feed;
    }

    internal FileStream Lock()
    {
        var timer = Stopwatch.StartNew();
        while (true)
        {
            try { return new FileStream(Path.Combine(root, "update.lock"), FileMode.OpenOrCreate, FileAccess.Write, FileShare.None); }
            catch (IOException)
            {
                if (timer.ElapsedMilliseconds > 180000) throw;
                Thread.Sleep(100);
            }
        }
    }

    internal bool ResetPending { get { return File.Exists(Path.Combine(root, "reset-in-progress")); } }

    internal void Reset()
    {
        EnsureSafeRoot();
        var targets = new List<string>();
        foreach (string name in new[] { "versions", "packages", "parts" })
            targets.Add(Path.Combine(root, name));
        foreach (string name in StateNames)
        {
            targets.Add(Path.Combine(root, name + ".txt"));
            targets.Add(Path.Combine(root, name + ".txt.tmp"));
        }
        string marker = Path.Combine(root, "reset-in-progress");
        CheckDeletionTarget(marker);
        foreach (string path in targets) CheckDeletionTarget(path);
        using (var flag = new FileStream(marker, FileMode.OpenOrCreate, FileAccess.Write, FileShare.None))
            flag.Flush(true);
        foreach (string path in targets) DeleteTarget(path);
        File.Delete(marker);
    }

    internal void Prune()
    {
        EnsureSafeRoot();
        var keepVersions = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var keepPackages = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var keepParts = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string state in new[] { "current", "previous", "pending" })
        {
            string version = ReadState(state);
            if (String.IsNullOrEmpty(version) || !keepVersions.Add(version)) continue;
            foreach (var component in ReadInstalled(version).Manifest.components.Values)
            {
                keepPackages.Add(component.sha256.Substring(0, 24));
                foreach (var part in component.parts) keepParts.Add(part.sha256);
            }
        }
        if (keepVersions.Count == 0) return;
        var targets = new List<string>();
        CollectUnused("versions", feed.InstallPattern, keepVersions, targets);
        CollectUnused("packages", new Regex(@"\A[0-9a-f]{24}\z"), keepPackages, targets);
        CollectUnused("parts", new Regex(@"\A[0-9a-f]{64}\z"), keepParts, targets);
        foreach (string path in targets) CheckDeletionTarget(path);
        foreach (string path in targets) DeleteTarget(path);
    }

    private void CollectUnused(string name, Regex pattern, HashSet<string> keep, List<string> targets)
    {
        string parent = Path.Combine(root, name);
        if (!Directory.Exists(parent)) return;
        if ((File.GetAttributes(parent) & FileAttributes.ReparsePoint) != 0)
            throw new IOException("缓存目录包含重解析点：" + parent);
        foreach (string path in Directory.EnumerateFileSystemEntries(parent))
        {
            string item = Path.GetFileName(path);
            if (pattern.IsMatch(item) && !keep.Contains(item)) targets.Add(path);
        }
    }

    private void EnsureSafeRoot()
    {
        for (var directory = new DirectoryInfo(root); directory != null; directory = directory.Parent)
            if ((directory.Attributes & FileAttributes.ReparsePoint) != 0)
                throw new IOException("更新目录包含重解析点：" + directory.FullName);
    }

    private void CheckDeletionTarget(string path)
    {
        if (!Path.GetFullPath(path).StartsWith(Path.GetFullPath(root) + Path.DirectorySeparatorChar,
            StringComparison.OrdinalIgnoreCase))
            throw new IOException("清理路径超出更新目录：" + path);
        FileAttributes attributes;
        try { attributes = File.GetAttributes(path); }
        catch (FileNotFoundException) { return; }
        catch (DirectoryNotFoundException) { return; }
        if ((attributes & FileAttributes.ReparsePoint) != 0)
            throw new IOException("清理路径包含重解析点：" + path);
        if ((attributes & FileAttributes.Directory) != 0)
            foreach (string child in Directory.EnumerateFileSystemEntries(path)) CheckDeletionTarget(child);
    }

    private static void DeleteTarget(string path)
    {
        if (Directory.Exists(path)) Directory.Delete(path, true);
        else File.Delete(path);
    }

    internal string ReleasePath(string version)
    {
        if (!feed.InstallPattern.IsMatch(version)) throw new InvalidDataException("安装标识无效。");
        return Path.Combine(root, "versions", version);
    }

    internal string ReadState(string name)
    {
        string path = Path.Combine(root, name + ".txt");
        return File.Exists(path) ? File.ReadAllText(path).Trim() : null;
    }

    internal void SetState(string name, string version)
    {
        string path = Path.Combine(root, name + ".txt");
        if (version == null)
        {
            File.Delete(path);
            return;
        }
        if (!feed.InstallPattern.IsMatch(version)) throw new InvalidDataException("安装标识无效。");
        string temporary = path + ".tmp";
        File.WriteAllText(temporary, version);
        if (File.Exists(path)) File.Replace(temporary, path, null);
        else File.Move(temporary, path);
    }

    internal VerifiedUpdate ReadInstalled(string version)
    {
        string directory = ReleasePath(version);
        var update = feed.Verify(File.ReadAllText(Path.Combine(directory, UpdateFeed.FileName)));
        if (feed.InstallKey(update) != version) throw new InvalidDataException("工具箱版本目录不符。");
        CheckLayout(directory);
        return update;
    }

    private static void CheckLayout(string directory)
    {
        if (!File.Exists(Path.Combine(directory, "toolbox_app.py"))
            || !File.Exists(Path.Combine(directory, "runtime", "pythonw.exe"))
            || !File.Exists(Path.Combine(directory, "vendor", "adb", "adb.exe")))
            throw new InvalidDataException("工具箱版本目录不完整。");
    }

    internal void Stage(VerifiedUpdate update, Action<string> progress)
    {
        string version = feed.InstallKey(update);
        string destination = ReleasePath(version);
        if (Directory.Exists(destination))
        {
            var existing = ReadInstalled(version);
            foreach (var component in update.Manifest.components)
                if (existing.Manifest.components[component.Key].sha256 != component.Value.sha256)
                    throw new InvalidDataException("同一版本号对应了不同的发布内容。");
            return;
        }
        Directory.CreateDirectory(Path.GetDirectoryName(destination));
        string temporary = StagingPath(Path.GetDirectoryName(destination));
        try
        {
            CopyTree(ComponentDirectory(update, "app", progress), temporary);
            CopyTree(ComponentDirectory(update, "runtime", progress), temporary);
            File.WriteAllText(Path.Combine(temporary, UpdateFeed.FileName), update.Envelope);
            CheckLayout(temporary);
            Directory.Move(temporary, destination);
        }
        finally
        {
            if (Directory.Exists(temporary)) Directory.Delete(temporary, true);
        }
    }

    internal void InstallResource(string version, string name)
    {
        if (name != "mainline" && name != "hunt")
            throw new InvalidDataException("资源名称无效。");
        var update = ReadInstalled(version);
        string destination = ReleasePath(version);
        string ready = Path.Combine(destination, "." + name + "-ready");
        var component = update.Manifest.components[name];
        if (File.Exists(ready) && File.ReadAllText(ready) == component.sha256)
            return;
        CopyTree(ComponentDirectory(update, name, delegate { }), destination);
        File.WriteAllText(ready, component.sha256);
    }

    private string ComponentDirectory(VerifiedUpdate update, string name, Action<string> progress)
    {
        var component = update.Manifest.components[name];
        string packages = Path.Combine(root, "packages");
        string parts = Path.Combine(root, "parts");
        // Short cache and staging names leave room for deeply nested Python files.
        string destination = Path.Combine(packages, component.sha256.Substring(0, 24));
        if (Directory.Exists(destination))
        {
            if (File.ReadAllText(Path.Combine(destination, "sha256")) != component.sha256)
                throw new InvalidDataException("缓存的更新组件 SHA-256 不匹配。");
            return Path.Combine(destination, "files");
        }
        Directory.CreateDirectory(packages);
        Directory.CreateDirectory(parts);
        string temporary = StagingPath(packages);
        Directory.CreateDirectory(temporary);
        string archive = temporary + ".zip";
        try
        {
            using (var output = File.Create(archive))
            {
                for (int index = 0; index < component.parts.Length; index++)
                {
                    var part = component.parts[index];
                    string path = Path.Combine(parts, part.sha256);
                    progress(String.Format("正在准备{0}（{1}/{2}）", name == "app" ? "主程序" : "公共运行库",
                        index + 1, component.parts.Length));
                    if (!UpdateFeed.Matches(path, part.size, part.sha256))
                    {
                        File.Delete(path);
                        string release = update.Manifest.format == 2 && name == "runtime"
                            ? "runtime-" + component.sha256 : update.Manifest.version;
                        feed.Download(release, part, path);
                    }
                    using (var source = File.OpenRead(path)) source.CopyTo(output);
                }
            }
            if (!UpdateFeed.Matches(archive, component.size, component.sha256))
                throw new InvalidDataException("合并后的更新包 SHA-256 校验失败。");
            string content = Path.Combine(temporary, "files");
            progress("正在解压更新文件…");
            Extract(archive, content);
            File.WriteAllText(Path.Combine(temporary, "sha256"), component.sha256);
            Directory.Move(temporary, destination);
            return Path.Combine(destination, "files");
        }
        finally
        {
            File.Delete(archive);
            if (Directory.Exists(temporary)) Directory.Delete(temporary, true);
        }
    }

    private static string StagingPath(string directory)
    {
        return Path.Combine(directory, ".tmp-" + Guid.NewGuid().ToString("N").Substring(0, 12));
    }

    private static void Extract(string archive, string destination)
    {
        Directory.CreateDirectory(destination);
        string prefix = Path.GetFullPath(destination) + Path.DirectorySeparatorChar;
        using (var bundle = ZipFile.OpenRead(archive))
        {
            long bytes = 0;
            foreach (var entry in bundle.Entries)
            {
                string path = Path.GetFullPath(Path.Combine(destination, entry.FullName));
                bytes += entry.Length;
                if (!path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) || entry.FullName.IndexOf(':') >= 0
                    || bytes > 2L * 1024 * 1024 * 1024)
                    throw new InvalidDataException("更新包包含无效路径或超出解压上限。");
                if (entry.Name.Length == 0)
                {
                    Directory.CreateDirectory(path);
                    continue;
                }
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                entry.ExtractToFile(path);
            }
        }
    }

    private static void CopyTree(string source, string target)
    {
        Directory.CreateDirectory(target);
        foreach (string file in Directory.EnumerateFiles(source))
            File.Copy(file, Path.Combine(target, Path.GetFileName(file)), true);
        foreach (string directory in Directory.EnumerateDirectories(source))
            CopyTree(directory, Path.Combine(target, Path.GetFileName(directory)));
    }
}
