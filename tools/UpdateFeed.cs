// SPDX-License-Identifier: GPL-3.0-only
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;

public sealed class LauncherConfig
{
    public string gitcode { get; set; }
    public string github { get; set; }
    public string key { get; set; }
    public string fixture { get; set; }
    public bool test_channel { get; set; }
}

public sealed class SignedUpdate
{
    public string payload { get; set; }
    public string signature { get; set; }
}

public sealed class UpdateManifest
{
    public int format { get; set; }
    public string version { get; set; }
    public Dictionary<string, UpdateComponent> components { get; set; }
}

public sealed class UpdateComponent
{
    public string sha256 { get; set; }
    public long size { get; set; }
    public UpdatePart[] parts { get; set; }
}

public sealed class UpdatePart
{
    public string name { get; set; }
    public string sha256 { get; set; }
    public int size { get; set; }
}

public sealed class GitCodeRelease
{
    public string tag_name { get; set; }
    public bool prerelease { get; set; }
    public string release_status { get; set; }
}

internal sealed class VerifiedUpdate
{
    internal readonly string Envelope;
    internal readonly UpdateManifest Manifest;

    internal VerifiedUpdate(string envelope, UpdateManifest manifest)
    {
        Envelope = envelope;
        Manifest = manifest;
    }
}

internal sealed class UpdateFeed
{
    internal const string FileName = "tt-update.json";
    private const string V2FileName = "tt-update-v2.json";
    internal const int PartLimit = 23 * 1024 * 1024;
    private const int ManifestLimit = 256 * 1024;
    private static readonly string[] ComponentNames = { "app", "runtime", "mainline", "hunt" };
    private static readonly Regex VersionPattern = new Regex(@"\Av[0-9]{1,4}\.[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,9}\z");
    private static readonly Regex HashPattern = new Regex(@"\A[0-9a-f]{64}\z");
    private static readonly Regex RuntimeReleasePattern = new Regex(@"\Aruntime-[0-9a-f]{64}\z");
    private readonly JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = ManifestLimit, RecursionLimit = 16 };
    private readonly LauncherConfig config;

    internal UpdateFeed()
    {
        using (var source = Assembly.GetExecutingAssembly().GetManifestResourceStream("update-config"))
        using (var reader = new StreamReader(source, Encoding.UTF8))
            config = json.Deserialize<LauncherConfig>(reader.ReadToEnd());
    }

    internal bool IsFixture { get { return !String.IsNullOrEmpty(config.fixture); } }
    internal bool IsTestChannel { get { return config.test_channel; } }

    internal static Version AsVersion(string value)
    {
        Version version;
        if (value == null || !VersionPattern.IsMatch(value) || !Version.TryParse(value.Substring(1), out version))
            throw new InvalidDataException("更新版本号格式无效。");
        return version;
    }

    internal VerifiedUpdate Verify(string envelope)
    {
        var signed = json.Deserialize<SignedUpdate>(envelope);
        if (signed == null || signed.payload == null || signed.signature == null)
            throw new InvalidDataException("更新清单缺少签名。");
        byte[] payload = Convert.FromBase64String(signed.payload);
        byte[] signature = Convert.FromBase64String(signed.signature);
        using (var rsa = new RSACryptoServiceProvider(new CspParameters(24)))
        {
            rsa.PersistKeyInCsp = false;
            rsa.FromXmlString(config.key);
            if (!rsa.VerifyData(payload, CryptoConfig.MapNameToOID("SHA256"), signature))
                throw new InvalidDataException("更新清单签名校验失败。");
        }
        var manifest = json.Deserialize<UpdateManifest>(Encoding.UTF8.GetString(payload));
        if (manifest == null)
            throw new InvalidDataException("更新清单为空。");
        AsVersion(manifest.version);
        if ((manifest.format != 1 && manifest.format != 2) ||
            manifest.components == null || manifest.components.Count != ComponentNames.Length)
            throw new InvalidDataException("更新清单格式不受支持。");
        foreach (string name in ComponentNames)
        {
            UpdateComponent component;
            if (!manifest.components.TryGetValue(name, out component) || component == null
                || !HashPattern.IsMatch(component.sha256 ?? "") || component.parts == null
                || component.parts.Length == 0 || component.parts.Length > 64)
                throw new InvalidDataException("更新组件格式无效。");
            long total = 0;
            for (int index = 0; index < component.parts.Length; index++)
            {
                var part = component.parts[index];
                string expected = String.Format(CultureInfo.InvariantCulture, "tt-{0}-{1:000}.part", component.sha256, index + 1);
                if (part == null || part.name != expected || part.size < 1 || part.size > PartLimit
                    || !HashPattern.IsMatch(part.sha256 ?? ""))
                    throw new InvalidDataException("更新分片格式无效。");
                total += part.size;
            }
            if (component.size != total)
                throw new InvalidDataException("更新组件大小与分片不符。");
        }
        return new VerifiedUpdate(envelope, manifest);
    }

    internal VerifiedUpdate Latest(Version installed)
    {
        VerifiedUpdate candidate = null;
        string primary = String.IsNullOrEmpty(config.fixture) ? null
            : new Uri(new Uri(config.fixture), "primary/latest/").AbsoluteUri;
        if (String.IsNullOrEmpty(primary) && !String.IsNullOrEmpty(config.gitcode))
        {
            try
            {
                var release = json.Deserialize<GitCodeRelease>(ReadText(
                    "https://api.gitcode.com/api/v5/repos/" + config.gitcode + "/releases/latest?type=latest"));
                if (release == null || release.prerelease || release.release_status == "pre")
                    throw new InvalidDataException("GitCode 尚无正式发行版。");
                AsVersion(release.tag_name);
                primary = AssetUrl(true, release.tag_name, "");
            }
            catch (Exception error) { if (!Recoverable(error)) throw; }
        }
        if (!String.IsNullOrEmpty(primary))
        {
            candidate = ReadRelease(primary);
            if (candidate != null && (installed == null || AsVersion(candidate.Manifest.version) > installed))
                return candidate;
        }
        if (!IsFixture && !String.IsNullOrEmpty(config.gitcode))
        {
            try
            {
                // GitCode can rate-limit its anonymous Release API while raw downloads still work.
                string uri = "https://raw.gitcode.com/" + config.gitcode + "/raw/main/" + V2FileName;
                var indexed = Verify(ReadText(uri));
                if (indexed.Manifest.format == 2 &&
                    (candidate == null || AsVersion(indexed.Manifest.version) > AsVersion(candidate.Manifest.version)))
                {
                    candidate = indexed;
                    if (installed == null || AsVersion(candidate.Manifest.version) > installed) return candidate;
                }
            }
            catch (Exception error) { if (!Recoverable(error)) throw; }
        }
        if (IsTestChannel)
        {
            if (candidate == null) throw new InvalidDataException("无法从 GitCode 测试仓库读取有效更新。");
            return candidate;
        }
        string fallback = String.IsNullOrEmpty(config.fixture)
            ? "https://github.com/" + config.github + "/releases/latest/download/"
            : new Uri(new Uri(config.fixture), "fallback/latest/").AbsoluteUri;
        var alternate = ReadRelease(fallback);
        if (alternate != null && (candidate == null || AsVersion(alternate.Manifest.version) > AsVersion(candidate.Manifest.version)))
            return alternate;
        if (candidate == null) throw new InvalidDataException("无法读取有效的更新清单。");
        return candidate;
    }

    private VerifiedUpdate ReadRelease(string prefix)
    {
        try
        {
            var update = Verify(ReadText(prefix + V2FileName));
            if (update.Manifest.format == 2) return update;
        }
        catch (Exception error) { if (!Recoverable(error)) throw; }
        try
        {
            var update = Verify(ReadText(prefix + FileName));
            if (update.Manifest.format == 1) return update;
        }
        catch (Exception error) { if (!Recoverable(error)) throw; }
        return null;
    }

    private string AssetUrl(bool gitcode, string version, string file)
    {
        if (!String.IsNullOrEmpty(config.fixture))
            return new Uri(new Uri(config.fixture), (gitcode ? "primary/" : "fallback/") + version + "/" + file).AbsoluteUri;
        return (gitcode ? "https://gitcode.com/" + config.gitcode : "https://github.com/" + config.github)
            + "/releases/download/" + version + "/" + file;
    }

    internal void Download(string version, UpdatePart part, string destination)
    {
        if (!RuntimeReleasePattern.IsMatch(version)) AsVersion(version);
        string temporary = destination + ".tmp";
        try
        {
            if (!String.IsNullOrEmpty(config.gitcode) || !String.IsNullOrEmpty(config.fixture))
            {
                try
                {
                    DownloadOne(AssetUrl(true, version, part.name), part, temporary);
                    File.Move(temporary, destination);
                    return;
                }
                catch (Exception error)
                {
                    if (IsTestChannel || !Recoverable(error)) throw;
                    File.Delete(temporary);
                }
            }
            DownloadOne(AssetUrl(false, version, part.name), part, temporary);
            File.Move(temporary, destination);
        }
        finally { File.Delete(temporary); }
    }

    internal static bool Recoverable(Exception error)
    {
        return error is WebException || error is IOException || error is InvalidDataException
            || error is FormatException || error is ArgumentException || error is InvalidOperationException
            || error is CryptographicException;
    }

    private static void DownloadOne(string url, UpdatePart part, string output)
    {
        using (var target = File.Create(output)) Fetch(url, target, part.size);
        if (!Matches(output, part.size, part.sha256))
            throw new InvalidDataException("更新分片大小或 SHA-256 校验失败。");
    }

    private static string ReadText(string url)
    {
        using (var target = new MemoryStream())
        {
            Fetch(url, target, ManifestLimit);
            return Encoding.UTF8.GetString(target.ToArray());
        }
    }

    private static void Fetch(string url, Stream output, long limit)
    {
        var request = (HttpWebRequest)WebRequest.Create(url);
        request.UserAgent = "TataToolbox-Windows";
        request.Timeout = 8000;
        request.ReadWriteTimeout = 15000;
        request.AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate;
        using (var response = (HttpWebResponse)request.GetResponse())
        using (var input = response.GetResponseStream())
        {
            if (request.RequestUri.Scheme == Uri.UriSchemeHttps && response.ResponseUri.Scheme != Uri.UriSchemeHttps)
                throw new InvalidDataException("更新源重定向到非 HTTPS 地址。");
            var buffer = new byte[65536];
            int read;
            while ((read = input.Read(buffer, 0, buffer.Length)) != 0)
            {
                if (output.Length + read > limit)
                    throw new InvalidDataException("更新文件超出允许大小。");
                output.Write(buffer, 0, read);
            }
        }
    }

    internal static bool Matches(string path, long size, string digest)
    {
        return File.Exists(path) && new FileInfo(path).Length == size && HashFile(path) == digest;
    }

    internal static string HashFile(string path)
    {
        using (var source = File.OpenRead(path))
        using (var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(source)).Replace("-", "").ToLowerInvariant();
    }
}
