//! In-app updates from GitHub Releases (public repo, no login).
//!
//! * check: newest non-draft `awaaz-vX.Y.Z` release newer than this build
//! * Android: system DownloadManager fetches the APK (with a notification), then the package
//!   installer opens. Same signing key on every release, so it installs over the old app and
//!   keeps the user's voices and models.
//! * Windows: download the zip, then a small PowerShell step waits for the app to quit,
//!   copies the new files over the old ones and starts the new version.

use anyhow::{anyhow, bail, Context, Result};
use std::io::{Read, Write};

const RELEASES: &str = "https://api.github.com/repos/AbhayDixitDev/my-voice-model/releases?per_page=20";
const TAG_PREFIX: &str = "awaaz-v";

#[derive(Clone, Debug)]
pub struct Release {
    pub version: String,
    pub notes: String,
    pub asset_url: String,
    pub asset_name: String,
    pub size: u64,
}

pub fn current() -> &'static str { env!("CARGO_PKG_VERSION") }

fn parse(v: &str) -> Option<(u32, u32, u32)> {
    let mut it = v.trim().trim_start_matches('v').split('.').map(|p| p.split(|c: char| !c.is_ascii_digit()).next().unwrap_or("").parse::<u32>());
    Some((it.next()?.ok()?, it.next().map(|r| r.ok()).flatten().unwrap_or(0), it.next().map(|r| r.ok()).flatten().unwrap_or(0)))
}

fn asset_for_this_platform(name: &str) -> bool {
    if cfg!(target_os = "android") { name.ends_with(".apk") } else if cfg!(windows) { name.ends_with("windows-x64.zip") } else { false }
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(15))
        .user_agent(&format!("Awaaz/{}", current()))
        .build()
}

/// The newest release that is newer than this build and has a file for this platform.
pub fn check() -> Result<Option<Release>> {
    let body = agent().get(RELEASES).set("Accept", "application/vnd.github+json").call()
        .context("GitHub se update check nahi ho paya")?.into_string()?;
    let list: serde_json::Value = serde_json::from_str(&body)?;
    let mine = parse(current()).ok_or_else(|| anyhow!("bad own version"))?;
    let mut best: Option<((u32, u32, u32), Release)> = None;
    for r in list.as_array().into_iter().flatten() {
        if r["draft"].as_bool() == Some(true) || r["prerelease"].as_bool() == Some(true) { continue; }
        let Some(tag) = r["tag_name"].as_str() else { continue };
        let Some(ver) = tag.strip_prefix(TAG_PREFIX) else { continue };
        let Some(v) = parse(ver) else { continue };
        if v <= mine || best.as_ref().map_or(false, |(b, _)| *b >= v) { continue; }
        let Some(a) = r["assets"].as_array().into_iter().flatten().find(|a| a["name"].as_str().map_or(false, asset_for_this_platform)) else { continue };
        let notes: String = r["body"].as_str().unwrap_or("").lines().map(str::trim).filter(|l| !l.is_empty()).take(4).collect::<Vec<_>>().join("\n");
        best = Some((v, Release {
            version: ver.to_string(),
            notes,
            asset_url: a["browser_download_url"].as_str().unwrap_or("").to_string(),
            asset_name: a["name"].as_str().unwrap_or("").to_string(),
            size: a["size"].as_u64().unwrap_or(0),
        }));
    }
    Ok(best.map(|(_, r)| r))
}

/// Download `url` to `dst`, reporting (done, total) bytes.
#[allow(dead_code)]
fn download(url: &str, dst: &std::path::Path, total: u64, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    let resp = agent().get(url).call().context("update download")?;
    let mut r = resp.into_reader();
    let part = dst.with_extension("part");
    let mut w = std::io::BufWriter::new(std::fs::File::create(&part)?);
    let mut buf = vec![0u8; 256 * 1024];
    let mut got = 0u64;
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 { break; }
        w.write_all(&buf[..n])?;
        got += n as u64;
        progress(got, total.max(got));
    }
    w.flush()?;
    drop(w);
    if total > 0 && got != total { let _ = std::fs::remove_file(&part); bail!("download adhoora raha ({got} / {total} bytes), dobara try karo"); }
    std::fs::rename(&part, dst)?;
    Ok(())
}

/// Download and start installing `rel`. On Windows this ends the process (the updater restarts it).
pub fn install(rel: &Release, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    #[cfg(target_os = "android")]
    {
        return crate::android::download_and_install(&rel.asset_url, &format!("Awaaz-{}.apk", rel.version), progress);
    }
    #[cfg(windows)]
    {
        return install_windows(rel, progress);
    }
    #[allow(unreachable_code)]
    { let _ = progress; bail!("is platform par in-app update nahi hai: {}", rel.asset_url) }
}

#[cfg(windows)]
fn install_windows(rel: &Release, progress: &mut dyn FnMut(u64, u64)) -> Result<()> {
    use std::os::windows::process::CommandExt;
    let exe = std::env::current_exe()?;
    let app_dir = exe.parent().ok_or_else(|| anyhow!("app folder?"))?.to_path_buf();
    // the app folder must be writable, otherwise the swap would fail after we quit
    let probe = app_dir.join(".update_probe");
    std::fs::write(&probe, b"").with_context(|| format!("{} mein likh nahi sakte; app ko kisi aur folder mein rakho", app_dir.display()))?;
    let _ = std::fs::remove_file(&probe);

    let tmp = std::env::temp_dir().join("awaaz-update");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    let zip = tmp.join(&rel.asset_name);
    download(&rel.asset_url, &zip, rel.size, progress)?;

    // wait for us to exit, unpack, copy the folder that holds Awaaz.exe over the app folder, restart
    let script = format!(r#"
$ErrorActionPreference = 'Stop'
Wait-Process -Id {pid} -Timeout 60 -ErrorAction SilentlyContinue
Expand-Archive -LiteralPath '{zip}' -DestinationPath '{tmp}\x' -Force
$src = (Get-ChildItem -LiteralPath '{tmp}\x' -Recurse -Filter Awaaz.exe | Select-Object -First 1).DirectoryName
Copy-Item -Path "$src\*" -Destination '{dir}' -Recurse -Force
Start-Process -FilePath '{exe}'
"#,
        pid = std::process::id(),
        zip = zip.display().to_string().replace('\'', "''"),
        tmp = tmp.display().to_string().replace('\'', "''"),
        dir = app_dir.display().to_string().replace('\'', "''"),
        exe = app_dir.join(exe.file_name().unwrap()).display().to_string().replace('\'', "''"));
    let ps1 = tmp.join("update.ps1");
    std::fs::write(&ps1, script)?;
    // CREATE_NO_WINDOW (not DETACHED_PROCESS: PowerShell without a console quits silently),
    // in its own process group, and out of any job we may be in, so it outlives this process
    let spawn = |flags: u32| std::process::Command::new("powershell")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&ps1)
        .creation_flags(flags)
        .spawn();
    const NO_WINDOW: u32 = 0x0800_0000;
    const NEW_GROUP: u32 = 0x0000_0200;
    const BREAKAWAY: u32 = 0x0100_0000;
    spawn(NO_WINDOW | NEW_GROUP | BREAKAWAY).or_else(|_| spawn(NO_WINDOW | NEW_GROUP)).context("updater start")?;
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::parse;
    #[test]
    fn versions() {
        assert!(parse("0.2.10") > parse("0.2.9"));
        assert!(parse("1.0.0") > parse("0.9.9"));
        assert_eq!(parse("0.3"), Some((0, 3, 0)));
    }
}
