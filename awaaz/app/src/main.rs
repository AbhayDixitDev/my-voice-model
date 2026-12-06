// Desktop entry point (Windows / Linux / macOS). No console window on Windows release builds.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

fn main() -> anyhow::Result<()> {
    let base = std::env::var_os("LOCALAPPDATA").or_else(|| std::env::var_os("XDG_DATA_HOME"))
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| ".".into());
    let data = base.join("Awaaz");
    let out = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))
        .map(|h| std::path::PathBuf::from(h).join("Documents").join("Awaaz"))
        .unwrap_or_else(|| data.join("saved"));
    awaaz_app::run(data, out)
}
