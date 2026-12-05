//! Hardware detection: CPU, RAM, GPUs, Vulkan device order, CUDA availability.

use serde::Serialize;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Serialize, Clone, Default)]
pub struct Gpu {
    pub name: String,
    pub vram_mb: u64,
}

#[derive(Serialize, Clone, Default)]
pub struct Hardware {
    pub cpu: String,
    pub cores: u32,
    pub threads: u32,
    pub ram_gb: u32,
    pub gpus: Vec<Gpu>,
    /// Vulkan devices in ggml's order (index = Vulkan<N>)
    pub vulkan: Vec<String>,
    pub cuda: bool,
}

fn hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

pub fn detect(native_exe: &str, model: &str, codec: &str) -> Hardware {
    let threads = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(4);
    let mut hw = Hardware { threads, cores: threads, ..Default::default() };

    let ps = "$c=Get-CimInstance Win32_Processor|Select-Object -First 1;\
              $m=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;\
              $g=@(Get-CimInstance Win32_VideoController|ForEach-Object{@{n=$_.Name;r=[uint64]$_.AdapterRAM}});\
              @{cpu=$c.Name.Trim();cores=$c.NumberOfCores;ram=[uint64]$m;gpus=$g}|ConvertTo-Json -Compress";
    if let Ok(out) = hidden(Command::new("powershell").args(["-NoProfile", "-Command", ps])).output() {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
            hw.cpu = v["cpu"].as_str().unwrap_or("").to_string();
            hw.cores = v["cores"].as_u64().unwrap_or(threads as u64) as u32;
            hw.ram_gb = ((v["ram"].as_f64().unwrap_or(0.0)) / 1073741824.0).round() as u32;
            for g in v["gpus"].as_array().cloned().unwrap_or_default() {
                hw.gpus.push(Gpu { name: g["n"].as_str().unwrap_or("").to_string(), vram_mb: g["r"].as_u64().unwrap_or(0) / 1048576 });
            }
        }
    }
    // AdapterRAM is capped/unreliable; nvidia-smi is exact for NVIDIA cards.
    if let Ok(out) = hidden(Command::new("nvidia-smi").args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])).output() {
        if out.status.success() {
            hw.cuda = true;
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let mut it = line.split(',');
                let (name, mem) = (it.next().unwrap_or("").trim(), it.next().unwrap_or("0").trim());
                if let Some(g) = hw.gpus.iter_mut().find(|g| g.name.contains(name) || name.contains(&g.name)) {
                    g.vram_mb = mem.parse().unwrap_or(g.vram_mb);
                }
            }
        }
    }
    hw.vulkan = vulkan_devices(native_exe, model, codec);
    hw
}

/// ggml prints "ggml_vulkan: N = <name> (...)" before it loads the model; read those lines and stop.
fn vulkan_devices(native_exe: &str, model: &str, codec: &str) -> Vec<String> {
    let Ok(mut child) = hidden(Command::new(native_exe)
        .args(["--model", model, "--codec", codec, "-o", "-", "--stream-by-line"])
        .stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()))
        .spawn() else { return vec![] };
    let mut devs = Vec::new();
    let t = Instant::now();
    if let Some(err) = child.stderr.take() {
        for line in BufReader::new(err).lines().map_while(Result::ok) {
            if let Some(rest) = line.strip_prefix("ggml_vulkan: ") {
                if let Some((idx, name)) = rest.split_once(" = ") {
                    if idx.trim().parse::<usize>().is_ok() {
                        devs.push(name.split(" (").next().unwrap_or(name).trim().to_string());
                    }
                }
            }
            if line.contains("[Load]") || line.contains("LM-Load") || t.elapsed() > Duration::from_secs(15) { break; }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    devs
}
