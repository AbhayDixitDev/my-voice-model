//! myvoice — text in, Abhay's voice out.
//!
//!   myvoice say "Hello" [-o out.wav] [--play]   one-shot (uses a running server if there is one)
//!   myvoice serve [--host 0.0.0.0] [--port 5050] keep the model warm, HTTP API + phone web app
//!   myvoice mcp                                 MCP stdio server so AI agents can call `speak`
//!
//! The heavy lifting is omnivoice.cpp's `tts-server` (ggml, Vulkan/CPU), which this
//! program starts as a child, keeps loaded, and feeds the reference voice to.

use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const VOICE: &str = "me";
const INDEX_HTML: &str = include_str!("index.html");

#[derive(Deserialize, Clone)]
#[serde(default)]
struct Config {
    engine: String,
    model: String,
    codec: String,
    ref_wav: String,
    ref_text: String,
    language: String,
    /// MaskGIT steps: 32 = best, 16 = ~2x faster, 8 = fastest.
    steps: u32,
    /// GGML_VK_VISIBLE_DEVICES value: "0" Intel iGPU, "1" NVIDIA, "cpu" = no GPU.
    device: String,
    engine_port: u16,
    port: u16,
    host: String,
    out_dir: String,
}

impl Default for Config {
    fn default() -> Self {
        let la = std::env::var("LOCALAPPDATA").unwrap_or_default();
        Config {
            engine: format!(r"{la}\Programs\VoiceStudio\resources\bin\tts-server-windows-x86_64.exe"),
            model: r"E:\VoiceStudio_data\models\omnivoice-base-Q8_0.gguf".into(),
            codec: r"E:\VoiceStudio_data\models\omnivoice-tokenizer-Q8_0.gguf".into(),
            ref_wav: r"reference\alt_1_669.wav".into(),
            ref_text: r"reference\alt_1_669.txt".into(),
            language: "English".into(),
            steps: 16,
            device: "0".into(),
            engine_port: 8181,
            port: 5050,
            host: "127.0.0.1".into(),
            out_dir: "outputs".into(),
        }
    }
}

/// myvoice.json is looked up next to the exe, then its parents (so it works from target\release).
fn load_config() -> (Config, PathBuf) {
    let exe = std::env::current_exe().unwrap_or_default();
    let mut dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    for _ in 0..4 {
        let f = dir.join("myvoice.json");
        if f.exists() {
            let txt = std::fs::read_to_string(&f).unwrap_or_default();
            let cfg = serde_json::from_str(&txt).unwrap_or_else(|e| die(&format!("{}: {e}", f.display())));
            return (cfg, dir);
        }
        if !dir.pop() { break; }
    }
    (Config::default(), std::env::current_dir().unwrap_or_default())
}

fn die(msg: &str) -> ! {
    eprintln!("myvoice: {msg}");
    std::process::exit(1)
}

fn resolve(base: &Path, p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() { pb } else { base.join(pb) }
}

// ---------------------------------------------------------------- engine

struct Engine {
    url: String,
    child: Option<Child>,
    cfg: Config,
}

impl Engine {
    /// Attach to an engine already on engine_port, or start one.
    fn start(cfg: &Config, base: &Path) -> Engine {
        let url = format!("http://127.0.0.1:{}", cfg.engine_port);
        let mut child = None;
        if !healthy(&url) {
            let mut cmd = Command::new(&cfg.engine);
            cmd.args(["--model", &cfg.model, "--codec", &cfg.codec, "--port", &cfg.engine_port.to_string(),
                      "--lang", &cfg.language])
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            if cfg.device == "cpu" {
                cmd.env("GGML_VK_VISIBLE_DEVICES", "").env("GGML_VULKAN_DISABLE", "1");
            } else {
                cmd.env("GGML_VK_VISIBLE_DEVICES", &cfg.device);
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
            }
            child = Some(cmd.spawn().unwrap_or_else(|e| die(&format!("cannot start engine {}: {e}", cfg.engine))));
            eprint!("loading voice engine");
            let t = Instant::now();
            while !healthy(&url) {
                if t.elapsed() > Duration::from_secs(120) { die("engine did not come up in 120 s"); }
                eprint!(".");
                std::thread::sleep(Duration::from_millis(500));
            }
            eprintln!(" ready in {:.1}s", t.elapsed().as_secs_f32());
        }
        let e = Engine { url, child, cfg: cfg.clone() };
        e.register_voice(base);
        e
    }

    fn register_voice(&self, base: &Path) {
        let voices: Value = ureq::get(&format!("{}/v1/audio/voices", self.url)).call()
            .ok().and_then(|r| r.into_json().ok()).unwrap_or(json!({}));
        let have = voices["voices"].as_array()
            .map(|v| v.iter().any(|x| x["name"] == VOICE)).unwrap_or(false);
        if have { return; }
        let wav = std::fs::read(resolve(base, &self.cfg.ref_wav))
            .unwrap_or_else(|e| die(&format!("reference wav {}: {e}", self.cfg.ref_wav)));
        let text = std::fs::read_to_string(resolve(base, &self.cfg.ref_text))
            .unwrap_or_else(|e| die(&format!("reference text {}: {e}", self.cfg.ref_text)));
        let body = json!({
            "name": VOICE,
            "wav_b64": base64::engine::general_purpose::STANDARD.encode(wav),
            "ref_text": text.trim(),
        });
        ureq::post(&format!("{}/v1/audio/voices", self.url)).send_json(body)
            .unwrap_or_else(|e| die(&format!("voice registration failed: {e}")));
    }

    fn speak(&self, text: &str, steps: Option<u32>) -> Result<Vec<u8>, String> {
        let body = json!({
            "input": text,
            "voice": VOICE,
            "response_format": "wav",
            "language": self.cfg.language,
            "steps": steps.unwrap_or(self.cfg.steps),
        });
        let resp = ureq::post(&format!("{}/v1/audio/speech", self.url))
            .timeout(Duration::from_secs(600))
            .send_json(body)
            .map_err(|e| match e {
                ureq::Error::Status(c, r) => format!("engine HTTP {c}: {}", r.into_string().unwrap_or_default()),
                other => format!("engine unreachable: {other}"),
            })?;
        let mut buf = Vec::new();
        resp.into_reader().read_to_end(&mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() { let _ = c.kill(); }
    }
}

fn healthy(url: &str) -> bool {
    ureq::get(&format!("{url}/health")).timeout(Duration::from_millis(800)).call().is_ok()
}

fn save(out_dir: &Path, wav: &[u8], name: Option<&str>) -> PathBuf {
    let path = match name {
        Some(n) => PathBuf::from(n),
        None => {
            std::fs::create_dir_all(out_dir).ok();
            let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis();
            out_dir.join(format!("myvoice-{ts}.wav"))
        }
    };
    std::fs::write(&path, wav).unwrap_or_else(|e| die(&format!("write {}: {e}", path.display())));
    std::fs::canonicalize(&path).unwrap_or(path)
}

fn play(path: &Path) {
    #[cfg(windows)]
    {
        let ps = format!("(New-Object Media.SoundPlayer '{}').PlaySync()", path.display().to_string().replace('\'', "''"));
        let _ = Command::new("powershell").args(["-NoProfile", "-Command", &ps]).status();
    }
}

// ---------------------------------------------------------------- CLI

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut cfg, base) = load_config();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    if let Some(p) = flag("--port") { cfg.port = p.parse().unwrap_or(cfg.port); }
    if let Some(h) = flag("--host") { cfg.host = h; }
    if let Some(s) = flag("--steps") { cfg.steps = s.parse().unwrap_or(cfg.steps); }
    if let Some(d) = flag("--device") { cfg.device = d; }
    let out_dir = resolve(&base, &cfg.out_dir);

    match args.first().map(String::as_str) {
        Some("say") => {
            let mut text = args.iter().skip(1)
                .scan(false, |skip, a| {
                    let r = if *skip { None } else { Some(a.clone()) };
                    *skip = a.starts_with("--") && a != "--play" || a == "-o";
                    Some(r)
                })
                .flatten()
                .filter(|a| !a.starts_with('-'))
                .collect::<Vec<_>>().join(" ");
            if text.trim().is_empty() || text == "-" {
                text.clear();
                std::io::stdin().read_to_string(&mut text).ok();
            }
            if text.trim().is_empty() { die("no text. usage: myvoice say \"hello\" [-o out.wav] [--play]"); }
            let t = Instant::now();
            // Prefer the warm `myvoice serve` instance; otherwise spin the engine up for this call.
            let wav = match ureq::post(&format!("http://127.0.0.1:{}/v1/audio/speech", cfg.port))
                .timeout(Duration::from_secs(600))
                .send_json(json!({"input": text, "steps": cfg.steps}))
            {
                Ok(r) => { let mut b = Vec::new(); r.into_reader().read_to_end(&mut b).ok(); b }
                Err(_) => Engine::start(&cfg, &base).speak(&text, None).unwrap_or_else(|e| die(&e)),
            };
            let path = save(&out_dir, &wav, flag("-o").as_deref());
            eprintln!("{:.1}s -> {}", t.elapsed().as_secs_f32(), path.display());
            println!("{}", path.display());
            if args.iter().any(|a| a == "--play") { play(&path); }
        }
        Some("serve") => serve(cfg, base),
        Some("mcp") => mcp(cfg, base),
        _ => {
            eprintln!("myvoice — text to speech in your own voice\n\n  myvoice say \"text\" [-o out.wav] [--play] [--steps 16]\n  myvoice serve [--host 0.0.0.0] [--port 5050] [--device 0|1|cpu]\n  myvoice mcp     (stdio MCP server for AI agents)\n\nConfig: myvoice.json next to the exe.");
        }
    }
}

// ---------------------------------------------------------------- HTTP server

fn serve(cfg: Config, base: PathBuf) {
    let engine = Arc::new(Mutex::new(Engine::start(&cfg, &base)));
    {
        let e = engine.clone();
        ctrlc::set_handler(move || {
            if let Ok(mut g) = e.lock() { if let Some(c) = g.child.as_mut() { let _ = c.kill(); } }
            std::process::exit(0);
        }).ok();
    }
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let server = tiny_http::Server::http(&addr).unwrap_or_else(|e| die(&format!("bind {addr}: {e}")));
    eprintln!("myvoice serving on http://{addr}  (web app at /, API POST /v1/audio/speech, GET /say?text=)");

    for mut req in server.incoming_requests() {
        let engine = engine.clone();
        std::thread::spawn(move || {
            let url = req.url().to_string();
            let (path, query) = url.split_once('?').unwrap_or((&url, ""));
            let cors = tiny_http::Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap();
            let json_resp = |code: u16, v: Value| tiny_http::Response::from_string(v.to_string())
                .with_status_code(code)
                .with_header(tiny_http::Header::from_bytes("Content-Type", "application/json").unwrap());

            let text_and_steps: Option<(String, Option<u32>)> = match (req.method(), path) {
                (tiny_http::Method::Get, "/say") => {
                    let q = parse_query(query);
                    Some((q.get("text").cloned().unwrap_or_default(), q.get("steps").and_then(|s| s.parse().ok())))
                }
                (tiny_http::Method::Post, "/v1/audio/speech") | (tiny_http::Method::Post, "/say") => {
                    let mut body = String::new();
                    req.as_reader().read_to_string(&mut body).ok();
                    let v: Value = serde_json::from_str(&body).unwrap_or(json!({"input": body}));
                    let t = v["input"].as_str().or(v["text"].as_str()).unwrap_or("").to_string();
                    Some((t, v["steps"].as_u64().map(|s| s as u32)))
                }
                _ => None,
            };

            let resp = match (text_and_steps, path) {
                (Some((t, _)), _) if t.trim().is_empty() => json_resp(400, json!({"error": "empty text"})),
                (Some((t, steps)), _) => {
                    let started = Instant::now();
                    // one synthesis at a time: the GPU is the bottleneck anyway
                    let r = engine.lock().unwrap().speak(&t, steps);
                    match r {
                        Ok(wav) => {
                            eprintln!("[{:.1}s] {}", started.elapsed().as_secs_f32(), t.chars().take(60).collect::<String>());
                            tiny_http::Response::from_data(wav)
                                .with_header(tiny_http::Header::from_bytes("Content-Type", "audio/wav").unwrap())
                        }
                        Err(e) => json_resp(502, json!({"error": e})),
                    }
                }
                (None, "/health") => json_resp(200, json!({"status": "ok", "voice": VOICE})),
                (None, "/") | (None, "/index.html") => tiny_http::Response::from_string(INDEX_HTML)
                    .with_header(tiny_http::Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap()),
                _ => json_resp(404, json!({"error": "not found"})),
            };
            let _ = req.respond(resp.with_header(cors));
        });
    }
}

fn parse_query(q: &str) -> std::collections::HashMap<String, String> {
    q.split('&').filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), url_decode(v))).collect()
}

fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() + 0 && i + 2 <= b.len() - 1 => {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) { out.push(v); i += 2; } else { out.push(b'%'); }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------------------------------------------------------------- MCP (stdio, JSON-RPC 2.0)

fn mcp(cfg: Config, base: PathBuf) {
    let mut engine: Option<Engine> = None; // started lazily on first call
    let out_dir = resolve(&base, &cfg.out_dir);
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
        let id = msg.get("id").cloned();
        let method = msg["method"].as_str().unwrap_or("");
        let result = match method {
            "initialize" => Some(json!({
                "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "myvoice", "version": env!("CARGO_PKG_VERSION")}
            })),
            "tools/list" => Some(json!({"tools": [{
                "name": "speak",
                "description": "Convert text to speech in Abhay Dixit's own cloned voice. Returns the path of a 24 kHz WAV file.",
                "inputSchema": {"type": "object", "properties": {
                    "text": {"type": "string", "description": "What to say"},
                    "play": {"type": "boolean", "description": "Also play it on the speakers", "default": false}
                }, "required": ["text"]}
            }]})),
            "tools/call" => {
                let text = msg["params"]["arguments"]["text"].as_str().unwrap_or("").to_string();
                let e = engine.get_or_insert_with(|| Engine::start(&cfg, &base));
                Some(match e.speak(&text, None) {
                    Ok(wav) => {
                        let p = save(&out_dir, &wav, None);
                        if msg["params"]["arguments"]["play"].as_bool() == Some(true) { play(&p); }
                        json!({"content": [{"type": "text", "text": format!("Saved speech to {}", p.display())}]})
                    }
                    Err(err) => json!({"content": [{"type": "text", "text": err}], "isError": true}),
                })
            }
            "ping" => Some(json!({})),
            _ => None,
        };
        if let Some(id) = id {
            let reply = match result {
                Some(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
                None => json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": "method not found"}}),
            };
            writeln!(stdout, "{reply}").ok();
            stdout.flush().ok();
        }
    }
}
