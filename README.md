# My Voice Model

Type text and get speech back in Abhay Dixit's own cloned voice. It runs fully offline on this laptop and is built on
[k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice), a zero-shot voice-cloning TTS, through its native C++ port
(`omnivoice.cpp`, which ships with [VoiceStudio](https://github.com/debpalash/VoiceStudio)).

```
OpenWhispr recordings ──► build_voice_model.py ──► reference/ (clean clip + transcript)
                                                        │
              myvoice (Rust) ──► tts-server (omnivoice.cpp, GPU) ──► WAV
               ├─ say    one-shot CLI
               ├─ serve  HTTP API + phone web app
               └─ mcp    tool for AI agents
```

> **Status, speed numbers and roadmap:** [docs/PROGRESS.md](docs/PROGRESS.md). To compare voices, listen to the files in [samples/](samples/).

**Quick start:** double-click `myvoice\target\release\myvoice.exe`. It loads the engine on the fastest device and opens the app.

## Use it

```powershell
cd myvoice; cargo build --release; cd ..
.\myvoice\target\release\myvoice.exe say "Hello from my own voice" --play
.\myvoice\target\release\myvoice.exe serve                  # http://127.0.0.1:5050
.\myvoice\target\release\myvoice.exe serve --host 0.0.0.0   # open http://<laptop-ip>:5050 on your phone
```

Keep `serve` running for fast results. The model stays loaded, so each request only pays for synthesis.
`say` uses the running server automatically when there is one.

### HTTP API (OpenAI-compatible)

```bash
curl -X POST http://127.0.0.1:5050/v1/audio/speech -H "Content-Type: application/json" \
     -d '{"input":"Hello world","steps":16}' -o out.wav
curl "http://127.0.0.1:5050/say?text=Hello%20world" -o out.wav
```

### AI agents (MCP)

```bash
claude mcp add myvoice -- "C:\Users\abhay.dixit_pabbly\Desktop\My Voice Model\myvoice\target\release\myvoice.exe" mcp
```

This exposes one tool, `speak(text, play?)`. It writes a WAV file to `outputs/` and returns the file's path.

## Config: `myvoice.json`

| key | meaning |
|---|---|
| `engine`, `model`, `codec` | omnivoice.cpp `tts-server` binary and its GGUF model files |
| `ref_wav`, `ref_text` | the voice reference clip and its exact transcript |
| `steps` | decoding steps: 8 is fastest, 16 is the default, 32 gives the best quality |
| `backend` | `auto`, `cuda`, `vulkan:N`, `cpu` (run `myvoice devices`) |
| `threads` | CPU threads for the `cpu` backend |
| `language` | `English`, `Hindi`, … |

## Rebuild the voice

```powershell
$py = "E:\VoiceStudio\project\.venv\Scripts\python.exe"
& $py -I -X utf8 build_voice_model.py               # score recordings, cut reference/ + dataset/
& $py -I -X utf8 transcribe_ref.py reference        # transcript for each reference clip
& $py -I -X utf8 build_voice_model.py --ref reference\alt_1_669.wav --register --name "Abhay"  # optional: add to VoiceStudio
```

`dataset/` uses the LJSpeech format (`wavs/` plus `metadata.csv`). It's ready for a future fine-tune with F5-TTS, XTTS or Piper.
It's git-ignored because it holds private dictation recordings.
For a better clone, record about 10 seconds of clear, natural speech in a quiet room and point `ref_wav`/`ref_text` at it.
