"""OmniVoice PyTorch worker (NVIDIA CUDA / CPU torch), driven by myvoice.

Protocol (one JSON object per line):
  stdin : {"text": "...", "steps": 16, "out": "C:/path/file.wav"}
  stdout: {"ok": true, "ms": 1234, "seconds": 5.8}   or   {"ok": false, "error": "..."}
The first stdout line is {"ready": true, "device": "...", "dtype": "..."} once the model is loaded.

Args: --model <hf dir or id> --ref-wav <wav> --ref-text <txt> [--device cuda|cpu] [--threads N] [--lang English]
"""
import argparse, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ref-wav", required=True)
ap.add_argument("--ref-text", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--lang", default="English")
a = ap.parse_args()

# stdout is the protocol channel: everything else goes to stderr
proto = sys.stdout
sys.stdout = sys.stderr

import torch
import soundfile as sf
from omnivoice import OmniVoice
from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

if a.threads > 0:
    torch.set_num_threads(a.threads)
dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
dtype = torch.float16 if dev == "cuda" else torch.float32
if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

model = OmniVoice.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
ref_text = open(a.ref_text, encoding="utf-8").read().strip()
with torch.inference_mode():
    prompt = model.create_voice_clone_prompt(a.ref_wav, ref_text=ref_text)
sr = getattr(model, "sampling_rate", None) or getattr(getattr(model, "config", None), "sampling_rate", None) or 24000


def say(obj):
    proto.write(json.dumps(obj) + "\n")
    proto.flush()


say({"ready": True, "device": dev, "dtype": str(dtype).replace("torch.", ""),
     "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        t = time.time()
        cfg = OmniVoiceGenerationConfig(num_step=int(req.get("steps", 16)))
        with torch.inference_mode():
            lang = req.get("language", a.lang)
            audio = model.generate(req["text"], language=None if lang in ("Auto", "None", "") else lang,
                                   voice_clone_prompt=prompt, generation_config=cfg)[0]
        wav = audio.detach().float().cpu().numpy().reshape(-1)
        sf.write(req["out"], wav, sr, subtype="PCM_16")
        say({"ok": True, "ms": int((time.time() - t) * 1000), "seconds": round(len(wav) / sr, 2)})
    except Exception as e:  # keep serving after a bad request
        say({"ok": False, "error": f"{type(e).__name__}: {e}"})
