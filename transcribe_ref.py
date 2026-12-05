"""Transcribe reference clips with the faster-whisper model VoiceStudio already downloaded.
Writes <clip>.txt next to each wav (OmniVoice needs a transcript matching the clip)."""
import os, sys
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
from faster_whisper import WhisperModel

model = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu",
                     compute_type="int8", download_root=r"E:\VoiceStudio\models")
for wav in sorted(Path(sys.argv[1]).glob("*.wav")):
    segs, info = model.transcribe(str(wav), beam_size=5, vad_filter=False)
    text = " ".join(s.text.strip() for s in segs).strip()
    wav.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(f"{wav.name} [{info.language}]: {text}")
