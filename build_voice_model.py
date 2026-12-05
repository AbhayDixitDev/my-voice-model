"""
Build a VoiceStudio-compatible voice model from OpenWhispr dictation recordings.

VoiceStudio (github.com/debpalash/VoiceStudio) runs k2-fsa/OmniVoice, a zero-shot
cloning TTS: a "voice" is a clean 3-10 s reference clip (+ transcript), stored as a
voice profile. This script:

  1. Reads every OpenWhispr recording (E:\\OpenWhispr\\audio\\*.webm) and its
     transcript from OpenWhispr's transcriptions.db (filename suffix = row id).
  2. Scores each clip (SNR, clipping, speech density).
  3. Writes a training dataset (24 kHz mono WAV + LJSpeech metadata.csv) for any
     future fine-tune (F5-TTS, XTTS, GPT-SoVITS, Piper all accept this layout).
  4. Cuts the best ~9 s continuous-speech window into reference/my_voice_ref.wav
     (+ 2 alternates), long pauses squeezed, loudness normalised.
  5. With --register, creates the voice profile through VoiceStudio's local API
     (POST http://127.0.0.1:3900/profiles). Transcript is left empty so VoiceStudio
     auto-transcribes the exact trimmed clip (OmniVoice needs text that matches it).

Run with VoiceStudio's Python (has numpy/scipy/soundfile):
  E:\\VoiceStudio\\project\\.venv\\Scripts\\python.exe -I build_voice_model.py [--register] [--name "My Voice"]
"""
import argparse, csv, json, re, sqlite3, subprocess, sys, uuid
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

AUDIO_DIR = Path(r"E:\OpenWhispr\audio")
DB = Path(r"C:\Users\abhay.dixit_pabbly\AppData\Roaming\open-whispr\transcriptions.db")
FFMPEG = r"E:\VoiceStudio\data\media_tools\shims\ffmpeg.exe"
OUT = Path(__file__).resolve().parent
SR = 24000
FRAME = int(0.02 * SR)          # 20 ms analysis frames
REF_SECONDS = 9.0               # OmniVoice tip: 3-10 s reference
API = "http://127.0.0.1:3900"


def load_transcripts():
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT id, COALESCE(NULLIF(raw_text,''), text), audio_duration_ms FROM transcriptions "
        "WHERE has_audio=1 AND deleted_at IS NULL"
    ).fetchall()
    return {r[0]: (r[1] or "").strip() for r in rows}


def decode(path):
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()
    x = sosfilt(butter(4, 70, "highpass", fs=SR, output="sos"), x)  # remove rumble/DC
    return x.astype(np.float32)


def frame_db(x):
    n = len(x) // FRAME
    if n == 0:
        return np.array([])
    f = x[: n * FRAME].reshape(n, FRAME)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def analyse(x):
    db = frame_db(x)
    if len(db) < 50:
        return None
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    voiced = db > floor + max(6.0, 0.45 * (peak - floor))   # adaptive: works for laptop mics
    return {
        "db": db, "voiced": voiced,
        "snr": float(peak - floor),
        "clip": float((np.abs(x) > 0.99).mean()),
        "speech_ratio": float(voiced.mean()),
        "dur": len(x) / SR,
    }


def trim_edges(x, a, pad=0.15):
    idx = np.flatnonzero(a["voiced"])
    if len(idx) == 0:
        return x
    s = max(0, idx[0] * FRAME - int(pad * SR))
    e = min(len(x), (idx[-1] + 1) * FRAME + int(pad * SR))
    return x[s:e]


def squeeze_pauses(x, voiced, max_gap=0.30):
    """Shorten silences longer than max_gap so the reference is dense speech."""
    keep, run, lim = [], 0, int(max_gap / 0.02)
    for i, v in enumerate(voiced):
        run = 0 if v else run + 1
        if run <= lim:
            keep.append(i)
    return np.concatenate([x[i * FRAME:(i + 1) * FRAME] for i in keep]) if keep else x


def normalise(x, target_dbfs=-20.0, peak=0.89):
    a = analyse(x)
    rms_db = np.mean(a["db"][a["voiced"]]) if a and a["voiced"].any() else -30
    y = x * 10 ** ((target_dbfs - rms_db) / 20)
    m = np.abs(y).max()
    return (y * (peak / m) if m > peak else y).astype(np.float32)


def best_window(x, a):
    """Best REF_SECONDS window: max speech density, no pause > 0.6 s."""
    win = int(REF_SECONDS / 0.02)
    v = a["voiced"].astype(float)
    if len(v) < win:
        return None
    best, best_i = -1, None
    for i in range(0, len(v) - win, 5):
        seg = a["voiced"][i:i + win]
        gaps = np.diff(np.flatnonzero(np.r_[True, seg, True]))  # silence run lengths + 1
        if gaps.max() - 1 > 30:            # >0.6 s pause inside
            continue
        if not seg[:3].any() or not seg[-3:].any():
            pass
        score = seg.mean()
        if score > best:
            best, best_i = score, i
    if best_i is None:
        return None
    # snap start/end to nearby silence so we don't cut words
    s, e = best_i, best_i + win
    while s > 0 and a["voiced"][s] and best_i - s < 15:
        s -= 1
    while e < len(v) and a["voiced"][e - 1] and e - (best_i + win) < 15:
        e += 1
    seg = x[s * FRAME:e * FRAME]
    return seg, a["voiced"][s:e], best


def register(ref_path, name):
    import urllib.request
    boundary = uuid.uuid4().hex
    fields = {"name": name, "ref_text": "", "language": "Auto", "kind": "clone"}
    body = b""
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"ref_audio\"; "
             f"filename=\"{ref_path.name}\"\r\nContent-Type: audio/wav\r\n\r\n").encode()
    body += ref_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{API}/profiles", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true", help="create the profile in VoiceStudio")
    ap.add_argument("--name", default="My Voice")
    ap.add_argument("--ref", help="register this wav instead of the auto-picked one")
    args = ap.parse_args()

    if args.ref:
        print(json.dumps(register(Path(args.ref), args.name), indent=2)); return

    texts = load_transcripts()
    wav_dir = OUT / "dataset" / "wavs"; wav_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = OUT / "reference"; ref_dir.mkdir(exist_ok=True)
    report, candidates, meta = [], [], []

    files = sorted(AUDIO_DIR.glob("*.webm"))
    for p in files:
        m = re.search(r"-(\d+)\.webm$", p.name)
        rid = int(m.group(1)) if m else None
        try:
            x = decode(p)
        except subprocess.CalledProcessError:
            report.append({"file": p.name, "status": "decode-failed"}); continue
        a = analyse(x)
        if not a:
            report.append({"file": p.name, "status": "too-short"}); continue
        text = texts.get(rid, "")
        ok = 15 <= a["snr"] < 80 and a["clip"] < 0.001 and a["speech_ratio"] > 0.3 and a["dur"] >= 4
        report.append({"file": p.name, "id": rid, "dur": round(a["dur"], 1), "snr": round(a["snr"], 1),
                       "speech": round(a["speech_ratio"], 2), "clip": a["clip"], "usable": ok,
                       "text": text[:80]})
        if not ok:
            continue
        y = normalise(trim_edges(x, a))
        sf.write(wav_dir / f"{rid}.wav", y, SR, subtype="PCM_16")
        if text:
            meta.append((str(rid), text.replace("|", " ").replace("\n", " ")))
        w = best_window(x, a)
        if w:
            seg, v, dens = w
            candidates.append((dens * 0.6 + min(a["snr"], 60) / 60 * 0.4, rid, seg, v))

    with open(OUT / "dataset" / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\").writerows(meta)
    (OUT / "quality_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    candidates.sort(key=lambda c: -c[0])
    if not candidates:
        sys.exit("No clip met the quality bar (SNR>=15 dB, no clipping). See quality_report.json")
    for n, (score, rid, seg, v) in enumerate(candidates[:3]):
        y = normalise(squeeze_pauses(seg, v))
        name = "my_voice_ref.wav" if n == 0 else f"alt_{n}_{rid}.wav"
        sf.write(ref_dir / name, y, SR, subtype="PCM_16")
        print(f"reference {name}: clip {rid}, score {score:.3f}, {len(y)/SR:.1f}s")

    usable = sum(r.get("usable", False) for r in report)
    print(f"{len(files)} recordings, {usable} usable, {len(meta)} with transcripts -> dataset/")

    if args.register:
        res = register(ref_dir / "my_voice_ref.wav", args.name)
        print("VoiceStudio profile created:", res.get("id"), "| transcript:", (res.get("ref_text") or "")[:120])


if __name__ == "__main__":
    main()
