"""Awaaz voice lab: speed + speaker-similarity measurements, and best-reference search.

  python -I -X utf8 eval_voice.py bench  [--voices DIR] [--voice NAME] [--tag T] [--ort "k=v"]
  python -I -X utf8 eval_voice.py score  WAV...           similarity of WAVs to the real voice
  python -I -X utf8 eval_voice.py search                  find the best reference per kind

Similarity = cosine between ECAPA speaker embeddings (speechbrain/spkrec-ecapa-voxceleb) of
the generated audio and the centroid of Abhay's real recordings. Same speaker usually scores
0.6-0.8, different speakers < 0.3.
"""
import argparse, json, os, re, sqlite3, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # repo root
DATA = Path(os.environ.get("AWAAZ_LAB", r"E:\AwaazData"))
CLI = DATA / "target" / "release" / "awaaz.exe"
MODELS = DATA / "models"
OUT = DATA / "out"
REAL = ROOT / "dataset" / "wavs"                      # Abhay's real clips (24 kHz, private)
DB = Path(os.environ["APPDATA"]) / "open-whispr" / "transcriptions.db"

TESTS = {
    "english": "Hello everyone, today I want to show you my own voice model. It runs fully offline on my phone.",
    "hindi": "नमस्ते दोस्तों, मेरा नाम अभय है। आज मैं आपको अपना नया प्रोजेक्ट दिखाने वाला हूँ।",
    "hinglish": "Doston, aaj hum samjhenge ki ye voice model kaise kaam karta hai, aur isko phone par kaise use karte hain.",
}


def cli(*args, env_extra=None):
    env = dict(os.environ, ORT_DYLIB_PATH=str(DATA / "ort" / "onnxruntime.dll"), AWAAZ_SEED="7")
    env.update(env_extra or {})
    r = subprocess.run([str(CLI), "--models", str(MODELS), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", env=env)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return r.stdout.strip()


def say(voices, voice, text, out, ort=None):
    extra = {"AWAAZ_ORT": ort} if ort else {}
    line = cli("--voices", voices, "--threads", "4", "say", voice, text, out, env_extra=extra)
    m = re.search(r"audio ([\d.]+)s\s+total ([\d.]+)s.*first audio ([\d.]+)s\s+RTF ([\d.]+)x", line)
    return dict(zip(["audio", "total", "first", "rtf"], map(float, m.groups()))) if m else {"raw": line}


# ------------------------------------------------------------------ speaker similarity

_enc = None
def encoder():
    global _enc
    if _enc is None:
        os.environ.setdefault("HF_HOME", str(DATA / "hf"))   # keep downloads off C:
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        # COPY: Windows refuses symlinks without admin / developer mode
        _enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=str(DATA / "ecapa"),
                                              run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
    return _enc


def embed(path):
    import torch, torchaudio, soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    w = torch.from_numpy(x.mean(1)).unsqueeze(0)
    if sr != 16000:
        w = torchaudio.functional.resample(w, sr, 16000)
    e = encoder().encode_batch(w).squeeze()
    return e / e.norm()


_centroid = None
def centroid():
    """Mean embedding of Abhay's real recordings (cached)."""
    global _centroid
    if _centroid is None:
        import torch
        cache = DATA / "real_centroid.pt"
        if cache.exists():
            _centroid = torch.load(cache)
        else:
            clips = sorted(REAL.glob("*.wav"))
            embs = [embed(p) for p in clips]
            c = torch.stack(embs).mean(0)
            _centroid = c / c.norm()
            torch.save(_centroid, cache)
            # ceiling: how similar are real clips to the centroid (leave-one-out-ish)?
            sims = sorted(float((e * _centroid).sum()) for e in embs)
            print(f"real clips vs centroid: median {sims[len(sims)//2]:.3f}  (n={len(sims)})")
    return _centroid


def score(path):
    return float((embed(path) * centroid()).sum())


# ------------------------------------------------------------------ commands

def cmd_bench(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for k, t in TESTS.items():
        out = OUT / f"{a.tag}_{k}.wav"
        r = say(a.voices, a.voice, t, out, a.ort)
        r["sim"] = round(score(out), 3)
        rows[k] = r
        print(f"{k:9} {json.dumps(r)}")
    return rows


def cmd_score(a):
    for p in a.wavs:
        print(f"{score(p):.3f}  {p}")


# ------------------------------------------------------------------ best-reference search

def clip_kinds():
    """id -> kind ('english' / 'hindi' / 'hinglish') from the clip transcripts."""
    meta = ROOT / "dataset" / "metadata.csv"
    out = {}
    for line in meta.read_text(encoding="utf-8").splitlines():
        cid, _, text = line.partition("|")
        if not text.strip():
            continue
        if any("ऀ" <= c <= "ॿ" for c in text):
            out[cid] = "hindi"
            continue
        routed = cli("route", text)
        kinds = re.findall(r"/(English|Hindi|Hinglish)\]", routed)
        out[cid] = max(set(kinds), key=kinds.count).lower() if kinds else "english"
    return out


def windows(path, secs=10.5, top=2):
    """The `top` densest-speech windows of a clip (no long pauses), as float32 arrays at 24 kHz."""
    import numpy as np, soundfile as sf
    x, sr = sf.read(str(path), dtype="float32")
    f = sr // 50
    n = len(x) // f
    if n * f < secs * sr:
        return [x] if len(x) > 6 * sr else []
    db = 20 * np.log10(np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(1)) + 1e-9)
    floor, peak = np.percentile(db, 10), np.percentile(db, 95)
    voiced = db > floor + max(6.0, 0.45 * (peak - floor))
    w = int(secs * 50)
    cands = []
    for i in range(0, n - w, 10):
        seg = voiced[i:i + w]
        runs = np.diff(np.flatnonzero(np.r_[True, seg, True])) - 1
        if runs.max() > 40:          # pause > 0.8 s inside
            continue
        cands.append((seg.mean(), i))
    cands.sort(reverse=True)
    picked = []
    for dens, i in cands:
        if all(abs(i - j) >= w for _, j in picked):
            picked.append((dens, i))
        if len(picked) == top:
            break
    return [x[i * f:(i + w) * f] for _, i in picked]


def cmd_search(a):
    import soundfile as sf
    lab = DATA / "search"
    cand_dir = lab / "cands"
    cand_dir.mkdir(parents=True, exist_ok=True)
    kinds = clip_kinds()
    # 1) cut windows, keep the ones that already sound most like Abhay (ECAPA vs centroid)
    pool = {"english": [], "hindi": [], "hinglish": []}
    for cid, kind in kinds.items():
        src = REAL / f"{cid}.wav"
        if not src.exists():
            continue
        for j, seg in enumerate(windows(src)):
            p = cand_dir / f"{kind}_{cid}_{j}.wav"
            sf.write(str(p), seg, 24000, subtype="PCM_16")
            pool[kind].append((score(p), p))
    results = {}
    for kind, items in pool.items():
        items.sort(reverse=True)
        print(f"\n== {kind}: {len(items)} windows, testing top {a.top} x (raw, clean)")
        rows = []
        for real_sim, p in items[: a.top]:
            for clean in (False, True):
                vdir = lab / "voices" / f"{p.stem}_{int(clean)}"
                vdir.mkdir(parents=True, exist_ok=True)
                args = ["--voices", vdir, "add-voice", "V", p, "--slot", kind] + (["--clean"] if clean else [])
                cli(*args)
                out = lab / f"gen_{p.stem}_{int(clean)}.wav"
                say(vdir, "V", TESTS[kind], out)
                sim = score(out)
                rows.append((sim, real_sim, clean, p, vdir))
                print(f"  {sim:.3f}  (ref itself {real_sim:.3f})  clean={clean}  {p.name}")
        rows.sort(key=lambda r: -r[0])
        results[kind] = rows[0]
    print("\n== best per kind")
    for kind, (sim, real_sim, clean, p, vdir) in results.items():
        print(f"{kind:9} {sim:.3f}  clean={clean}  {p.name}")
    (lab / "best.json").write_text(json.dumps({k: {"sim": r[0], "clean": r[2], "ref": str(r[3]), "voices": str(r[4])}
                                               for k, r in results.items()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--voices", default=str(DATA / "voices"))
    b.add_argument("--voice", default="Abhay")
    b.add_argument("--tag", default="base")
    b.add_argument("--ort", default=None)
    s = sub.add_parser("score")
    s.add_argument("wavs", nargs="+")
    se = sub.add_parser("search")
    se.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    {"bench": cmd_bench, "score": cmd_score, "search": cmd_search}[a.cmd](a)
