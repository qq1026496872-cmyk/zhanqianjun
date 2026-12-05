"""Synthesize ep01 v3 lines with the narr2 weights via GPT-SoVITS api_v2."""
import glob, io, subprocess, sys, time
import numpy as np
import requests
import soundfile as sf

WORK = sys.argv[1] if len(sys.argv) > 1 else "."
W = glob.glob(WORK + "/weights/*")
gpt = next(p for p in W if p.endswith(".ckpt"))
sov = next(p for p in W if p.endswith(".pth"))
ref = next(p for p in W if p.endswith(".wav") and "ref" in p)
reftxt = open(next(p for p in W if p.endswith("ref.txt")), encoding="utf-8").read().strip()
print("GPT:", gpt, "\nSOV:", sov, "\nREF:", ref, "\nREFTXT:", reftxt, flush=True)

srv = subprocess.Popen(
    ["python", "api_v2.py", "-a", "127.0.0.1", "-p", "9880", "-g", gpt, "-s", sov],
    cwd=WORK + "/GPT-SoVITS",
    stdout=open(WORK + "/api.log", "w"), stderr=subprocess.STDOUT)
for _ in range(90):
    try:
        requests.get("http://127.0.0.1:9880/control", timeout=2)
        break
    except Exception:
        time.sleep(3)
else:
    raise SystemExit("api server did not come up; see api.log")
print("server up", flush=True)

lines = [l.strip() for l in open(WORK + "/lines.txt", encoding="utf-8") if l.strip()]
wavs, sr = [], 32000
for i, line in enumerate(lines):
    r = requests.post("http://127.0.0.1:9880/tts", json={
        "text": line, "text_lang": "zh", "ref_audio_path": ref,
        "prompt_text": reftxt, "prompt_lang": "zh",
        "text_split_method": "cut0", "batch_size": 1, "streaming_mode": False},
        timeout=600)
    r.raise_for_status()
    data, sr = sf.read(io.BytesIO(r.content))
    wavs.append(data)
    wavs.append(np.zeros(int(sr * 0.35)))
    print(i + 1, "/", len(lines), line[:16], flush=True)
full = np.concatenate(wavs)
out = WORK + "/ep01_v3_full.wav"
sf.write(out, full, sr)
print("SYNTH DONE", out, "seconds:", len(full) / sr, flush=True)
srv.terminate()
