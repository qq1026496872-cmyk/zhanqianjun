# Synthesize ep01 v3 lines with the narr2 weights via GPT-SoVITS api_v2.
# Usage: python3 synth_gsv.py <workdir>   (workdir has weights/ and lines.txt)
import glob, json, os, subprocess, sys, time
import requests

work = sys.argv[1] if len(sys.argv) > 1 else "/root/gsv-work"
gsv = os.path.join(work, "GPT-SoVITS")
w = os.path.join(work, "weights")
ckpt = sorted(glob.glob(w + "/*.ckpt"))[0]
pth = sorted(glob.glob(w + "/*.pth"))[0]
ref = sorted(glob.glob(w + "/*.wav"))[0]
reftxt = open(sorted(glob.glob(w + "/*.txt"))[0], encoding="utf-8").read().strip()
print("GPT:", ckpt); print("SOV:", pth); print("REF:", ref); print("REFTXT:", reftxt[:30])

# Newer api_v2.py takes weights only via a tts_infer yaml config.
import yaml
cfg_path = os.path.join(gsv, "GPT_SoVITS/configs/tts_infer.yaml")
cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
custom = cfg.setdefault("custom", {})
custom["gpt_path"] = ckpt
custom["sovits_path"] = pth
custom["device"] = "cuda"
custom["is_half"] = True
my_cfg = os.path.join(work, "tts_infer.yaml")
yaml.safe_dump(cfg, open(my_cfg, "w", encoding="utf-8"), allow_unicode=True)
print("config written:", my_cfg)

log = open(os.path.join(work, "api.log"), "w")
proc = subprocess.Popen(
    [sys.executable, "api_v2.py", "-c", my_cfg, "-a", "127.0.0.1", "-p", "9880"],
    cwd=gsv, stdout=log, stderr=subprocess.STDOUT)
base = "http://127.0.0.1:9880"
for i in range(120):
    try:
        requests.get(base + "/control", timeout=2)
        break
    except Exception:
        if proc.poll() is not None:
            print("api exited early, see api.log"); sys.exit(1)
        time.sleep(3)
else:
    print("api server did not come up"); sys.exit(1)
print("api up")

from pydub import AudioSegment
lines = [l.strip() for l in open(os.path.join(work, "lines.txt"), encoding="utf-8") if l.strip()]
out = AudioSegment.empty()
gap = AudioSegment.silent(duration=350)
for i, text in enumerate(lines):
    r = requests.post(base + "/tts", json={
        "text": text, "text_lang": "zh",
        "ref_audio_path": ref, "prompt_text": reftxt, "prompt_lang": "zh",
        "text_split_method": "cut0", "media_type": "wav", "streaming_mode": False,
    }, timeout=600)
    if r.status_code != 200:
        print("TTS FAIL", i, r.status_code, r.text[:200]); sys.exit(1)
    p = os.path.join(work, f"line_{i:02d}.wav")
    open(p, "wb").write(r.content)
    out += AudioSegment.from_wav(p) + gap
    print(f"line {i + 1}/{len(lines)} ok", flush=True)
final = os.path.join(work, "ep01_v3_full.wav")
out.export(final, format="wav")
print("SYNTH DONE", final, round(len(out) / 1000.0, 1), "seconds")
