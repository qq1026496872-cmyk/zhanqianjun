# Runs on Kaggle inside the GPT-SoVITS venv, cwd = GPT-SoVITS repo root.
# v3 narration: every plan.json seg x seeds [42,7,123,2024] (natural speed, speed_factor 1.0, no atempo),
# faster-whisper small (GPU) scores each candidate exactly like tools/tts/qc.py, then up to 3 retry rounds
# (seeds 99, 314, 777) only for segs still scoring < 0.9. Writes OUT/raw/{p}_{s}_{k}.wav, OUT/qc.json, OUT/qc_rounds.json.
import os, sys, json, time, re, difflib, numpy as np, soundfile as sf
sys.path.append(os.getcwd()); sys.path.append(os.getcwd() + "/GPT_SoVITS")
os.environ["version"] = "v2Pro"
import torch
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
C = json.load(open(os.environ["INF_JSON"])); DEV = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(os.cpu_count())
OUT = C["out"]; RAW = OUT + "/raw"; os.makedirs(RAW, exist_ok=True)
sys.path.insert(0, C["pay"]); from plan_util import cn
cfg = {"custom": {"device": DEV, "is_half": DEV=="cuda", "version": "v2Pro", "t2s_weights_path": C["gpt"], "vits_weights_path": C["sov"],
       "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large", "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base"}}
tts = TTS(TTS_Config(cfg))
REF_TEXT = '三年前，他调查过一个叫秋吉雄一的男人。那时，他始终查不到对方的真实来历。'
def trim(a, sr):
    h = sr // 100; e = np.sqrt(np.convolve(a ** 2, np.ones(h) / h, 'same')[::h]); th = 0.06 * np.percentile(e, 95)
    idx = np.where(e > th)[0]
    return a if len(idx) == 0 else a[max(0, (idx[0] - 3) * h):min(len(a), (idx[-1] + 4) * h)]
def gen(t, seed):
    req = dict(text=t, text_lang="zh", ref_audio_path=C["ref"], prompt_text=REF_TEXT, prompt_lang="zh",
               top_k=15, top_p=1, temperature=1, text_split_method="cut0", batch_size=1, speed_factor=1.0,
               fragment_interval=0.3, seed=seed, parallel_infer=True, repetition_penalty=1.35, split_bucket=False)
    outs = list(tts.run(req)); sr = outs[-1][0]; a = np.concatenate([o[1] for o in outs]).astype(np.float32)
    if np.abs(a).max() > 2: a = a / 32768.0
    return trim(a, sr), sr
from faster_whisper import WhisperModel
import librosa
wm = WhisperModel("small", device=DEV, compute_type="float16" if DEV=="cuda" else "int8")
N = lambda s: re.sub(r'(\d+)', lambda m: cn(m.group(1)), ''.join(c for c in s if c.isalnum()))
def score(e, f):
    a, sr = sf.read(f)
    r, _ = wm.transcribe(librosa.resample(a.astype(np.float32), orig_sr=sr, target_sr=16000), language="zh", initial_prompt="以下是普通话的句子。", beam_size=5)
    h = ''.join(z.text for z in r); smt = difflib.SequenceMatcher(None, N(e['text']), N(h))
    extra = sum((j2 - j1) - (i2 - i1) for op, i1, i2, j1, j2 in smt.get_opcodes() if op in ("insert", "replace") and (j2 - j1) > (i2 - i1))
    dur = len(a) / sr; cps = len(N(e['text'])) / max(dur, 0.1)
    sc = smt.ratio() - 0.15 * extra - (0.2 if cps > 7.5 or cps < 2.6 else 0)
    return dict(asr=h, score=round(sc, 3), dur=round(dur, 2))
segs = json.load(open(C["pay"] + "/plan.json"))["segs"]; _a,_b = map(int, os.environ.get("SHARD","0/1").split("/")); _only = json.load(open(C["pay"] + "/only.json")) if os.path.exists(C["pay"] + "/only.json") else None
if _only: segs = [e for e in segs if f"{e['p']}_{e['s']}" in _only["keys"]]
segs = segs[_a::_b]
key = lambda e: f"{e['p']}_{e['s']}"
cache = {}; rounds = []
def run(todo, seeds, k0):
    for e in todo:
        for j, seed in enumerate(seeds):
            k = k0 + j; f = f"{RAW}/{key(e)}_{k}.wav"
            t0 = time.time()
            a = None
            for tv in (e["text"], e["text"].rstrip("，；：。") + "。", e["text"].replace("多", "多一点").rstrip("，") + "。"):
                try:
                    a, sr = gen(tv, seed); break
                except Exception:
                    import traceback; print("ERR", key(e), repr(tv), traceback.format_exc().replace("\n", " | "), flush=True)
            if a is None: continue
            sf.write(f, a, sr)
            cache[f"{key(e)}_{k}"] = dict(seed=seed, **score(e, f))
            print("GEN", key(e), k, seed, cache[f"{key(e)}_{k}"], round(time.time() - t0, 1), flush=True)
def best(e):
    c = [(v['score'], int(ck.rsplit('_', 1)[1]), v) for ck, v in cache.items() if ck.rsplit('_', 1)[0] == key(e)]
    c.sort(key=lambda x: -x[0]); return c[0]
T0 = time.time()
run(segs, _only["seeds"] if _only else [42, 7], 0)
low = [e for e in segs if best(e)[0] < 0.9]; rounds.append(dict(round=0, low=[key(e) for e in low], t=round(time.time() - T0)))
print("ROUND0 low", len(low), [key(e) for e in low], flush=True)
for r, seed in enumerate([] if _only else [123, 2024, 99], 1):          # at most 3 retries per weak seg
    if not low: break
    run(low, [seed], 1 + r)
    low = [e for e in low if best(e)[0] < 0.9]; rounds.append(dict(round=r, seed=seed, low=[key(e) for e in low]))
    print(f"ROUND{r} low", len(low), [key(e) for e in low], flush=True)
res = []
for e in segs:
    sc, k, d = best(e); n = sum(1 for ck in cache if ck.rsplit('_', 1)[0] == key(e))
    res.append(dict(key=key(e), text=e['text'], pick=k, score=sc, asr=d['asr'], n=n, seed=d['seed']))
json.dump(res, open(OUT + "/qc.json", "w"), ensure_ascii=False, indent=1)
json.dump(cache, open(OUT + "/qc_cache.json", "w"), ensure_ascii=False, indent=0)
json.dump(dict(rounds=rounds, still_low=[r['key'] for r in res if r['score'] < 0.9]), open(OUT + "/qc_rounds.json", "w"), ensure_ascii=False, indent=1)
print("QCDONE still_low", [(r['key'], r['score'], r['text'], r['asr']) for r in res if r['score'] < 0.9], flush=True)
