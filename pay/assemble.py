# 由 qc.json 选中的逐段合成，拼成逐句旁白 -> audio/narration/NN.wav（48 kHz 单声道，高通 70 Hz，限幅 0.89；不变速、不压停顿），
# 再按自然句间停顿排出全片时间轴 script/timeline_v3.json（含字幕分块，faster-whisper 字级时间戳对齐）与 audio/narration.wav、out/subtitles.srt。
#   /workspace/work/han/gsvl/venv/bin/python tools/tts/assemble.py
import json, os, re, subprocess, difflib, sys, numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get('OUT_ROOT') or os.path.dirname(os.path.dirname(HERE))
# env (Kaggle): OUT_ROOT=output root, RAW=candidate wav dir, QC=qc.json, WDEV=cuda|cpu
RAW = os.environ.get('RAW', HERE + '/raw'); QCF = os.environ.get('QC', HERE + '/qc.json'); WDEV = os.environ.get('WDEV', 'cpu')
sys.path.insert(0, HERE); from plan_util import cn
plan = json.load(open(HERE + '/plan.json')); qc = {r['key']: r for r in json.load(open(QCF))}
GAP = {'，': 0.20, '、': 0.14, '：': 0.26, '；': 0.28, '—': 0.28, '。': 0.30, '？': 0.32, '！': 0.30}
SENT_GAP, PARA_GAP, LEAD, TAIL = 0.42, 0.85, 0.6, 2.6
os.makedirs(ROOT + '/audio/narration', exist_ok=True); os.makedirs(ROOT + '/out', exist_ok=True); os.makedirs(ROOT + '/script', exist_ok=True)
tmp = ROOT + '/out/tmp_line.wav'
durs = []
for l in plan['lines']:
    pcs = []; sr = None
    segs = [e for e in plan['segs'] if e['p'] == l['i']]
    for j, e in enumerate(segs):
        r = qc[f"{e['p']}_{e['s']}"]; a, sr = sf.read(f"{RAW}/{e['p']}_{e['s']}_{r['pick']}.wav")
        pcs.append(a.astype(np.float32))
        if j < len(segs) - 1: pcs.append(np.zeros(int(GAP.get(e['disp'].strip()[-1], 0.16) * sr), np.float32))
    sf.write(tmp, np.concatenate(pcs), sr)
    out = f"{ROOT}/audio/narration/{l['i']:02d}.wav"
    # 只去句首句尾静音（句内停顿保持原样），无 atempo
    af = ('silenceremove=start_periods=1:start_threshold=-45dB:detection=rms,areverse,'
          'silenceremove=start_periods=1:start_threshold=-45dB:detection=rms,areverse,'
          'highpass=f=70,aresample=48000:resampler=soxr,alimiter=limit=0.89:level=false')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-af', af, '-ar', '48000', '-ac', '1', '-sample_fmt', 's16', out], check=True)
    durs.append(sf.info(out).duration)
os.remove(tmp)

# ---- timeline
t = LEAD; lines = []
for k, l in enumerate(plan['lines']):
    if k > 0: t += PARA_GAP if l['para'] != plan['lines'][k - 1]['para'] else SENT_GAP
    lines.append({'i': l['i'], 'para': l['para'], 'text': l['text'], 'start': round(t, 3), 'end': round(t + durs[k], 3)}); t += durs[k]
duration = round(t + TAIL, 3)
full = np.zeros(int(duration * 48000) + 1, np.float32)
for l in lines:
    a, _ = sf.read(f"{ROOT}/audio/narration/{l['i']:02d}.wav"); s = int(l['start'] * 48000); full[s:s + len(a)] += a
sf.write(ROOT + '/audio/narration.wav', full, 48000, subtype='PCM_16')

# ---- subtitle chunks: split only at the line's own punctuation (，。？！：；——); chunks >14 chars also at 、
def chunks(text):
    out = []
    for p in re.findall(r'[^，。？！：；—]+(?:[，。？！：；]|——)?', text):
        core = re.sub(r'(——|[，。！：；])$', '', p)
        if not core.strip('？'): continue
        if len(core) > 14 and '、' in core: out += [x for x in re.findall(r'[^、]+、?', core)]
        else: out.append(core)
    return [re.sub(r'、$', '', c) for c in out]
strip = lambda s: re.sub(r'[，。？！、：；—\s]', '', s)
from faster_whisper import WhisperModel
wm = WhisperModel('small', device=WDEV, compute_type='float16' if WDEV == 'cuda' else 'int8', cpu_threads=2)
Nn = lambda s: re.sub(r'(\d+)', lambda m: cn(m.group(1)), s)
for l in lines:
    cs = chunks(l['text']); flat = strip(l['text']); t0, t1 = l['start'], l['end']
    # map display chars -> spoken reading chars (digits expand), so whisper times can be looked up per display char
    spoken = ''; owner = []
    for di, ch in enumerate(flat):
        pass
    tokens = re.findall(r'\d+|.', flat); disp_idx = []; pos = 0
    for tk in tokens:
        rd = cn(tk) if tk.isdigit() else tk
        for _ in rd: owner.append(pos)
        spoken += rd; pos += len(tk)
    segs, _ = wm.transcribe(f"{ROOT}/audio/narration/{l['i']:02d}.wav", language='zh', word_timestamps=True, initial_prompt=Nn(l['text']), beam_size=5)
    chars = []
    for s in segs:
        for w in s.words:
            ws = strip(Nn(w.word))
            for k, ch in enumerate(ws): chars.append((ch, w.start + (w.end - w.start) * k / max(1, len(ws))))
    hyp = ''.join(c for c, _ in chars)
    smt = difflib.SequenceMatcher(None, spoken, hyp, autojunk=False); mp = {}
    for b in smt.get_matching_blocks():
        for k in range(b.size):
            d = owner[b.a + k]
            if d not in mp: mp[d] = chars[b.b + k][1]
    n = len(flat); acc = 0; times = []
    for c in cs:
        L = len(strip(c)); prop = t0 + (t1 - t0) * acc / n
        st = next((mp[p] for p in range(acc, min(acc + 2, acc + L)) if p in mp), None)
        times.append(t0 + max(0, st - 0.05) if st is not None and acc > 0 else (t0 if acc == 0 else prop)); acc += L
    ok = all(times[j + 1] - times[j] >= 0.3 for j in range(len(times) - 1)) and (t1 - times[-1]) >= 0.3
    if not ok:
        acc = 0; times = []
        for c in cs: times.append(t0 + (t1 - t0) * acc / n); acc += len(strip(c))
        print('line', l['i'], 'proportional fallback')
    l['subs'] = [{'text': c, 'start': round(a, 3), 'end': round(times[j + 1] if j + 1 < len(cs) else t1, 3)} for j, (c, a) in enumerate(zip(cs, times))]
    assert strip(''.join(cs)) == flat
    print(l['i'], f"{t0:.2f}-{t1:.2f}", ' | '.join(f"{s['text']}@{s['start']:.2f}" for s in l['subs']), f"(ratio {smt.ratio():.2f})", flush=True)
json.dump({'duration': duration, 'script': 'ep01_script_v3.txt', 'lines': lines}, open(ROOT + '/script/timeline_v3.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
def ts(x):
    ms = int(round(x * 1000)); return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
with open(ROOT + '/out/subtitles.srt', 'w', encoding='utf8') as f:
    k = 0
    for l in lines:
        for s in l['subs']: k += 1; f.write(f"{k}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n\n")
print('DURATION', duration, 'narration end', lines[-1]['end'])
