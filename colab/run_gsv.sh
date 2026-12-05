#!/bin/bash
# GPT-SoVITS male-voice synthesis on a fresh GPU box (ModelScope DSW / Colab).
# Fixed 2026-12-06 after the first live ModelScope run. Lessons baked in:
#  - pretrained models: HF repo lj1995/GPT-SoVITS, fetch the 5 big files by direct
#    curl from hf-mirror (snapshot_download stalls on big files; XXXXRT repo is dead)
#  - fast_langdetect needs lid.176.bin from the fastText CDN
#  - pip: full requirements + ffmpeg-python + resampy + pypinyin==0.53.0 (0.55 breaks)
#  - api_v2.py on current master takes ONLY -c/-a/-p (yaml config), no -g/-s flags
#  - NEVER double-launch: two curls writing one file truncated a weight last time
#  - kill any stale api_v2 before starting (an old server holds :9880 and poisons runs)
set -e
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
GH=https://ghfast.top/https://github.com/qq1026496872-cmyk/zhanqianjun
WORK=$HOME/gsv-work
mkdir -p $WORK/weights
cd $WORK

[ -d GPT-SoVITS ] || git clone --depth 1 https://ghfast.top/https://github.com/RVC-Boss/GPT-SoVITS.git
curl -sL $GH/releases/download/gsv-narr2/narr2-e20.ckpt        -o weights/narr2-e20.ckpt
curl -sL $GH/releases/download/gsv-narr2/narr2_e12_s324.pth   -o weights/narr2_e12_s324.pth
curl -sL $GH/releases/download/gsv-narr2/ref2.wav             -o weights/ref2.wav
curl -sL $GH/releases/download/gsv-narr2/ref.txt              -o weights/ref.txt
curl -sL https://ghfast.top/https://raw.githubusercontent.com/qq1026496872-cmyk/zhanqianjun/main/colab/ep01_lines.txt -o lines.txt
curl -sL https://ghfast.top/https://raw.githubusercontent.com/qq1026496872-cmyk/zhanqianjun/main/colab/synth_gsv.py -o synth_gsv.py

cd GPT-SoVITS
python3 -m pip install -q -r requirements.txt
python3 -m pip install -q ffmpeg-python resampy "pypinyin==0.53.0"
PM=GPT_SoVITS/pretrained_models
mkdir -p $PM/chinese-roberta-wwm-ext-large $PM/chinese-hubert-base $PM/gsv-v2final-pretrained $PM/fast_langdetect
HF=https://hf-mirror.com/lj1995/GPT-SoVITS/resolve/main
curl -sL $HF/chinese-roberta-wwm-ext-large/pytorch_model.bin -o $PM/chinese-roberta-wwm-ext-large/pytorch_model.bin
curl -sL $HF/chinese-hubert-base/pytorch_model.bin           -o $PM/chinese-hubert-base/pytorch_model.bin
curl -sL "$HF/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt" -o "$PM/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
curl -sL $HF/gsv-v2final-pretrained/s2G2333k.pth             -o $PM/gsv-v2final-pretrained/s2G2333k.pth
curl -sL $HF/gsv-v2final-pretrained/s2D2333k.pth             -o $PM/gsv-v2final-pretrained/s2D2333k.pth
curl -sL https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin -o $PM/fast_langdetect/lid.176.bin
# small config/tokenizer files for roberta+hubert via snapshot of just those two dirs
python3 - <<'PY'
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download
for pat in (["chinese-roberta-wwm-ext-large/*.json", "chinese-roberta-wwm-ext-large/*.txt"],
            ["chinese-hubert-base/*.json"]):
    snapshot_download("lj1995/GPT-SoVITS", local_dir="GPT_SoVITS/pretrained_models", allow_patterns=pat)
PY
cd $WORK
pkill -f api_v2.py || true
sleep 2
python3 synth_gsv.py $WORK
echo ALL_DONE
