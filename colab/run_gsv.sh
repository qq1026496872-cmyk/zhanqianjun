#!/bin/bash
# GPT-SoVITS narr2 setup on a fresh GPU box (ModelScope/Colab).
# All GitHub traffic via ghfast.top proxy; HF via hf-mirror.
set -x
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
GH=https://ghfast.top/https://github.com
RAW=https://ghfast.top/https://raw.githubusercontent.com
WORK=$HOME/gsv-work
mkdir -p $WORK/weights && cd $WORK

# 1. weights from the GitHub release (direct asset URLs)
for f in narr2-e20.ckpt narr2_e12_s324.pth ref2.wav ref.txt; do
  curl -sL -o weights/$f $GH/qq1026496872-cmyk/zhanqianjun/releases/download/gsv-narr2/$f
done

# 2. lines for ep01 v3
curl -sL -o lines.txt $RAW/qq1026496872-cmyk/zhanqianjun/main/colab/ep01_lines.txt

# 3. GPT-SoVITS code + deps + pretrained models
[ -d GPT-SoVITS ] || git clone --depth 1 $GH/RVC-Boss/GPT-SoVITS.git
cd GPT-SoVITS
pip install -q -r requirements.txt
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("XXXXRT/GPT-SoVITS-Pretrained-Models", local_dir="GPT_SoVITS/pretrained_models")
PY
cd $WORK
ls -la weights/ lines.txt

# 4. synthesize
curl -sL -o synth_gsv.py $RAW/qq1026496872-cmyk/zhanqianjun/main/colab/synth_gsv.py
python3 synth_gsv.py $WORK
echo ALL_DONE
