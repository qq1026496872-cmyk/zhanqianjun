#!/bin/bash
# GSV narration pipeline: works on ModelScope Notebook GPU or Colab.
# Weights come from GitHub Release tag gsv-narr2 (no Kaggle token needed).
set -x
export HF_ENDPOINT=https://hf-mirror.com
WORK=$HOME/gsv-work
mkdir -p $WORK && cd $WORK
if [ ! -d GPT-SoVITS ]; then
  git clone --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git || \
  git clone --depth 1 https://gh-proxy.com/https://github.com/RVC-Boss/GPT-SoVITS.git GPT-SoVITS
fi
cd GPT-SoVITS
pip -q install -r requirements.txt
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('XXXXRT/GPT-SoVITS-Pretrained-Models', local_dir='GPT_SoVITS/pretrained_models')
PY
cd $WORK
python3 - <<'PY'
import requests, os
rel = requests.get('https://api.github.com/repos/qq1026496872-cmyk/zhanqianjun/releases/tags/gsv-narr2').json()
os.makedirs('weights', exist_ok=True)
for a in rel.get('assets', []):
    p = 'weights/' + a['name']
    if not os.path.exists(p):
        print('downloading', a['name'], flush=True)
        with requests.get(a['browser_download_url'], stream=True) as r:
            with open(p, 'wb') as f:
                for c in r.iter_content(1 << 20): f.write(c)
print('weights:', os.listdir('weights'))
PY
curl -sL -o lines.txt https://raw.githubusercontent.com/qq1026496872-cmyk/zhanqianjun/main/colab/ep01_lines.txt
ls -la weights/ lines.txt
curl -sL -o synth_gsv.py https://raw.githubusercontent.com/qq1026496872-cmyk/zhanqianjun/main/colab/synth_gsv.py
python3 synth_gsv.py $WORK
echo ALL_DONE
