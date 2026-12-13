#!/bin/bash
# GPT-SoVITS v2Pro CPU setup on GitHub runner (python 3.10 active). Usage: setup.sh <key-file>
set -eo pipefail
W=$HOME/w; R=$W/gsv; mkdir -p $W
git clone -q --depth 1 https://github.com/RVC-Boss/GPT-SoVITS.git $R
skip='^(gradio|pyopenjtalk|g2pk2|ko_pron|python_mecab_ko|--no-binary|torchaudio|onnxruntime;|onnxruntime ;)'
grep -v -E "$skip" $R/requirements.txt | grep -v '^\s*$' > $W/req.txt
pip install -q -U uv
uv pip install --system -q --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1 torchaudio==2.7.1 gradio==4.44.1 "huggingface_hub<1.0" soundfile resampy librosa faster-whisper==1.2.1 "ctranslate2>=4.5" -r $W/req.txt
SP=$(python -c 'import site;print(site.getsitepackages()[0])')
printf "%s\n" $R $R/GPT_SoVITS/BigVGAN $R/tools $R/tools/asr $R/GPT_SoVITS $R/tools/uvr5 > $SP/users.pth
python - <<PY
p='$R/tools/my_utils.py'; t=open(p).read()
if 'import gradio as gr' in t: open(p,'w').write(t.replace('import gradio as gr','try:\n    import gradio as gr\nexcept Exception:\n    gr = None',1))
from huggingface_hub import snapshot_download, hf_hub_download
PM='$R/GPT_SoVITS/pretrained_models'
snapshot_download("lj1995/GPT-SoVITS", local_dir=PM, allow_patterns=["chinese-roberta-wwm-ext-large/*","chinese-hubert-base/*","s1v3.ckpt","v2Pro/s2Gv2Pro.pth","v2Pro/s2Dv2Pro.pth","sv/*"])
hf_hub_download("XXXXRT/GPT-SoVITS-Pretrained","G2PWModel.zip",local_dir='$W')
from faster_whisper import WhisperModel; WhisperModel("small", device="cpu", compute_type="int8")
import os; os.makedirs(PM+'/fast_langdetect',exist_ok=True)
PY
cd $R/GPT_SoVITS/text && unzip -q -o $W/G2PWModel.zip
cat $GITHUB_WORKSPACE/gsv/w.enc.part* | openssl enc -d -aes-256-cbc -pbkdf2 -pass file:$1 | tar xf - -C $W
ls -la $W
