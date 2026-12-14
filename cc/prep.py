# 底图预处理：深度 + 手臂蒙版 + 去手臂干净底图 + 放大（同 S2E02）
import numpy as np, cv2, sys, os
from PIL import Image
K = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kf') + '/'
U = os.environ.get('POV_UP', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'up')) + '/'
os.makedirs(U, exist_ok=True)
FAKE = os.environ.get('FAKE') == '1'
if not FAKE:
    from transformers import pipeline
    p = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device='cpu')
UW, UH = 1620, 2902
def dep(img):
    if FAKE:
        h, w = img.shape[:2]; return np.tile(np.linspace(0, 1, h, dtype=np.float32)[:, None], (1, w))
    d = p(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))['predicted_depth'].squeeze().numpy().astype(np.float32)
    d = cv2.resize(d, (img.shape[1], img.shape[0]))
    lo, hi = np.percentile(d, 1), np.percentile(d, 99.7); return np.clip((d - lo) / (hi - lo), 0, 1)
def up(img):
    u = cv2.resize(img, (UW, UH), interpolation=cv2.INTER_LANCZOS4)
    b = cv2.GaussianBlur(u, (0, 0), 1.6); return cv2.addWeighted(u, 1.35, b, -0.35, 0)
names = sys.argv[1:] or [f[3:-4] for f in sorted(os.listdir(K)) if f.startswith('dj_') and not f.endswith('_arm.png')]
for n in names:
    o = cv2.imread(K + 'dj_%s.png' % n)
    d = dep(o)
    hsv = cv2.cvtColor(o, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0]; sat = hsv[..., 1] / 255.
    armcol = ((hue <= 14) | (hue >= 172)) & (sat > 0.28)
    m = ((d > 0.55) & armcol).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    nlab, lab, st, _ = cv2.connectedComponentsWithStats(m); keep = np.zeros_like(m); hh, ww = m.shape
    for i in range(1, nlab):
        x, y, w_, h_, a = st[i]
        if a > 0.004 * hh * ww and (y + h_ >= hh - 3 or x + w_ >= ww - 3 or x <= 2): keep[lab == i] = 1
    ff = keep.copy() * 255; cv2.floodFill(ff, None, (ww // 2, 5), 128); keep = ((keep == 1) | (ff == 0)).astype(np.uint8)
    skin = ((d > 0.40) & ((hue <= 25) | (hue >= 168)) & (sat > 0.12) & (hsv[..., 2] > 60)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    nl2, lab2, st2, _ = cv2.connectedComponentsWithStats(skin | keep)
    ids = set(np.unique(lab2[keep > 0])) - {0}
    keep = np.isin(lab2, list(ids)).astype(np.uint8)
    ff = keep.copy() * 255; cv2.floodFill(ff, None, (ww // 2, 5), 128); keep = ((keep == 1) | (ff == 0)).astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    if os.path.exists(K + 'dj_%s_arm.png' % n): keep = (cv2.imread(K + 'dj_%s_arm.png' % n, 0) > 127).astype(np.uint8)   # 手工手臂蒙版（彩绘俑红色会被误判成手臂）
    mi = cv2.dilate(keep, np.ones((13, 13), np.uint8))
    c = cv2.inpaint(o, mi * 255, 15, cv2.INPAINT_TELEA)
    dc = dep(c)
    cv2.imwrite(U + n + '_o768.png', o); cv2.imwrite(U + n + '_c768.png', c)
    cv2.imwrite(U + n + '_arm.png', keep * 255)
    cv2.imwrite(U + n + '_up.jpg', up(o), [cv2.IMWRITE_JPEG_QUALITY, 95]); cv2.imwrite(U + n + 'c_up.jpg', up(c), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(U + n + '_depth.png', (cv2.resize(d, (UW, UH)) * 65535).astype(np.uint16))
    cv2.imwrite(U + n + 'c_depth.png', (cv2.resize(dc, (UW, UH)) * 65535).astype(np.uint16))
    print(n, round(float(keep.mean()), 3), flush=True)
