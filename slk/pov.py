# S2E01 C 风格「第一人称穿越 POV」渲染器（2.5D 深度视差 + 粒子 + 手机 AR HUD）
# 全片统一用此渲染器（numpy/OpenCV/PIL，CPU），不与 SwiftShader 混用。
# 用法: python3 pov.py frames <shot> <f0> <f1> <outdir>   |   python3 pov.py still <shot> <t> <out.png>
import sys, os, json, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                          # c_style/
FONT = os.environ.get('POV_FONTS', '/workspace/work/fonts/')
W, H, FPS = 1080, 1920, 30
TL = json.load(open(os.path.join(HERE, 'timeline.json')))   # 大运河旁白时间轴（定版 narration.wav）
CH = {}

# —— 第二季配色「长安暮色」
ZHU = (217, 85, 59); AMB = (242, 183, 102); MI = (246, 234, 210); DAI = (143, 211, 230)
GRN = (92, 200, 120)

def F(sz, bold=True):
    return ImageFont.truetype(FONT + ('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc'), sz, index=2)

def onset(line, ci):
    """第 line 句第 ci 个字的开口时刻 -> 出现帧（同帧，向上取整，绝不超前）"""
    return CH[str(line)][ci][1]

def fr(t):
    return math.ceil(t * FPS - 1e-6)

def vis(f, t_on, t_off=None, fade=4):
    """元素在帧 f 的不透明度：t_on 所在帧即可见（首帧 0.35 起），之后 fade 帧淡入"""
    f_on = fr(t_on)
    if f < f_on: return 0.0
    a = min(1.0, 0.35 + 0.65 * (f - f_on) / max(1, fade))
    if t_off is not None:
        f_off = fr(t_off)
        if f >= f_off: return 0.0
        a = min(a, (f_off - f) / 3.0)
    return max(0.0, a)

# ---------------------------------------------------------------- plate / camera
ARM_DIFF_ONLY = {'k5'}

class Plate:
    """底图拆两层：场景层（手臂区域修补掉，做深度视差推拉）+ 手臂层（跟着镜头走，只做手持晃动）"""
    def __init__(self, name):
        UP = os.environ.get('POV_UP', os.path.join(ROOT, 'up'))
        rd = lambda f: cv2.imread(os.path.join(UP, f), cv2.IMREAD_UNCHANGED) if os.path.exists(os.path.join(UP, f)) else cv2.imread(os.path.join(UP, f[:-4] + '.jpg'), cv2.IMREAD_UNCHANGED)
        orig = rd(name + '_up.png'); clean = rd(name + 'c_up.png')
        self.h, self.w = orig.shape[:2]
        self.base_w = 768.0; self.k = self.w / self.base_w
        # 手臂蒙版：原图 vs 去手臂干净底图 的差异 ∩ 原图近景深度，取贴画面边缘的大块
        o8, c8 = rd(name + '_o768.png').astype(np.float32), rd(name + '_c768.png').astype(np.float32)
        diff = cv2.GaussianBlur(np.abs(o8 - c8).mean(axis=2), (0, 0), 2)
        dor = cv2.resize(rd(name + '_depth.png').astype(np.float32) / 65535, (o8.shape[1], o8.shape[0]))
        if name in ARM_DIFF_ONLY:   # 近景是桌面/纸面（要在上面画图）：手臂层只取原图与干净底图的差异区
            m = ((diff > 22) & (dor > 0.15)).astype(np.uint8)
        else:
            m = ((dor > 0.33) | ((diff > 22) & (dor > 0.22))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        keep = np.zeros_like(m); hh8, ww8 = m.shape
        for i in range(1, n):
            x, y, w_, h_, area = st[i]
            if area > 0.01 * hh8 * ww8 and (y + h_ >= hh8 - 3 or x <= 2 or x + w_ >= ww8 - 2):
                keep[lab == i] = 1
        # 填洞
        ff = keep.copy() * 255
        if True:   # 左上角就是前景（窗框/门框）：改从最远处的背景像素起填，免得把整个背景当成手臂层
            dsm = np.where(keep == 0, cv2.resize(dor, (keep.shape[1], keep.shape[0])), 9)
            sy_, sx_ = np.unravel_index(np.argmin(dsm), dsm.shape)
            cv2.floodFill(ff, None, (int(sx_), int(sy_)), 128)
            keep = ((keep == 1) | (ff == 0)).astype(np.float32)
        else:
            cv2.floodFill(ff, None, (0, 0), 128)
            keep = ((keep == 1) | (ff == 0)).astype(np.float32)
        ap = os.path.join(UP, name + '_arm.png')
        if os.path.exists(ap):
            keep = (cv2.imread(ap, 0) > 127).astype(np.float32)
        self.arm_frac = float(keep.mean())
        keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
        A = cv2.resize(keep, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        self.arm_a = cv2.GaussianBlur(A, (0, 0), 2.0)
        self.has_arm = keep.any()
        self.img = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        self.arm_rgb = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        d = rd(name + 'c_depth.png').astype(np.float32) / 65535
        if d.shape[:2] != (self.h, self.w): d = cv2.resize(d, (self.w, self.h))
        lo, hi = np.percentile(d, 2), np.percentile(d, 99.5)
        d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)
        self.depth = cv2.GaussianBlur(d, (0, 0), 3).astype(np.float32)

    def warp(self, cam):
        """cam: z 基础缩放, a 深度推拉系数(近处放大更多), cx/cy 推进中心(原图 768 坐标), sx/sy 视差平移(输出 px), rot 度；
        手臂层: arm_dx/arm_dy/arm_rot/arm_s（相对镜头几乎不动）"""
        z, a = cam['z'], cam['a']
        cP = np.array([cam['cx'], cam['cy']], np.float32) * self.k
        s0 = (self.w / W) / z
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        qx = xx - W / 2 - cam.get('ox', 0); qy = yy - H / 2 - cam.get('oy', 0)
        r = math.radians(cam.get('rot', 0)); cr, sr = math.cos(r), math.sin(r)
        qx, qy = qx * cr - qy * sr, qx * sr + qy * cr
        d = np.full((H, W), 0.3, np.float32)
        for _ in range(3):
            m = 1.0 + a * d
            px = cP[0] + (qx - cam['sx'] * d) * s0 / m
            py = cP[1] + (qy - cam['sy'] * d) * s0 / m
            d = cv2.remap(self.depth, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        tex = cam['paint'](self.img) if cam.get('paint') else self.img
        out = cv2.remap(tex, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        self._map = (cP, s0, a, cam)
        if self.has_arm:
            sa = cam.get('arm_s', 1.0); ra = math.radians(cam.get('arm_rot', 0))
            sc = self.w / W / sa
            ca, sn = math.cos(ra), math.sin(ra)
            # 输出 -> 原图：以画面底部中点为轴
            ax, ay = xx - W / 2 - cam.get('arm_dx', 0), yy - H - cam.get('arm_dy', 0)
            ax, ay = ax * ca - ay * sn, ax * sn + ay * ca
            mx = (self.w / 2 + ax * sc).astype(np.float32); my = (self.h + ay * sc).astype(np.float32)
            A = cv2.remap(self.arm_a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
            C = cv2.remap(self.arm_rgb, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            self.armA = A
            out = out * (1 - A) + C * A
        else:
            self.armA = None
        return out, d

    def fwd(self, bx, by, dep=None):
        """原图 768 坐标 -> 当前帧输出坐标（AR 标注跟随场景）"""
        cP, s0, a, cam = self._map
        px, py = bx * self.k, by * self.k
        if dep is None:
            dep = float(self.depth[int(min(self.h - 1, max(0, py))), int(min(self.w - 1, max(0, px)))])
        m = 1 + a * dep
        qx = (px - cP[0]) * m / s0 + cam['sx'] * dep
        qy = (py - cP[1]) * m / s0 + cam['sy'] * dep
        r = -math.radians(cam.get('rot', 0)); cr, sr = math.cos(r), math.sin(r)
        qx, qy = qx * cr - qy * sr, qx * sr + qy * cr
        return qx + W / 2 + cam.get('ox', 0), qy + H / 2 + cam.get('oy', 0)

def ease(x):
    x = min(1, max(0, x)); return x * x * (3 - 2 * x)

def shake(t, amp=5.0, seed=0):
    """手持感（稳定版 2026-12-13）：只保留 0.2–0.45 Hz 的缓慢呼吸式漂移，去掉 1–4 Hz 高频抖动"""
    s = seed * 1.7
    a = amp * 0.6
    return (a * (0.7 * math.sin(2 * math.pi * 0.23 * t + s) + 0.3 * math.sin(2 * math.pi * 0.41 * t + 2 * s)),
            a * (0.7 * math.sin(2 * math.pi * 0.19 * t + 3 * s) + 0.3 * math.sin(2 * math.pi * 0.37 * t + s)))

# ---------------------------------------------------------------- 动效层
def dust(img, f, seed, n=140, light=(540, 700), drift=(0.25, -0.35), zoom=1.0, col=(1.0, 0.92, 0.75), strength=1.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, W, n); y = rng.uniform(0, H, n); z = rng.uniform(0.2, 1.0, n)
    ph = rng.uniform(0, 6.28, n); sz = rng.uniform(1.2, 4.5, n) * z
    t = f / FPS
    x = (x + drift[0] * 60 * t * z + 14 * np.sin(t * 0.9 + ph)) % W
    y = (y + drift[1] * 60 * t * z + 10 * np.cos(t * 0.7 + ph)) % H
    x = W / 2 + (x - W / 2) * (1 + (zoom - 1) * (1 + 2 * z)); y = H / 2 + (y - H / 2) * (1 + (zoom - 1) * (1 + 2 * z))
    lay = np.zeros((H // 2, W // 2), np.float32)
    for i in range(n):
        if 0 <= x[i] < W and 0 <= y[i] < H:
            dl = math.hypot(x[i] - light[0], y[i] - light[1])
            b = (0.25 + 0.75 * math.exp(-dl / 520)) * (0.6 + 0.4 * math.sin(t * 2.3 + ph[i]))
            cv2.circle(lay, (int(x[i] / 2), int(y[i] / 2)), max(1, int(sz[i] / 2 + 0.5)), b, -1, cv2.LINE_AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 1.2)
    lay = cv2.resize(lay, (W, H))[..., None] * np.array(col, np.float32)[None, None] * 0.55 * strength
    return img + lay

def mist(img, dep, f, seed=3, amt=0.16, col=(0.95, 0.9, 0.82), far=0.45):
    rng = np.random.default_rng(seed)
    base = rng.random((24, 14)).astype(np.float32)
    base = cv2.resize(base, (14 * 40, 24 * 40), interpolation=cv2.INTER_CUBIC)
    off = int(f * 1.6) % (14 * 40 - 300)
    n = cv2.resize(base[:, off:off + 300], (W, H), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), 25)
    m = np.clip((far - dep) / far, 0, 1) * n * amt
    return img * (1 - m[..., None]) + np.array(col, np.float32) * m[..., None]

def rays(img, sun, amt=0.35, thr=0.82):
    sm = cv2.resize(img, (W // 4, H // 4))
    lum = sm.mean(axis=2)
    m = np.clip((lum - thr) / (1 - thr), 0, 1).astype(np.float32)
    acc = m.copy(); cx, cy = sun[0] / 4, sun[1] / 4
    for i in range(1, 14):
        s = 1 + i * 0.045
        M = np.float32([[1 / s, 0, cx * (1 - 1 / s)], [0, 1 / s, cy * (1 - 1 / s)]])
        acc += cv2.warpAffine(m, M, (W // 4, H // 4), flags=cv2.INTER_LINEAR) * (1 - i / 14)
    acc = cv2.GaussianBlur(acc / 6, (0, 0), 3)
    acc = cv2.resize(acc, (W, H))[..., None] * np.array([1.0, 0.85, 0.6], np.float32)
    return img + acc * amt

def grade(img, exp=0.0, warm=0.0, contrast=1.0, vign=0.35, f=0, grain=0.02):
    img = img * (2 ** exp)
    img = (img - 0.5) * contrast + 0.5
    img = img * np.array([1 + warm, 1 + warm * 0.3, 1 - warm * 0.6], np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = 1 - vign * (((xx - W / 2) / (W * 0.7)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    img = img * np.clip(v, 0, 1)[..., None]
    if grain:
        g = np.random.default_rng(f).normal(0, grain, (H // 2, W // 2)).astype(np.float32)
        img = img + cv2.resize(g, (W, H))[..., None]
    return np.clip(img, 0, 1)

def warpflash(img, k):
    """穿越瞬间：曝光闪白 + 色散 + 径向模糊，k=0 开始 -> 1 结束"""
    if k >= 1: return img
    e = 0.6 * (1 - k) ** 2
    sh = int(18 * e)
    out = img.copy()
    if sh:
        out[..., 0] = np.roll(img[..., 0], sh, axis=1); out[..., 2] = np.roll(img[..., 2], -sh, axis=1)
    acc = out.copy()
    for i in range(1, 6):
        s = 1 + 0.012 * i * e
        M = np.float32([[s, 0, W / 2 * (1 - s)], [0, s, H / 2 * (1 - s)]])
        acc += cv2.warpAffine(out, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    out = acc / 6
    return np.clip(out * (1 + 0.6 * e) + e * 0.18, 0, 1)

# ---------------------------------------------------------------- HUD（PIL）
class HUD:
    def __init__(self, f):
        self.f = f; self.t = f / FPS
        self.L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); self.d = ImageDraw.Draw(self.L)

    def topband(self, h0=250, h1=440, a=1.0):
        g = np.zeros((H, W, 4), np.uint8)
        al = np.zeros(H, np.float32); al[:h0] = 1
        al[h0:h1] = np.linspace(1, 0, h1 - h0) ** 1.6
        g[..., 3] = (al[:, None] * 255 * a).astype(np.uint8)
        self.L = Image.alpha_composite(self.L, Image.fromarray(g)); self.d = ImageDraw.Draw(self.L)

    def text(self, xy, s, sz, col=MI, a=1.0, anchor='la', stroke=0, scol=(0, 0, 0), bold=True, glow=0):
        if a <= 0: return
        if glow:
            g = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ImageDraw.Draw(g).text(xy, s, font=F(sz, bold), fill=col + (int(200 * a),), anchor=anchor)
            g = g.filter(ImageFilter.GaussianBlur(glow)); self.L = Image.alpha_composite(self.L, g); self.d = ImageDraw.Draw(self.L)
        self.d.text(xy, s, font=F(sz, bold), fill=col + (int(255 * a),), anchor=anchor,
                    stroke_width=stroke, stroke_fill=scol + (int(255 * a),))

    def pill(self, box, fill=(12, 12, 14), a=0.72, r=None, outline=None, ow=2):
        if a <= 0: return
        x0, y0, x1, y1 = box; r = r or (y1 - y0) // 2
        self.d.rounded_rectangle(box, r, fill=fill + (int(255 * a),), outline=(outline + (int(255 * a),)) if outline else None, width=ow)

    def tw(self, s, sz, bold=True):
        return self.d.textlength(s, font=F(sz, bold))

    def pin(self, x, y, a, col=ZHU):
        self.d.ellipse((x - 11, y - 14, x + 11, y + 8), fill=col + (int(255 * a),))
        self.d.polygon([(x - 9, y + 2), (x + 9, y + 2), (x, y + 18)], fill=col + (int(255 * a),))
        self.d.ellipse((x - 4, y - 7, x + 4, y + 1), fill=(20, 20, 20, int(255 * a)))

    def line(self, p0, p1, col, a, w=4, dash=None):
        if a <= 0: return
        if not dash:
            self.d.line([p0, p1], fill=col + (int(255 * a),), width=w); return
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); n = int(L / dash)
        for i in range(0, n, 2):
            u0, u1 = i / n, min(1, (i + 1) / n)
            self.d.line([(p0[0] + (p1[0] - p0[0]) * u0, p0[1] + (p1[1] - p0[1]) * u0),
                         (p0[0] + (p1[0] - p0[0]) * u1, p0[1] + (p1[1] - p0[1]) * u1)], fill=col + (int(255 * a),), width=w)

    def dot(self, p, a, col=AMB, r=11):
        if a <= 0: return
        self.d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(255, 255, 255, int(255 * a)), outline=col + (int(255 * a),), width=5)

    def composite(self, img):
        base = Image.fromarray((np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)).convert('RGBA')
        return Image.alpha_composite(base, self.L).convert('RGB')

# —— 通用 HUD 组件（全片共用版式）
LEFT = 48
Y_DATE, Y_LOC, Y_REC = 352, 424, 494       # 左侧手机 UI 栈（顶部黑边之下）
Y_SUB, Y_SRC = 1372, 1452                   # 字幕 / 来源条（避开 y>1500 抖音文案区、右侧 x>930 按钮区）

def hud_common(h, f, date=None, loc=None, rec=True, src=None):
    t = f / FPS
    if date:  # date=(text, t_on)
        s, t_on = date; a = vis(f, t_on)
        if a > 0:
            w = h.tw(s, 34) + 44
            h.pill((LEFT, Y_DATE, LEFT + w, Y_DATE + 56), fill=ZHU, a=0.92 * a)
            h.text((LEFT + 22, Y_DATE + 28), s, 34, MI, a, anchor='lm')
    if loc:   # loc=(text, a)
        s, a = loc
        w = h.tw(s, 32) + 84
        h.pill((LEFT, Y_LOC, LEFT + w, Y_LOC + 56), a=0.7 * a, outline=(255, 255, 255), ow=1)
        h.pin(LEFT + 30, Y_LOC + 26, a)
        h.text((LEFT + 56, Y_LOC + 28), s, 32, MI, a, anchor='lm')
    if rec:
        blink = 1.0 if (f // 15) % 2 == 0 else 0.25
        h.d.ellipse((LEFT + 4, Y_REC + 10, LEFT + 26, Y_REC + 32), fill=(235, 50, 40, int(255 * blink)))
        h.text((LEFT + 38, Y_REC + 21), 'REC  %02d:%02d' % (int(t) // 60, int(t) % 60), 26, (255, 255, 255), 0.9, anchor='lm')
    # AI 合成角标（右上，黑边之下）
    h.pill((W - 48 - 150, Y_DATE + 6, W - 48, Y_DATE + 50), a=0.45)
    h.text((W - 48 - 75, Y_DATE + 28), 'AI合成', 26, (255, 255, 255), 0.85, anchor='mm', bold=False)
    if src:
        lines = [src]
        if h.tw(src, 24, False) > 780:
            parts = src.split(' · '); a_, b_ = [], []
            for p_ in parts:
                (a_ if h.tw(' · '.join(a_ + [p_]), 24, False) <= 780 and not b_ else b_).append(p_)
            lines = [' · '.join(a_), ' · '.join(b_)]
        ys = [Y_SRC] if len(lines) == 1 else [Y_SRC - 12, Y_SRC + 20]
        for yy_, ln_ in zip(ys, lines):
            sz = 24
            while sz > 18 and h.tw(ln_, sz, False) > 780: sz -= 1
            h.text((W / 2, yy_), ln_, sz, MI, 0.78, anchor='mm', bold=False, stroke=2, scol=(0, 0, 0))

def subtitle(h, f):
    """字幕块：在该块首字开口帧出现，下一块首字开口帧切换（不早于口播）"""
    t = f / FPS
    cur = None
    for ln in TL['lines']:
        for sb in ln['subs']:
            t_on = sb['on']
            t_off = sb.get('next_on', sb['end'] + 0.35)
            if fr(t_on) <= f < fr(t_off): cur = sb['text']
    if cur:
        sz = 60
        while sz > 44 and h.tw(cur, sz) > 780: sz -= 2
        h.text((W / 2, Y_SUB), cur, sz, (255, 255, 255), 1.0, anchor='mm', stroke=6, scol=(0, 0, 0))

def mission(h, f, title='活过今晚的宵禁', small='主线任务', a=1.0, t0=0.0):
    """顶部黑边：任务钩子（巨字只放黑边内）"""
    k = min(1, max(0, (f - fr(t0)) / 6))
    h.pill((W / 2 - 92, 176, W / 2 + 92, 222), fill=AMB, a=a)
    h.text((W / 2, 199), small, 28, (30, 22, 12), a, anchor='mm')
    h.text((W / 2, 292), title, 92, (255, 255, 255), a, anchor='mm', glow=10 if k < 1 else 6)

def section(h, f, big, small=None, t_on=0.0, size=96):
    a = vis(f, t_on)
    if a <= 0: return
    if small:
        h.text((W / 2, 196), small, 34, AMB, a, anchor='mm')
    h.text((W / 2, 290), big, size, (255, 255, 255), a, anchor='mm', glow=6)

# ---------------------------------------------------------------- 镜头
def whip(img, k, d=1):
    """转场：横向甩镜（运动模糊 + 位移），k∈[0,1]"""
    if k <= 0: return img
    L = int(10 + 150 * k)
    ker = np.zeros((1, L), np.float32); ker[0, :] = 1.0 / L
    sh = int(d * 140 * k * k)
    M = np.float32([[1, 0, sh], [0, 1, 0]])
    out = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    out = cv2.filter2D(out, -1, ker, borderType=cv2.BORDER_REFLECT)
    return np.clip(out * (1 + 0.12 * k), 0, 1)

def render(shot_id, f):
    import shots
    r = shots.SHOTS[shot_id](f)
    if isinstance(r, tuple):
        img, h = r; return h.composite(img)
    return r

XF = 8   # 转场：8 帧交叉溶解（不用甩镜，避免突兀晃动）
def render_seq(f):
    import shots
    S = shots.SCHED
    for i, (sid, f0, f1) in enumerate(S):
        if f0 <= f < f1: break
    img, h = shots.SHOTS[sid](f)
    out = h.composite(img)
    if i < len(S) - 1 and f1 - f <= XF // 2 or (i > 0 and f - f0 < XF // 2):
        if f - f0 < XF // 2 and i > 0:
            j = i - 1; k = 0.5 + (f - f0 + 0.5) / XF        # 本镜权重
        else:
            j = i + 1; k = 0.5 + (f1 - f - 0.5) / XF
        sj = S[j][0]; img2, h2 = shots.SHOTS[sj](f)
        o2 = h2.composite(img2)
        out = Image.blend(o2, out, float(min(1, max(0, k))))
    return out

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'seq':
        f0, f1, od = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        os.makedirs(od, exist_ok=True)
        for f in range(f0, f1):
            render_seq(f).save(os.path.join(od, '%05d.png' % f), compress_level=1)
            print(f, flush=True)
    elif mode == 'seqstill':
        for a in sys.argv[2:]:
            t, out = a.split('=')
            render_seq(int(round(float(t) * FPS))).save(out)
    elif mode == 'frames':
        sid, f0, f1, od = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        os.makedirs(od, exist_ok=True)
        for f in range(f0, f1):
            render(sid, f).save(os.path.join(od, '%05d.png' % f), compress_level=1)
            print(f, flush=True)
    else:
        sid, t, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]
        render(sid, int(round(t * FPS))).save(out)
