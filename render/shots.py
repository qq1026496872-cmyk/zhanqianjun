# S2E01 C 版整片镜头表：每个镜头 = 底图(放大+深度) + 机位曲线 + 动效 + HUD；时间一律取自旁白字级开口（chars.json）
# 镜头函数返回 (场景图, HUD)；pov.render_seq 负责镜头排程与甩镜转场（HUD/字幕不参与模糊）
import math
import numpy as np, cv2
from PIL import Image, ImageDraw
import pov as P
from pov import W, H, FPS, ZHU, AMB, MI, DAI, GRN, LEFT, onset, vis, fr, ease, shake

O = onset
WHITE = (255, 255, 255); INK = (34, 24, 18)
_plates = {}
def plate(n):
    if n not in _plates: _plates[n] = P.Plate(n)
    return _plates[n]

def lerp(a, b, u): return a + (b - a) * u
def seg(t, t0, t1): return ease((t - t0) / max(1e-6, t1 - t0))

def bigcard(h, f, items, small=None, t_small=0.0, size=100):
    """顶部黑边巨字：items=[(t_on, text)]，取最后一个已开口的（开口帧出现，绝不超前）"""
    if small and vis(f, t_small) > 0:
        h.text((W / 2, 196), small, 34, AMB, vis(f, t_small), anchor='mm')
    cur = None
    for t_on, s in items:
        if f >= fr(t_on): cur = (t_on, s)
    if cur:
        t_on, s = cur; a = vis(f, t_on)
        sz = size
        while sz > 56 and h.tw(s, sz) > 980: sz -= 4
        h.text((W / 2, 290), s, sz, WHITE, a, anchor='mm', glow=6)

def tag(h, x, y, s, a, up=110, col=AMB, side=0, sz=30):
    if x > 925 and 900 < y < 1500: x = 925
    if y - up < 470: a *= max(0.0, min(1.0, (y - up - 420) / 50))   # 锚点跑进顶部黑边就淡出，不压巨字
    if a <= 0: return
    tx, ty = x + side, y - up
    w = h.tw(s, sz) + 40
    tx = min(max(tx, LEFT + w / 2), W - 48 - w / 2)
    if 900 < ty < 1500: tx = min(tx, 930 - w / 2)            # 右侧按钮区不放东西
    h.d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=WHITE + (int(255 * a),), outline=col + (int(255 * a),), width=4)
    h.line((x, y), (tx, ty + 24), WHITE, a * 0.85, 3)
    h.pill((tx - w / 2, ty - 25, tx + w / 2, ty + 25), fill=(14, 12, 10), a=0.8 * a, outline=col, ow=2)
    h.text((tx, ty), s, sz, col, a, anchor='mm')

def ptag(h, pl, base, s, a, **kw):
    if a <= 0: return
    x, y = pl.fwd(*base); tag(h, x, y, s, a, **kw)

def chip(h, x, y, s, a, col=AMB, sz=28, fill=(12, 12, 14), tcol=None, anchor='l'):
    if a <= 0: return
    w = h.tw(s, sz) + 36
    x0 = x if anchor == 'l' else x - w / 2
    h.pill((x0, y, x0 + w, y + sz + 22), fill=fill, a=0.78 * a, outline=col, ow=2)
    h.text((x0 + w / 2, y + (sz + 22) / 2), s, sz, tcol or col, a, anchor='mm')
    return x0 + w

def cam_base(t, seed, amp=3, **kw):
    sx, sy = shake(t, amp, seed)
    c = dict(z=1.0, a=0.1, cx=384, cy=700, sx=sx * 2, sy=sy * 2, rot=0.3 * math.sin(t * 1.1),
             arm_dx=sx * 0.5, arm_dy=sy * 0.5 + 3 * math.sin(t * 1.3), arm_rot=0.5 * math.sin(t * 1.2))
    c.update(kw); return c

# ======================================================================== 唐长安平面（米；x 向东，y 向南，原点=外郭西北角）
TW_, TH_ = 9721.0, 8652.0
GONG = (3450, 0, 6270, 1492)          # 宫城（太极宫）2820 × 1492
HUANG = (3450, 1492, 6270, 3335)      # 皇城 2820 × 1843
NS_X = [0, 1150, 2300, 3450, 4155, 4860, 5565, 6270, 7420, 8570, 9721]   # 11 条南北街（含两条顺城街）
EW_Y = [i * TH_ / 13 for i in range(14)]                                    # 14 条东西街
XISHI = (1225, 3400, 2225, 4330); DONGSHI = (7495, 3400, 8495, 4330)        # 东西两市（约 1000 × 930 m，示意）
ZQ = (4785, 4935)                                                            # 朱雀大街 150 m

def plan_lines():
    """返回 (外郭, 南北街, 东西街) 线段（米）"""
    outer = [((0, 0), (TW_, 0)), ((TW_, 0), (TW_, TH_)), ((TW_, TH_), (0, TH_)), ((0, TH_), (0, 0))]
    ns = []
    for x in NS_X[1:-1]:
        y0 = HUANG[3] if HUANG[0] < x < HUANG[2] else 0
        ns.append(((x, y0), (x, TH_)))
    ew = []
    for y in EW_Y[1:-1]:
        if y < HUANG[3] - 5:
            ew += [((0, y), (HUANG[0], y)), ((HUANG[2], y), (TW_, y))]
        else:
            ew.append(((0, y), (TW_, y)))
    return outer, ns, ew

# ---------------------------------------------------------------- k5：纸上画图（画在底图纹理上，手在纸上面）
PAPER = np.float32([(130, 633), (688, 640), (762, 1000), (20, 1032)])   # 768 坐标：纸四角 TL TR BR BL
PU0, PU1, PV0, PV1 = 0.14, 0.80, 0.05, 0.86                               # 图在纸上的 uv 范围
CW, CHh = 1100, int(1100 * TH_ / TW_)                                     # 画布像素
_k5 = {}
def k5_mats(pl):
    if 'Hc' not in _k5:
        uv = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
        Huv = cv2.getPerspectiveTransform(uv, PAPER * pl.k)
        A = np.float32([[(PU1 - PU0) / CW, 0, PU0], [0, (PV1 - PV0) / CHh, PV0], [0, 0, 1]])
        _k5['Hc'] = Huv @ A
        q = cv2.perspectiveTransform(np.float32([[(0, 0), (CW, 0), (CW, CHh), (0, CHh)]]), _k5['Hc'])[0]
        x0, y0 = np.floor(q.min(0)).astype(int) - 4; x1, y1 = np.ceil(q.max(0)).astype(int) + 4
        _k5['box'] = (x0, y0, x1, y1)
        T = np.float32([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])
        _k5['Hb'] = T @ _k5['Hc']
    return _k5

def m2c(x, y): return (x / TW_ * CW, y / TH_ * CHh)

def m2s(pl, x, y):
    """平面米坐标 -> 当前帧屏幕坐标（经纸面透视 + 深度视差）"""
    M = k5_mats(pl)
    cx, cy = m2c(x, y)
    p = cv2.perspectiveTransform(np.float32([[(cx, cy)]]), M['Hc'])[0, 0] / pl.k
    return pl.fwd(float(p[0]), float(p[1]))

def draw_plan(st):
    """st: 各要素进度 0..1 -> RGBA 画布（墨线 + 朱砂填色）"""
    im = Image.new('RGBA', (CW, CHh), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    ink = lambda a: (28, 20, 16, int(235 * a))
    def rect(b, fill, a):
        d.rectangle((*m2c(b[0], b[1]), *m2c(b[2], b[3])), fill=fill[:3] + (int(fill[3] * a),))
    # 宫城/皇城 填色
    if st.get('gong', 0) > 0: rect(GONG, (190, 60, 40, 150), st['gong'])
    if st.get('huang', 0) > 0: rect(HUANG, (205, 120, 50, 120), st['huang'])
    if st.get('shi', 0) > 0:
        rect(XISHI, (60, 120, 150, 140), st['shi']); rect(DONGSHI, (190, 60, 40, 140), st['shi'])
    if st.get('fang', 0) > 0:     # 坊块淡染
        a = st['fang']
        for i in range(len(NS_X) - 1):
            for j in range(13):
                x0, x1 = NS_X[i] + 40, NS_X[i + 1] - 40; y0, y1 = EW_Y[j] + 40, EW_Y[j + 1] - 40
                if x1 > HUANG[0] and x0 < HUANG[2] and y0 < HUANG[3]: continue
                rect((x0, y0, x1, y1), (150, 110, 60, 60), a)
    outer, ns, ew = plan_lines()
    def strokes(lines, p, w):
        n = len(lines)
        for i, (a_, b_) in enumerate(lines):
            u = min(1, max(0, p * n - i))
            if u <= 0: break
            e = (a_[0] + (b_[0] - a_[0]) * u, a_[1] + (b_[1] - a_[1]) * u)
            d.line((m2c(*a_), m2c(*e)), fill=ink(1), width=w)
    strokes(ns, st.get('ns', 0), 3); strokes(ew, st.get('ew', 0), 3)
    if st.get('zq', 0) > 0:
        u = st['zq']
        d.rectangle((*m2c(ZQ[0], HUANG[3]), *m2c(ZQ[1], HUANG[3] + (TH_ - HUANG[3]) * u)), fill=ink(0.9))
    if st.get('gongl', 0) > 0:
        for b in (GONG, HUANG):
            d.rectangle((*m2c(b[0], b[1]), *m2c(b[2], b[3])), outline=ink(st['gongl']), width=4)
    # 外郭：按周长逐段画（「图纸」开口起笔，「方」开口闭合）
    p = st.get('outer', 0)
    if p > 0:
        L = [TW_, TH_, TW_, TH_]; tot = sum(L); acc = p * tot
        for (a_, b_), l in zip(outer, L):
            u = min(1, acc / l); acc -= l
            if u <= 0: break
            e = (a_[0] + (b_[0] - a_[0]) * u, a_[1] + (b_[1] - a_[1]) * u)
            d.line((m2c(*a_), m2c(*e)), fill=ink(1), width=7)
    arr = np.asarray(im).astype(np.float32) / 255
    if st.get('glow', 0) > 0:     # 「方」闭合瞬间的朱砂描边光
        g = cv2.GaussianBlur(arr[..., 3], (0, 0), 6) * st['glow']
        arr[..., :3] = arr[..., :3] * (1 - g[..., None]) + np.array([0.95, 0.45, 0.25]) * g[..., None]
        arr[..., 3] = np.maximum(arr[..., 3], g * 0.8)
    return arr

def paint_plan(pl, st):
    M = k5_mats(pl); x0, y0, x1, y1 = M['box']
    can = draw_plan(st)
    warped = cv2.warpPerspective(can, M['Hb'], (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    def fn(tex):
        out = tex.copy(); reg = out[y0:y1, x0:x1]
        a = warped[..., 3:4]
        reg[:] = reg * (1 - a) + warped[..., :3] * a
        return out
    return fn

# ======================================================================== A 开场 0–9.4 s：坊门口（清晨）
def shot_open(f):
    t = f / FPS
    tc = t + 0.5                      # 第 0 帧 = 旧预览 0.5 s 处的清晰画面（去掉穿越闪白），推进不停
    pl = plate('k1')
    k = 0.043 + 0.957 * (1 - (1 - min(1.0, t / 3.6)) ** 2)   # 第 0 帧 = 旧预览 0.5 s 的构图；推进从第 0 帧起就最快、3.6 s 后收住
    bob = 7 * math.sin(2 * math.pi * 1.9 * tc) * (1 - ease((tc - 3.4) / 1.0))
    sx, sy = shake(tc, 5, 1)
    cam = dict(z=1.0 + 0.24 * k + 0.012 * tc, a=0.05 + 0.40 * k, cx=400, cy=690,
               sx=24 * k, sy=-10 * k, ox=sx, oy=sy + bob, rot=0.5 * math.sin(tc * 1.7),
               arm_dx=0.6 * sx + 10 * k, arm_dy=0.8 * bob + 6 * k, arm_rot=0.6 * math.sin(tc * 1.9), arm_s=1.0 + 0.02 * k)
    img, dep = pl.warp(cam)
    sun = pl.fwd(512, 548, 0.0)
    img = P.mist(img, dep, f, amt=0.14)
    img = P.rays(img, sun, amt=0.28 + 0.06 * math.sin(tc * 2.1))
    img = P.dust(img, f, 11, n=150, light=sun, zoom=cam['z'] * (1 + cam['a'] * 0.5))
    img = P.grade(img, exp=0.05, warm=0.04, contrast=1.05, vign=0.38, f=f)

    h = P.HUD(f)
    h.topband()
    P.mission(h, f)
    date = ('1300年前', O(0, 0)) if t < O(2, 2) else ('公元582年', O(2, 2))
    loc = ('定位中 ' + '·' * (1 + (f // 6) % 3), 1.0) if t < O(0, 23) else ('长安 · 坊门口', 1.0)
    P.hud_common(h, f, date=date, loc=loc, src='画面为AI生成示意')
    a = vis(f, O(0, 6))
    if a > 0:
        cx, cy = pl.fwd(400, 700)
        s = 150 + 40 * (1 - min(1, (f - fr(O(0, 6))) / 8))
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            x0, y0 = cx + dx * s, cy + dy * s * 0.7
            h.line((x0, y0), (x0 - dx * 46, y0), AMB, a, 6); h.line((x0, y0), (x0, y0 - dy * 46), AMB, a, 6)
        sweep = (f % 30) / 30
        h.line((cx - s, cy - s * 0.7 + sweep * s * 1.4), (cx + s, cy - s * 0.7 + sweep * s * 1.4), AMB, a * 0.5, 2)
        lab = '世界最大城市' if t < O(0, 23) else '长安 · 世界第一大城'
        w = h.tw(lab, 34) + 40
        h.pill((cx - w / 2, cy - s * 0.7 - 74, cx + w / 2, cy - s * 0.7 - 20), fill=(16, 14, 12), a=0.78 * a, outline=AMB, ow=2)
        h.text((cx, cy - s * 0.7 - 47), lab, 34, AMB, a, anchor='mm')
    a1, a2 = vis(f, O(0, 14)), vis(f, O(0, 18))
    if a1 > 0:
        y = 590
        h.pill((LEFT, y, LEFT + 262, y + 128 if a2 > 0 else y + 66), fill=(12, 12, 14), a=0.72 * a1, r=18)
        h.text((LEFT + 22, y + 33), '欧洲', 34, WHITE, a1 * 0.8, anchor='lm')
        h.text((LEFT + 232, y + 33), '×', 44, (235, 70, 60), a1, anchor='rm')
        h.line((LEFT + 18, y + 35), (LEFT + 104, y + 35), (235, 70, 60), a1 * 0.9, 4)
        if a2 > 0:
            h.text((LEFT + 22, y + 95), '中国', 34, WHITE, a2, anchor='lm')
            h.text((LEFT + 232, y + 95), '✓', 38, GRN, a2, anchor='rm')
    # 「不是长出来的，是画出来的」：画笔图标卡
    ap = vis(f, O(1, 9))
    if ap > 0:
        chip(h, LEFT, 740, '不是长出来的 → 是画出来的', ap, col=AMB, sz=30)
    P.subtitle(h, f)
    return img, h

# ======================================================================== B/C 9.4–34.1 s：龙首原上的图纸（k5）
def shot_plan(f):
    t = f / FPS
    pl = plate('k5')
    # 机位：先看工地 → 低头看纸 → 推近读尺寸 → 稍拉开
    tilt = seg(t, 16.6, 18.8)
    push = seg(t, 21.8, 26.5)
    back = seg(t, 29.8, 33.6)
    cam = cam_base(t, 5, 3, z=lerp(1.28, 1.24, tilt) + 0.002 * (t - 9.4) + 0.06 * push - 0.06 * back,
                   a=0.16, cx=lerp(400, 392, tilt), cy=lerp(560, 872, tilt) - 10 * back)
    # 图纸状态
    st = {}
    st['outer'] = seg(t, O(3, 14), O(3, 20)) if t >= O(3, 14) else 0
    if t >= O(3, 20): st['outer'] = 1.0
    st['glow'] = max(0, 1 - (t - O(3, 20)) / 0.8) if t >= O(3, 20) else 0
    st['ns'] = min(1, max(0, (t - O(4, 0)) / max(0.3, O(4, 7) - O(4, 0)))) if t >= O(4, 0) else 0
    st['ew'] = min(1, max(0, (t - O(4, 7)) / max(0.3, O(4, 14) - O(4, 7)))) if t >= O(4, 7) else 0
    st['zq'] = st['ew']
    st['gongl'] = vis(f, O(5, 0))
    st['gong'] = vis(f, O(5, 0), fade=6); st['huang'] = vis(f, O(5, 3), fade=6)
    cam['paint'] = paint_plan(pl, st)
    img, dep = pl.warp(cam)
    sun = pl.fwd(720, 150, 0.0)
    img = P.mist(img, dep, f, amt=0.10)
    img = P.rays(img, sun, amt=0.20, thr=0.86)
    img = P.dust(img, f, 51, n=120, light=sun, zoom=cam['z'])
    img = P.grade(img, exp=0.02, warm=0.04, contrast=1.05, vign=0.34, f=f)

    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(3, 20), '一个字：方'), (O(5, 5), '9 个月 · 宫城皇城立起来'), (O(6, 10), '住了快 300 年')],
            small='一 · 画出来的城', t_small=O(2, 0))
    date = ('1300年前', 0.0) if t < O(2, 2) else ('公元582年', O(2, 2)) if t < O(6, 5) else ('公元618年 · 唐', O(6, 5))
    P.hud_common(h, f, date=date, loc=('龙首原 · 新城工地', 1.0),
                 src=('宇文恺主持规划（《隋书·宇文恺传》）· 画面AI生成示意' if t < O(4, 0) else
                      '考古实测：东西9721 m × 南北8652 m · 平面为示意' if t < O(6, 0) else
                      '隋开皇二年（582）建大兴城，唐改称长安 · 至904年被毁'))
    # 工地 AR
    ptag(h, pl, (60, 520), '← 旧长安（汉长安故城）', vis(f, O(2, 10), O(2, 17)), up=60, side=190, col=MI)
    ptag(h, pl, (384, 430), '新城 · 大兴城', vis(f, O(2, 29), O(3, 9)), up=120, side=0)
    ptag(h, pl, (300, 470), '龙首原以南', vis(f, O(2, 20), O(3, 0)), up=70, side=-80, col=MI)
    # 设计者卡
    ay = vis(f, O(3, 6), O(4, 0))
    if ay > 0:
        chip(h, LEFT, 590, '总设计 · 宇文恺', ay, col=AMB, sz=32)
    # 尺寸标注（AR，贴纸面）
    if t >= O(4, 0):
        a = vis(f, O(4, 0))
        p0, p1 = m2s(pl, 0, -350), m2s(pl, TW_, -350)
        g = ease(min(1, (f - fr(O(4, 0))) / 10))
        h.line(p0, (lerp(p0[0], p1[0], g), lerp(p0[1], p1[1], g)), AMB, a, 5)
        h.dot(p0, a, r=8)
        if g >= 1: h.dot(p1, a, r=8)
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 - 36
        h.pill((mx - 130, my - 28, mx + 130, my + 28), fill=AMB, a=0.95 * a)
        h.text((mx, my), '东西 9700 米', 32, (40, 26, 10), a, anchor='mm')
    if t >= O(4, 7):
        a = vis(f, O(4, 7))
        q0, q1 = m2s(pl, -300, 0), m2s(pl, -300, TH_)
        g = ease(min(1, (f - fr(O(4, 7))) / 10))
        h.line(q0, (lerp(q0[0], q1[0], g), lerp(q0[1], q1[1], g)), DAI, a, 5)
        h.dot(q0, a, col=DAI, r=8)
        mx, my = max(LEFT + 32, (q0[0] + q1[0]) / 2 - 10), (q0[1] + q1[1]) / 2
        h.pill((mx - 30, my - 120, mx + 30, my + 120), fill=DAI, a=0.95 * a, r=30)
        for i, c in enumerate('南北8600米'):
            h.text((mx, my - 96 + i * 38 + (0 if i < 2 else 6)), c, 30, (12, 30, 38), a, anchor='mm')
    a = vis(f, O(4, 14))
    if a > 0:
        chip(h, LEFT, 1180, '近乎完美的长方形 · 约 84 km²', a, col=AMB, sz=30)
    # 宫城 / 皇城 标签
    if t >= O(5, 0):
        g0 = m2s(pl, (GONG[0] + GONG[2]) / 2, (GONG[1] + GONG[3]) / 2)
        g1 = m2s(pl, (HUANG[0] + HUANG[2]) / 2, (HUANG[1] + HUANG[3]) / 2)
        tag(h, g0[0], g0[1], '宫城', vis(f, O(5, 0)), up=40, side=-230, col=ZHU)
        tag(h, g1[0], g1[1], '皇城', vis(f, O(5, 3)), up=20, side=230, col=AMB)
    # 隋→唐 时间条
    a = vis(f, O(6, 0))
    if a > 0:
        x0, y0, w = LEFT, 1212, 820
        h.pill((x0, y0, x0 + w, y0 + 116), fill=(12, 12, 14), a=0.78 * a, r=18)
        k = (582, 618, 904)
        def X(yr): return x0 + 30 + (w - 60) * (yr - 582) / (904 - 582)
        h.line((X(582), y0 + 70), (X(618), y0 + 70), DAI, a, 14)
        ag = vis(f, O(6, 5))
        if ag > 0:
            g = ease(min(1, (f - fr(O(6, 5))) / 18))
            h.line((X(618), y0 + 70), (lerp(X(618), X(904), g), y0 + 70), ZHU, ag, 14)
        h.text((X(582), y0 + 30), '隋 582 建城', 24, DAI, a, anchor='lm', bold=False)
        if ag > 0:
            h.text((X(618) + 10, y0 + 30), '唐 618 住进来', 24, ZHU, ag, anchor='lm', bold=False)
        a3 = vis(f, O(6, 10))
        if a3 > 0:
            h.text((X(904), y0 + 30), '904 · 共 286 年', 24, AMB, a3, anchor='rm', bold=False)
    P.subtitle(h, f)
    return img, h

# ======================================================================== D 34.1–51.1 s：外郭城墙上（k6）+ 七倍
TILE = (3840.0, 3125.0)                       # 明城墙轮廓（约 12 km²，按其东西:南北比例示意）
MING0 = (3450.0, 210.0)                       # 明城：西、南墙大致压在唐皇城西、南墙上，向东、向北扩
SLOTS = [(600, 0), (5281, 0), (0, 2763), (2940, 2763), (5881, 2763), (600, 5527), (5281, 5527)]

def shot_wall(f):
    t = f / FPS
    pl = plate('k6')
    lt = t - 34.1
    cam = cam_base(t, 6, 3, z=1.06 + 0.012 * lt, a=0.10 + 0.018 * lt, cx=470, cy=640, sx=-2 * lt)
    img, dep = pl.warp(cam)
    sun = pl.fwd(560, 120, 0.0)
    img = P.mist(img, dep, f, amt=0.12)
    img = P.rays(img, sun, amt=0.18, thr=0.86)
    img = P.dust(img, f, 61, n=110, light=sun, zoom=cam['z'])
    img = P.grade(img, exp=0.0, warm=0.03, contrast=1.05, vign=0.32, f=f)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(7, 0), '有多大？'), (O(8, 0), '84 平方公里'), (O(8, 9), '一圈将近 37 公里'),
                   (O(9, 9), '今天的明城墙'), (O(9, 33), '整座唐长安'), (O(9, 49), '七倍')], small='二 · 有多大', t_small=O(7, 0))
    if t < O(9, 0): date = ('唐 · 长安', 0.0)
    elif t < O(9, 33): date = ('2026 · 今天', O(9, 0))
    else: date = ('唐 · 长安', O(9, 33))
    P.hud_common(h, f, date=date, loc=('外郭城墙上', 1.0),
                 src='唐长安约84 km²、周长约36.7 km（考古实测）· 明城墙约12 km² · 轮廓为示意比例')
    # 城墙测距光带：沿墙顶一路射向天际
    a = vis(f, O(8, 7))
    if a > 0 and t < O(9, 0) + 0.3:
        a *= min(1, max(0, (O(9, 0) + 0.3 - t) / 0.3))
        pts = [pl.fwd(lerp(500, 497, u), lerp(1240, 312, u ** 0.55)) for u in np.linspace(0, 1, 24)]
        g = ease(min(1, (f - fr(O(8, 7))) / 20))
        n = max(2, int(len(pts) * g))
        for i in range(n - 1):
            h.line(pts[i], pts[i + 1], AMB, a, int(12 - 9 * i / len(pts)))
        pp = pts[int((f * 0.7) % (n - 1))]
        h.dot(pp, a, r=10)
        x, y = pts[min(n - 1, 10)]
        tag(h, x, y, '城墙一圈 ≈ 37 km', a, up=150, side=-200)
    a = vis(f, O(8, 0))
    if a > 0 and t < O(9, 0):
        chip(h, LEFT, 590, '面积 84 km²', a, col=AMB, sz=34)
    # —— 地图面板：明城墙 vs 唐长安
    ap = vis(f, O(9, 0), fade=6)
    if ap > 0:
        x0, y0, w = 70, 560, 780
        s = w / TW_; hh = TH_ * s
        slide = 40 * (1 - ease(min(1, (f - fr(O(9, 0))) / 8)))
        y0 += slide
        h.pill((x0 - 22, y0 - 70, x0 + w + 22, y0 + hh + 22), fill=(10, 12, 14), a=0.80 * ap, r=22, outline=(90, 90, 90), ow=1)
        h.text((x0, y0 - 38), '俯视 · 同比例', 26, (210, 210, 210), ap, anchor='lm', bold=False)
        def R(x, y): return (x0 + x * s, y0 + y * s)
        # 唐长安外郭
        glow = 0.0
        if t >= O(9, 33): glow = 0.5 + 0.5 * math.sin((t - O(9, 33)) * 6)
        h.d.rectangle((*R(0, 0), *R(TW_, TH_)), outline=AMB + (int(255 * ap),), width=5 + int(3 * glow))
        ht = '唐长安 84 km²' if t >= O(9, 39) else '唐长安'
        h.text((x0 + w, y0 - 38), ht, 30, AMB, ap, anchor='rm')
        # 唐皇城（虚线）
        ah = vis(f, O(9, 21))
        if ah > 0:
            for (p, q) in (((HUANG[0], HUANG[1]), (HUANG[2], HUANG[1])), ((HUANG[2], HUANG[1]), (HUANG[2], HUANG[3])),
                           ((HUANG[2], HUANG[3]), (HUANG[0], HUANG[3])), ((HUANG[0], HUANG[3]), (HUANG[0], HUANG[1]))):
                h.line(R(*p), R(*q), ZHU, ah, 3, dash=10)
            c = R((HUANG[0] + HUANG[2]) / 2, HUANG[3] + 380)
            h.text(c, '唐皇城 ≈5.2 km²', 24, ZHU, ah, anchor='mm')
        # 明城墙原位
        am = vis(f, O(9, 9))
        if am > 0:
            g = ease(min(1, (f - fr(O(9, 9))) / 10))
            mx, my = MING0
            box = (*R(mx, my), *R(mx + TILE[0] * g, my + TILE[1]))
            h.d.rectangle(box, outline=DAI + (int(255 * am),), width=5, fill=(38, 62, 72, int(215 * am)))
            if t < O(9, 33):
                lab = '明城墙 ≈12 km²' if t >= O(9, 14) else '明城墙'
                c = R(mx + TILE[0] / 2, my + TILE[1] / 2)
                h.text(c, lab, 30, WHITE, am, anchor='mm', stroke=3, scol=(0, 0, 0))
                if ah > 0:
                    h.text((c[0], c[1] + 44), '比皇城大一倍多', 26, DAI, ah, anchor='mm', stroke=3, scol=(0, 0, 0))
        # 七块明城墙轮廓依次铺满（第 7 块落在「七」开口帧）
        if t >= O(9, 33):
            T0, T7 = O(9, 34), O(9, 49)
            n_on = 0
            for i, (sxm, sym) in enumerate(SLOTS):
                tl = T0 + (T7 - T0) * (i + 1) / 7      # 落位时刻
                ts = tl - 0.45                         # 起飞时刻
                if t < ts: continue
                if i == 6: tl = T7
                u = 1.0 if f >= fr(tl) else ease((t - ts) / (tl - ts))
                if f >= fr(tl): n_on += 1
                px = lerp(MING0[0], sxm, u); py = lerp(MING0[1], sym, u)
                aa = 0.55 + 0.45 * u
                h.d.rectangle((*R(px, py), *R(px + TILE[0], py + TILE[1])), outline=DAI + (int(255 * aa),), width=4,
                              fill=(int(lerp(10, 50, aa)), int(lerp(12, 84, aa)), int(lerp(14, 96, aa)), 215))
                if f >= fr(tl):
                    h.text(R(px + TILE[0] / 2, py + TILE[1] / 2), str(i + 1), 44, WHITE, 1.0, anchor='mm', stroke=3, scol=(0, 0, 0))
            if n_on:
                h.text((x0 + w / 2, y0 - 38), '明城墙 × %d' % n_on, 40, DAI if n_on < 7 else AMB, 1.0, anchor='mm', stroke=3, scol=(0, 0, 0))
            a7 = vis(f, T7)
            if a7 > 0:
                h.d.rectangle((*R(0, 0), *R(TW_, TH_)), outline=WHITE + (int(255 * a7 * max(0, 1 - (f - fr(T7)) / 12)),), width=12)
    P.subtitle(h, f)
    return img, h

# ======================================================================== E 51.1–60.8 s：大街人潮（k7）
_crowd = None
def shot_crowd(f):
    global _crowd
    t = f / FPS
    pl = plate('k7')
    lt = t - 51.1
    cam = cam_base(t, 7, 4, z=1.05 + 0.016 * lt, a=0.12 + 0.02 * lt, cx=340, cy=640, sx=3 * lt)
    img, dep = pl.warp(cam)
    sun = pl.fwd(420, 300, 0.0)
    img = P.rays(img, sun, amt=0.24, thr=0.84)
    img = P.dust(img, f, 71, n=170, light=sun, drift=(0.1, -0.25), zoom=cam['z'], col=(1.0, 0.86, 0.62), strength=1.2)
    img = P.grade(img, exp=0.0, warm=0.03, contrast=1.05, vign=0.32, f=f)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(10, 9), '将近 100 万人'), (O(12, 4), '世界第一大城')], small='二 · 有多大', t_small=0.0)
    P.hud_common(h, f, date=('盛唐', O(10, 0)) if t >= O(10, 0) else ('唐 · 长安', 0.0), loc=('长安 · 大街边', 1.0),
                 src='盛唐人口为学界估算（约百万）· 画面AI生成示意')
    # 人头识别点（随人口计数逐批亮起）
    if _crowd is None:
        rng = np.random.default_rng(7)
        pts = []
        while len(pts) < 70:
            x, y = rng.uniform(150, 560), rng.uniform(430, 760)
            if not (x > 380 and y > 700): pts.append((x, y))
        _crowd = pts
    ac = vis(f, O(10, 9))
    if ac > 0:
        k = min(1, (t - O(10, 9)) / max(0.5, O(10, 14) - O(10, 9) + 0.4))
        for i, (x, y) in enumerate(_crowd[:int(len(_crowd) * k)]):
            X, Y = pl.fwd(x, y)
            h.d.rectangle((X - 9, Y - 9, X + 9, Y + 9), outline=AMB + (int(200 * ac),), width=2)
        n = int(1000000 * ease(k))
        y0 = 580
        h.pill((LEFT, y0, LEFT + 440, y0 + 128), fill=(12, 12, 14), a=0.8 * ac, r=18)
        h.text((LEFT + 24, y0 + 32), '城内人口（估算）', 24, (210, 210, 210), ac, anchor='lm', bold=False)
        h.text((LEFT + 24, y0 + 88), '≈ {:,}'.format(n), 54, AMB, ac, anchor='lm')
    # 同期对比条（「君」开口；「往后站」时对方条后退变暗）
    ab = vis(f, O(11, 4))
    if ab > 0:
        x0, y0 = LEFT, 1150
        h.pill((x0, y0, x0 + 820, y0 + 160), fill=(12, 12, 14), a=0.8 * ab, r=18)
        h.text((x0 + 24, y0 + 30), '同一时期 · 世界大城', 24, (210, 210, 210), ab, anchor='lm', bold=False)
        h.pill((x0 + 24, y0 + 58, x0 + 24 + 560, y0 + 98), fill=AMB, a=0.95 * ab, r=10)
        h.text((x0 + 40, y0 + 78), '长安 · 约百万', 26, (40, 26, 10), ab, anchor='lm')
        back = seg(t, O(11, 11), O(11, 13) + 0.3)
        wb = lerp(380, 220, back); ab2 = ab * lerp(1, 0.55, back)
        h.pill((x0 + 24 + 30 * back, y0 + 108, x0 + 24 + 30 * back + wb, y0 + 148), fill=DAI, a=0.9 * ab2, r=10)
        h.text((x0 + 40 + 30 * back, y0 + 128), '君士坦丁堡', 26, (12, 30, 38), ab2, anchor='lm')
        if back > 0:
            h.text((x0 + 60 + 30 * back + wb, y0 + 128), '← 往后站', 26, DAI, back, anchor='lm')
    P.subtitle(h, f)
    return img, h

# ======================================================================== F/I 俯瞰全城（k8）：白天 108 坊 / 黎明 围棋局
VPY, FH = 345.0, 535.0                                  # k8 干净底图实测：灭点 y≈345，近坊南墙 y≈880（Z=1）
X0, WX, DZ = -0.624, 1.095, 0.52                        # 近坊西墙 X、坊宽、坊深（地面单位）
def gpt(X, Z): return (384 + FH * X / Z, VPY + FH / Z)
WIN_Y0, WIN_Y1, WIN_X0, WIN_X1 = 262, 984, 44, 726      # 窗洞（768 坐标）

def grid_paint(pl, f, ns_p, ew_p, col, a, fill_p=0.0, stones=0.0, torches=False, t=0.0):
    """把坊网格直接画进底图纹理（在手和窗框下面，随深度视差走）"""
    k = pl.k
    y0, y1 = int(WIN_Y0 * k), int(WIN_Y1 * k); x0, x1 = int(WIN_X0 * k), int(WIN_X1 * k)
    hh, ww = y1 - y0, x1 - x0
    ov = np.zeros((hh, ww, 3), np.uint8); al = np.zeros((hh, ww), np.uint8)
    def P_(X, Z):
        x, y = gpt(X, Z); return (int(round(x * k - x0)) * 4, int(round(y * k - y0)) * 4)
    Xs = [X0 + WX * n for n in range(-4, 5)]
    Zs = [1.0 + DZ * n for n in range(-1, 24)]
    def ln(p, q, w, aa):
        cv2.line(ov, p, q, col[::-1], w, cv2.LINE_AA, 2); cv2.line(al, p, q, int(255 * aa), w, cv2.LINE_AA, 2)
    def xm(Z): return 360.0 * Z / FH
    if fill_p > 0:
        for j in range(len(Zs) - 1):
            Za, Zb = Zs[j] + 0.03, Zs[j + 1] - 0.03
            if Zb > 9: break
            for X in Xs[:-1]:
                Xa, Xb = X + 0.05, X + WX - 0.05
                if ((j * 37 + int((X + 9) * 10) * 11) % 100) / 100 > fill_p: continue
                q = np.array([P_(Xa, Za), P_(Xb, Za), P_(Xb, Zb), P_(Xa, Zb)], np.int32)
                cv2.fillPoly(ov, [q], col[::-1], cv2.LINE_AA, 2); cv2.fillPoly(al, [q], int(70 * a), cv2.LINE_AA, 2)
    for i, X in enumerate(sorted(Xs, key=lambda v: abs(v + 0.08))):
        u = min(1, max(0, ns_p * len(Xs) - i))
        if u <= 0: continue
        z0 = max(0.95, abs(X) * FH / 360.0); z1 = lerp(z0, 14.0, u)
        zs = np.geomspace(z0, z1, 16)
        for p_, q_ in zip(zs[:-1], zs[1:]): ln(P_(X, p_), P_(X, q_), max(2, int(8 / p_ ** 0.6)), a * max(0.15, min(1, 1.25 - p_ / 9)))
    for i, Z in enumerate(Zs[1:]):
        if Z > 7.5: break
        u = min(1, max(0, ew_p * 13 - i))
        if u <= 0: continue
        m = xm(Z) * u
        ln(P_(-m, Z), P_(m, Z), max(2, int(8 / Z ** 0.6)), a * max(0.2, min(1, 1.25 - Z / 7)))
    if stones > 0:
        rng = np.random.default_rng(3)
        for j, Z in enumerate(Zs[1:10]):
            for X in Xs:
                if abs(X) > xm(Z): continue
                if rng.random() > stones * 0.5: continue
                c = (240, 240, 235) if rng.random() < 0.5 else (18, 18, 20)
                p = P_(X, Z); r = int(max(3, 15 / Z) * k * 4)
                cv2.ellipse(ov, p, (r, int(r * 0.55)), 0, 0, 360, c[::-1], -1, cv2.LINE_AA, 2)
                cv2.ellipse(al, p, (r, int(r * 0.55)), 0, 0, 360, int(240 * a), -1, cv2.LINE_AA, 2)
    if torches:
        for i in range(7):
            u = ((t * 0.07 + i / 7) % 1); Z = lerp(1.3, 9, u)
            X = X0 + WX * (1 if i % 2 else 0) + 0.02
            p = P_(X, Z); r = int(max(2, 7 / Z) * k * 4)
            cv2.circle(ov, p, r, (90, 190, 255), -1, cv2.LINE_AA, 2); cv2.circle(al, p, r, 255, -1, cv2.LINE_AA, 2)
    A = cv2.GaussianBlur(al.astype(np.float32) / 255, (0, 0), 0.8)[..., None]
    glow = cv2.GaussianBlur(A, (0, 0), 6)[..., None] * 0.35
    C = ov.astype(np.float32)[..., ::-1] / 255
    def fn(tex):
        out = tex.copy(); reg = out[y0:y1, x0:x1]
        g = np.clip(glow, 0, 1)
        reg[:] = reg * (1 - A) + C * A
        reg[:] = np.clip(reg + g * np.array(col, np.float32) / 255 * 0.5, 0, 1)
        return out
    return fn

def shot_grid(f):
    t = f / FPS
    pl = plate('k8')
    lt = t - 60.8
    cam = cam_base(t, 8, 2, z=1.05 + 0.02 * lt, a=0.10 + 0.02 * lt, cx=384, cy=640)
    nsp = min(1, max(0, (t - O(13, 3)) / 1.2)) if t >= O(13, 3) else 0
    ewp = min(1, max(0, (t - O(13, 10)) / 1.2)) if t >= O(13, 10) else 0
    fp = min(1, max(0, (t - O(13, 17)) / 0.9)) if t >= O(13, 17) else 0
    if nsp > 0: cam['paint'] = grid_paint(pl, f, nsp, ewp, AMB, 0.95, fill_p=fp)
    img, dep = pl.warp(cam)
    sun = pl.fwd(700, 330, 0.0)
    img = P.mist(img, dep, f, amt=0.10, far=0.35)
    img = P.rays(img, sun, amt=0.18, thr=0.86)
    img = P.dust(img, f, 81, n=90, light=sun, zoom=cam['z'])
    img = P.grade(img, exp=0.0, warm=0.03, contrast=1.05, vign=0.3, f=f)
    h = P.HUD(f); h.topband()
    h.text((W / 2, 196), '三 · 坊与宵禁', 34, AMB, vis(f, O(13, 0)), anchor='mm')
    a = vis(f, O(13, 19))
    if a > 0:
        h.text((W / 2 - 40, 290), '108坊', 104, WHITE, a, anchor='rm', glow=6)
        h.text((W / 2 - 20, 300), '（一说110坊）', 46, AMB, a, anchor='lm')
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('高处 · 俯瞰全城', 1.0),
                 src='南北11街、东西14街（《长安志》）· 坊数通常记108，一说110 · 网格示意')
    # 计数卡
    y0 = 1150
    a1, a2 = vis(f, O(13, 3)), vis(f, O(13, 10))
    if a1 > 0:
        h.pill((LEFT, y0, LEFT + 820, y0 + 120), fill=(12, 12, 14), a=0.8 * a1, r=18)
        h.text((LEFT + 30, y0 + 60), '南北大街 11', 34, AMB, a1, anchor='lm')
        if a2 > 0: h.text((LEFT + 290, y0 + 60), '东西大街 14', 34, AMB, a2, anchor='lm')
        a3 = vis(f, O(13, 17))
        if a3 > 0:
            n = int(round(108 * ease(min(1, (t - O(13, 17)) / max(0.4, O(13, 22) - O(13, 17))))))
            h.text((LEFT + 560, y0 + 60), '坊 %d' % n, 40, WHITE, a3, anchor='lm')
    P.subtitle(h, f)
    return img, h

def shot_go(f):
    t = f / FPS
    pl = plate('k8')
    lt = t - 80.6
    cam = cam_base(t, 9, 2, z=1.12 + 0.012 * lt, a=0.14 + 0.01 * lt, cx=384, cy=620)
    sp = min(1, max(0, (t - O(18, 11)) / 1.2)) if t >= O(18, 11) else 0
    cam['paint'] = grid_paint(pl, f, 1.0, 1.0, (235, 235, 225), 0.8, stones=sp, torches=True, t=t)
    img, dep = pl.warp(cam)
    # 黎明前的蓝调（白居易诗「遥认微微入朝火」——上朝的火把）
    img = img * np.array([0.42, 0.5, 0.72], np.float32) + np.array([0.0, 0.01, 0.04], np.float32)
    img = P.mist(img, dep, f, amt=0.18, col=(0.35, 0.42, 0.6), far=0.4)
    img = P.grade(img, exp=-0.15, warm=-0.02, contrast=1.08, vign=0.42, f=f)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(18, 7), '百千家似围棋局'), (O(18, 14), '十二街如种菜畦'), (O(19, 0), '百万人 · 一盘棋')],
            small='白居易《登观音台望城》', t_small=O(18, 0), size=92)
    P.hud_common(h, f, date=('盛唐 · 黎明', 0.0), loc=('高处 · 俯瞰全城', 1.0),
                 src='白居易《登观音台望城》：百千家似围棋局，十二街如种菜畦 · 画面AI生成示意')
    P.subtitle(h, f)
    return img, h

# ======================================================================== G 66.7–73.0 s：坊门（k1 白天）
def shot_gate(f):
    t = f / FPS
    pl = plate('k1')
    lt = t - 66.7
    cam = cam_base(t, 10, 3, z=1.16 + 0.012 * lt, a=0.30 + 0.01 * lt, cx=470, cy=700, sx=-3 * lt)
    img, dep = pl.warp(cam)
    sun = pl.fwd(512, 548, 0.0)
    img = P.mist(img, dep, f, amt=0.12)
    img = P.rays(img, sun, amt=0.26)
    img = P.dust(img, f, 91, n=130, light=sun, zoom=cam['z'])
    img = P.grade(img, exp=0.03, warm=0.04, contrast=1.05, vign=0.36, f=f)
    # 鼓声：每个「鼓」开口后 0.6 s 轻微脉冲
    for tb in (O(14, 15), O(14, 24)):
        if 0 <= t - tb < 0.6: img = np.clip(img * (1 + 0.05 * (1 - (t - tb) / 0.6)), 0, 1)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(14, 0), '每个坊 四面有墙'), (O(14, 13), '傍晚 · 鼓响关门'), (O(14, 21), '早上 · 听鼓开门')],
            small='三 · 坊与宵禁', t_small=0.0)
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('长安 · 坊门口', 1.0),
                 src='坊门早晚随街鼓启闭（唐代坊市与宵禁制度）· 画面AI生成示意')
    chip(h, W - 48 - 300, 424, '108坊（一说110坊）', 1.0, col=AMB, sz=26)
    ptag(h, pl, (225, 690), '坊墙（夯土）', vis(f, O(14, 6)), up=150, side=40)
    ptag(h, pl, (618, 820), '守门兵', vis(f, O(14, 10)), up=170, side=-60, col=ZHU)
    ab = vis(f, O(14, 15))
    if ab > 0:
        x, y = pl.fwd(682, 772)
        x = min(x, 880)
        for tb in (O(14, 15), O(14, 24)):
            if t >= tb:
                k = ((t - tb) % 0.5) / 0.5
                r = 20 + 40 * k
                h.d.ellipse((x - r, y - r, x + r, y + r), outline=AMB + (int(220 * (1 - k)),), width=4)
        tag(h, x, y, '街鼓', ab, up=210, side=-120)
    P.subtitle(h, f)
    return img, h

# ======================================================================== H 73.0–80.6 s：夜里坊门紧闭（k9）
def shot_night(f):
    t = f / FPS
    pl = plate('k9')
    lt = t - 72.97
    push = 0.0
    for tp in (O(17, 0), O(17, 7)):
        if 0 <= t - tp < 0.5: push = max(push, math.sin(math.pi * (t - tp) / 0.5))
    cam = cam_base(t, 11, 2, z=1.04 + 0.012 * lt, a=0.10 + 0.015 * lt, cx=384, cy=640)
    cam['arm_dy'] -= 26 * push; cam['arm_s'] = 1.0 + 0.03 * push
    img, dep = pl.warp(cam)
    torch = pl.fwd(512, 470, 0.0)
    fl = 1 + 0.08 * math.sin(t * 23) + 0.05 * math.sin(t * 37)
    img = P.rays(img, torch, amt=0.22 * fl, thr=0.80)
    img = P.dust(img, f, 101, n=60, light=torch, zoom=cam['z'], col=(1.0, 0.6, 0.3), strength=0.8)
    img = P.grade(img, exp=-0.05, warm=0.0, contrast=1.08, vign=0.45, f=f)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(15, 0), '一到晚上'), (O(15, 8), '画地为牢'), (O(16, 0), '想串个门？'), (O(17, 0), '没门！')],
            small='三 · 坊与宵禁', t_small=0.0)
    P.hud_common(h, f, date=('盛唐 · 夜', 0.0), loc=('坊门内 · 夜禁', 1.0),
                 src='唐律：闭门鼓后、开门鼓前在街上行走为「犯夜」，笞二十（《唐律疏议·杂律》）')
    ptag(h, pl, (384, 720), '门闩已落', vis(f, O(15, 4)), up=200, side=-140, col=ZHU)
    a = vis(f, O(17, 0))
    if a > 0:
        y0 = 590
        h.pill((LEFT, y0, LEFT + 430, y0 + 110), fill=(30, 10, 8), a=0.82 * a, r=18, outline=ZHU, ow=2)
        h.text((LEFT + 26, y0 + 34), '出门申请', 26, (220, 200, 190), a, anchor='lm', bold=False)
        h.text((LEFT + 26, y0 + 78), '× 已拒绝 · 犯夜笞二十', 32, (255, 120, 100), a, anchor='lm')
    P.subtitle(h, f)
    return img, h

# ======================================================================== J 88.8–105.8 s：朱雀大街 AR 测距（k2）
def shot_zhuque(f):
    t = f / FPS
    pl = plate('k2')
    lt = t - 89.3
    sx, sy = shake(t, 3, 2)
    cam = dict(z=1.02 + 0.004 * lt, a=0.10 + 0.012 * lt, cx=384, cy=720, sx=sx * 2 - 4 * lt, sy=sy * 2, rot=0.3 * math.sin(t), arm_dx=sx * 0.5, arm_dy=sy * 0.5 + 3 * math.sin(t * 1.4), arm_rot=0.4 * math.sin(t * 0.9))
    img, dep = pl.warp(cam)
    sun = pl.fwd(560, 230, 0.0)
    img = P.mist(img, dep, f, amt=0.10, col=(0.93, 0.9, 0.85))
    img = P.rays(img, sun, amt=0.18, thr=0.86)
    img = P.dust(img, f, 21, n=110, light=sun, drift=(0.5, -0.1), zoom=cam['z'])
    img = P.grade(img, exp=0.0, warm=0.03, contrast=1.06, vign=0.3, f=f)

    h = P.HUD(f)
    h.topband()
    bigcard(h, f, [(O(20, 10), '宽 150 米'), (O(21, 21), '长出小半个'), (O(22, 0), '皇帝 · 使节 都走这条街'), (O(23, 4), '对面的人 像蚂蚁')],
            small='四 · 朱雀大街', t_small=O(20, 0), size=104)
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('朱雀大街 · 西侧路边', 1.0),
                 src='朱雀大街宽150–155 m（考古实测）· 足球场长105 m · 画面AI生成示意' if t < O(22, 0) else
                 '皇帝赴南郊圜丘祭天出明德门 · 圜丘遗址在明德门外东侧 · 画面AI生成示意')
    P0, P1 = pl.fwd(232, 792), pl.fwd(716, 606)
    VP = pl.fwd(262, 548)
    t150 = O(20, 11)
    g = min(1, max(0, (f - fr(t150)) / 12))
    a = vis(f, t150, O(22, 0) + 0.2)
    if a > 0:
        Pg = (P0[0] + (P1[0] - P0[0]) * ease(g), P0[1] + (P1[1] - P0[1]) * ease(g))
        ap = vis(f, O(21, 2), fade=6) * min(1, a)
        if ap > 0:
            A = (P0[0] + 0.7 * (P1[0] - P0[0]), P0[1] + 0.7 * (P1[1] - P0[1]))
            def tw(p, u): return (p[0] + (VP[0] - p[0]) * u, p[1] + (VP[1] - p[1]) * u)
            quad = [P0, A, tw(A, 0.16), tw(P0, 0.22)]
            ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            od.polygon(quad, fill=GRN + (int(95 * ap),), outline=(255, 255, 255, int(220 * ap)))
            mid0 = ((P0[0] + A[0]) / 2, (P0[1] + A[1]) / 2)
            od.line([mid0, tw(mid0, 0.19)], fill=(255, 255, 255, int(200 * ap)), width=3)
            h.L = Image.alpha_composite(h.L, ov); h.d = ImageDraw.Draw(h.L)
            lx, ly = (P0[0] + A[0]) / 2 - 10, (P0[1] + A[1]) / 2 + 52
            h.pill((lx - 120, ly - 26, lx + 120, ly + 26), fill=(20, 60, 34), a=0.85 * ap)
            h.text((lx, ly), '足球场 105 m', 32, WHITE, ap, anchor='mm')
            ax = vis(f, O(21, 21)) * min(1, a)
            if ax > 0:
                h.line(A, P1, AMB, ax, 12)
                mx, my = min((A[0] + P1[0]) / 2, W - 48 - 104), (A[1] + P1[1]) / 2 + 58
                h.pill((mx - 104, my - 26, mx + 104, my + 26), fill=AMB, a=0.95 * ax)
                h.text((mx, my), '多出 45 m', 32, (40, 26, 10), ax, anchor='mm')
        h.line(P0, Pg, WHITE, a, 6, dash=16)
        h.dot(P0, a); h.dot(Pg, a)
        bx, by = min(P1[0] - 60, W - 48 - 150), P1[1] - 130
        h.pill((bx - 150, by - 52, bx + 150, by + 52), fill=WHITE, a=0.95 * a, r=22)
        h.text((bx, by), '150 m', 72, (20, 20, 20), a, anchor='mm')
        h.d.polygon([(bx - 14, by + 50), (bx + 14, by + 50), (bx + 20, by + 76)], fill=(255, 255, 255, int(240 * a)))
    ac = vis(f, O(21, 2), O(22, 0) + 0.2)
    if ac > 0:
        x0, y0 = LEFT, 1130
        h.pill((x0, y0, x0 + 400, y0 + 196), fill=(14, 14, 16), a=0.74 * ac, r=20)
        h.text((x0 + 22, y0 + 34), '俯视对比', 26, (200, 200, 200), ac, anchor='lm', bold=False)
        h.pill((x0 + 20, y0 + 58, x0 + 380, y0 + 102), fill=AMB, a=0.95 * ac, r=10)
        h.text((x0 + 34, y0 + 80), '朱雀大街 宽 150', 28, (40, 26, 10), ac, anchor='lm')
        h.pill((x0 + 20, y0 + 112, x0 + 20 + 252, y0 + 156), fill=GRN, a=0.95 * ac, r=10)
        h.text((x0 + 34, y0 + 134), '足球场 长 105', 28, WHITE, ac, anchor='lm')
        ax = vis(f, O(21, 21))
        if ax > 0:
            h.text((x0 + 22, y0 + 178), '150 ÷ 105 ≈ 1.43 个', 26, AMB, ax, anchor='lm')
    agt = vis(f, O(20, 6))
    if agt > 0:
        gx, gy = pl.fwd(330, 505)
        s = '朱雀门 · 5 门道（勘探推测）' if t < O(22, 0) else '↑ 朱雀门 · 进皇城'
        w = h.tw(s, 26, False) + 30
        tx, ty = gx + 90, gy - 70
        h.d.ellipse((gx - 6, gy - 6, gx + 6, gy + 6), fill=(255, 255, 255, int(255 * agt)))
        h.line((gx, gy), (tx, ty + 21), WHITE, agt * 0.8, 2)
        h.pill((tx, ty - 21, tx + w, ty + 21), fill=(12, 12, 14), a=0.7 * agt)
        h.text((tx + 15, ty), s, 26, WHITE, agt, anchor='lm', bold=False)
    # 22：祭天 / 使节 路线
    a = vis(f, O(22, 0))
    if a > 0:
        y0 = 1150
        h.pill((LEFT, y0, LEFT + 620, y0 + 120), fill=(12, 12, 14), a=0.8 * a, r=18)
        h.text((LEFT + 24, y0 + 36), '↓ 身后：明德门外 圜丘 · 皇帝祭天', 28, AMB, a, anchor='lm')
        a2 = vis(f, O(22, 6))
        if a2 > 0: h.text((LEFT + 24, y0 + 86), '↑ 外国使节 由此进城', 28, DAI, a2, anchor='lm')
    # 23：对面的人 ≈ 蚂蚁（放大镜）
    a = vis(f, O(23, 4))
    if a > 0:
        x, y = pl.fwd(640, 640)
        r = 34
        h.d.ellipse((x - r, y - r, x + r, y + r), outline=WHITE + (int(255 * a),), width=4)
        h.line((x + r * 0.7, y + r * 0.7), (x + r * 1.6, y + r * 1.6), WHITE, a, 6)
        tag(h, x, y - r, '150 m 外 ≈ 一只蚂蚁', vis(f, O(23, 8)), up=100, side=-120)
    P.subtitle(h, f)
    return img, h

# ======================================================================== 两市小地图
def minimap(h, x0, y0, w, a, here='xi'):
    if a <= 0: return
    hh = w * TH_ / TW_
    h.pill((x0 - 10, y0 - 40, x0 + w + 10, y0 + hh + 10), fill=(12, 12, 14), a=0.7 * a, r=14)
    h.text((x0 + w / 2, y0 - 20), '唐长安 · 两市', 22, (220, 220, 220), a, anchor='mm', bold=False)
    h.d.rectangle((x0, y0, x0 + w, y0 + hh), outline=MI + (int(200 * a),), width=2)
    h.d.rectangle((x0 + w * 0.355, y0, x0 + w * 0.645, y0 + hh * 0.385), fill=(120, 110, 100, int(120 * a)))
    for nm, cx in (('东市', 0.82), ('西市', 0.18)):
        on = (nm == '西市') == (here == 'xi') if here else False
        c = (ZHU if nm == '东市' else DAI) if (on or here is None) else (170, 170, 170)
        bx, by = x0 + w * cx, y0 + hh * 0.445
        h.d.rectangle((bx - w * 0.055, by - hh * 0.055, bx + w * 0.055, by + hh * 0.055), fill=c + (int(230 * a),))
        h.text((bx, by + hh * 0.14), nm, 20, WHITE, a, anchor='mm')
        if on:
            r = 10 + 8 * ((h.f % 30) / 30)
            h.d.ellipse((bx - r, by - r, bx + r, by + r), outline=AMB + (int(255 * a * (1 - (h.f % 30) / 30)),), width=3)

# ======================================================================== K 105.8–115.9 s：东市（k10）
def shot_east(f):
    t = f / FPS
    pl = plate('k10')
    lt = t - 105.8
    cam = cam_base(t, 12, 3, z=1.04 + 0.01 * lt, a=0.08 + 0.015 * lt, cx=400, cy=700, sx=2 * lt)
    img, dep = pl.warp(cam)
    sun = pl.fwd(60, 60, 0.0)
    img = P.rays(img, sun, amt=0.2, thr=0.84)
    img = P.dust(img, f, 111, n=110, light=sun, drift=(0.2, -0.15), zoom=cam['z'], col=(1.0, 0.88, 0.65))
    img = P.grade(img, exp=0.02, warm=0.03, contrast=1.05, vign=0.32, f=f)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(24, 8), '全城只有 2 个市场'), (O(25, 0), '东市 · 国货奢侈品'), (O(25, 20), '贵，但不烧心')],
            small='五 · 东市 西市', t_small=O(24, 0), size=96)
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('东市 · 金银铺', 1.0),
                 src='东市近宫城与权贵坊里，多国内上等货；西市多胡商（学界通说）· 画面AI生成示意')
    am = vis(f, O(24, 8))
    here = None if t < O(25, 0) else 'dong'
    minimap(h, W - 48 - 230, 500, 230, am, here=here)
    ptag(h, pl, (340, 760), '金银器', vis(f, O(25, 6)), up=150, side=-90)
    ptag(h, pl, (640, 790), '丝绸 · 织锦', vis(f, O(25, 6) + 0.25), up=230, side=-150, col=ZHU)
    ptag(h, pl, (450, 650), '漆器', vis(f, O(25, 7)), up=110, side=60, col=MI)
    ptag(h, pl, (730, 650), '瓷器', vis(f, O(25, 8)), up=140, side=-60, col=DAI)
    ptag(h, pl, (318, 520), '达官贵人', vis(f, O(25, 9)), up=60, side=150, col=AMB)
    a = vis(f, O(25, 15))
    if a > 0:
        y0 = 1180
        h.pill((LEFT, y0, LEFT + 470, y0 + 110), fill=(12, 12, 14), a=0.8 * a, r=18)
        h.text((LEFT + 26, y0 + 34), '价格', 24, (210, 210, 210), a, anchor='lm', bold=False)
        h.text((LEFT + 110, y0 + 34), '¥¥¥¥', 30, AMB, a, anchor='lm')
        a2 = vis(f, O(25, 21))
        if a2 > 0:
            h.text((LEFT + 26, y0 + 80), '烧心指数', 24, (210, 210, 210), a2, anchor='lm', bold=False)
            h.text((LEFT + 160, y0 + 80), '0 · 不烧心', 30, GRN, a2, anchor='lm')
    P.subtitle(h, f)
    return img, h

# ======================================================================== L 115.9–128.4 s：西市（k3）
def shot_market(f):
    t = f / FPS
    pl = plate('k3')
    lt = t - 116.3
    sx, sy = shake(t, 4, 3)
    cam = dict(z=1.02 + 0.006 * lt, a=0.06 + 0.02 * lt, cx=384, cy=700, sx=sx * 2 + 3 * lt, sy=sy * 2, rot=0.4 * math.sin(t * 1.3), arm_dx=sx * 0.5, arm_dy=sy * 0.5 + 4 * math.sin(t * 1.2), arm_rot=0.6 * math.sin(t * 1.1))
    img, dep = pl.warp(cam)
    sun = pl.fwd(420, 250, 0.0)
    img = P.rays(img, sun, amt=0.22, thr=0.84)
    img = P.dust(img, f, 31, n=170, light=sun, drift=(0.15, -0.25), zoom=cam['z'], col=(1.0, 0.85, 0.6), strength=1.2)
    late = seg(t, O(27, 6), O(27, 13) + 0.5)        # 「太阳落山前就收摊」：天色转暮
    img = img * np.array([1.0, 1.0 - 0.10 * late, 1.0 - 0.22 * late], np.float32)
    img = P.grade(img, exp=-0.12 * late, warm=0.02 + 0.04 * late, contrast=1.05, vign=0.32 + 0.08 * late, f=f)
    h = P.HUD(f)
    h.topband()
    bigcard(h, f, [(O(26, 0), '西市 · 万国超市'), (O(27, 0), '中午开市 · 日落收摊')], small='五 · 东市 西市', t_small=0.0, size=96)
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('西市 · 胡商街', 1.0),
                 src=('东罗马＝拜占庭 · 西市多胡商（大唐西市博物馆资料）· 画面AI生成示意' if t < O(27, 0) else
                      '「凡市，以日午击鼓三百声而众以会；日入前七刻，击钲三百声而众以散」——《唐六典》'))
    minimap(h, W - 48 - 230, 500, 230, 1.0)
    ptag(h, pl, (90, 860), '波斯地毯', vis(f, O(26, 7)), up=150, side=60)
    ptag(h, pl, (388, 760), '东罗马玻璃', vis(f, O(26, 12)), up=150, col=DAI)
    ptag(h, pl, (650, 840), '印度香料', vis(f, O(26, 18)), up=250, side=-200)
    ptag(h, pl, (472, 625), '胡商', vis(f, O(26, 28)), up=120, side=-40)
    a = vis(f, O(27, 0))
    if a > 0:
        y0 = 1160
        h.pill((LEFT, y0, LEFT + 560, y0 + 130), fill=(12, 12, 14), a=0.82 * a, r=18)
        h.text((LEFT + 26, y0 + 38), '☀ 午时 · 击鼓三百声 · 开市', 28, AMB, a, anchor='lm')
        a2 = vis(f, O(27, 6))
        if a2 > 0: h.text((LEFT + 26, y0 + 92), '◐ 日落前 · 击钲三百声 · 收摊', 28, DAI, a2, anchor='lm')
    P.subtitle(h, f)
    return img, h

# ======================================================================== M 128.4–141.5 s：回到图纸（k5）+ 东亚模板
def shot_reprise(f):
    t = f / FPS
    pl = plate('k5')
    lt = t - 128.35
    cam = cam_base(t, 13, 3, z=1.30 - 0.004 * lt, a=0.16, cx=392, cy=lerp(820, 760, seg(t, 135.8, 138.5)))
    full = dict(outer=1, ns=1, ew=1, zq=1, gongl=1, gong=1, huang=1, shi=1)
    full['fang'] = 0.6 * vis(f, O(28, 26), fade=8)
    full['glow'] = 0.0
    for tg in (O(28, 14), O(28, 20)):
        if 0 <= t - tg < 0.8: full['glow'] = max(full['glow'], 1 - (t - tg) / 0.8)
    cam['paint'] = paint_plan(pl, full)
    img, dep = pl.warp(cam)
    sun = pl.fwd(720, 150, 0.0)
    img = P.mist(img, dep, f, amt=0.10)
    img = P.rays(img, sun, amt=0.24, thr=0.84)
    img = P.dust(img, f, 121, n=120, light=sun, zoom=cam['z'])
    img = P.grade(img, exp=0.0, warm=0.06, contrast=1.05, vign=0.34, f=f)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(28, 0), '长安不是一座城'), (O(28, 9), '是一张图纸'), (O(29, 8), '东亚都城的模板')],
            small='六 · 一张图纸', t_small=O(28, 0))
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('回到龙首原 · 图纸前', 1.0),
                 src='日本平城京（奈良，710）、平安京（京都，794）仿长安规划 · 平面为示意' if t >= O(29, 0) else
                 '唐长安平面示意（据考古实测）· 画面AI生成示意')
    # 三句排比 chip
    xs = LEFT
    for k, (ci, s, col) in enumerate(((14, '画出来的棋盘', AMB), (20, '量出来的大街', MI), (26, '管出来的百万人', ZHU))):
        a = vis(f, O(28, ci), O(29, 0) + 0.2)
        if a > 0:
            xe = chip(h, LEFT, 580 + k * 74, s, a, col=col, sz=30)
    # 大街测量 chip
    a = vis(f, O(28, 20), O(29, 0) + 0.2)
    if a > 0:
        p = m2s(pl, 4860, 6200)
        tag(h, p[0], p[1], '朱雀大街 150 m', a, up=120, side=160)
    # 东亚都城同比例对比
    a = vis(f, O(29, 8))
    if a > 0:
        x0, y0 = LEFT, 600
        h.pill((x0, y0, x0 + 840, y0 + 300), fill=(12, 12, 14), a=0.82 * a, r=20)
        h.text((x0 + 24, y0 + 32), '同比例 · 都城平面', 24, (210, 210, 210), a, anchor='lm', bold=False)
        s = 230 / TW_
        def city(cx, w, hgt, name, sub, col, aa):
            if aa <= 0: return
            bx, by = cx - w * s / 2, y0 + 70
            fc = tuple(int(12 + (c_ - 12) * 0.25) for c_ in col)
            h.d.rectangle((bx, by, bx + w * s, by + hgt * s), outline=col + (int(255 * aa),), width=3, fill=fc + (int(235 * aa),))
            h.line((cx, by), (cx, by + hgt * s), col, aa, 3)
            h.text((cx, y0 + 258), name, 26, col, aa, anchor='mm')
            h.text((cx, y0 + 288), sub, 20, (200, 200, 200), aa, anchor='mm', bold=False)
        city(x0 + 160, TW_, TH_, '长安', '唐 · 约9.7×8.7 km', AMB, a)
        city(x0 + 450, 4300, 4800, '平城京 · 奈良', '710 年', DAI, vis(f, O(29, 18)))
        city(x0 + 690, 4500, 5200, '平安京 · 京都', '794 年', ZHU, vis(f, O(29, 20)))
    P.subtitle(h, f)
    return img, h

# ======================================================================== N 141.5–147.8 s：宵禁关门 + 站队（k4）
def shot_curfew(f):
    t = f / FPS
    pl = plate('k4')
    lt = t - 141.8
    sx, sy = shake(t, 4, 4)
    cam = dict(z=1.0 + 0.008 * lt, a=0.05 + 0.03 * lt, cx=400, cy=700, sx=sx * 2, sy=sy * 2, rot=0.3 * math.sin(t), arm_dx=sx * 0.5, arm_dy=sy * 0.5, arm_rot=0.5 * math.sin(t * 1.3))
    img, dep = pl.warp(cam)
    sun = pl.fwd(410, 560, 0.0)
    img = P.rays(img, sun, amt=0.3, thr=0.8)
    img = P.dust(img, f, 41, n=120, light=sun, zoom=cam['z'], col=(1.0, 0.7, 0.45))
    img = P.grade(img, exp=-0.05, warm=0.05, contrast=1.08, vign=0.42, f=f)
    pulse = 0.03 * max(0, 1 - ((t * 2) % 1) * 4)
    img = np.clip(img * (1 + pulse), 0, 1)
    h = P.HUD(f)
    h.topband()
    a = vis(f, O(30, 10))
    if a > 0:
        h.text((W / 2, 196), '如果穿越回长安一天', 34, AMB, a, anchor='mm')
        h.text((W / 2, 290), '你住哪边？', 100, WHITE, a, anchor='mm', glow=6)
    P.hud_common(h, f, date=('盛唐', 0.0), loc=('长安 · 坊门内', 1.0),
                 src='「日暮，鼓八百声而门闭」——《新唐书·百官志》· 画面AI生成示意')
    y = 590
    h.pill((LEFT, y, LEFT + 360, y + 112), fill=(12, 12, 14), a=0.75, r=18)
    h.text((LEFT + 22, y + 32), '主线任务', 24, (200, 200, 200), 1, anchor='lm', bold=False)
    h.text((LEFT + 22, y + 76), '活过今晚的宵禁', 34, WHITE, 1, anchor='lm')
    h.text((LEFT + 330, y + 76), '✓', 40, GRN, 1, anchor='rm')
    ae, ax = vis(f, O(30, 13)), vis(f, O(30, 18))
    for i, (s, aa, c) in enumerate((('住东市边', ae, ZHU), ('住西市边', ax, DAI))):
        if aa <= 0: continue
        x0 = 60 + i * 420; y0 = 1196
        h.pill((x0, y0, x0 + 380, y0 + 104), fill=c, a=0.92 * aa, r=52)
        h.text((x0 + 190, y0 + 52), s, 44, WHITE if i == 0 else (12, 30, 38), aa, anchor='mm')
    if ae > 0 and ax > 0:
        h.text((460, 1248), 'VS', 34, WHITE, min(ae, ax), anchor='mm', stroke=3, scol=(0, 0, 0))
    a = vis(f, O(31, 0))
    if a > 0:
        chip(h, W / 2 - 40, 1100, '评论区站队 ↓', a, col=AMB, sz=32, anchor='c')
    P.subtitle(h, f)
    return img, h

# ======================================================================== O 147.8–156.2 s：下集预告 大运河（k11）
def shot_canal(f):
    t = f / FPS
    pl = plate('k11')
    lt = t - 147.77
    cam = cam_base(t, 14, 3, z=1.06 + 0.02 * lt, a=0.12 + 0.03 * lt, cx=395, cy=560)
    img, dep = pl.warp(cam)
    sun = pl.fwd(720, 120, 0.0)
    img = P.mist(img, dep, f, amt=0.12, col=(0.98, 0.8, 0.6))
    img = P.rays(img, sun, amt=0.3, thr=0.82)
    img = P.dust(img, f, 131, n=100, light=sun, zoom=cam['z'], col=(1.0, 0.75, 0.5))
    img = P.grade(img, exp=0.0, warm=0.05, contrast=1.06, vign=0.36, f=f)
    end = 156.233
    if t > end - 0.5: img = img * (1 - 0.6 * (t - (end - 0.5)) / 0.5)
    h = P.HUD(f); h.topband()
    bigcard(h, f, [(O(32, 12), '大运河')], small='下集预告', t_small=O(32, 0), size=120)
    P.hud_common(h, f, date=('下集 · 公元605年', O(32, 0)) if t >= O(32, 0) else ('盛唐', 0.0), loc=('通济渠畔（下集）', 1.0),
                 src='下集：隋大运河 · 通济渠605年开凿 · 画面AI生成示意')
    ptag(h, pl, (390, 400), '隋炀帝龙舟（示意）', vis(f, O(32, 4)), up=130, side=0)
    a = vis(f, O(32, 21))
    if a > 0:
        chip(h, LEFT, 1180, '一条河 · 把南北缝在一起', a, col=AMB, sz=32)
    a = vis(f, O(32, 25))
    if a > 0:
        chip(h, LEFT, 1260, '看到这儿的，下集接着穿越 ▶', a, col=MI, sz=28)
    P.subtitle(h, f)
    return img, h

SHOTS = {'open': shot_open, 'plan': shot_plan, 'wall': shot_wall, 'crowd': shot_crowd, 'grid': shot_grid,
         'gate': shot_gate, 'night': shot_night, 'go': shot_go, 'zhuque': shot_zhuque, 'east': shot_east,
         'market': shot_market, 'reprise': shot_reprise, 'curfew': shot_curfew, 'canal': shot_canal}

NF = 4687
_cut = [('open', 0.0), ('plan', 9.40), ('wall', 34.10), ('crowd', 51.12), ('grid', 60.80), ('gate', 66.70),
        ('night', 72.97), ('go', 80.62), ('zhuque', 88.82), ('east', 105.80), ('market', 115.90),
        ('reprise', 128.35), ('curfew', 141.54), ('canal', 147.77)]
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
