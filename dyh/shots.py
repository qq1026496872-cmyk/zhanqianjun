# S2E02 大运河 C 版整片镜头表（第一人称穿越视角）
# 镜头原则（用户 2026-12-13）：镜头要稳、运动要顺；只允许缓慢推进 + 0.2–0.45 Hz 的呼吸式漂移，
# 漂移整体平移（不走深度视差，避免近远景各抖各的），手臂层与场景同步；转场为 8 帧溶解。
import math
import numpy as np, cv2
import pov as P
from pov import W, H, FPS, ZHU, AMB, MI, DAI, GRN, LEFT, vis, fr, ease, shake

WHITE = (255, 255, 255)
NF = int(round(143.229 * FPS))
_plates = {}
def plate(n):
    if n not in _plates: _plates[n] = P.Plate(n)
    return _plates[n]

def lerp(a, b, u): return a + (b - a) * u

# ------------------------------------------------------------ 镜头运动（唯一入口）
def cam(t, t0, t1, seed, z0=1.0, z1=1.06, a0=0.03, a1=0.08, cx=384, cy=700, dx=0.0, dy=0.0, sway=3.0, walk=0.0):
    """t0..t1 镜头时长内：缓慢推进（ease 曲线，首尾无突变），dx/dy 为全程缓慢平移(px)，
    sway 为低频漂移幅度；walk>0 时加 0.9 Hz 的轻微行走起伏（幅度 walk px，竖直为主）。"""
    u = (t - t0) / max(1e-6, t1 - t0)
    ue = 0.5 - 0.5 * math.cos(math.pi * min(1, max(0, u)))      # 余弦缓动：速度连续
    sx, sy = shake(t, sway, seed)
    by = walk * math.sin(2 * math.pi * 0.9 * t); bx = 0.4 * walk * math.sin(2 * math.pi * 0.45 * t)
    z = lerp(z0, z1, ue)
    ox = sx + bx + dx * ue; oy = sy + by + dy * ue
    return dict(z=z, a=lerp(a0, a1, ue), cx=cx, cy=cy, sx=0.0, sy=0.0, ox=ox, oy=oy,
                rot=0.15 * math.sin(2 * math.pi * 0.11 * t + seed),
                arm_dx=ox, arm_dy=oy + 0.6 * by * 0, arm_rot=0.15 * math.sin(2 * math.pi * 0.11 * t + seed),
                arm_s=1.0 + 0.5 * (z - 1.0))

def bigcard(h, f, items, small=None, t_small=None, size=96):
    if small:
        a = vis(f, t_small if t_small is not None else 0.0)
        if a > 0: h.text((W / 2, 196), small, 34, AMB, a, anchor='mm')
    cur = None
    for t_on, s in items:
        if f >= fr(t_on): cur = (t_on, s)
    if cur:
        t_on, s = cur; a = vis(f, t_on)
        sz = size
        while sz > 56 and h.tw(s, sz) > 980: sz -= 4
        h.text((W / 2, 290), s, sz, WHITE, a, anchor='mm', glow=6)

def missioncard(h, big, small='主线任务'):
    h.pill((W / 2 - 92, 176, W / 2 + 92, 222), fill=AMB, a=1)
    h.text((W / 2, 199), small, 28, (30, 22, 12), 1, anchor='mm')
    sz = 92
    while h.tw(big, sz) > 960: sz -= 2
    h.text((W / 2, 292), big, sz, WHITE, 1, anchor='mm', glow=6)

def panel(h, x, y, big, small, a, col=AMB):
    if a <= 0: return
    w = max(h.tw(big, 56), h.tw(small, 26, False)) + 56
    x = min(x, 930 - w)
    h.pill((x, y, x + w, y + 130), a=0.72 * a, r=18, outline=col, ow=2)
    h.text((x + 28, y + 50), big, 56, col, a, anchor='lm'); h.text((x + 28, y + 102), small, 26, MI, 0.9 * a, anchor='lm', bold=False)

def chip(h, x, y, s, a, col=AMB, sz=30, fill=(12, 12, 14)):
    if a <= 0: return x
    w = h.tw(s, sz) + 44
    h.pill((x, y, x + w, y + sz + 26), fill=fill, a=0.75 * a, outline=col, ow=2)
    h.text((x + 22, y + (sz + 26) / 2), s, sz, col, a, anchor='lm')
    return x + w

def tag(h, x, y, s, a, up=120, col=AMB, side=0, sz=30):
    if a <= 0: return
    tx, ty = x + side, y - up
    w = h.tw(s, sz) + 40
    tx = min(max(tx, LEFT + w / 2), 930 - w / 2)
    h.d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=WHITE + (int(255 * a),), outline=col + (int(255 * a),), width=4)
    h.line((x, y), (tx, ty + 24), WHITE, a * 0.85, 3)
    h.pill((tx - w / 2, ty - 25, tx + w / 2, ty + 25), fill=(14, 12, 10), a=0.8 * a, outline=col, ow=2)
    h.text((tx, ty), s, sz, col, a, anchor='mm')

def path(h, pl, pts, k, col, a, w=7, glow=True):
    """沿 768 坐标折线 pts 画出前 k(0..1) 比例（跟随场景）"""
    if a <= 0 or k <= 0: return
    q = [pl.fwd(x, y, 0.5) for x, y in pts]
    L = [math.hypot(q[i + 1][0] - q[i][0], q[i + 1][1] - q[i][1]) for i in range(len(q) - 1)]
    tot = sum(L); rem = tot * min(1, k)
    seg = [q[0]]
    for i, l in enumerate(L):
        if rem <= 0: break
        u = min(1, rem / max(l, 1e-6))
        seg.append((q[i][0] + (q[i + 1][0] - q[i][0]) * u, q[i][1] + (q[i + 1][1] - q[i][1]) * u)); rem -= l
    for i in range(len(seg) - 1):
        if glow: h.line(seg[i], seg[i + 1], col, a * 0.35, w + 8)
        h.line(seg[i], seg[i + 1], col, a, w)

def place(h, pl, x, y, s, a, col=MI, sz=30, dx=16, dy=0, anchor='lm'):
    if a <= 0: return
    p = pl.fwd(x, y, 0.5)
    h.d.ellipse((p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8), fill=ZHU + (int(255 * a),), outline=WHITE + (int(255 * a),), width=2)
    h.text((p[0] + dx, p[1] + dy), s, sz, (40, 26, 16), a, anchor=anchor, bold=True)

def prog(t, t0, t1): return ease((t - t0) / max(1e-6, t1 - t0))

def finish(img, f, warm=0.03, exp=0.0, vign=0.32, contrast=1.04, light=None, dust_n=0, seed=1, zoom=1.0, dcol=(1.0, 0.9, 0.7)):
    if dust_n:
        img = P.dust(img, f, seed, n=dust_n, light=light or (540, 600), drift=(0.08, -0.06), zoom=zoom, col=dcol, strength=0.7)
    return P.grade(img, exp=exp, warm=warm, contrast=contrast, vign=vign, f=f, grain=0.015)

def hud(f, date, loc, src='画面为AI生成示意'):
    h = P.HUD(f); h.topband()
    P.hud_common(h, f, date=date, loc=loc, src=src)
    return h

# ------------------------------------------------------------ 镜头
def s_open(f):                       # 0.0 – 7.3  洛阳城头 · 通济渠起点（关键帧1）
    t = f / FPS; pl = plate('k1')
    c = cam(t, 0.0, 7.3, 1, z0=1.0, z1=1.07, a0=0.03, a1=0.09, cx=384, cy=640, sway=2.5)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(384, 470, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.86)
    img = finish(img, f, light=sun, dust_n=70, seed=11, zoom=c['z'])
    h = hud(f, ('公元605年', 0.0), ('洛阳城头 · 通济渠起点', 1.0))
    missioncard(h, '一条河，缝起南北')
    a = vis(f, 5.47)
    if a > 0:
        y = 1000
        h.text((LEFT, y - 40), '五水 · 一线贯通', 28, AMB, a, anchor='lm')
        for i, (nm, col) in enumerate([('海河', DAI), ('黄河', AMB), ('淮河', MI), ('长江', DAI), ('钱塘江', GRN)]):
            ai = vis(f, 5.47 + 0.12 * i)
            chip(h, LEFT, y + i * 62, nm, ai, col=col, sz=28)
    P.subtitle(h, f); return img, h

def s_throne(f):                     # 7.3 – 14.9  空大殿：十四年 vs 一千四百年
    t = f / FPS; pl = plate('a')
    c = cam(t, 7.3, 14.9, 2, z0=1.0, z1=1.06, cx=384, cy=640, sway=2.0)
    img, dep = pl.warp(c)
    lamp = pl.fwd(330, 600, 0.0)
    img = P.rays(img, lamp, amt=0.12, thr=0.88)
    img = finish(img, f, warm=0.04, exp=-0.02, light=lamp, dust_n=60, seed=12, zoom=c['z'])
    h = hud(f, ('隋 · 洛阳', 0.0), ('东都 · 空荡的大殿', 1.0), src='隋炀帝604年即位，618年身亡 · 画面AI生成示意')
    bigcard(h, f, [(7.6, '挖河的人'), (8.47, '当了十四年皇帝'), (10.21, '隋朝就亡了'), (12.14, '这条河，用了一千四百多年')], small='序', t_small=7.3)
    panel(h, 930, 980, '14 年', '隋炀帝在位', vis(f, 8.47), col=ZHU)
    panel(h, 930, 1130, '1400+ 年', '大运河至今在用', vis(f, 12.14), col=AMB)
    P.subtitle(h, f); return img, h

# 羊皮纸地图（b 底图，768 坐标）：纸面约 x 30–740, y 210–1190
MAP = dict(北京=(430, 420), 洛阳=(170, 600), 淮河口=(400, 700), 扬州=(470, 765), 镇江=(485, 778), 杭州=(610, 835))
RIV = [('海河', [(330, 440), (430, 425), (540, 440), (650, 425)], DAI),
       ('黄河', [(70, 545), (170, 575), (290, 560), (420, 540), (650, 505)], AMB),
       ('淮河', [(200, 705), (300, 712), (400, 700), (650, 685)], MI),
       ('长江', [(90, 790), (250, 772), (380, 776), (485, 778), (700, 760)], DAI),
       ('钱塘江', [(560, 860), (640, 846), (720, 830)], GRN)]
TONGJI = [MAP['洛阳'], (250, 640), (330, 680), MAP['淮河口']]
YONGJI = [MAP['洛阳'], (220, 530), (320, 470), MAP['北京']]
HANGOU = [MAP['淮河口'], (440, 735), MAP['扬州']]
JIANGNAN = [MAP['镇江'], (550, 805), MAP['杭州']]

def s_map1(f):                       # 14.9 – 23.2  公元605年：洛阳 → 淮河（通济渠）
    t = f / FPS; pl = plate('b')
    c = cam(t, 14.9, 23.2, 3, z0=1.0, z1=1.05, a0=0.02, a1=0.04, cx=384, cy=700, sway=1.6)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('公元605年', 0.0), ('东都 · 案头舆图', 1.0), src='通济渠：自洛阳西苑引谷、洛水达于河，自板渚引河通于淮 · 画面AI生成示意')
    bigcard(h, f, [(15.17, '公元605年'), (16.48, '隋炀帝下令挖河'), (18.64, '从洛阳出发'), (21.47, '这段叫 通济渠')], small='一 · 通济渠', t_small=14.9)
    place(h, pl, *MAP['洛阳'], '洛阳', vis(f, 18.64))
    path(h, pl, TONGJI, prog(t, 19.71, 21.2), ZHU, vis(f, 19.71), w=8)
    place(h, pl, *MAP['淮河口'], '淮河', vis(f, 21.0))
    a = vis(f, 21.47)
    if a > 0:
        p = pl.fwd(260, 645, 0.5); tag(h, p[0], p[1], '通济渠', a, up=110, side=-40)
    P.subtitle(h, f); return img, h

def s_dig(f, t0=23.2, t1=26.0, late=False):   # 通济渠工地（关键帧2）
    t = f / FPS; pl = plate('k2')
    c = cam(t, t0, t1, 4, z0=1.0 if not late else 1.03, z1=1.05 if not late else 1.08, cx=384, cy=640, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.07)
    img = finish(img, f, light=pl.fwd(384, 420, 0.0), dust_n=90, seed=13, zoom=c['z'])
    h = hud(f, ('公元605年', 0.0), ('通济渠 · 洛阳→淮河' if not late else '通济渠 · 工地', 1.0),
            src='通济渠征发河南、淮北诸郡民前后百余万（《隋书·炀帝纪》）· 画面AI生成示意')
    if not late:
        bigcard(h, f, [(t0, '五个月，挖通一千公里')], small='一 · 通济渠', t_small=t0)
        panel(h, 930, 1000, '≈1000 公里', '通济渠 · 五个月挖通', vis(f, 24.28))
    else:
        bigcard(h, f, [(77.05, '光通济渠一段'), (78.2, '征了上百万民夫')], small='四 · 代价', t_small=t0)
        panel(h, 930, 1000, '100万+', '通济渠 · 征发民夫', vis(f, 78.2), col=ZHU)
    P.subtitle(h, f); return img, h

def s_dig2(f): return s_dig(f, 76.4, 79.4, True)

def s_boat(f):                       # 26.0 – 31.7  同年秋，龙舟南下扬州
    t = f / FPS; pl = plate('c')
    c = cam(t, 26.0, 31.7, 5, z0=1.0, z1=1.06, cx=384, cy=620, dy=-10, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(384, 150, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, warm=0.04, light=sun, dust_n=60, seed=14, zoom=c['z'])
    h = hud(f, ('公元605年 · 秋', 0.0), ('通济渠 · 南下扬州', 1.0), src='《资治通鉴》：龙舟四重，高四十五尺，长二百尺 · 画面AI生成示意')
    bigcard(h, f, [(26.1, '同年秋天'), (26.9, '坐两百尺大龙舟'), (29.52, '顺流南下 到扬州')], small='一 · 通济渠', t_small=26.0)
    a = vis(f, 27.4)
    if a > 0:
        p = pl.fwd(250, 560, None); tag(h, p[0], p[1], '龙舟 · 长二百尺', a, up=150, side=-40)
    P.subtitle(h, f); return img, h

def s_granary(f):                    # 31.7 – 41.0  南粮北运不了
    t = f / FPS; pl = plate('d')
    c = cam(t, 31.7, 41.0, 6, z0=1.0, z1=1.06, cx=384, cy=560, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10)
    sun = pl.fwd(470, 150, 0.0)
    img = P.rays(img, sun, amt=0.18, thr=0.85)
    img = finish(img, f, warm=0.04, light=sun, dust_n=80, seed=15, zoom=c['z'])
    h = hud(f, ('隋初', 0.0), ('江南粮仓 · 水路不通', 1.0))
    bigcard(h, f, [(32.3, '为什么急着挖？'), (33.96, '南方的粮，运不到北方'), (38.97, '南北就是两个国家')], small='二 · 为什么急', t_small=31.7)
    x = chip(h, LEFT, 1000, '粮食', vis(f, 33.96), col=GRN)
    chip(h, x + 14, 1000, '布匹', vis(f, 34.9), col=GRN)
    chip(h, LEFT, 1072, '× 运不到都城和边关', vis(f, 35.67), col=ZHU)
    P.subtitle(h, f); return img, h

def s_barge(f, t0=41.0, t1=47.4, late=False):   # 粮船（关键帧3）
    t = f / FPS; pl = plate('k3')
    c = cam(t, t0, t1, 7, z0=1.0 if not late else 1.02, z1=1.05 if not late else 1.07, cx=384, cy=600, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(384, 200, 0.0)
    img = P.rays(img, sun, amt=0.15, thr=0.86)
    img = finish(img, f, warm=0.04, light=sun, dust_n=70, seed=16, zoom=c['z'])
    if not late:
        h = hud(f, ('隋', 0.0), ('运河粮船', 1.0))
        bigcard(h, f, [(41.19, '古代的快递专线'), (45.53, '一个帝国的饭碗')], small='二 · 为什么急', t_small=t0)
        chip(h, LEFT, 1000, '× 包裹', vis(f, 43.83), col=ZHU)
        chip(h, LEFT, 1072, '✓ 饭碗：粮 · 兵', vis(f, 45.53), col=GRN)
    else:
        h = hud(f, ('盛唐', 0.0), ('运河粮船 · 进京路上', 1.0))
        bigcard(h, f, [(88.65, '好处，唐朝全占了'), (90.94, '每年上百万石进京')], small='四 · 河的好处', t_small=t0)
        panel(h, 930, 1000, '上百万石/年', '盛唐 · 粮食顺河进京', vis(f, 90.94))
    P.subtitle(h, f); return img, h

def s_barge2(f): return s_barge(f, 88.4, 94.6, True)

def s_north(f):                      # 47.4 – 57.0  608 永济渠北上涿郡
    t = f / FPS; pl = plate('e')
    c = cam(t, 47.4, 57.0, 8, z0=1.0, z1=1.07, cx=384, cy=560, sway=2.0, walk=1.5)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10, col=(0.86, 0.9, 0.95))
    img = finish(img, f, warm=-0.01, contrast=1.05)
    h = hud(f, ('公元608年', 0.0), ('永济渠 · 北上涿郡', 1.0), src='永济渠：引沁水南达于河，北通涿郡（《隋书·炀帝纪》）· 画面AI生成示意')
    bigcard(h, f, [(47.95, '608年 · 永济渠'), (50.85, '一直挖到涿郡'), (52.22, '今天的北京边上'), (54.1, '往东北边关 运粮运兵')], small='三 · 五水连一线', t_small=47.4)
    a = vis(f, 54.6)
    if a > 0:
        p = pl.fwd(600, 700, None); tag(h, p[0], p[1], '粮船 · 兵', a, up=140, side=60, col=DAI)
    P.subtitle(h, f); return img, h

def s_south(f):                      # 57.0 – 61.6  610 江南河
    t = f / FPS; pl = plate('f')
    c = cam(t, 57.0, 61.6, 9, z0=1.0, z1=1.05, cx=384, cy=560, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10)
    img = finish(img, f, warm=0.02)
    h = hud(f, ('公元610年', 0.0), ('江南河 · 京口→余杭', 1.0), src='江南河：自京口至余杭，八百余里（《资治通鉴》）· 画面AI生成示意')
    bigcard(h, f, [(57.18, '610年 · 江南河'), (59.89, '镇江 → 杭州')], small='三 · 五水连一线', t_small=57.0)
    P.subtitle(h, f); return img, h

def s_map2(f):                       # 61.6 – 76.4  全图：五水一线，北京到杭州
    t = f / FPS; pl = plate('b')
    c = cam(t, 61.6, 76.4, 10, z0=1.0, z1=1.10, a0=0.02, a1=0.05, cx=420, cy=700, sway=1.6)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('隋 · 大业六年', 0.0), ('全图 · 北京→杭州', 1.0), src='隋运河以洛阳为中心，北抵涿郡，南达余杭 · 画面AI生成示意')
    bigcard(h, f, [(61.93, '到这一步'), (62.89, '五条水系 连成一条线'), (68.62, '北到北京'), (70.64, '南到杭州'), (73.01, '全长两千七百多公里')], small='三 · 五水连一线', t_small=61.6)
    t_r = [64.74, 65.5, 66.2, 66.9, 67.4]
    for (nm, pts, col), tr in zip(RIV, t_r):
        a = vis(f, tr)
        path(h, pl, pts, prog(t, tr, tr + 0.6), col, a * 0.85, w=5, glow=False)
        if a > 0:
            p = pl.fwd(*pts[-1], 0.5); h.text((min(p[0] + 10, 900), p[1] - 26), nm, 28, (40, 26, 16), a, anchor='lm')
    k1 = prog(t, 68.62, 70.36); k2 = prog(t, 70.64, 72.36)
    path(h, pl, YONGJI[::-1], k1, ZHU, vis(f, 68.62), w=8)
    path(h, pl, TONGJI + HANGOU[1:], k2, ZHU, vis(f, 70.64), w=8)
    path(h, pl, JIANGNAN, prog(t, 71.6, 72.36), ZHU, vis(f, 71.6), w=8)
    place(h, pl, *MAP['北京'], '涿郡（北京）', vis(f, 68.62))
    place(h, pl, *MAP['洛阳'], '洛阳', vis(f, 68.62))
    place(h, pl, *MAP['杭州'], '余杭（杭州）', vis(f, 70.64))
    panel(h, LEFT, 1150, '2700+ 公里', '隋运河 · 全长', vis(f, 73.01))
    P.subtitle(h, f); return img, h

def s_fall(f):                       # 79.4 – 88.4  隋亡 · 诗
    t = f / FPS; pl = plate('a')
    c = cam(t, 79.4, 88.4, 11, z0=1.06, z1=1.0, cx=384, cy=640, sway=1.8)   # 缓慢后拉
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.02, exp=-0.08, vign=0.42)
    h = hud(f, ('公元618年 · 隋亡', 0.0), ('东都 · 空荡的大殿', 1.0), src='皮日休《汴河怀古》 · 画面AI生成示意')
    bigcard(h, f, [(79.56, '隋朝亡了'), (81.3, '尽道隋亡为此河'), (83.42, '至今千里赖通波'), (85.7, '隋朝是为这条河亡的？')], small='四 · 代价', t_small=79.4)
    a = vis(f, 81.3)
    if a > 0:
        x0 = 140; y0 = 960
        h.pill((x0 - 60, y0 - 30, x0 + 60, y0 + 420), fill=(18, 12, 8), a=0.65 * a, r=20, outline=AMB, ow=2)
        for i, ch in enumerate('尽道隋亡为此河'):
            h.text((x0 + 20, y0 + 30 + i * 52), ch, 40, MI, a, anchor='mm')
        a2 = vis(f, 83.42)
        for i, ch in enumerate('至今千里赖通波'):
            h.text((x0 - 26, y0 + 30 + i * 52), ch, 40, AMB, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_yangzhou(f):                   # 94.6 – 98.1  扬一益二
    t = f / FPS; pl = plate('h')
    c = cam(t, 94.6, 98.1, 12, z0=1.0, z1=1.05, cx=384, cy=640, sway=2.0)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.02, light=pl.fwd(150, 640, 0.0), dust_n=50, seed=17, zoom=c['z'], dcol=(1.0, 0.75, 0.45))
    h = hud(f, ('盛唐 · 夜', 0.0), ('扬州 · 运河夜市', 1.0), src='唐时谚「扬一益二」：天下之盛，扬为一而益次之（洪迈《容斋随笔》）· 画面AI生成示意')
    bigcard(h, f, [(94.6, '扬州靠着河'), (96.16, '扬一益二')], small='四 · 河的好处', t_small=94.6)
    chip(h, LEFT, 1000, '一 扬州', vis(f, 96.16), col=AMB, sz=34)
    chip(h, LEFT, 1080, '二 益州（成都）', vis(f, 96.6), col=MI, sz=30)
    P.subtitle(h, f); return img, h

# 手卷（g 底图）：卷面约 x 110–530, y 690–990
def s_scroll(f):                     # 98.1 – 108.0  元朝改直 · 1794 公里
    t = f / FPS; pl = plate('g')
    c = cam(t, 98.1, 108.0, 13, z0=1.0, z1=1.06, cx=384, cy=760, sway=1.6)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, light=pl.fwd(384, 250, 0.0), dust_n=40, seed=18, zoom=c['z'])
    h = hud(f, ('元', 0.0), ('京杭大运河 · 北京→杭州', 1.0), src='京杭大运河全长约1794公里 · 画面AI生成示意')
    bigcard(h, f, [(98.63, '元朝把河改直'), (101.63, '一千七百九十四公里'), (103.62, '京杭大运河'), (105.68, '世界最长的人工运河')], small='五 · 京杭大运河', t_small=98.1)
    BJ, LY, HZ = (170, 760), (290, 900), (480, 900)
    path(h, pl, [BJ, LY, HZ], 1.0, (150, 120, 90), vis(f, 98.63) * 0.7, w=4, glow=False)
    path(h, pl, [BJ, (330, 830), HZ], prog(t, 100.65, 103.39), ZHU, vis(f, 100.65), w=7)
    place(h, pl, *BJ, '北京', vis(f, 100.65), sz=26)
    place(h, pl, *HZ, '杭州', vis(f, 101.63), sz=26, dx=-16, anchor='rm')
    a = vis(f, 98.63)
    if a > 0:
        p = pl.fwd(290, 900, 0.5); h.text((p[0], p[1] + 30), '隋 · 绕道洛阳', 24, (90, 70, 50), a * 0.9, anchor='mm', bold=False)
    panel(h, 930, 1130, '1794 公里', '京杭大运河 · 世界最长', vis(f, 101.63))
    P.subtitle(h, f); return img, h

def s_today(f, t0=108.0, t1=116.8, late=False):   # 今天 · 江南段（关键帧4）
    t = f / FPS; pl = plate('k4')
    c = cam(t, t0, t1, 14, z0=1.0 if not late else 1.03, z1=1.05 if not late else 1.07, cx=384, cy=620, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.07)
    sun = pl.fwd(384, 150, 0.0)
    img = P.rays(img, sun, amt=0.12, thr=0.87)
    img = finish(img, f, warm=0.03, light=sun, dust_n=40, seed=19, zoom=c['z'])
    h = hud(f, ('今天', 0.0), ('京杭大运河 · 江南段', 1.0), src='2014年6月22日列入世界遗产名录 · 2022年京杭大运河实现全线水流贯通')
    if not late:
        bigcard(h, f, [(108.16, '2014 · 世界遗产'), (111.29, '一千四百多年过去'), (112.85, '全线又通了水'), (114.48, '南段还跑着货船')], small='五 · 京杭大运河', t_small=t0)
        panel(h, LEFT, 1080, '1794 公里', '京杭大运河 · 世界最长', 1.0 if f >= fr(t0) else 0)
        chip(h, LEFT, 1230, '2014 · 世界遗产', vis(f, 108.16), col=MI, sz=28)
    else:
        h2 = h
        h2.text((W / 2, 196), '评论区站队', 34, AMB, 1, anchor='mm')
        bigcard(h2, f, [(t0, '功大，还是过大？')])
        a1, a2 = vis(f, 130.33), vis(f, 131.42)
        h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '功大', 48, MI, a1, anchor='mm')
        h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 90, 140), a=0.9 * a2); h.text((W / 2 + 180, 1245), '过大', 48, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_vote(f): return s_today(f, 128.1, 134.0, True)

def s_needle(f):                     # 116.8 – 128.1  一根针
    t = f / FPS; pl = plate('i')
    c = cam(t, 116.8, 128.1, 15, z0=1.0, z1=1.07, cx=384, cy=820, sway=1.5)
    img, dep = pl.warp(c)
    flame = pl.fwd(120, 230, 0.0)
    img = P.rays(img, flame, amt=0.10, thr=0.9)
    img = finish(img, f, warm=0.04, exp=-0.02, light=flame, dust_n=40, seed=20, zoom=c['z'], dcol=(1.0, 0.8, 0.5))
    h = hud(f, ('隋 → 今', 0.0), ('一根针 · 一条线', 1.0))
    bigcard(h, f, [(117.41, '大运河不是一条河'), (119.26, '是一根针'), (124.13, '一针缝在了一起'), (125.89, '针断了，线还在')], small='六 · 一根针', t_small=116.8)
    items = [(120.29, '南方的粮', GRN), (121.2, '北方的兵', DAI), (122.15, '东边的海', DAI), (123.0, '西边的都城', AMB)]
    for i, (tt, s, col) in enumerate(items):
        chip(h, LEFT, 980 + i * 70, s, vis(f, tt), col=col, sz=30)
    P.subtitle(h, f); return img, h

def s_next(f):                       # 134.0 – 143.23  下集：丝绸之路
    t = f / FPS; pl = plate('j')
    c = cam(t, 134.0, 143.3, 16, z0=1.0, z1=1.08, cx=384, cy=640, sway=2.0, walk=1.5)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10)
    sun = pl.fwd(600, 480, 0.0)
    img = P.rays(img, sun, amt=0.22, thr=0.84)
    img = finish(img, f, warm=0.05, light=sun, dust_n=110, seed=21, zoom=c['z'])
    h = hud(f, ('盛唐', 0.0), ('长安 · 西门', 1.0))
    bigcard(h, f, [(134.32, '下一集'), (136.5, '一条路'), (137.25, '长安 → 罗马'), (139.76, '丝绸之路 · 下集见')], small='下集预告', t_small=134.0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('throne', 7.3), ('map1', 14.9), ('dig', 23.2), ('boat', 26.0), ('granary', 31.7), ('barge', 41.0),
        ('north', 47.4), ('south', 57.0), ('map2', 61.6), ('dig2', 76.4), ('fall', 79.4), ('barge2', 88.4), ('yangzhou', 94.6),
        ('scroll', 98.1), ('today', 108.0), ('needle', 116.8), ('vote', 128.1), ('next', 134.0)]
SHOTS = {'open': s_open, 'throne': s_throne, 'map1': s_map1, 'dig': s_dig, 'boat': s_boat, 'granary': s_granary, 'barge': s_barge,
         'north': s_north, 'south': s_south, 'map2': s_map2, 'dig2': s_dig2, 'fall': s_fall, 'barge2': s_barge2, 'yangzhou': s_yangzhou,
         'scroll': s_scroll, 'today': s_today, 'needle': s_needle, 'vote': s_vote, 'next': s_next}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
