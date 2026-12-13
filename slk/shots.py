# S2E03 丝绸之路 C 版整片镜头表（第一人称穿越视角）
# 镜头原则（用户 2026-12-13/14）：只留慢而顺的推拉 + 轻微行走感；低频漂移整体平移，手臂层与场景同步；转场 8 帧溶解。
import math
import numpy as np, cv2
import pov as P
from pov import W, H, FPS, ZHU, AMB, MI, DAI, GRN, LEFT, vis, fr, ease, shake

WHITE = (255, 255, 255)
NF = int(round(145.33 * FPS))
_plates = {}
def plate(n):
    if n not in _plates: _plates[n] = P.Plate(n)
    return _plates[n]

def lerp(a, b, u): return a + (b - a) * u
def cosu(t, t0, t1):
    u = min(1, max(0, (t - t0) / max(1e-6, t1 - t0)))
    return 0.5 - 0.5 * math.cos(math.pi * u)

def cam(t, t0, t1, seed, z0=1.0, z1=1.06, a0=0.03, a1=0.08, cx=384, cy=700, cx1=None, cy1=None, dx=0.0, dy=0.0, sway=2.0, walk=0.0):
    ue = cosu(t, t0, t1)
    sx, sy = shake(t, sway, seed)
    by = walk * math.sin(2 * math.pi * 0.9 * t); bx = 0.4 * walk * math.sin(2 * math.pi * 0.45 * t)
    z = lerp(z0, z1, ue)
    ox = sx + bx + dx * ue; oy = sy + by + dy * ue
    return dict(z=z, a=lerp(a0, a1, ue), cx=lerp(cx, cx if cx1 is None else cx1, ue), cy=lerp(cy, cy if cy1 is None else cy1, ue),
                sx=0.0, sy=0.0, ox=ox, oy=oy, rot=0.15 * math.sin(2 * math.pi * 0.11 * t + seed),
                arm_dx=ox, arm_dy=oy, arm_rot=0.15 * math.sin(2 * math.pi * 0.11 * t + seed), arm_s=1.0 + 0.5 * (z - 1.0))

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

def missioncard(h, big, small='主线任务', a=1.0):
    if a <= 0: return
    h.pill((W / 2 - 92, 176, W / 2 + 92, 222), fill=AMB, a=a)
    h.text((W / 2, 199), small, 28, (30, 22, 12), a, anchor='mm')
    sz = 92
    while h.tw(big, sz) > 960: sz -= 2
    h.text((W / 2, 292), big, sz, WHITE, a, anchor='mm', glow=6)

def panel(h, x, y, big, small, a, col=AMB):
    if a <= 0: return
    w = max(h.tw(big, 56), h.tw(small, 26, False)) + 56
    x = min(x, 1032 - w)
    h.pill((x, y, x + w, y + 130), a=0.72 * a, r=18, outline=col, ow=2)
    h.text((x + 28, y + 50), big, 56, col, a, anchor='lm'); h.text((x + 28, y + 102), small, 26, MI, 0.9 * a, anchor='lm', bold=False)

def chip(h, x, y, s, a, col=AMB, sz=30, fill=(12, 12, 14)):
    if a <= 0: return x
    w = h.tw(s, sz) + 44
    h.pill((x, y, x + w, y + sz + 26), fill=fill, a=0.75 * a, outline=col, ow=2)
    h.text((x + 22, y + (sz + 26) / 2), s, sz, col, a, anchor='lm')
    return x + w

def path(h, pl, pts, k, col, a, w=7, glow=True):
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

def place(h, pl, x, y, s, a, sz=28, dx=14, dy=-22, anchor='lm'):
    if a <= 0: return
    p = pl.fwd(x, y, 0.5)
    h.d.ellipse((p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8), fill=ZHU + (int(255 * a),), outline=WHITE + (int(255 * a),), width=2)
    tx, ty = p[0] + dx, p[1] + dy
    tw = h.tw(s, sz) + 20
    x0 = tx - 10 if anchor == 'lm' else tx - tw + 10
    h.pill((x0, ty - sz / 2 - 8, x0 + tw, ty + sz / 2 + 8), fill=(20, 14, 10), a=0.72 * a)
    h.text((tx, ty), s, sz, MI, a, anchor=anchor)

def prog(t, t0, t1): return ease((t - t0) / max(1e-6, t1 - t0))

def finish(img, f, warm=0.03, exp=0.0, vign=0.32, contrast=1.04, light=None, dust_n=0, seed=1, zoom=1.0, dcol=(1.0, 0.9, 0.7)):
    if dust_n:
        img = P.dust(img, f, seed, n=dust_n, light=light or (540, 600), drift=(0.08, -0.06), zoom=zoom, col=dcol, strength=0.7)
    return P.grade(img, exp=exp, warm=warm, contrast=contrast, vign=vign, f=f, grain=0.015)

def hud(f, date, loc, src='画面为AI生成示意'):
    h = P.HUD(f); h.topband()
    P.hud_common(h, f, date=date, loc=loc, src=src)
    return h

def list_chips(h, f, x, y, items, sz=28, head=None, t_head=None):
    if head:
        chip(h, x, y - 72, head, vis(f, t_head), col=AMB, sz=26)
    for i, (tt, s, col) in enumerate(items):
        chip(h, x, y + i * 64, s, vis(f, tt), col=col, sz=sz)

# ---------------------------------------------------------------- 地图（m 底图，768 坐标）
M = dict(长安=(615, 715), 河西=(580, 690), 敦煌=(545, 672), 焉耆=(500, 655), 龟兹=(468, 660), 楼兰=(518, 683), 于阗=(458, 702),
         喀什=(432, 674), 葱岭=(414, 684), 中亚=(385, 660), 波斯=(300, 715), 地中海=(235, 690), 罗马=(150, 640))
EAST = [M['长安'], M['河西'], M['敦煌']]
NORTH = [M['敦煌'], M['焉耆'], M['龟兹'], M['喀什']]
SOUTH = [M['敦煌'], M['楼兰'], M['于阗'], M['喀什']]
WEST = [M['喀什'], M['葱岭'], M['中亚'], M['波斯'], M['地中海'], M['罗马']]
NET = [[M['长安'], (560, 610), (470, 560), (380, 590), (300, 600), (220, 560), (150, 640)],
       [M['长安'], (650, 780), (600, 840), (520, 860), (430, 820), (300, 790), (235, 690)],
       [M['敦煌'], (520, 600), (430, 600), M['中亚']],
       [M['于阗'], (440, 760), (420, 800)],
       [M['波斯'], (260, 640), (200, 600), (150, 640)]]

def s_open(f):                       # 0.0 – 10.0  全图俯冲：不是一条路，是一张网
    t = f / FPS; pl = plate('m')
    c = cam(t, 0.0, 10.0, 1, z0=1.0, z1=1.42, a0=0.01, a1=0.02, cx=400, cy=640, cx1=560, cy1=690, sway=1.2)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('公元前138年', 0.0), ('案头舆图 · 欧亚大陆', 1.0), src='路线为示意 · 画面AI生成示意')
    a1 = vis(f, 0.0)
    h.text((W / 2, 196), '你以为丝绸之路', 34, AMB, a1, anchor='mm')
    bigcard(h, f, [(0.0, '是一条路？'), (2.9, '错了'), (5.61, '是一张网')])
    path(h, pl, EAST + NORTH + WEST, prog(t, 0.6, 2.6), AMB, vis(f, 0.6), w=6)
    for i, p_ in enumerate(NET):
        path(h, pl, p_, prog(t, 5.61 + 0.35 * i, 6.9 + 0.35 * i), DAI, vis(f, 5.61 + 0.35 * i) * 0.9, w=4, glow=False)
    path(h, pl, SOUTH, prog(t, 5.8, 7.0), DAI, vis(f, 5.8) * 0.9, w=4, glow=False)
    place(h, pl, *M['长安'], '长安', vis(f, 6.71))
    place(h, pl, *M['罗马'], '罗马', vis(f, 6.71))
    P.subtitle(h, f); return img, h

def s_k1(f):                         # 10.0 – 19.55  长安西门 · 张骞出使（关键帧1）
    t = f / FPS; pl = plate('k1')
    c = cam(t, 10.0, 19.55, 2, z0=1.0, z1=1.07, cx=384, cy=640, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(384, 260, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.86)
    img = finish(img, f, light=sun, dust_n=70, seed=11, zoom=c['z'])
    h = hud(f, ('公元前138年', 0.0), ('长安西门 · 张骞出使', 1.0), src='《史记·大宛列传》 · 画面AI生成示意')
    if f < fr(11.94):
        missioncard(h, '不是一条路，是一张网')
    else:
        bigcard(h, f, [(11.94, '汉武帝派张骞出使西域'), (15.71, '走了13年'), (16.87, '两次被匈奴扣下'), (18.43, '两次逃出来')], small='一 · 凿空', t_small=11.94)
    panel(h, 1032, 1000, '13 年', '张骞第一次出使', vis(f, 15.71))
    chip(h, LEFT, 1000, '× 匈奴扣留 ×2', vis(f, 16.87), col=ZHU, sz=28)
    chip(h, LEFT, 1072, '✓ 逃脱 ×2', vis(f, 18.43), col=GRN, sz=28)
    P.subtitle(h, f); return img, h

def s_a(f):                          # 19.55 – 24.6  百余人出发，二人归来
    t = f / FPS; pl = plate('a')
    c = cam(t, 19.55, 24.6, 3, z0=1.0, z1=1.05, cx=384, cy=620, sway=1.8, walk=1.2)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08, col=(0.85, 0.88, 0.95))
    img = finish(img, f, warm=0.0, exp=-0.03, vign=0.38)
    h = hud(f, ('公元前126年', 0.0), ('归途 · 戈壁', 1.0), src='《史记·大宛列传》：初，骞行时百余人，去十三岁，唯二人得还 · 画面AI生成示意')
    bigcard(h, f, [(19.73, '出发时一百多人'), (21.32, '回来只剩两个人')], small='一 · 凿空', t_small=19.55)
    panel(h, 1032, 1000, '100+ → 2', '张骞与随从堂邑父', vis(f, 21.32), col=ZHU)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 24.6 – 35.2  大宛 · 大夏 · 安息
    t = f / FPS; pl = plate('b')
    c = cam(t, 24.6, 35.2, 4, z0=1.0, z1=1.07, cx=384, cy=640, sway=2.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.09)
    sun = pl.fwd(384, 200, 0.0)
    img = P.rays(img, sun, amt=0.12, thr=0.88)
    img = finish(img, f, light=sun, dust_n=50, seed=12, zoom=c['z'])
    h = hud(f, ('西汉', 0.0), ('大宛 · 汗血宝马', 1.0), src='张骞亲至大宛、大月氏、大夏；安息为传闻所知 · 画面AI生成示意')
    bigcard(h, f, [(24.76, '他带回来的消息'), (26.46, '值了'), (31.77, '中国第一次知道'), (33.49, '世界原来这么大')], small='一 · 凿空', t_small=24.6)
    list_chips(h, f, LEFT, 1000, [(26.89, '大宛 · 汗血宝马', AMB), (29.02, '大夏 · 市集', DAI), (30.31, '安息 · 听说', GRN)], head='西边 · 第一次', t_head=26.89)
    P.subtitle(h, f); return img, h

def s_route(f):                      # 35.2 – 51.4  路线：长安 → 罗马
    t = f / FPS; pl = plate('m')
    c = cam(t, 35.2, 51.4, 5, z0=1.25, z1=1.18, a0=0.01, a1=0.01, cx=560, cy=690, cx1=380, cy1=680, sway=1.2)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('汉', 0.0), ('丝绸之路 · 长安→罗马', 1.0), src='路线为示意 · 画面AI生成示意')
    bigcard(h, f, [(35.42, '从长安出发'), (37.66, '穿过河西走廊'), (39.3, '出玉门关、阳关'), (41.85, '分成两路'), (47.08, '翻过葱岭'), (48.35, '中亚、波斯'), (50.27, '最后到罗马')], small='二 · 路线', t_small=35.2)
    place(h, pl, *M['长安'], '长安', vis(f, 35.42))
    path(h, pl, EAST, prog(t, 37.66, 39.3), AMB, vis(f, 37.66), w=7)
    place(h, pl, *M['敦煌'], '敦煌 · 玉门关/阳关', vis(f, 39.3), dy=26)
    path(h, pl, NORTH, prog(t, 42.84, 44.9), DAI, vis(f, 42.84), w=6)
    place(h, pl, *M['焉耆'], '焉耆', vis(f, 43.3), dy=-26)
    place(h, pl, *M['龟兹'], '龟兹', vis(f, 44.0), dx=-14, dy=-26, anchor='rm')
    path(h, pl, SOUTH, prog(t, 45.05, 46.9), AMB, vis(f, 45.05), w=6)
    place(h, pl, *M['楼兰'], '楼兰', vis(f, 45.4), dy=26)
    place(h, pl, *M['于阗'], '于阗', vis(f, 46.1), dx=-14, dy=26, anchor='rm')
    path(h, pl, WEST, prog(t, 47.08, 50.6), ZHU, vis(f, 47.08), w=7)
    place(h, pl, *M['葱岭'], '葱岭', vis(f, 47.08), dx=-14, dy=30, anchor='rm')
    place(h, pl, *M['波斯'], '波斯', vis(f, 49.2), dy=28)
    place(h, pl, *M['罗马'], '罗马', vis(f, 50.27))
    chip(h, LEFT, 1300, '北道 · 焉耆 · 龟兹', vis(f, 42.84), col=DAI, sz=28)
    chip(h, LEFT, 1372, '南道 · 楼兰 · 于阗', vis(f, 45.05), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 51.4 – 59.5  玉门关 · 一站一站转手（关键帧2）
    t = f / FPS; pl = plate('k2')
    c = cam(t, 51.4, 59.5, 6, z0=1.0, z1=1.06, cx=384, cy=620, sway=1.8, walk=1.2)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(470, 330, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, light=sun, dust_n=90, seed=13, zoom=c['z'])
    h = hud(f, ('汉代', 0.0), ('玉门关 · 出关西行', 1.0))
    bigcard(h, f, [(51.59, '七千多公里'), (53.22, '没有商队一口气走完'), (55.79, '一站一站转手')], small='二 · 路线', t_small=51.4)
    panel(h, 1032, 960, '7000+ 公里', '长安 → 罗马 · 全程', vis(f, 51.59))
    list_chips(h, f, LEFT, 1000, [(55.79, '汉商', AMB), (56.4, '→ 粟特商', DAI), (57.0, '→ 波斯商', MI), (57.65, '→ 罗马', GRN)], sz=28)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 59.5 – 70.45  货：东去西来
    t = f / FPS; pl = plate('c')
    c = cam(t, 59.5, 70.45, 7, z0=1.0, z1=1.07, cx=384, cy=640, sway=2.0)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.04, light=pl.fwd(384, 150, 0.0), dust_n=60, seed=14, zoom=c['z'])
    h = hud(f, ('汉 — 唐', 0.0), ('驿站 · 货物交换', 1.0))
    bigcard(h, f, [(59.67, '运的不只是丝绸'), (61.87, '丝绸 瓷器 铁器 往西'), (65.18, '葡萄 石榴 胡椒 往东')], small='三 · 货', t_small=59.5)
    list_chips(h, f, LEFT, 1000, [(61.87, '丝绸 →', AMB), (63.0, '瓷器 →', AMB), (63.9, '铁器 →', AMB)], head='往西', t_head=61.87)
    x0 = 1032 - 250
    list_chips(h, f, x0, 1000, [(65.18, '← 葡萄', GRN), (66.3, '← 石榴', GRN), (67.06, '← 胡椒', GRN), (67.66, '← 玻璃器', DAI), (68.7, '← 汗血宝马', DAI)], head='往东', t_head=65.18)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 70.45 – 79.4  罗马：贵得吓人
    t = f / FPS; pl = plate('d')
    c = cam(t, 70.45, 79.4, 8, z0=1.0, z1=1.06, cx=384, cy=620, sway=2.0)
    img, dep = pl.warp(c)
    sun = pl.fwd(300, 120, 0.0)
    img = P.rays(img, sun, amt=0.12, thr=0.88)
    img = finish(img, f, warm=0.03, light=sun, dust_n=40, seed=15, zoom=c['z'])
    h = hud(f, ('公元16年', 0.0), ('罗马 · 广场', 1.0), src='塔西佗《编年史》2.33：公元16年元老院禁男子穿丝绸 · 画面AI生成示意')
    bigcard(h, f, [(70.65, '丝绸在罗马贵得吓人'), (72.64, '罗马人穿上瘾'), (74.6, '元老院下令'), (76.4, '男人不许穿丝绸'), (78.04, '照样禁不住')], small='三 · 货', t_small=70.45)
    panel(h, 1032, 1000, '公元16年', '元老院禁令 · 仅限男子', vis(f, 74.6), col=ZHU)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 79.4 – 88.6  佛教东来 · 造纸西去
    t = f / FPS; pl = plate('e')
    c = cam(t, 79.4, 88.6, 9, z0=1.0, z1=1.06, cx=384, cy=620, sway=1.8, walk=1.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10)
    sun = pl.fwd(640, 420, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.85)
    img = finish(img, f, light=sun, dust_n=60, seed=16, zoom=c['z'])
    h = hud(f, ('汉 — 唐', 0.0), ('绿洲驿道', 1.0))
    bigcard(h, f, [(79.82, '更值钱的看不见'), (82.07, '佛教 传进中国'), (84.8, '造纸术 传到西方')], small='四 · 看不见的东西', t_small=79.4)
    chip(h, LEFT, 1000, '佛教 → 东', vis(f, 82.07), col=AMB, sz=30)
    chip(h, LEFT, 1076, '造纸术 → 西', vis(f, 84.8), col=DAI, sz=30)
    P.subtitle(h, f); return img, h

def s_f(f):                          # 88.6 – 95.0  玄奘西行
    t = f / FPS; pl = plate('f')
    c = cam(t, 88.6, 95.0, 10, z0=1.0, z1=1.05, cx=384, cy=620, sway=1.8, walk=1.2)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10, col=(0.88, 0.92, 0.98))
    sun = pl.fwd(250, 300, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.86)
    img = finish(img, f, warm=-0.01, light=sun, dust_n=50, seed=17, zoom=c['z'], dcol=(0.95, 0.97, 1.0))
    h = hud(f, ('唐', 0.0), ('葱岭 · 西行路上', 1.0))
    bigcard(h, f, [(88.83, '没有这条路'), (89.92, '长安没那么多胡商'), (92.6, '玄奘也不会西行')], small='四 · 看不见的东西', t_small=88.6)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 95.0 – 110.3  长安西市（关键帧3）
    t = f / FPS; pl = plate('k3')
    c = cam(t, 95.0, 110.3, 11, z0=1.0, z1=1.08, cx=384, cy=620, sway=1.8, walk=1.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.06)
    img = finish(img, f, warm=0.04, light=pl.fwd(384, 120, 0.0), dust_n=60, seed=18, zoom=c['z'], dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('盛唐', 0.0), ('长安西市', 1.0))
    bigcard(h, f, [(95.16, '最兴盛是唐朝'), (98.13, '长安的西市'), (102.76, '卖香料 卖珠宝 卖骆驼'), (107.18, '全世界最热闹的市场之一')], small='五 · 最兴盛', t_small=95.0)
    list_chips(h, f, LEFT, 1000, [(99.56, '波斯', AMB), (100.5, '粟特', MI), (101.3, '大食', DAI)], head='西市 · 胡商云集', t_head=99.56)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 110.3 – 117.2  冷清：安史之乱后
    t = f / FPS; pl = plate('g')
    c = cam(t, 110.3, 117.2, 12, z0=1.06, z1=1.0, cx=384, cy=640, sway=1.6)   # 缓慢后拉
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.12, col=(0.85, 0.82, 0.76))
    img = finish(img, f, warm=0.0, exp=-0.04, vign=0.40, dust_n=70, seed=19, zoom=c['z'], dcol=(0.9, 0.85, 0.75))
    h = hud(f, ('公元755年后', 0.0), ('河西故道', 1.0), src='755年安史之乱，此后吐蕃占据河西 · 画面AI生成示意')
    bigcard(h, f, [(110.67, '后来为什么冷清了？'), (112.88, '安史之乱后'), (114.05, '唐朝丢了河西'), (115.73, '陆路越来越难走')], small='六 · 冷清', t_small=110.3)
    panel(h, 1032, 1000, '755 年', '安史之乱', vis(f, 112.88), col=ZHU)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 117.2 – 122.7  宋元：海路接班
    t = f / FPS; pl = plate('h')
    c = cam(t, 117.2, 122.7, 13, z0=1.0, z1=1.05, cx=384, cy=620, sway=1.8)
    img, dep = pl.warp(c)
    sun = pl.fwd(560, 300, 0.0)
    img = P.rays(img, sun, amt=0.18, thr=0.85)
    img = finish(img, f, warm=0.04, light=sun, dust_n=30, seed=20, zoom=c['z'])
    h = hud(f, ('宋 · 元', 0.0), ('泉州港', 1.0))
    bigcard(h, f, [(117.37, '宋元以后'), (118.51, '海上航线起来了'), (120.03, '走海路 更快更便宜')], small='六 · 冷清', t_small=117.2)
    chip(h, LEFT, 1000, '陆路 ↓', vis(f, 117.37), col=ZHU, sz=30)
    chip(h, LEFT, 1076, '海路 ↑', vis(f, 118.51), col=DAI, sz=30)
    P.subtitle(h, f); return img, h

def s_i(f):                          # 122.7 – 129.6  留下的东西
    t = f / FPS; pl = plate('i')
    c = cam(t, 122.7, 129.6, 14, z0=1.0, z1=1.06, cx=384, cy=600, sway=1.6)
    img, dep = pl.warp(c)
    lamp = pl.fwd(470, 860, 0.0)
    img = P.rays(img, lamp, amt=0.10, thr=0.9)
    img = finish(img, f, warm=0.05, exp=-0.02, light=lamp, dust_n=50, seed=21, zoom=c['z'], dcol=(1.0, 0.8, 0.5))
    h = hud(f, ('今天', 0.0), ('敦煌 · 莫高窟', 1.0))
    bigcard(h, f, [(122.88, '留下的东西没断'), (124.63, '敦煌壁画 楼兰遗址'), (127.09, '「一带一路」的名字')], small='七 · 留下的', t_small=122.7)
    list_chips(h, f, LEFT, 1000, [(124.63, '敦煌壁画', AMB), (125.6, '楼兰遗址', MI), (127.09, '一带一路', DAI)], sz=28)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 129.6 – 136.1  值吗？（关键帧4）
    t = f / FPS; pl = plate('k4')
    c = cam(t, 129.6, 136.1, 15, z0=1.0, z1=1.05, cx=384, cy=620, sway=1.6)
    img, dep = pl.warp(c)
    sun = pl.fwd(384, 330, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, warm=0.05, light=sun, dust_n=40, seed=22, zoom=c['z'])
    h = hud(f, ('今天', 0.0), ('敦煌 · 玉门关遗址', 1.0))
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, 129.6), anchor='mm')
    bigcard(h, f, [(129.6, '张骞那13年，值吗？'), (133.62, '一个人，换了一张网')])
    panel(h, 1032, 960, '13 年', '出发百余人 · 归来二人', vis(f, 130.49))
    a1, a2 = vis(f, 132.43), vis(f, 132.8)
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '值', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 90, 140), a=0.9 * a2); h.text((W / 2 + 180, 1245), '不值', 48, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_j(f):                          # 136.1 – 145.33  下集：郑和下西洋
    t = f / FPS; pl = plate('j')
    c = cam(t, 136.1, 145.4, 16, z0=1.0, z1=1.07, cx=384, cy=620, sway=1.8)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(470, 420, 0.0)
    img = P.rays(img, sun, amt=0.2, thr=0.84)
    img = finish(img, f, warm=0.05, light=sun, dust_n=50, seed=23, zoom=c['z'])
    h = hud(f, ('明 · 永乐', 0.0), ('宝船船头', 1.0))
    bigcard(h, f, [(136.44, '下一集'), (137.47, '郑和下西洋'), (139.38, '一支船队'), (140.41, '航线开到非洲东海岸')], small='下集预告', t_small=136.1)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('k1', 10.0), ('a', 19.55), ('b', 24.6), ('route', 35.2), ('k2', 51.4), ('c', 59.5), ('d', 70.45),
        ('e', 79.4), ('f', 88.6), ('k3', 95.0), ('g', 110.3), ('h', 117.2), ('i', 122.7), ('k4', 129.6), ('j', 136.1)]
SHOTS = {'open': s_open, 'k1': s_k1, 'a': s_a, 'b': s_b, 'route': s_route, 'k2': s_k2, 'c': s_c, 'd': s_d, 'e': s_e,
         'f': s_f, 'k3': s_k3, 'g': s_g, 'h': s_h, 'i': s_i, 'k4': s_k4, 'j': s_j}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
