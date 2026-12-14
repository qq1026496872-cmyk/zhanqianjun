# 参赛片 海昏侯 C 版整片镜头表（第一人称穿越视角）
# 镜头原则（用户 2026-12-13/14）：只留慢而顺的推拉 + 轻微行走感；低频漂移整体平移，手臂层与场景同步；转场 8 帧溶解。
import math
import numpy as np, cv2
import pov as P
from pov import W, H, FPS, ZHU, AMB, MI, DAI, GRN, LEFT, vis, fr, ease, shake

WHITE = (255, 255, 255)
NF = int(round(P.TL["duration"] * FPS))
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
        h.line(seg[i], seg[i + 1], (30, 18, 8), a * 0.55, w + 6)
    for i in range(len(seg) - 1):
        if glow: h.line(seg[i], seg[i + 1], col, a * 0.45, w + 10)
        h.line(seg[i], seg[i + 1], col, a, w)
        if glow: h.line(seg[i], seg[i + 1], (255, 248, 225), a, max(2, w // 3))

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





T = P.TL['lines']
def L(i): return T[i]['start']
def at(i, ph):
    """短语 ph 在第 i 行中的开口时刻（落在哪条字幕里就按字数比例插值）。"""
    for s in T[i]['subs']:
        k = s['text'].find(ph)
        if k >= 0:
            n = max(1, len(s['text']))
            return s['start'] + (s['end'] - s['start']) * k / n
    raise KeyError((i, ph))

def std(pl, c, f, seed, warm=0.05, exp=0.0, vign=0.34, lx=384, ly=60, rays=0.0, dcol=(1.0, 0.9, 0.7), dust=40, mist=0.0):
    img, dep = pl.warp(c)
    sun = pl.fwd(lx, ly, 0.0)
    if mist: img = P.mist(img, dep, f, amt=mist, col=(1.0, 0.93, 0.82))
    if rays: img = P.rays(img, sun, amt=rays, thr=0.85)
    return finish(img, f, warm=warm, exp=exp, vign=vign, light=sun, dust_n=dust, seed=seed, zoom=c['z'], dcol=dcol)






GOLD = (240, 196, 90)
JADE = (120, 200, 170)

def s_open(f):                       # 角标 公元前74年 + 长安全图俯冲
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.07, cx=384, cy=640, cy1=560, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=420, ly=110, rays=0.08, mist=0.05)
    h = hud(f, ('公元前74年', 0.0), ('西汉 · 长安', 1.0), src='西汉长安示意 · 画面AI生成示意')
    bigcard(h, f, [(0.0, '一座汉墓'), (at(0, '四百八十件'), '480件金器'), (at(0, '一百多公斤'), '一百多公斤'), (L(1), '当过皇帝'), (at(1, '二十七天'), '只当27天'), (at(1, '海昏侯'), '海昏侯刘贺')])
    panel(h, 1032, 1000, '480 件', '金器 · 一百多公斤', vis(f, at(0, '四百八十件')))
    chip(h, LEFT, 1000, '刘贺 · liú hè', vis(f, at(1, '他叫刘贺')), col=GOLD, sz=24)
    chip(h, LEFT, 1060, '海昏 · hǎi hūn', vis(f, at(1, '海昏侯')), col=GOLD, sz=24)
    P.subtitle(h, f); return img, h

def s_k1(f):                         # 长安登基（关键帧1）
    t = f / FPS; pl = plate('k1'); t0, t1 = L(2) - 0.3, L(4) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.10, cx=384, cy=560, cy1=480, sway=0.8, walk=0.6)
    img = std(pl, c, f, 2, warm=0.06, lx=420, ly=160, rays=0.08)
    h = hud(f, ('公元前74年', 0.0), ('未央宫', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(2), '汉武帝的孙子'), (at(2, '汉昭帝'), '昭帝去世'), (at(2, '没有儿子'), '没有儿子'), (L(3), '霍光迎立'), (at(3, '当了皇帝'), '刘贺登基')], small='一 · 登基', t_small=t0)
    chip(h, LEFT, 1000, '霍光 · huò guāng', vis(f, L(3)), col=GOLD, sz=24)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 二十七天被废（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(4) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.10, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 3, warm=-0.02, exp=-0.02, vign=0.38, dcol=(0.95, 0.97, 1.02))
    h = hud(f, ('公元前74年', 0.0), ('未央宫', 1.0), src='据《汉书·霍光传》 · 画面AI生成示意')
    bigcard(h, f, [(L(4), '只过了27天'), (at(4, '联合太后'), '联合太后'), (at(4, '把他废了'), '被废'), (L(5), '罪名？'), (at(5, '二十七天里'), '《汉书》记载'), (at(5, '一千一百'), '1127件事'), (at(5, '平均'), '一天40多件')], small='二 · 被废', t_small=t0)
    panel(h, 1032, 1000, '27 天', '在位天数', vis(f, L(4)))
    panel(h, 1032, 1150, '1127 件', '27天里做的事', vis(f, at(5, '一千一百')))
    P.subtitle(h, f); return img, h

def s_e(f):                          # 送回老家 · 海昏
    t = f / FPS; pl = plate('e'); t0, t1 = L(6) - 0.3, L(9) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.10, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 4, warm=0.04, mist=0.06, lx=420, ly=160)
    h = hud(f, ('公元前63年', at(7, '公元前63年')), ('豫章 · 海昏', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(6), '这就是荒唐'), (at(6, '送回'), '送回山东老家'), (at(6, '十一年'), '一等十一年'), (L(7), '公元前63年'), (at(7, '海昏侯'), '封海昏侯'), (at(7, '南昌'), '今南昌一带'), (L(8), '四年后'), (at(8, '葬在'), '葬在这里')], small='三 · 海昏', t_small=t0)
    panel(h, 1032, 1000, '11 年', '从被废到封侯', vis(f, at(6, '十一年')))
    P.subtitle(h, f); return img, h

def s_f(f):                          # 2011 盗洞 · 抢救发掘
    t = f / FPS; pl = plate('f'); t0, t1 = L(9) - 0.3, L(10) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.10, cx=384, cy=620, cy1=700, sway=0.8)
    img = std(pl, c, f, 5, warm=0.02, lx=420, ly=120)
    h = hud(f, ('2011年', 0.0), ('南昌 · 新建区', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(9), '两千多年后'), (at(9, '盗墓的人'), '盗洞14米'), (at(9, '考古队'), '抢救发掘'), (at(9, '就是五年'), '一挖五年')], small='四 · 发掘', t_small=t0)
    panel(h, 1032, 1000, '14 米', '盗洞深度', vis(f, at(9, '十四米')))
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 墓室黄金五铢钱（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(10) - 0.3, at(12, '墓旁') - 0.2
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.12, cx=384, cy=640, cy1=720, sway=0.8, walk=0.5)
    img = std(pl, c, f, 6, warm=0.08, lx=420, ly=300, rays=0.10)
    h = hud(f, ('今天', 0.0), ('海昏侯墓', 1.0), src='金器约115–120公斤 · 画面AI生成示意')
    bigcard(h, f, [(L(10), '一万多件文物'), (at(10, '金饼'), '金饼马蹄金'), (at(10, '四百八十件'), '480件金器'), (at(10, '最多的一次'), '汉墓之最'), (L(11), '100枚金饼'), (at(11, '遗骸下面'), '铺在身下'), (L(12), '钱堆成山'), (at(12, '十几吨'), '五铢钱十几吨')], small='五 · 黄金', t_small=t0)
    panel(h, 1032, 1000, '1 万+', '出土文物（件/套）', vis(f, L(10)))
    panel(h, 1032, 1150, '100+ 公斤', '480件金器总重', vis(f, at(10, '总重')))
    panel(h, 1032, 1300, '十几吨', '五铢钱', vis(f, at(12, '十几吨')))
    chip(h, LEFT, 1000, '五铢 · wǔ zhū', vis(f, L(12)), col=GOLD, sz=24)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 车马坑
    t = f / FPS; pl = plate('g'); t0, t1 = at(12, '墓旁') - 0.2, L(13) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.08, cx=384, cy=600, cy1=680, sway=0.8)
    img = std(pl, c, f, 7, warm=0.03, lx=420, ly=120)
    h = hud(f, ('今天', 0.0), ('车马坑', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(t0, '车马坑'), (at(12, '五辆'), '5车20马'), (at(12, '长江以南'), '江南唯一')], small='五 · 黄金', t_small=t0)
    panel(h, 1032, 1000, '5 车 20 马', '真车马陪葬', vis(f, at(12, '五辆')))
    P.subtitle(h, f); return img, h

def s_k3b(f):                        # 哪来这么多钱
    t = f / FPS; pl = plate('k3'); t0, t1 = L(13) - 0.3, L(14) - 0.3
    c = cam(t, t0, t1, 8, z0=1.12, z1=1.04, cx=420, cy=560, sway=0.8)
    img = std(pl, c, f, 8, warm=0.08, lx=420, ly=300, rays=0.08)
    h = hud(f, ('今天', 0.0), ('海昏侯墓', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(13), '哪来的钱？'), (at(13, '昌邑'), '昌邑王家底'), (at(13, '马蹄金'), '皇家赏赐')], small='五 · 黄金', t_small=t0)
    chip(h, LEFT, 1000, '昌邑 · chāng yì', vis(f, at(13, '昌邑')), col=GOLD, sz=24)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 竹简 · 孔子像（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(14) - 0.3, L(17) - 0.3
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.10, cx=384, cy=700, cy1=560, sway=0.8)
    img = std(pl, c, f, 9, warm=0.06, lx=420, ly=200)
    h = hud(f, ('今天', 0.0), ('海昏侯墓', 1.0), src='《齐论语》为学界初步判断 · 画面AI生成示意')
    bigcard(h, f, [(L(14), '最珍贵的'), (at(14, '五千两百'), '5200多枚竹简'), (at(14, '儒家经典'), '儒家经典'), (L(15), '《论语》'), (at(15, '齐论语'), '《齐论语》'), (L(16), '孔子衣镜'), (at(16, '最早'), '最早孔子像')], small='六 · 书', t_small=t0)
    panel(h, 1032, 1000, '5200+ 枚', '竹简', vis(f, at(14, '五千两百')))
    panel(h, 1032, 1150, '约 1800 年', '《齐论语》失传', vis(f, at(15, '一千八百')))
    P.subtitle(h, f); return img, h

def s_k4b(f):                        # 收尾站队
    t = f / FPS; pl = plate('k4'); t0 = L(17) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.10, z1=1.02, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 10, warm=0.06, lx=420, ly=200)
    h = hud(f, ('今天', 0.0), ('海昏侯墓', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(17), '史书里的废帝'), (at(17, '满墓的书'), '满墓的书'), (L(18), '27天皇帝'), (at(18, '说了话'), '一座墓替他说话'), (L(19), '你怎么看？'), (at(19, '评论区'), '评论区站队')])
    a = vis(f, L(19))
    for k, (s, col) in enumerate([('真荒唐', (150, 60, 50)), ('被坑了', (40, 100, 160))]):
        x0 = W / 2 - 290 + k * 310
        h.pill((x0, 1200, x0 + 270, 1290), fill=col, a=0.9 * a); h.text((x0 + 135, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('k1', L(2) - 0.3), ('k2', L(4) - 0.3), ('e', L(6) - 0.3), ('f', L(9) - 0.3), ('k3', L(10) - 0.3),
        ('g', at(12, '墓旁') - 0.2), ('k3b', L(13) - 0.3), ('k4', L(14) - 0.3), ('k4b', L(17) - 0.3)]
SHOTS = {'open': s_open, 'k1': s_k1, 'k2': s_k2, 'e': s_e, 'f': s_f, 'k3': s_k3, 'g': s_g, 'k3b': s_k3b, 'k4': s_k4, 'k4b': s_k4b}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
