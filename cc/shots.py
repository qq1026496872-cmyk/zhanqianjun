# S2E12 开封 C 版整片镜头表（第一人称穿越视角）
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





CANAL = [(130, 560), (260, 610), (400, 680), (520, 760), (640, 860)]
WB = (90, 170, 255)
SAND = (230, 170, 90)

def s_open(f):                       # 角标 公元960年 + 东京全图俯冲（关键帧1）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.07, cx=384, cy=640, cy1=560, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=420, ly=110, rays=0.08, mist=0.05)
    h = hud(f, ('公元960年', 0.0), ('东京汴梁', 1.0), src='北宋东京全景 · 画面AI生成示意')
    bigcard(h, f, [(0.0, '一座城'), (at(0, '地下叠着'), '地下六座城'), (at(0, '最上面'), '上面还住着人'), (L(1), '脚下五六米'), (at(1, '是明朝'), '明朝开封'), (at(1, '八米左右'), '再往下八米'), (at(1, '是宋朝'), '北宋东京')])
    panel(h, 1032, 1000, '6 座城', '地下叠压', vis(f, at(0, '地下叠着')))
    list_chips(h, f, LEFT, 1000, [(at(1, '脚底下'), '明 · 5–6 米', AMB), (at(1, '八米左右'), '北宋 · 约 8 米', SAND)], sz=26)
    P.subtitle(h, f); return img, h

def s_m2(f):                         # 东京多大
    t = f / FPS; pl = plate('m'); t0, t1 = L(2) - 0.3, L(4) - 0.3
    c = cam(t, t0, t1, 2, z0=1.16, z1=1.05, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 2, warm=0.05, lx=420, ly=110, rays=0.08)
    h = hud(f, ('约公元1100年', 0.0), ('东京汴梁', 1.0), src='人口为学者估算 · 画面AI生成示意')
    bigcard(h, f, [(L(2), '一千年前'), (at(2, '北宋的首都'), '北宋首都'), (at(2, '有多大'), '有多大？'), (L(3), '百万人口'), (at(3, '一百五十万'), '估算至150万'), (at(3, '很可能'), '世界最大之一')], small='一 · 东京', t_small=t0)
    panel(h, 1032, 1000, '100 万+', '人口估计', vis(f, L(3)))
    chip(h, LEFT, 1000, '高估算 150 万', vis(f, at(3, '一百五十万')), col=SAND, sz=26)
    chip(h, LEFT, 1060, '汴梁 · biàn liáng', vis(f, at(2, '北宋的首都')), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 清明上河图（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(4) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=600, sway=1.0, walk=0.8)
    img = std(pl, c, f, 3, warm=0.06, lx=420, ly=120, rays=0.08)
    h = hud(f, ('北宋', 0.0), ('汴河 · 虹桥', 1.0), src='参照《清明上河图》 · 画面AI生成示意')
    bigcard(h, f, [(L(4), '清明上河图'), (at(4, '汴河上'), '船挤船'), (at(4, '桥头'), '人挤人'), (at(4, '酒楼'), '酒楼一座挨一座')], small='一 · 东京', t_small=t0)
    chip(h, LEFT, 1000, '汴河 · biàn hé', vis(f, at(4, '汴河上')), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 汴河养活东京
    t = f / FPS; pl = plate('k2'); t0, t1 = L(5) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 4, z0=1.08, z1=1.16, cx=384, cy=700, sway=1.0, walk=0.6)
    img = std(pl, c, f, 4, warm=0.07, lx=420, ly=120, rays=0.08)
    h = hud(f, ('北宋', 0.0), ('汴河', 1.0), src='漕运量据史载600万至800万石')
    bigcard(h, f, [(L(5), '为什么选这里？'), (at(5, '汴河'), '汴河'), (at(5, '江南的粮食'), '江南粮食丝绸'), (at(5, '一年能运'), '一年600万石+')], small='二 · 命脉', t_small=t0)
    panel(h, 1032, 1000, '600 万石+', '汴河一年漕运', vis(f, at(5, '一年能运')))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 无险可守 · 靖康
    t = f / FPS; pl = plate('a'); t0, t1 = L(6) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 5, warm=-0.02, exp=-0.03, vign=0.40, mist=0.05, dcol=(0.95, 0.95, 1.0))
    h = hud(f, ('公元1127年', 0.0), ('东京城下', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(6), '一百六十多年'), (at(6, '代价是'), '代价'), (at(6, '一马平川'), '一马平川'), (at(6, '无险可守'), '无险可守'), (L(7), '金兵南下'), (at(7, '靖康之变'), '靖康之变'), (at(7, '东京就这么'), '东京没了')], small='二 · 命脉', t_small=t0)
    chip(h, LEFT, 1000, '靖康 · jìng kāng', vis(f, at(7, '靖康之变')), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 黄河灌城
    t = f / FPS; pl = plate('b'); t0, t1 = L(8) - 0.3, L(11) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 6, warm=-0.01, exp=-0.02, vign=0.40, mist=0.04, dcol=(0.95, 0.92, 0.85))
    h = hud(f, ('金元明清', 0.0), ('开封', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(8), '黄河接手'), (at(8, '一次次决口'), '一次次决口'), (L(9), '最惨的一次'), (at(9, '1642年'), '1642年'), (at(9, '城淹了'), '旧城上盖新城'), (at(9, '再淹'), '再淹，再盖'), (L(10), '明压宋金'), (at(10, '清朝的开封'), '清压明')], small='三 · 黄河', t_small=t0)
    panel(h, 1032, 1000, '1642 年', '黄河大水灌城', vis(f, at(9, '1642年')))
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 城摞城剖面（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(11) - 0.3, L(14) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.08, cx=384, cy=640, cy1=720, sway=0.8)
    img = std(pl, c, f, 7, warm=0.06, lx=420, ly=160, rays=0.08)
    h = hud(f, ('今天', 0.0), ('开封地下', 1.0), src='各层深度为考古勘探的大致数据 · 画面AI生成示意')
    bigcard(h, f, [(L(11), '挖了几十年'), (at(11, '地下三到'), '地下3–12米'), (at(11, '叠着六座城'), '六座城'), (L(12), '像千层饼'), (at(12, '最底下'), '大梁城最深'), (at(12, '至今'), '未完全探明'), (L(13), '北宋御街'), (at(13, '八米左右'), '中山路下8米')], small='四 · 城摞城', t_small=t0)
    panel(h, 1032, 1000, '3–12 米', '六座城的深度', vis(f, at(11, '地下三到')))
    list_chips(h, f, LEFT, 960, [(at(12, '战国'), '清 · 约 3 米', MI), (at(12, '唐'), '明 · 5–6 米', MI), (at(12, '北宋'), '金 · 约 6 米', AMB), (at(12, '金'), '北宋 · 约 8 米', AMB), (at(12, '明'), '唐 · 约 10 米', SAND), (at(12, '清'), '战国 · 10 余米', SAND)], sz=24)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 龙亭湖底
    t = f / FPS; pl = plate('c'); t0, t1 = L(14) - 0.3, L(16) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.08, cx=384, cy=620, cy1=700, sway=0.8)
    img = std(pl, c, f, 8, warm=0.05, lx=420, ly=120, mist=0.05)
    h = hud(f, ('今天', 0.0), ('龙亭公园', 1.0), src='1981年清淤发现明周王府与宋皇宫遗迹 · 画面AI生成示意')
    bigcard(h, f, [(L(14), '照常过日子'), (L(15), '龙亭湖底'), (at(15, '明朝的王府'), '明朝王府'), (at(15, '北宋的皇宫'), '北宋皇宫')], small='五 · 脚下', t_small=t0)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 州桥
    t = f / FPS; pl = plate('d'); t0, t1 = L(16) - 0.3, L(17) - 0.3
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.08, cx=384, cy=600, cy1=660, sway=0.8)
    img = std(pl, c, f, 9, warm=0.05, lx=420, ly=120)
    h = hud(f, ('今天', 0.0), ('州桥遗址', 1.0), src='2022年度全国十大考古新发现 · 画面AI生成示意')
    bigcard(h, f, [(L(16), '十字路口底下'), (at(16, '州桥'), '宋代州桥')], small='五 · 脚下', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 现代街市脚下古城 · 收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(17) - 0.3, L(20) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.08, cx=384, cy=620, cy1=560, sway=0.8, walk=0.6)
    img = std(pl, c, f, 10, warm=0.06, lx=420, ly=160)
    h = hud(f, ('今天', 0.0), ('开封街头', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(17), '买菜遛弯'), (at(17, '脚底下'), '脚下是东京'), (L(18), '叠起来的城'), (at(18, '别的古都'), '历史在地面'), (at(18, '开封把'), '开封埋在脚下'), (L(19), '三座古都'), (at(19, '评论区'), '评论区站队')])
    a = vis(f, L(19))
    for k, (s, col) in enumerate([('西安', (40, 100, 160)), ('洛阳', (120, 80, 160)), ('开封', ZHU)]):
        x0 = W / 2 - 390 + k * 270
        h.pill((x0, 1200, x0 + 240, 1290), fill=col, a=0.9 * a); h.text((x0 + 120, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：西安城墙
    t = f / FPS; pl = plate('i'); t0 = L(20) - 0.3
    c = cam(t, t0, NF / FPS, 11, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 11, warm=0.06, lx=560, ly=140, rays=0.10)
    h = hud(f, ('下集', 0.0), ('西安城墙', 1.0))
    bigcard(h, f, [(L(20), '下一集'), (at(20, '西安城墙'), '西安城墙'), (at(20, '围了六百多年'), '围了六百多年'), (at(20, '至今还在'), '至今还在')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('m2', L(2) - 0.3), ('k2', L(4) - 0.3), ('e', L(5) - 0.3), ('a', L(6) - 0.3), ('b', L(8) - 0.3),
        ('k3', L(11) - 0.3), ('c', L(14) - 0.3), ('d', L(16) - 0.3), ('k4', L(17) - 0.3), ('i', L(20) - 0.3)]
SHOTS = {'open': s_open, 'm2': s_m2, 'k2': s_k2, 'e': s_e, 'a': s_a, 'b': s_b, 'k3': s_k3, 'c': s_c, 'd': s_d,
         'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
