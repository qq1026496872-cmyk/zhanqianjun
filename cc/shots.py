# S2E26 石家庄 C 版整片镜头表（第一人称穿越视角）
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






SAND = (230, 170, 90)
SAND = (230, 170, 90)



def s_open(f):
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.07, cx=384, cy=640, cy1=600, sway=1.0)
    img = std(pl, c, f, 1, warm=0.04, lx=420, ly=110, rays=0.06, mist=0.05)
    h = hud(f, ('今天 · 铁路交汇', 0.0), ('石家庄', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(0.0, '火车拉来的城'), (L(1), '和火车一样长'), (at(1, '火车差不多'), '石家庄')])
    P.subtitle(h, f); return img, h

def s_b(f):
    t = f / FPS; pl = plate('b'); t0, t1 = L(2) - 0.3, L(4) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 2, warm=0.05, lx=420, ly=120, mist=0.04)
    h = hud(f, ('约1900年', 0.0), ('获鹿县 · 石家庄村', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(2), '小村子'), (at(2, '获鹿县'), '获鹿县'), (at(2, '两百户'), '不到两百户'), (L(3), '滹沱河'), (at(3, '正定'), '对岸是正定')], small='一 · 小村子', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k2(f):
    t = f / FPS; pl = plate('k2'); t0, t1 = L(4) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 3, warm=0.05, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1902年', 0.0), ('石家庄村东', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(4), '1902'), (at(4, '京汉铁路'), '京汉铁路'), (at(4, '小站'), '设了小站'), (L(5), '名气太小'), (at(5, '振头'), '振头站')], small='二 · 小站', t_small=t0)
    panel(h, 1032, 1000, '1902', '京汉设站', vis(f, L(4)))
    P.subtitle(h, f); return img, h

def s_a(f):
    t = f / FPS; pl = plate('a'); t0, t1 = L(6) - 0.3, L(9) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 4, warm=0.05, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1904年', 0.0), ('滹沱河边', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(6), '正太铁路'), (at(6, '太原'), '通往太原'), (L(7), '起点正定'), (at(7, '大桥'), '要架大桥'), (L(8), '为了省钱'), (at(8, '石家庄'), '挪到石家庄')], small='三 · 绕开滹沱河', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k3(f):
    t = f / FPS; pl = plate('k3'); t0, t1 = L(9) - 0.3, L(13) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 5, warm=0.08, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1907年', 0.0), ('两路交汇', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(9), '1907'), (at(9, '交汇'), '两路交汇'), (L(10), '一米窄轨'), (at(10, '卸下来'), '卸货换车'), (L(11), '货栈 旅馆 饭馆'), (L(12), '大石桥'), (at(12, '桥东桥西'), '桥东 · 桥西')], small='四 · 交汇', t_small=t0)
    panel(h, 1032, 1000, '1907', '正太通车', vis(f, L(9)))
    P.subtitle(h, f); return img, h

def s_c(f):
    t = f / FPS; pl = plate('c'); t0, t1 = L(13) - 0.3, L(17) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 6, warm=0.05, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1947年11月', 0.0), ('石门', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(13), '1925 设市'), (at(13, '休门'), '并入休门'), (at(13, '石门'), '石门'), (L(14), '1947.11'), (at(14, '第一座大城市'), '第一座大城市'), (L(15), '改名石家庄'), (L(16), '1968 省会')], small='五 · 石门', t_small=t0)
    panel(h, 1032, 1000, '1947', '攻克石门', vis(f, L(14)))
    P.subtitle(h, f); return img, h

def s_d(f):
    t = f / FPS; pl = plate('d'); t0, t1 = L(17) - 0.3, L(20) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.12, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 7, warm=0.05, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1958年', 0.0), ('华北制药', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(17), '华北制药'), (L(18), '第一家'), (at(18, '抗生素'), '大型抗生素厂'), (at(18, '青霉素'), '青霉素'), (L(19), '药都')], small='六 · 药都', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4(f):
    t = f / FPS; pl = plate('k4'); t0, t1 = L(20) - 0.3, L(27) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.12, cx=384, cy=560, sway=0.6, walk=0.4)
    img = std(pl, c, f, 8, warm=0.06, lx=420, ly=160)
    h = hud(f, ('今天', 0.0), ('石家庄 · 夜', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(20), '2010'), (at(20, '万能青年旅店'), '万能青年旅店'), (at(20, '杀死'), '杀死那个石家庄人'), (L(21), '失落和倔强'), (L(22), '长得快'), (L(23), '一百多年'), (at(23, '千万'), '千万人口省会'), (L(24), '暴发户'), (at(24, '底子薄'), '底子薄 劲头足'), (L(25), '跑起来不回头'), (L(26), '水灵'), (at(26, '劲足'), '劲足'), (at(26, '哪座'), '更想去哪座？'), (at(26, '评论区'), '评论区站队')])
    a = vis(f, at(26, '济南和石家庄'))
    for k, (s, col) in enumerate([('济南', (40, 120, 140)), ('石家庄', (150, 70, 50))]):
        x0 = W / 2 - 290 + k * 310
        h.pill((x0, 1200, x0 + 270, 1290), fill=col, a=0.9 * a); h.text((x0 + 135, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):
    t = f / FPS; pl = plate('i'); t0 = L(27) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 10, warm=0.0, lx=560, ly=140)
    h = hud(f, ('下集', 0.0), ('哈尔滨', 1.0))
    bigcard(h, f, [(L(27), '下一集'), (at(27, '哈尔滨'), '哈尔滨'), (at(27, '冬天'), '冬天比夏天出名')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('b', L(2) - 0.3), ('k2', L(4) - 0.3), ('a', L(6) - 0.3), ('k3', L(9) - 0.3), ('c', L(13) - 0.3),
        ('d', L(17) - 0.3), ('k4', L(20) - 0.3), ('i', L(27) - 0.3)]
SHOTS = {'open': s_open, 'b': s_b, 'k2': s_k2, 'a': s_a, 'k3': s_k3, 'c': s_c, 'd': s_d, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
