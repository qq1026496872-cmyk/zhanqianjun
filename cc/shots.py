# S2E29 大连 C 版整片镜头表（第一人称穿越视角）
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
    t = f / FPS; pl = plate('m'); t1 = L(1) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.12, a0=0.02, a1=0.05, cx=384, cy=640, cy1=600, sway=0.5)
    img = std(pl, c, f, 1, warm=0.03, lx=420, ly=110, rays=0.06, mist=0.04)
    h = hud(f, ('今天 · 星海湾', 0.0), ('大连', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(0.0, '广场比楼还多')])
    P.subtitle(h, f); return img, h

def s_k1(f):
    t = f / FPS; pl = plate('k1'); t0, t1 = L(1) - 0.3, L(3) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.4, walk=0.3)
    img = std(pl, c, f, 2, warm=0.0, lx=420, ly=120, mist=0.04)
    h = hud(f, ('今天', 0.0), ('星海广场', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(1), '号称亚洲最大'), (at(1, '一百多万平方米'), '100 多万 m²'), (at(1, '海就在脚边'), '海在脚边'), (L(2), '建城才 100 多年')], small='这座城，是从海边长出来的', t_small=t0)
    panel(h, 1032, 1000, '1997', '星海广场', vis(f, L(1)))
    P.subtitle(h, f); return img, h

def s_k2(f):
    t = f / FPS; pl = plate('k2'); t0, t1 = L(3) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.4, walk=0.3)
    img = std(pl, c, f, 3, warm=0.06, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1899年', 0.0), ('达里尼港', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(3), '1898 沙俄租借旅大'), (L(4), '1899 开建港口'), (at(4, '遥远的地方'), '达里尼＝遥远的地方'), (L(5), '1905 改叫大连'), (L(6), '大豆装船出海'), (L(7), '东北的出海口')], small='先有港，后有城', t_small=t0)
    panel(h, 1032, 1000, '1899', '开建港口', vis(f, L(4)))
    P.subtitle(h, f); return img, h

def s_k3(f):
    t = f / FPS; pl = plate('k3'); t0, t1 = L(8) - 0.3, L(12) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.4, walk=0.3)
    img = std(pl, c, f, 4, warm=0.0, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1909年', 0.0), ('中山广场', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(8), '照着广场画出来'), (L(9), '十条马路'), (at(9, '星形广场'), '仿巴黎星形广场'), (L(10), '百年老建筑'), (L(11), '1909 有轨电车'), (at(11, '叮当'), '至今还在跑')], small='这座城是照着广场画的', t_small=t0)
    panel(h, 1032, 1000, '1909', '有轨电车', vis(f, L(11)))
    P.subtitle(h, f); return img, h

def s_b(f):
    t = f / FPS; pl = plate('b'); t0, t1 = L(12) - 0.3, L(15) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=600, sway=0.4, walk=0.3)
    img = std(pl, c, f, 5, warm=0.0, lx=420, ly=120, mist=0.04)
    h = hud(f, ('2019年', 0.0), ('大连造船厂', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(12), '船越造越大'), (L(13), '山东舰'), (at(13, '二零一九年'), '2019 入列'), (L(14), '渔船到航母')], small='从渔船到航母，只用了一百多年', t_small=t0)
    panel(h, 1032, 1000, '2019', '山东舰入列', vis(f, at(13, "二零一九年")))
    P.subtitle(h, f); return img, h

def s_c(f):
    t = f / FPS; pl = plate('c'); t0, t1 = L(15) - 0.3, L(18) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.4, walk=0.3)
    img = std(pl, c, f, 6, warm=0.0, lx=420, ly=120, mist=0.04)
    h = hud(f, ('1994—2005', 0.0), ('足球城', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(15), '比冬天还热'), (L(16), '8 次顶级联赛冠军'), (L(17), '万达 4 次'), (at(17, '实德'), '实德 4 次'), (at(17, '足球城'), '足球城')], small='大连的冬天，被足球烧热了', t_small=t0)
    panel(h, 1032, 1000, '8', '联赛冠军', vis(f, L(16)))
    P.subtitle(h, f); return img, h

def s_d(f):
    t = f / FPS; pl = plate('d'); t0, t1 = L(18) - 0.3, L(21) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.1, cx=384, cy=600, sway=0.4, walk=0.3)
    img = std(pl, c, f, 7, warm=0.0, lx=420, ly=120, mist=0.04)
    h = hud(f, ('今天', 0.0), ('海鲜市场', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(18), '现捞现吃'), (at(18, '海胆'), '海胆'), (at(18, '鲍鱼'), '鲍鱼'), (at(18, '海参'), '海参'), (L(19), '海蛎子蘸姜醋'), (at(19, '焖子'), '焖子'), (L(20), '沿海走一圈')], small='大连的鲜，是海直接给的', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4(f):
    t = f / FPS; pl = plate('k4'); t0, t1 = L(21) - 0.3, L(27) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.10, cx=384, cy=560, sway=0.4, walk=0.3)
    img = std(pl, c, f, 8, warm=0.06, lx=420, ly=160)
    h = hud(f, ('今天', 0.0), ('滨海路', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(21), '厉害在海'), (L(22), '从这里出海'), (at(22, '大连港照样开船'), '不冻港'), (L(23), '大连靠海'), (L(24), '最不像东北'), (at(24, '浪漫'), '海风一吹'), (L(25), '沈阳厚重'), (at(25, '大连浪漫'), '大连浪漫'), (at(25, '那阵海风'), '滨海路的海风'), (L(26), '第一口海鲜？')], small='东北最不像东北的城市', t_small=t0)
    a = vis(f, L(25))
    for k, (s, col) in enumerate([('沈阳', (150, 60, 40)), ('大连', (30, 110, 170))]):
        x0 = W / 2 - 290 + k * 310
        h.pill((x0, 1200, x0 + 270, 1290), fill=col, a=0.9 * a); h.text((x0 + 135, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):
    t = f / FPS; pl = plate('i'); t0 = L(27) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.0, z1=1.06, cx=384, cy=560, sway=0.5, walk=0.3)
    img = std(pl, c, f, 10, warm=0.0, lx=560, ly=140)
    h = hud(f, ('下集', 0.0), ('青岛', 1.0))
    bigcard(h, f, [(L(27), '下一集'), (at(27, '青岛'), '青岛'), (at(27, '论袋装'), '啤酒论袋装')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('k1', L(1) - 0.3), ('k2', L(3) - 0.3), ('k3', L(8) - 0.3), ('b', L(12) - 0.3), ('c', L(15) - 0.3),
        ('d', L(18) - 0.3), ('k4', L(21) - 0.3), ('i', L(27) - 0.3)]
SHOTS = {'open': s_open, 'k1': s_k1, 'k2': s_k2, 'k3': s_k3, 'b': s_b, 'c': s_c, 'd': s_d, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
