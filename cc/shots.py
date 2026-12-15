# S2E22 长沙 C 版整片镜头表（第一人称穿越视角）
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


def s_open(f):                       # 角标 + 湘江橘子洲全图俯冲（关键帧1）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.07, cx=384, cy=620, cy1=580, sway=1.0)
    img = std(pl, c, f, 1, warm=0.04, lx=420, ly=110, rays=0.06, mist=0.05)
    h = hud(f, ('今天 · 湘江', 0.0), ('橘子洲 · 岳麓山', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(0.0, '烧了又建'), (at(0, '建了又烧'), '建了又烧'), (L(1), '烧不掉的'), (at(1, '骨气'), '是骨气')])
    P.subtitle(h, f); return img, h

def s_b(f):                          # 楚汉古城
    t = f / FPS; pl = plate('b'); t0, t1 = L(2) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.4)
    img = std(pl, c, f, 2, warm=0.05, lx=420, ly=110, mist=0.06)
    h = hud(f, ('西汉 · 长沙国', 0.0), ('湘江东岸', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(2), '号称三千年'), (at(2, '城址'), '城址两千多年未挪'), (L(3), '湘江'), (at(3, '橘子洲'), '橘子洲'), (at(3, '岳麓山'), '岳麓山'), (L(4), '楚国'), (at(4, '长沙郡'), '秦 长沙郡'), (at(4, '长沙国'), '汉 长沙国')], small='一 · 古城', t_small=t0)
    chip(h, LEFT, 1000, '楚 · 秦 · 汉', vis(f, L(4)), col=SAND, sz=26)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 马王堆（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(5) - 0.3, L(9) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.14, cx=384, cy=620, sway=0.6, walk=0.4)
    img = std(pl, c, f, 3, warm=0.07, lx=420, ly=160)
    h = hud(f, ('1972年', 0.0), ('马王堆汉墓', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(5), '1972年'), (at(5, '马王堆'), '马王堆汉墓'), (L(6), '辛追'), (at(6, '两千一百'), '两千一百多年'), (at(6, '弹性'), '皮肤有弹性'), (L(7), '素纱襌衣'), (at(7, '四十九克'), '49克'), (L(8), '帛书 漆器')], small='二 · 马王堆', t_small=t0)
    panel(h, 1032, 1000, '49g', '素纱襌衣', vis(f, at(7, '四十九克')))
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 岳麓书院（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(9) - 0.3, L(15) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.12, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 4, warm=0.06, lx=420, ly=110, mist=0.05)
    h = hud(f, ('北宋 · 976年', 0.0), ('岳麓书院', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(9), '出读书人'), (L(10), '976年'), (at(10, '岳麓书院'), '岳麓书院'), (at(10, '一千多年'), '一千多年'), (L(11), '惟楚有材'), (at(11, '于斯为盛'), '于斯为盛'), (L(12), '1167年'), (at(12, '朱张会讲'), '朱张会讲'), (L(13), '湖南人才'), (L(14), '第一师范')], small='三 · 书院', t_small=t0)
    panel(h, 1032, 1000, '976', '岳麓书院', vis(f, L(10)))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 文夕大火
    t = f / FPS; pl = plate('a'); t0, t1 = L(15) - 0.3, L(19) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.12, cx=384, cy=600, sway=1.0, walk=0.6)
    img = std(pl, c, f, 5, warm=0.10, lx=420, ly=180)
    h = hud(f, ('1938年11月', 0.0), ('长沙城', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(15), '1938年11月'), (at(15, '岳阳'), '日军占岳阳'), (L(16), '大火冲天'), (at(16, '废墟'), '大半座城成废墟'), (L(17), '不是日军放的'), (at(17, '焦土'), '焦土抗战'), (L(18), '文日 · 夜'), (at(18, '文夕大火'), '文夕大火')], small='四 · 大火', t_small=t0)
    panel(h, 1032, 1000, '1938', '文夕大火', vis(f, L(16)))
    P.subtitle(h, f); return img, h

def s_c(f):                          # 长沙会战
    t = f / FPS; pl = plate('c'); t0, t1 = L(19) - 0.3, L(23) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.10, cx=384, cy=600, sway=1.0, walk=0.6)
    img = std(pl, c, f, 6, warm=0.03, lx=420, ly=120, mist=0.06)
    h = hud(f, ('1939–1944年', 0.0), ('长沙外围', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(19), '四次会战'), (L(20), '前三次'), (at(20, '站住脚'), '日军没站住'), (L(21), '1944年'), (at(21, '失守'), '长沙失守'), (L(22), '最惨的城市之一')], small='五 · 会战', t_small=t0)
    chip(h, LEFT, 1000, '1939 · 1941 · 1941 · 1944', vis(f, L(19)), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 重建老街
    t = f / FPS; pl = plate('d'); t0, t1 = L(23) - 0.3, L(27) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.6)
    img = std(pl, c, f, 7, warm=0.07, lx=420, ly=140)
    h = hud(f, ('今天', 0.0), ('长沙老街', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(23), '人还在'), (L(24), '老街重修'), (at(24, '夜市'), '夜市重开'), (at(24, '排起长队'), '排起长队'), (L(25), '臭豆腐'), (at(25, '口味虾'), '口味虾'), (at(25, '坡子街'), '坡子街'), (L(26), '烟火气')], small='六 · 烟火', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 夜市收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(27) - 0.3, L(30) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.10, cx=384, cy=580, sway=0.6, walk=0.4)
    img = std(pl, c, f, 8, warm=0.08, lx=420, ly=160)
    h = hud(f, ('今天 · 深夜', 0.0), ('长沙夜市', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(27), '烧不掉'), (L(28), '火烧过'), (at(28, '仗打过'), '仗打过'), (at(28, '那股劲'), '还是那股劲'), (L(29), '两座江城'), (at(29, '哪座'), '更想去哪座？'), (at(29, '评论区'), '评论区站队')])
    a = vis(f, at(29, '武汉和长沙'))
    for k, (s, col) in enumerate([('武汉', (50, 100, 160)), ('长沙', (190, 70, 40))]):
        x0 = W / 2 - 290 + k * 310
        h.pill((x0, 1200, x0 + 270, 1290), fill=col, a=0.9 * a); h.text((x0 + 135, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：郑州
    t = f / FPS; pl = plate('i'); t0 = L(30) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 10, warm=0.05, lx=560, ly=140)
    h = hud(f, ('下集', 0.0), ('郑州 · 铁路枢纽', 1.0))
    bigcard(h, f, [(L(30), '下一集'), (at(30, '郑州'), '郑州'), (at(30, '火车'), '火车拉来的')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('b', L(2) - 0.3), ('k2', L(5) - 0.3), ('k3', L(9) - 0.3), ('a', L(15) - 0.3), ('c', L(19) - 0.3),
        ('d', L(23) - 0.3), ('k4', L(27) - 0.3), ('i', L(30) - 0.3)]
SHOTS = {'open': s_open, 'b': s_b, 'k2': s_k2, 'k3': s_k3, 'a': s_a, 'c': s_c, 'd': s_d, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
