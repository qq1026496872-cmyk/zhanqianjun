# S2E05 长城 C 版整片镜头表（第一人称穿越视角）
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



# ---------------------------------------------------------------- 长城图（m 底图，768 坐标，示意）
M = dict(鸭绿江=(744, 532), 山海关=(590, 588), 居庸关=(532, 622), 雁门关=(458, 634), 嘉峪关=(72, 566), 敦煌=(36, 545), 北京=(548, 640))
MING = [M['鸭绿江'], (725, 488), (680, 468), (640, 490), (612, 540), M['山海关'], (560, 606), M['居庸关'], (505, 604), (470, 596),
        (415, 600), (385, 640), (340, 628), (310, 612), (285, 660), (245, 705), (190, 650), (130, 605), M['嘉峪关']]
QIN = [(700, 470), (640, 470), (600, 515), (540, 540), (470, 548), (400, 556), (340, 556), (300, 590), (270, 650), (240, 720)]
HAN = [(245, 705), (190, 650), (130, 605), M['嘉峪关'], M['敦煌']]
T = P.TL['lines']
def L(i, k=0): return T[i]['subs'][k]['start'] if k < len(T[i]['subs']) else T[i]['start']

def globe(h, x, y, r, u, a):
    if a <= 0: return
    h.d.ellipse((x - r - 14, y - r - 14, x + r + 14, y + r + 14), fill=(12, 12, 14, int(170 * a)))
    h.d.ellipse((x - r, y - r, x + r, y + r), outline=MI + (int(150 * a),), width=3)
    h.d.ellipse((x - r * 0.42, y - r, x + r * 0.42, y + r), outline=MI + (int(60 * a),), width=2)
    h.d.line((x - r, y, x + r, y), fill=MI + (int(60 * a),), width=2)
    if u > 0: h.d.arc((x - r, y - r, x + r, y + r), 180, 180 + 360 * u, fill=AMB + (int(255 * a),), width=9)

def s_open(f):                       # 0 – 9.3  角标两万一千公里 + 长城全图俯冲（关键帧1）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.25
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.12, a0=0.01, a1=0.02, cx=370, cy=600, cx1=355, cy1=610, sway=1.0)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('历代长城', 0.0), ('案头 · 北方全图', 1.0), src='2012年国家文物局：历代长城总长21196.18公里 · 线路为示意 · 画面AI生成示意')
    chip(h, LEFT, 560, '两万一千公里', 1.0, col=AMB, sz=34)
    bigcard(h, f, [(0.0, '长城不是一堵墙'), (L(1), '历代加起来'), (L(1, 1), '两万一千多公里'), (L(1, 3), '差不多绕地球半圈')])
    path(h, pl, MING, prog(t, 0.3, 4.2), AMB, 1.0, w=10)
    path(h, pl, QIN, prog(t, 2.0, 4.6), DAI, vis(f, 2.0), w=7)
    path(h, pl, HAN, prog(t, 3.6, 4.8), AMB, vis(f, 3.6), w=10)
    place(h, pl, *M['山海关'], '山海关', vis(f, 1.2), dy=26)
    place(h, pl, *M['嘉峪关'], '嘉峪关', vis(f, 3.9), dy=30)
    panel(h, 1032, 1020, '21196 公里', '历代长城总长 · 2012年调查', vis(f, L(1, 1)))
    a = vis(f, L(1, 3)); globe(h, 560, 1090, 60, 0.529 * prog(t, L(1, 3), L(1, 3) + 1.4), a)
    if a > 0: h.text((560, 1172), '赤道约 40075 公里', 22, MI, a, anchor='mm', bold=False)
    P.subtitle(h, f); return img, h

def s_a(f):                          # 战国各修各的
    t = f / FPS; pl = plate('a'); t0, t1 = L(2) - 0.25, L(4) - 0.2
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.06, cx=384, cy=640, sway=1.6, walk=1.0)
    img, dep = pl.warp(c)
    sun = pl.fwd(700, 150, 0.0)
    img = P.mist(img, dep, f, amt=0.10, col=(1.0, 0.92, 0.8))
    img = finish(img, f, warm=0.05, light=sun, dust_n=50, seed=11, zoom=c['z'])
    h = hud(f, ('战国', 0.0), ('北境 · 夯土墙', 1.0))
    bigcard(h, f, [(L(2), '不是秦始皇一个人修的'), (L(3), '战国时候'), (L(3, 1), '各国各修各的')], small='一 · 两千年', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(3, 2), '防邻居', MI), (L(3, 2) + 0.9, '防匈奴', ZHU)], sz=30)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 秦 蒙恬 连成一条
    t = f / FPS; pl = plate('b'); t0, t1 = L(4) - 0.2, L(5) - 0.2
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.06, cx=384, cy=620, sway=1.6)
    img, dep = pl.warp(c)
    sun = pl.fwd(420, 130, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.85)
    img = finish(img, f, warm=0.02, light=sun, dust_n=40, seed=12, zoom=c['z'])
    h = hud(f, ('前214年前后', 0.0), ('北疆 · 秦军营地', 1.0), src='《史记·蒙恬列传》：将三十万众北逐戎狄，筑长城 · 画面AI生成示意')
    bigcard(h, f, [(L(4), '秦始皇统一之后'), (L(4, 1), '蒙恬 · 三十万人'), (L(4, 2), '北边的墙连成一条')], small='一 · 两千年', t_small=t0)
    panel(h, 1032, 1000, '30 万', '蒙恬北击匈奴', vis(f, L(4, 1)))
    P.subtitle(h, f); return img, h

def s_route(f):                      # 汉 推过敦煌 · 北朝隋
    t = f / FPS; pl = plate('m'); t0, t1 = L(5) - 0.2, L(7) - 0.2
    c = cam(t, t0, t1, 4, z0=1.12, z1=1.30, a0=0.01, a1=0.01, cx=355, cy=610, cx1=230, cy1=620, sway=1.0)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('汉 → 隋', 0.0), ('北方全图 · 向西', 1.0), src='线路为示意 · 画面AI生成示意')
    bigcard(h, f, [(L(5), '汉朝往西推'), (L(5, 1), '推过了敦煌'), (L(6), '北朝、隋朝接着修')], small='一 · 两千年', t_small=t0)
    path(h, pl, QIN, 1.0, DAI, 0.8, w=4, glow=False)
    path(h, pl, HAN, prog(t, L(5), L(5, 1) + 0.8), AMB, vis(f, L(5)), w=11)
    place(h, pl, *M['敦煌'], '敦煌', vis(f, L(5, 1)), dy=28)
    list_chips(h, f, LEFT, 1080, [(L(6), '北魏 · 北齐 · 北周', MI), (L(6) + 0.8, '隋', MI)], sz=26)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 明长城砖墙攀爬（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(7) - 0.2, L(9) - 0.4
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.6, walk=1.4)
    img, dep = pl.warp(c)
    sun = pl.fwd(430, 180, 0.0)
    img = P.rays(img, sun, amt=0.18, thr=0.84)
    img = finish(img, f, warm=0.05, light=sun, dust_n=50, seed=13, zoom=c['z'])
    h = hud(f, ('明', 0.0), ('明长城 · 敌楼下', 1.0))
    bigcard(h, f, [(L(7), '到了明朝'), (L(7, 1), '又修了两百多年'), (L(7, 2), '东段换成砖石'), (L(7, 3), '今天我们爬的那道'), (L(8, 1), '修了两千多年')], small='一 · 两千年', t_small=t0)
    panel(h, 1032, 1000, '两千多年', '战国 → 明', vis(f, L(8, 1)))
    P.subtitle(h, f); return img, h

def s_map2(f):                       # 明长城 鸭绿江→嘉峪关 8851.8
    t = f / FPS; pl = plate('m'); t0, t1 = L(9) - 0.4, L(10) - 0.2
    c = cam(t, t0, t1, 6, z0=1.04, z1=1.0, a0=0.01, a1=0.01, cx=384, cy=600, cx1=384, cy1=600, sway=1.0)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('明', 0.0), ('明长城 · 全线', 1.0), src='明长城8851.8公里（2009年国家文物局）· 线路为示意 · 画面AI生成示意')
    bigcard(h, f, [(L(9), '东起鸭绿江边'), (L(9, 1), '西到嘉峪关'), (L(9, 2), '八千八百多公里')], small='二 · 明长城', t_small=t0)
    path(h, pl, MING, prog(t, L(9), L(9, 1) + 1.0), AMB, 1.0, w=11)
    place(h, pl, *M['鸭绿江'], '鸭绿江', vis(f, L(9)), dx=-14, dy=-30, anchor='rm')
    place(h, pl, *M['嘉峪关'], '嘉峪关', vis(f, L(9, 1)), dy=30)
    panel(h, 1032, 1020, '8851.8 公里', '明长城', vis(f, L(9, 2)))
    P.subtitle(h, f); return img, h

def s_d(f):                          # 城砖 人背牲口驮
    t = f / FPS; pl = plate('d'); t0, t1 = L(10) - 0.2, L(11) - 0.2
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.06, cx=384, cy=600, sway=1.6, walk=1.2)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.12)
    sun = pl.fwd(150, 200, 0.0)
    img = finish(img, f, warm=0.05, light=sun, dust_n=50, seed=14, zoom=c['z'])
    h = hud(f, ('明', 0.0), ('山脊 · 修墙工地', 1.0))
    bigcard(h, f, [(L(10), '东边多是砖石'), (L(10, 1), '一块城砖二三十斤'), (L(10, 2), '人背 · 牲口驮')], small='二 · 明长城', t_small=t0)
    panel(h, 1032, 1000, '二三十斤', '一块城砖', vis(f, L(10, 1)))
    P.subtitle(h, f); return img, h

def s_c(f):                          # 甘肃夯土 · 敦煌汉长城芦苇砂石
    t = f / FPS; pl = plate('c'); t0, t1 = L(11) - 0.2, L(13) - 0.4
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.07, cx=384, cy=620, sway=1.6)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.04, light=pl.fwd(600, 100, 0.0), dust_n=40, seed=15, zoom=c['z'], dcol=(1.0, 0.95, 0.85))
    h = hud(f, ('汉', 0.0), ('敦煌 · 汉长城', 1.0))
    bigcard(h, f, [(L(11), '到了甘肃'), (L(11, 1), '多是夯土'), (L(12), '敦煌的汉长城'), (L(12, 1), '一层芦苇一层砂石'), (L(12, 2), '站了两千年')], small='二 · 明长城', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(12, 1), '芦苇', GRN), (L(12, 1) + 0.6, '砂石', AMB), (L(12, 1) + 1.2, '芦苇', GRN), (L(12, 1) + 1.8, '砂石', AMB)], sz=26)
    panel(h, 1032, 1000, '两千年', '汉长城遗存', vis(f, L(12, 2)))
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 烽火台夜景（关键帧3）+ 暗号
    t = f / FPS; pl = plate('k3'); t0, t1 = L(13) - 0.4, L(16) - 0.2
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4)
    img, dep = pl.warp(c)
    fire = pl.fwd(300, 560, 0.0)
    img = finish(img, f, warm=0.04, exp=-0.02, vign=0.40, light=fire, dust_n=60, seed=16, zoom=c['z'], dcol=(1.0, 0.65, 0.35))
    h = hud(f, ('明', 0.0), ('烽火台 · 夜', 1.0), src='《明会典》成化二年烽炮之制 · 画面AI生成示意')
    if f < fr(L(15)):
        bigcard(h, f, [(L(13), '墙只是防线的一部分'), (L(14), '每隔一段一座烽火台'), (L(14, 1), '白天烧烟 · 晚上点火'), (L(14, 3), '一站传一站'), (L(14, 5), '一夜几百里')], small='三 · 防线', t_small=t0)
    else:
        bigcard(h, f, [(L(15), '明朝的暗号')], small='三 · 防线', t_small=t0)
        chip(h, LEFT, 1000, '一两百人 → 一烟 · 一炮', vis(f, L(15, 1)), col=AMB, sz=30)
        chip(h, LEFT, 1080, '上万人 → 五烟 · 五炮', vis(f, L(15, 3)), col=ZHU, sz=30)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 关隘 + 墙台关兵
    t = f / FPS; pl = plate('e'); t0, t1 = L(16) - 0.2, L(18) - 0.4
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.07, cx=384, cy=640, sway=1.6, walk=1.0)
    img, dep = pl.warp(c)
    sun = pl.fwd(384, 520, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, warm=0.05, light=sun, dust_n=40, seed=17, zoom=c['z'])
    h = hud(f, ('明', 0.0), ('关隘 · 山口', 1.0))
    if f < fr(L(17)):
        bigcard(h, f, [(L(16), '重要山口修关隘'), (L(16, 5), '派兵常年守着')], small='三 · 防线', t_small=t0)
        list_chips(h, f, LEFT, 1000, [(L(16, 1), '山海关', AMB), (L(16, 2), '居庸关', AMB), (L(16, 3), '雁门关', AMB), (L(16, 4), '嘉峪关', AMB)], sz=28)
    else:
        bigcard(h, f, [(L(17), '墙 · 台 · 关 · 兵'), (L(17, 2), '才叫防线')], small='三 · 防线', t_small=t0)
        x = LEFT
        for i, s in enumerate(['墙', '台', '关', '兵']):
            x = chip(h, x, 1000, s, vis(f, L(17) + 0.45 * i), col=[AMB, ZHU, DAI, GRN][i], sz=40) + 18
    P.subtitle(h, f); return img, h

def s_f(f):                          # 大军没挡住
    t = f / FPS; pl = plate('f'); t0, t1 = L(18) - 0.4, L(21) - 0.2
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.07, cx=384, cy=600, sway=1.6)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.12, col=(0.95, 0.85, 0.7))
    img = finish(img, f, warm=0.04, exp=-0.02, light=pl.fwd(600, 200, 0.0), dust_n=70, seed=18, zoom=c['z'])
    h = hud(f, ('1211—1644', 0.0), ('长城 · 关口', 1.0), src='满清入关吴三桂开山海关为通说 · 画面AI生成示意')
    bigcard(h, f, [(L(18), '它挡住谁了？'), (L(19, 1), '真正的大军'), (L(19, 2), '基本没挡住')], small='四 · 挡住谁', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(20), '1211 成吉思汗南下 · 金界壕', MI), (L(20, 3), '1449 / 1550 蒙古破关 · 兵临北京', ZHU), (L(20, 5), '1644 吴三桂开山海关', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 小股骑兵 进不来出不去
    t = f / FPS; pl = plate('g'); t0, t1 = L(21) - 0.2, L(23) - 0.4
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.06, cx=384, cy=600, sway=1.6)
    img, dep = pl.warp(c)
    sun = pl.fwd(300, 150, 0.0)
    img = P.rays(img, sun, amt=0.12, thr=0.87)
    img = finish(img, f, warm=0.05, light=sun, dust_n=40, seed=19, zoom=c['z'])
    h = hud(f, ('明', 0.0), ('城头 · 边境农田', 1.0))
    bigcard(h, f, [(L(21), '小股骑兵 抢一票就跑'), (L(21, 1), '进不来 · 出不去'), (L(22), '护农田和商路'), (L(22, 1), '防的是天天骚扰'), (L(22, 2), '不是决战')], small='四 · 挡住谁', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(22), '农田', GRN), (L(22) + 0.8, '商路', AMB)], sz=28)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 代价 · 孟姜女（传说）
    t = f / FPS; pl = plate('h'); t0, t1 = L(23) - 0.4, L(26) - 0.4
    c = cam(t, t0, t1, 13, z0=1.06, z1=1.0, cx=384, cy=600, sway=1.4)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.12, col=(0.85, 0.87, 0.9))
    img = finish(img, f, warm=-0.01, exp=-0.04, vign=0.40, dust_n=30, seed=20, zoom=c['z'], dcol=(0.9, 0.9, 0.9))
    h = hud(f, ('两千年', 0.0), ('修墙工地 · 黄昏', 1.0), src='孟姜女哭长城为民间传说 · 画面AI生成示意')
    bigcard(h, f, [(L(23), '代价呢？'), (L(24, 1), '数以百万计的人'), (L(25), '孟姜女 · 传说'), (L(25, 2), '无数人死在工地上'), (L(25, 3), '没能回家')], small='五 · 代价', t_small=t0)
    chip(h, LEFT, 1000, '传说', vis(f, L(25)), col=DAI, sz=28)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 嘉峪关收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(26) - 0.4, L(29) - 0.4
    c = cam(t, t0, t1, 14, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.4)
    img, dep = pl.warp(c)
    sun = pl.fwd(384, 200, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.85)
    img = finish(img, f, warm=0.06, light=sun, dust_n=40, seed=21, zoom=c['z'])
    h = hud(f, ('明', 0.0), ('嘉峪关 · 日落', 1.0))
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, t0), anchor='mm')
    bigcard(h, f, [(L(26, 1), '修了两千年'), (L(26, 2), '大军挡不住'), (L(26, 3), '小贼防得住'), (L(27, 2), '这条防线，值吗？')])
    a1, a2 = vis(f, L(27, 2)), vis(f, L(27, 2) + 0.3)
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '值', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 90, 140), a=0.9 * a2); h.text((W / 2 + 180, 1245), '不值', 48, MI, a2, anchor='mm')
    chip(h, LEFT, 1340, '评论区聊聊', vis(f, L(28)), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：兵马俑
    t = f / FPS; pl = plate('i'); t0 = L(29) - 0.4
    c = cam(t, t0, NF / FPS, 15, z0=1.0, z1=1.07, cx=384, cy=600, sway=1.4, walk=1.0)
    img, dep = pl.warp(c)
    lamp = pl.fwd(500, 520, 0.0)
    img = finish(img, f, warm=0.06, exp=-0.02, vign=0.40, light=lamp, dust_n=50, seed=22, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('骊山 · 俑坑', 1.0))
    bigcard(h, f, [(L(29), '下一集'), (L(29, 1), '兵马俑'), (L(29, 2), '差不多八千个陶土士兵'), (L(29, 3), '每一张脸都不一样')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', L(2) - 0.25), ('b', L(4) - 0.2), ('route', L(5) - 0.2), ('k2', L(7) - 0.2), ('map2', L(9) - 0.4),
        ('d', L(10) - 0.2), ('c', L(11) - 0.2), ('k3', L(13) - 0.4), ('e', L(16) - 0.2), ('f', L(18) - 0.4), ('g', L(21) - 0.2),
        ('h', L(23) - 0.4), ('k4', L(26) - 0.4), ('i', L(29) - 0.4)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'route': s_route, 'k2': s_k2, 'map2': s_map2, 'd': s_d, 'c': s_c, 'k3': s_k3,
         'e': s_e, 'f': s_f, 'g': s_g, 'h': s_h, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
