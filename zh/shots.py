# S2E04 郑和下西洋 C 版整片镜头表（第一人称穿越视角）
# 镜头原则（用户 2026-12-13/14）：只留慢而顺的推拉 + 轻微行走感；低频漂移整体平移，手臂层与场景同步；转场 8 帧溶解。
import math
import numpy as np, cv2
import pov as P
from pov import W, H, FPS, ZHU, AMB, MI, DAI, GRN, LEFT, vis, fr, ease, shake

WHITE = (255, 255, 255)
NF = int(round(140.895 * FPS))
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


# ---------------------------------------------------------------- 航线图（m 底图，768 坐标）
M = dict(南京=(725, 395), 长乐=(712, 440), 占城=(645, 560), 暹罗=(598, 572), 满剌加=(590, 652), 苏门答腊=(545, 640),
         锡兰=(440, 630), 古里=(396, 590), 忽鲁谟斯=(265, 470), 阿拉伯=(190, 590), 木骨都束=(170, 680), 麻林=(140, 752))
R1 = [M['南京'], (740, 425), M['长乐'], (700, 490), (668, 530), M['占城'], (630, 590), (612, 615), M['满剌加'], M['苏门答腊']]
R2 = [M['苏门答腊'], (500, 640), M['锡兰'], (420, 615), M['古里']]
R3 = [M['古里'], (330, 560), (300, 520), (280, 490), M['忽鲁谟斯']]
R4 = [M['古里'], (320, 600), (250, 600), M['阿拉伯']]
R5 = [M['古里'], (300, 640), (220, 670), M['木骨都束'], (160, 715), M['麻林']]
SIAM = [M['占城'], (620, 575), M['暹罗']]

def s_open(f):                       # 0 – 10.2  1405 + 舰队全图俯冲
    t = f / FPS; pl = plate('m')
    c = cam(t, 0.0, 10.2, 1, z0=1.0, z1=1.38, a0=0.01, a1=0.02, cx=400, cy=600, cx1=520, cy1=600, sway=1.2)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('1405年', 0.0), ('案头海图 · 西洋', 1.0), src='航线为示意 · 画面AI生成示意')
    h.text((W / 2, 196), '六百多年前', 34, AMB, vis(f, 0.0), anchor='mm')
    bigcard(h, f, [(0.0, '一支中国舰队'), (3.33, '开到非洲东海岸'), (6.66, '比哥伦布早87年')])
    k = prog(t, 0.6, 4.6)
    path(h, pl, R1 + R2[1:], min(1, k * 1.0), AMB, vis(f, 0.6), w=6)
    path(h, pl, R5, prog(t, 3.3, 5.0), AMB, vis(f, 3.3), w=6)
    place(h, pl, *M['南京'], '南京', vis(f, 0.6), dx=-14, anchor='rm')
    place(h, pl, *M['麻林'], '非洲东海岸', vis(f, 4.4))
    panel(h, 1032, 1000, '87 年', '1405 → 1492 哥伦布', vis(f, 8.54))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 10.2 – 19.4  郑和是谁
    t = f / FPS; pl = plate('a')
    c = cam(t, 10.2, 19.4, 2, z0=1.0, z1=1.06, cx=384, cy=640, sway=1.8, walk=1.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10, col=(0.9, 0.92, 0.95))
    img = finish(img, f, warm=0.0, exp=-0.02, light=pl.fwd(500, 150, 0.0), dust_n=40, seed=11, zoom=c['z'])
    h = hud(f, ('洪武年间', 0.0), ('北平 · 燕王府', 1.0))
    bigcard(h, f, [(10.39, '领队的人叫郑和'), (12.02, '本名马和 · 云南人'), (15.48, '少年被俘'), (17.24, '进了燕王府')], small='一 · 郑和', t_small=10.2)
    list_chips(h, f, LEFT, 1000, [(12.02, '本名 马和', AMB), (13.26, '云南人', MI), (14.24, '信伊斯兰教', DAI), (18.42, '太监', ZHU)], sz=28)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 19.4 – 28.0  永乐三年 下西洋
    t = f / FPS; pl = plate('b')
    c = cam(t, 19.4, 28.0, 3, z0=1.0, z1=1.06, cx=384, cy=620, sway=1.8)
    img, dep = pl.warp(c)
    sun = pl.fwd(384, 150, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.87)
    img = finish(img, f, warm=0.04, light=sun, dust_n=50, seed=12, zoom=c['z'])
    h = hud(f, ('1405年', 0.0), ('南京 · 宫城', 1.0))
    bigcard(h, f, [(19.58, '永乐三年'), (22.41, '朱棣派他下西洋'), (25.2, '前后七次'), (26.28, '跑了28年')], small='一 · 郑和', t_small=19.4)
    panel(h, 1032, 1000, '28 年', '1405—1433 · 七次', vis(f, 26.28))
    P.subtitle(h, f); return img, h

def s_c(f):                          # 28.0 – 37.05  船队规模
    t = f / FPS; pl = plate('c')
    c = cam(t, 28.0, 37.05, 4, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.8)
    img, dep = pl.warp(c)
    sun = pl.fwd(420, 120, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.86)
    img = finish(img, f, warm=0.05, light=sun, dust_n=30, seed=13, zoom=c['z'])
    h = hud(f, ('永乐年间', 0.0), ('宝船船尾 · 西洋', 1.0), src='《明史·郑和传》：将士卒二万七千八百余人 · 画面AI生成示意')
    bigcard(h, f, [(28.07, '船队有多大？'), (29.3, '两百多艘船'), (30.65, '两万七千多人'), (35.43, '一座会走的城')], small='二 · 船队', t_small=28.0)
    panel(h, 1032, 960, '200+ 艘', '大小船只', vis(f, 29.3))
    panel(h, 1032, 1110, '27000+ 人', '随船将士', vis(f, 30.65), col=DAI)
    list_chips(h, f, LEFT, 1000, [(31.95, '宝船', AMB), (32.67, '马船', MI), (33.39, '粮船', GRN), (34.05, '战船', ZHU)], sz=28)
    P.subtitle(h, f); return img, h

def s_k1(f):                         # 37.05 – 46.8  宝船尺度（关键帧1）
    t = f / FPS; pl = plate('k1')
    c = cam(t, 37.05, 46.8, 5, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.8)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10)
    sun = pl.fwd(600, 300, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, light=sun, dust_n=60, seed=14, zoom=c['z'])
    h = hud(f, ('1405年', 0.0), ('南京 · 龙江船厂', 1.0), src='宝船尺寸据《明史》，学界有争议 · 哥伦布旗舰为估算 · 画面AI生成示意')
    bigcard(h, f, [(37.24, '最大的宝船'), (38.43, '史书记载长44丈'), (40.99, '一百多米'), (42.82, '哥伦布的旗舰'), (45.01, '只有二十米上下')], small='二 · 船队', t_small=37.05)
    panel(h, 1032, 960, '44 丈', '史书记载 · 一百多米', vis(f, 38.43))
    a = vis(f, 42.82)
    if a > 0:
        x0, y0 = LEFT, 1180
        u1 = prog(t, 42.82, 43.8); u2 = prog(t, 45.01, 45.8)
        h.text((x0, y0), '宝船', 26, MI, a, anchor='lm'); h.pill((x0 + 110, y0 - 16, x0 + 110 + 400 * u1, y0 + 16), fill=AMB, a=0.9 * a)
        h.text((x0, y0 + 56), '哥伦布', 26, MI, a, anchor='lm'); h.pill((x0 + 110, y0 + 40, x0 + 110 + max(1, 80 * u2), y0 + 72), fill=DAI, a=0.9 * a)
    P.subtitle(h, f); return img, h

def s_route(f):                      # 46.8 – 57.55  航线一站一站
    t = f / FPS; pl = plate('m')
    c = cam(t, 46.8, 57.55, 6, z0=1.32, z1=1.22, a0=0.01, a1=0.01, cx=640, cy=520, cx1=470, cy1=600, sway=1.2)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.03, vign=0.36)
    h = hud(f, ('永乐年间', 0.0), ('航线 · 南京→古里', 1.0), src='航线为示意 · 画面AI生成示意')
    bigcard(h, f, [(47.01, '一站一站开出去'), (49.14, '占城 暹罗 满剌加'), (51.34, '苏门答腊 锡兰 古里'), (54.29, '古里＝今卡利卡特')], small='三 · 航线', t_small=46.8)
    place(h, pl, *M['南京'], '南京', vis(f, 46.9), dx=-14, anchor='rm')
    path(h, pl, R1, prog(t, 47.3, 52.0), AMB, vis(f, 47.3), w=7)
    path(h, pl, SIAM, prog(t, 49.6, 50.4), AMB, vis(f, 49.6), w=5, glow=False)
    place(h, pl, *M['占城'], '占城', vis(f, 49.14))
    place(h, pl, *M['暹罗'], '暹罗', vis(f, 49.7), dx=-14, anchor='rm')
    place(h, pl, *M['满剌加'], '满剌加', vis(f, 50.3), dy=28)
    path(h, pl, R2, prog(t, 51.34, 53.5), AMB, vis(f, 51.34), w=7)
    place(h, pl, *M['苏门答腊'], '苏门答腊', vis(f, 51.5), dx=-14, dy=30, anchor='rm')
    place(h, pl, *M['锡兰'], '锡兰', vis(f, 52.4), dy=28)
    place(h, pl, *M['古里'], '古里', vis(f, 53.0), dx=-14, anchor='rm')
    chip(h, LEFT, 1300, '古里 ＝ 卡利卡特（印度西南海岸）', vis(f, 54.29), col=DAI, sz=26)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 57.55 – 63.75  马六甲（关键帧2）
    t = f / FPS; pl = plate('k2')
    c = cam(t, 57.55, 63.75, 7, z0=1.0, z1=1.06, cx=384, cy=600, sway=1.8, walk=1.0)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    sun = pl.fwd(560, 260, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, light=sun, dust_n=50, seed=15, zoom=c['z'])
    h = hud(f, ('永乐年间', 0.0), ('满剌加 · 船队仓库', 1.0), src='马欢《瀛涯胜览》记满剌加设仓库 · 画面AI生成示意')
    bigcard(h, f, [(57.75, '满剌加＝马六甲'), (59.84, '建了仓库'), (61.88, '每次停靠补给')], small='三 · 航线', t_small=57.55)
    list_chips(h, f, LEFT, 1000, [(59.84, '仓库', AMB), (61.88, '补给 · 中转', DAI)], sz=28)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 63.75 – 69.0  印度洋 · 波斯湾
    t = f / FPS; pl = plate('d')
    c = cam(t, 63.75, 69.0, 8, z0=1.0, z1=1.05, cx=384, cy=600, sway=1.8)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10, col=(1.0, 0.95, 0.85))
    img = finish(img, f, warm=0.04, light=pl.fwd(384, 150, 0.0), dust_n=40, seed=16, zoom=c['z'])
    h = hud(f, ('永乐年间', 0.0), ('忽鲁谟斯 · 波斯湾', 1.0))
    bigcard(h, f, [(63.93, '后几次远航'), (65.14, '过了印度洋'), (66.68, '进了波斯湾'), (67.7, '到了阿拉伯半岛')], small='三 · 航线', t_small=63.75)
    list_chips(h, f, LEFT, 1000, [(65.14, '印度洋', DAI), (66.68, '波斯湾 · 忽鲁谟斯', AMB), (67.7, '阿拉伯半岛', MI)], sz=28)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 69.0 – 76.8  非洲东海岸 + 长颈鹿（关键帧3）
    t = f / FPS; pl = plate('k3')
    c = cam(t, 69.0, 76.8, 9, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.8)
    img, dep = pl.warp(c)
    sun = pl.fwd(600, 250, 0.0)
    img = P.rays(img, sun, amt=0.14, thr=0.86)
    img = finish(img, f, warm=0.05, light=sun, dust_n=50, seed=17, zoom=c['z'])
    h = hud(f, ('永乐年间', 0.0), ('非洲东海岸 · 麻林', 1.0))
    bigcard(h, f, [(69.1, '非洲东海岸'), (73.31, '最出名的东西'), (75.48, '一只长颈鹿')], small='三 · 航线', t_small=69.0)
    chip(h, LEFT, 1000, '木骨都束 · 今摩加迪沙', vis(f, 69.6), col=DAI, sz=26)
    chip(h, LEFT, 1070, '麻林 · 今马林迪', vis(f, 70.6), col=AMB, sz=26)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 76.8 – 86.0  长颈鹿＝麒麟
    t = f / FPS; pl = plate('e')
    c = cam(t, 76.8, 86.0, 10, z0=1.0, z1=1.06, cx=384, cy=600, sway=1.8)
    img, dep = pl.warp(c)
    sun = pl.fwd(600, 200, 0.0)
    img = P.rays(img, sun, amt=0.12, thr=0.87)
    img = finish(img, f, warm=0.05, light=sun, dust_n=40, seed=18, zoom=c['z'])
    h = hud(f, ('1414年', 0.0), ('南京 · 宫城', 1.0), src='沈度《瑞应麒麟颂》：永乐甲午秋九月，麒麟出榜葛剌国 · 画面AI生成示意')
    bigcard(h, f, [(76.99, '1414年 送到南京'), (79.58, '被当成了麒麟'), (82.38, '满朝文武'), (84.01, '盛世祥瑞')], small='四 · 麒麟', t_small=76.8)
    panel(h, 1032, 1000, '1414 年', '长颈鹿 → 「麒麟」', vis(f, 79.58))
    P.subtitle(h, f); return img, h

def s_f(f):                          # 86.0 – 99.3  去干什么
    t = f / FPS; pl = plate('f')
    c = cam(t, 86.0, 99.3, 11, z0=1.0, z1=1.07, cx=384, cy=600, sway=1.8)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.04, light=pl.fwd(200, 200, 0.0), dust_n=40, seed=19, zoom=c['z'])
    h = hud(f, ('永乐年间', 0.0), ('宝船甲板 · 互赠', 1.0))
    bigcard(h, f, [(86.13, '郑和去干什么？'), (87.73, '主要不是打仗'), (88.94, '也没有占地殖民'), (90.64, '宣扬国威'), (91.98, '各国来朝贡')], small='五 · 目的', t_small=86.0)
    list_chips(h, f, LEFT, 1000, [(93.97, '丝绸 →', AMB), (94.9, '瓷器 →', AMB)], head='带去', t_head=93.97)
    x0 = 1032 - 260
    list_chips(h, f, x0, 1000, [(95.86, '← 香料', GRN), (96.8, '← 珍宝', GRN), (97.78, '← 各国使节', DAI)], head='换回', t_head=95.86)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 99.3 – 103.9  万国来朝
    t = f / FPS; pl = plate('g')
    c = cam(t, 99.3, 103.9, 12, z0=1.0, z1=1.05, cx=384, cy=600, sway=1.8, walk=1.0)
    img, dep = pl.warp(c)
    sun = pl.fwd(384, 150, 0.0)
    img = P.rays(img, sun, amt=0.12, thr=0.87)
    img = finish(img, f, warm=0.05, light=sun, dust_n=40, seed=20, zoom=c['z'])
    h = hud(f, ('永乐年间', 0.0), ('南京 · 各国使节', 1.0))
    bigcard(h, f, [(99.48, '给的多'), (100.35, '拿的少'), (101.21, '「万国来朝」的面子')], small='五 · 目的', t_small=99.3)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 103.9 – 114.8  停了
    t = f / FPS; pl = plate('h')
    c = cam(t, 103.9, 114.8, 13, z0=1.06, z1=1.0, cx=384, cy=600, sway=1.6)   # 缓慢后拉
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.12, col=(0.85, 0.87, 0.9))
    img = finish(img, f, warm=-0.01, exp=-0.04, vign=0.40, dust_n=30, seed=21, zoom=c['z'], dcol=(0.9, 0.9, 0.9))
    h = hud(f, ('1433年后', 0.0), ('船厂 · 宝船闲置', 1.0))
    bigcard(h, f, [(104.03, '只跑了28年'), (106.99, '1433年最后一次回来'), (109.52, '朝廷再也不派了'), (111.2, '那一年'), (113.51, '离哥伦布出海还有59年')], small='六 · 关门', t_small=103.9)
    panel(h, 1032, 1000, '59 年', '1433 → 1492', vis(f, 112.07), col=ZHU)
    P.subtitle(h, f); return img, h

def s_i(f):                          # 114.8 – 118.3  档案被烧（传说）
    t = f / FPS; pl = plate('i')
    c = cam(t, 114.8, 118.3, 14, z0=1.0, z1=1.05, cx=384, cy=600, sway=1.4)
    img, dep = pl.warp(c)
    fire = pl.fwd(420, 640, 0.0)
    img = finish(img, f, warm=0.06, exp=-0.02, light=fire, dust_n=60, seed=22, zoom=c['z'], dcol=(1.0, 0.7, 0.4))
    h = hud(f, ('传说', 0.0), ('兵部 · 档案库', 1.0), src='档案被焚为传说，史料存疑 · 画面AI生成示意')
    bigcard(h, f, [(114.96, '传说航海档案'), (116.95, '后来被人烧了')], small='六 · 关门', t_small=114.8)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 118.3 – 132.4  海门关闭 + 值吗（关键帧4）
    t = f / FPS; pl = plate('k4')
    c = cam(t, 118.3, 132.4, 15, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.6)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.08)
    img = finish(img, f, warm=0.03, exp=-0.02, light=pl.fwd(384, 250, 0.0), dust_n=30, seed=23, zoom=c['z'])
    h = hud(f, ('1433年', 0.0), ('海港 · 远洋的大门关上', 1.0))
    if f < fr(124.14):
        bigcard(h, f, [(118.48, '再没有这样的远洋船队'), (121.13, '远洋的大门'), (122.45, '就此关上了')], small='六 · 关门', t_small=118.3)
    else:
        h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, 124.14), anchor='mm')
        bigcard(h, f, [(124.14, '七下西洋，换回面子'), (129.28, '你觉得，值吗？')])
    panel(h, 1032, 960, '28 年', '1405—1433 · 七下西洋', vis(f, 125.19))
    a1, a2 = vis(f, 129.99), vis(f, 130.3)
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '值', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 90, 140), a=0.9 * a2); h.text((W / 2 + 180, 1245), '不值', 48, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_j(f):                          # 132.4 – end  下集：长城
    t = f / FPS; pl = plate('j')
    c = cam(t, 132.4, 141.0, 16, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.8)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10)
    sun = pl.fwd(500, 160, 0.0)
    img = P.rays(img, sun, amt=0.2, thr=0.84)
    img = finish(img, f, warm=0.05, light=sun, dust_n=40, seed=24, zoom=c['z'])
    h = hud(f, ('明', 0.0), ('长城 · 敌楼', 1.0), src='2012年国家文物局公布历代长城总长21196.18公里 · 画面AI生成示意')
    bigcard(h, f, [(132.66, '下一集'), (133.65, '长城'), (134.93, '不是一堵墙'), (136.41, '两万多公里的防线')], small='下集预告', t_small=132.4)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', 10.2), ('b', 19.4), ('c', 28.0), ('k1', 37.05), ('route', 46.8), ('k2', 57.55), ('d', 63.75),
        ('k3', 69.0), ('e', 76.8), ('f', 86.0), ('g', 99.3), ('h', 103.9), ('i', 114.8), ('k4', 118.3), ('j', 132.4)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'c': s_c, 'k1': s_k1, 'route': s_route, 'k2': s_k2, 'd': s_d, 'k3': s_k3,
         'e': s_e, 'f': s_f, 'g': s_g, 'h': s_h, 'i': s_i, 'k4': s_k4, 'j': s_j}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
