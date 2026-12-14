# S2E06 兵马俑 C 版整片镜头表（第一人称穿越视角）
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
def L(i, k=0):
    assert k < len(T[i]['subs']), (i, k)
    return T[i]['subs'][k]['start']

# 俑坑俯瞰图上的标注（768 坐标，示意）
M = dict(一号坑=(384, 600))

def s_open(f):                       # 角标 1974年 + 俑坑全图俯冲
    t = f / FPS; pl = plate('m'); t1 = L(1) - 0.2
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.06, cx=384, cy=560, cx1=384, cy1=600, sway=1.0)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.04, vign=0.34, light=pl.fwd(384, 60, 0.0), dust_n=40, seed=1, zoom=c['z'])
    h = hud(f, ('1974年', 0.0), ('西安临潼 · 俑坑全景', 1.0), src='一号坑 · 画面AI生成示意')
    chip(h, LEFT, 560, '1974年', 1.0, col=AMB, sz=34)
    bigcard(h, f, [(0.0, '兵马俑刚出土时'), (L(0, 1), '是彩色的')])
    P.subtitle(h, f); return img, h

_NZ = None
def flake_mask(u, shape):
    global _NZ
    if _NZ is None or _NZ.shape != shape:
        rng = np.random.default_rng(7)
        a = cv2.resize(rng.random((shape[0] // 40, shape[1] // 40)).astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
        b = cv2.resize(rng.random((shape[0] // 9, shape[1] // 9)).astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
        _NZ = np.clip(0.65 * a + 0.35 * b, 0, 1)
    return np.clip((u * 1.25 - _NZ) / 0.06, 0, 1)[..., None]

def s_k1(f):                         # 彩绘俑特写 → 颜色一片片掉光（关键帧1）
    t = f / FPS; pl = plate('k1'); pb = plate('k1b'); t0, t1 = L(1) - 0.2, L(3) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4)
    u = cosu(t, L(1, 2), L(1, 3) + 2.0)
    if u > 0:
        Mk = flake_mask(u, pl.img.shape[:2]); B = pb.img
        c['paint'] = lambda im: im * (1 - Mk) + B * Mk
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.04, light=pl.fwd(384, 80, 0.0), dust_n=50, seed=2, zoom=c['z'])
    h = hud(f, ('1974年', 0.0), ('一号坑 · 探方', 1.0), src='彩绘遇空气后会快速起翘脱落 · 画面AI生成示意')
    bigcard(h, f, [(L(1), '紫 · 红 · 绿'), (L(1, 1), '一见空气'), (L(1, 2), '几分钟'), (L(1, 3), '颜色掉光了'), (L(2), '边挖边喷保护液'), (L(2, 2), '留住一部分彩绘')], small='一 · 出土', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(1), '紫', (170, 120, 230)), (L(1) + 0.45, '红', ZHU), (L(1) + 0.9, '绿', GRN)], sz=30)
    if f >= fr(L(1, 2)):
        panel(h, 1032, 1000, '几分钟', '彩绘起翘脱落', vis(f, L(1, 2)))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 1974 打井
    t = f / FPS; pl = plate('a'); t0, t1 = L(3) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=760, sway=1.6, walk=0.8)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.05, light=pl.fwd(600, 60, 0.0), dust_n=50, seed=3, zoom=c['z'])
    h = hud(f, ('1974年', 0.0), ('西安临潼 · 西杨村', 1.0))
    bigcard(h, f, [(L(3), '1974年 · 临潼'), (L(3, 2), '农民打井'), (L(3, 4), '挖出一颗陶土人头'), (L(4), '秦始皇的地下军团')], small='二 · 发现', t_small=t0)
    chip(h, LEFT, 1000, '杨志发等村民', vis(f, L(3, 3)), col=MI, sz=28)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 一号坑全景军阵（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(5) - 0.3, L(8) - 0.2
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.10, a0=0.03, a1=0.10, cx=384, cy=520, sway=1.4, walk=1.0)
    img, dep = pl.warp(c)
    sun = pl.fwd(384, 40, 0.0)
    img = P.rays(img, sun, amt=0.20, thr=0.84)
    img = finish(img, f, warm=0.05, light=sun, dust_n=60, seed=4, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('一号坑 · 军阵', 1.0), src='八千余件为三坑估算总数 · 画面AI生成示意')
    bigcard(h, f, [(L(5), '规模有多大？'), (L(6), '三个俑坑'), (L(6, 1), '八千多个陶土士兵'), (L(7), '最大的一号坑'), (L(7, 3), '六千人上下')], small='三 · 规模', t_small=t0)
    if f < fr(L(7)):
        panel(h, 1032, 1000, '8000+', '三坑估算 · 陶俑', vis(f, L(6, 1)))
        list_chips(h, f, LEFT, 1000, [(L(6, 2), '战车 100+', AMB), (L(6, 3), '陶马 600+', AMB)], sz=28)
    else:
        panel(h, 1032, 1000, '230 米', '一号坑长 · 宽 62 米', vis(f, L(7, 1)))
        chip(h, LEFT, 1000, '约 6000 人', vis(f, L(7, 3)), col=ZHU, sz=30)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 二号坑混编 · 三号坑指挥部
    t = f / FPS; pl = plate('b'); t0, t1 = L(8) - 0.2, L(9) - 0.2
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.4)
    img, dep = pl.warp(c)
    sun = pl.fwd(420, 30, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.85)
    img = finish(img, f, warm=0.04, light=sun, dust_n=50, seed=5, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('二号坑 · 混编', 1.0))
    bigcard(h, f, [(L(8), '二号坑 · 混编'), (L(8, 1), '三号坑 · 指挥部')], small='三 · 规模', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(8) + 0.4, '骑兵', AMB), (L(8) + 1.0, '弩兵', AMB), (L(8) + 1.6, '战车', AMB), (L(8, 1), '三号坑 · 60 多俑', ZHU)], sz=28)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 一米八 · 三百多斤
    t = f / FPS; pl = plate('c'); t0, t1 = L(9) - 0.2, L(10) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.06, cx=384, cy=520, sway=1.4)
    img, dep = pl.warp(c)
    img = P.rays(img, pl.fwd(384, 20, 0.0), amt=0.14, thr=0.86)
    img = finish(img, f, warm=0.04, light=pl.fwd(384, 20, 0.0), dust_n=40, seed=6, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('一号坑 · 近看', 1.0))
    bigcard(h, f, [(L(9), '一米八左右'), (L(9, 1), '重的三百多斤'), (L(9, 2), '比一般人还高大')], small='三 · 规模', t_small=t0)
    panel(h, 1032, 1000, '≈1.8 米', '陶俑身高', vis(f, L(9)))
    chip(h, LEFT, 1000, '300+ 斤', vis(f, L(9, 1)), col=AMB, sz=30)
    P.subtitle(h, f); return img, h

FACES = [(155, 645), (395, 645), (630, 645), (130, 780), (393, 780), (655, 775)]
def s_k3(f):                         # 脸部特写拼图（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(10) - 0.3, L(13) - 0.2
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.07, cx=384, cy=620, sway=1.4)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.06, exp=-0.01, vign=0.38, light=pl.fwd(80, 900, 0.0), dust_n=50, seed=7, zoom=c['z'], dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('秦', 0.0), ('制俑作坊 · 灯下', 1.0), src='“千人千面”：至今未见两张完全相同的脸 · 画面AI生成示意')
    bigcard(h, f, [(L(10), '最绝的是脸'), (L(11), '分块做 · 再拼起来'), (L(11, 3), '脸一笔一笔修'), (L(12), '千人千面')], small='四 · 千人千面', t_small=t0)
    if f < fr(L(12)):
        list_chips(h, f, LEFT, 1000, [(L(11, 1), '头', AMB), (L(11, 1) + 0.4, '身子', AMB), (L(11, 1) + 0.8, '手', AMB)], sz=28)
    else:
        for i, (x, y) in enumerate(FACES):
            a = vis(f, L(12) + 0.25 * i)
            if a <= 0: continue
            p = pl.fwd(x, y, None); r = 78 * c['z']
            h.d.rectangle((p[0] - r, p[1] - r * 1.15, p[0] + r, p[1] + r * 1.15), outline=[AMB, ZHU, DAI, GRN, AMB, ZHU][i] + (int(255 * a),), width=4)
            h.text((p[0] - r + 8, p[1] - r * 1.15 - 22), '#%d' % (i + 1), 26, MI, a, anchor='lm')
        chip(h, LEFT, 1000, '没有两张一样', vis(f, L(12, 1)), col=ZHU, sz=30)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 甲片 · 鞋底针脚 · 工匠名字
    t = f / FPS; pl = plate('d'); t0, t1 = L(13) - 0.2, L(15) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.08, cx=384, cy=640, sway=1.4)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.04, light=pl.fwd(150, 60, 0.0), dust_n=30, seed=8, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('跪射俑 · 背后', 1.0), src='物勒工名：器物刻上工匠名 · 画面AI生成示意')
    bigcard(h, f, [(L(13), '发型 · 胡子都不一样'), (L(13, 2), '甲片 · 鞋底针脚'), (L(14), '刻着工匠的名字'), (L(14, 2), '查得到人')], small='四 · 千人千面', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(13), '发型', MI), (L(13, 1), '胡子', MI), (L(13, 2), '甲片', AMB), (L(13, 2) + 1.2, '鞋底针脚', AMB)], sz=26)
    panel(h, 1032, 1000, '物勒工名', '干得不好 · 查得到人', vis(f, L(14)), col=ZHU)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 青铜剑 · 弩机
    t = f / FPS; pl = plate('e'); t0, t1 = L(15) - 0.3, L(17) - 0.2
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.07, cx=384, cy=640, sway=1.4)
    img, dep = pl.warp(c)
    img = P.rays(img, pl.fwd(400, 40, 0.0), amt=0.14, thr=0.86)
    img = finish(img, f, warm=0.05, light=pl.fwd(470, 420, 0.0), dust_n=50, seed=9, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('一号坑 · 兵器', 1.0))
    bigcard(h, f, [(L(15), '武器是真的'), (L(16), '青铜剑 · 青铜弩机'), (L(16, 1), '埋了两千两百年'), (L(16, 2), '出土时还闪着光')], small='五 · 兵器', t_small=t0)
    panel(h, 1032, 1000, '2200 年', '埋在地下', vis(f, L(16, 1)))
    P.subtitle(h, f); return img, h

def s_f(f):                          # 标准化 · 铬
    t = f / FPS; pl = plate('f'); t0, t1 = L(17) - 0.2, L(19) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.07, cx=384, cy=640, sway=1.4)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.06, exp=-0.01, vign=0.38, light=pl.fwd(600, 200, 0.0), dust_n=40, seed=10, zoom=c['z'], dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('秦', 0.0), ('兵器作坊', 1.0), src='2019年《Scientific Reports》：铬多来自漆，防锈主要靠土壤 · 画面AI生成示意')
    if f < fr(L(18)):
        bigcard(h, f, [(L(17), '零件尺寸几乎一样'), (L(17, 1), '坏了能互相换'), (L(17, 3), '标准化生产')], small='五 · 兵器', t_small=t0)
        chip(h, LEFT, 1000, '可互换零件', vis(f, L(17, 1)), col=AMB, sz=30)
    else:
        bigcard(h, f, [(L(18), '表面检测出铬'), (L(18, 1), '“防锈黑科技”？'), (L(18, 2), '2019年的研究'), (L(18, 3), '铬多半来自漆'), (L(18, 5), '主要靠这里的土')], small='五 · 兵器', t_small=t0)
        list_chips(h, f, LEFT, 1000, [(L(18), '现象：表面有铬', MI), (L(18, 1), '传言：人工防锈', DAI), (L(18, 3), '研究：铬多来自漆', AMB), (L(18, 5), '不锈：主要靠土', GRN)], sz=26)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 走向封土堆
    t = f / FPS; pl = plate('g'); t0, t1 = L(19) - 0.3, L(21) - 0.2
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.10, a0=0.03, a1=0.10, cx=384, cy=600, sway=1.4, walk=1.4)
    img, dep = pl.warp(c)
    img = P.mist(img, dep, f, amt=0.10, col=(1.0, 0.93, 0.82))
    img = finish(img, f, warm=0.05, light=pl.fwd(384, 120, 0.0), dust_n=40, seed=11, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('骊山北麓 · 封土堆', 1.0))
    bigcard(h, f, [(L(19), '这只是陪葬坑'), (L(20), '真正的陵墓'), (L(20, 1), '封土堆下面'), (L(20, 2), '至今没挖')], small='六 · 地宫', t_small=t0)
    panel(h, 1032, 1000, '1 公里多', '俑坑 → 封土堆', vis(f, L(20, 1)))
    P.subtitle(h, f); return img, h

def s_h(f):                          # 水银江河（想象）· 汞异常
    t = f / FPS; pl = plate('h'); t0, t1 = L(21) - 0.2, L(24) - 0.3
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.08, cx=384, cy=640, sway=1.2)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=-0.01, exp=-0.02, vign=0.42, light=pl.fwd(470, 1000, 0.0), dust_n=40, seed=12, zoom=c['z'], dcol=(0.85, 0.9, 1.0))
    h = hud(f, ('秦', 0.0), ('地宫 · 想象示意', 1.0), src='《史记·秦始皇本纪》：以水银为百川江河大海 · 地宫画面为想象')
    bigcard(h, f, [(L(21), '司马迁写过'), (L(21, 1), '水银做江河大海'), (L(22), '现代人测过'), (L(22, 1), '汞含量异常偏高'), (L(23), '还没人见过')], small='六 · 地宫', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(21), '史记记载', MI), (L(22, 1), '封土汞异常 · 实测', AMB), (L(23), '地宫全貌 · 未知', ZHU)], sz=26)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 封土堆收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(24) - 0.3, L(28) - 0.3
    c = cam(t, t0, t1, 13, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.2)
    img, dep = pl.warp(c)
    sun = pl.fwd(560, 470, 0.0)
    img = P.rays(img, sun, amt=0.16, thr=0.85)
    img = finish(img, f, warm=0.06, light=sun, dust_n=40, seed=13, zoom=c['z'])
    h = hud(f, ('秦', 0.0), ('秦始皇陵 · 日落', 1.0))
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, t0), anchor='mm')
    bigcard(h, f, [(L(24, 1), '秦始皇陵'), (L(24, 2), '该不该挖？'), (L(25), '挖了怕毁'), (L(25, 1), '不挖又好奇'), (L(26), '你站哪边？')])
    a1, a2 = vis(f, L(25)), vis(f, L(25, 1))
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '挖', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 90, 140), a=0.9 * a2); h.text((W / 2 + 180, 1245), '不挖', 48, MI, a2, anchor='mm')
    chip(h, LEFT, 1000, '评论区聊聊', vis(f, L(27)), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：科举
    t = f / FPS; pl = plate('i'); t0 = L(28) - 0.3
    c = cam(t, t0, NF / FPS, 14, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img, dep = pl.warp(c)
    img = finish(img, f, warm=0.06, exp=-0.02, vign=0.40, light=pl.fwd(150, 880, 0.0), dust_n=40, seed=14, zoom=c['z'], dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('下集', 0.0), ('贡院 · 号舍', 1.0))
    bigcard(h, f, [(L(28), '下一集'), (L(28, 1), '科举'), (L(28, 2), '一千三百年'), (L(28, 3), '一张考卷改命')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('k1', L(1) - 0.2), ('a', L(3) - 0.3), ('k2', L(5) - 0.3), ('b', L(8) - 0.2), ('c', L(9) - 0.2),
        ('k3', L(10) - 0.3), ('d', L(13) - 0.2), ('e', L(15) - 0.3), ('f', L(17) - 0.2), ('g', L(19) - 0.3), ('h', L(21) - 0.2),
        ('k4', L(24) - 0.3), ('i', L(28) - 0.3)]
SHOTS = {'open': s_open, 'k1': s_k1, 'a': s_a, 'k2': s_k2, 'b': s_b, 'c': s_c, 'k3': s_k3, 'd': s_d, 'e': s_e, 'f': s_f,
         'g': s_g, 'h': s_h, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
