# S2E16 北京中轴线 C 版整片镜头表（第一人称穿越视角）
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
RED = (190, 60, 50)

def s_open(f):                       # 角标 + 中轴线光轨俯冲（关键帧1）
    t = f / FPS; pl = plate('m'); t1 = L(3) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.20, a0=0.02, a1=0.07, cx=384, cy=600, cy1=520, sway=1.0)
    img = std(pl, c, f, 1, warm=0.03, lx=384, ly=180, rays=0.06, mist=0.03)
    h = hud(f, ('始建 · 公元1267年', 0.0), ('北京 · 中轴线', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(0.0, '看不见的线'), (L(1), '7.8公里'), (at(1, '永定门'), '南起永定门'), (at(1, '钟鼓楼'), '北到钟鼓楼'), (L(2), '正阳门'), (at(2, '天安门'), '天安门'), (at(2, '故宫'), '故宫'), (at(2, '景山'), '景山'), (at(2, '围着它长'), '城围着它长')])
    panel(h, 1032, 1000, '7.8 公里', '永定门 → 钟鼓楼', vis(f, L(1)))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 元大都 · 万宁桥
    t = f / FPS; pl = plate('a'); t0, t1 = L(3) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.6)
    img = std(pl, c, f, 2, warm=0.06, lx=420, ly=120, mist=0.05)
    h = hud(f, ('元 · 公元1267年', 0.0), ('大都 · 万宁桥', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(3), '不是明朝才有'), (L(4), '1267年'), (at(4, '大都'), '元修大都'), (at(4, '骨架'), '定下骨架'), (L(5), '万宁桥'), (at(5, '元代修'), '元代古桥'), (at(5, '大运河'), '大运河'), (at(5, '开到这儿'), '船开到这儿')], small='一 · 来历', t_small=t0)
    panel(h, 1032, 1000, '1267', '元大都始建', vis(f, L(4)))
    P.subtitle(h, f); return img, h

def s_b(f):                          # 明清 · 永定门外城
    t = f / FPS; pl = plate('b'); t0, t1 = L(6) - 0.3, L(9) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.5)
    img = std(pl, c, f, 3, warm=0.06, lx=560, ly=120, rays=0.06)
    h = hud(f, ('明 · 嘉靖年间', L(7)), ('北京 · 永定门', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(6), '明朝迁都'), (at(6, '皇宫'), '皇宫'), (at(6, '坛庙'), '坛庙'), (at(6, '城门'), '城门'), (at(6, '线上摆'), '往线上摆'), (L(7), '修外城'), (at(7, '永定门'), '永定门'), (at(7, '拉长'), '往南拉长'), (L(8), '清朝接着用'), (at(8, '两百六十多年'), '260多年')], small='一 · 来历', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 左祖右社（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(9) - 0.3, L(14) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.6, walk=0.4)
    img = std(pl, c, f, 4, warm=0.05, lx=420, ly=120)
    h = hud(f, ('清', 0.0), ('天安门 · 左祖右社', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(9), '多讲究？'), (L(10), '左祖右社'), (at(10, '太庙'), '东 · 太庙'), (at(10, '社稷坛'), '西 · 社稷坛'), (L(11), '天坛 · 先农坛'), (at(11, '左右相对'), '左右相对'), (L(12), '祭天祭祖'), (L(13), '不是一条路'), (at(13, '天子居中'), '天子居中')], small='二 · 讲究', t_small=t0)
    chip(h, LEFT, 1000, '东 · 太庙 · 祭祖', vis(f, at(10, '太庙')), col=SAND, sz=26)
    chip(h, LEFT, 1060, '西 · 社稷坛 · 祭社稷', vis(f, at(10, '社稷坛')), col=SAND, sz=26)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 太和殿
    t = f / FPS; pl = plate('c'); t0, t1 = L(14) - 0.3, L(16) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.10, cx=384, cy=560, sway=0.6, walk=0.8)
    img = std(pl, c, f, 5, warm=0.05, lx=420, ly=120)
    h = hud(f, ('今天', 0.0), ('故宫 · 太和殿', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(14), '端门'), (at(14, '午门'), '午门'), (at(14, '太和门'), '太和门'), (at(14, '一道接一道'), '一道接一道'), (L(15), '太和殿'), (at(15, '最大'), '紫禁城最大')], small='三 · 正中', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 景山俯瞰（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(16) - 0.3, L(19) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.14, cx=384, cy=620, cy1=580, sway=0.6, walk=0.4)
    img = std(pl, c, f, 6, warm=0.06, lx=420, ly=110, rays=0.08)
    h = hud(f, ('今天', 0.0), ('景山 · 万春亭', 1.0), src='梁思成《北京——都市计划的无比杰作》 · 画面AI生成示意')
    bigcard(h, f, [(L(16), '景山顶'), (at(16, '最震撼'), '最震撼'), (L(17), '金色屋顶'), (at(17, '笔直'), '一线切过'), (at(17, '对称'), '两边对称'), (L(18), '梁思成'), (at(18, '壮美秩序'), '壮美秩序')], small='三 · 正中', t_small=t0)
    panel(h, 1032, 1000, '梁思成', '1951年', vis(f, L(18)))
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 钟鼓楼（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(19) - 0.3, L(21) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.08, cx=384, cy=560, sway=0.6, walk=0.4)
    img = std(pl, c, f, 7, warm=0.06, lx=200, ly=300)
    h = hud(f, ('今天', 0.0), ('北京 · 钟鼓楼', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(19), '线的北头'), (at(19, '钟鼓楼'), '钟鼓楼'), (L(20), '晨钟暮鼓'), (at(20, '时辰'), '全城报时'), (at(20, '大铜钟'), '明代铜钟'), (at(20, '六十三吨'), '约63吨')], small='四 · 北头', t_small=t0)
    panel(h, 1032, 1000, '约63吨', '钟楼大铜钟', vis(f, at(20, '六十三吨')))
    P.subtitle(h, f); return img, h

def s_d(f):                          # 2024 世界遗产
    t = f / FPS; pl = plate('d'); t0, t1 = L(21) - 0.3, L(23) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.10, cx=384, cy=560, sway=0.6, walk=0.5)
    img = std(pl, c, f, 8, warm=0.03, lx=384, ly=420)
    h = hud(f, ('2024年7月', 0.0), ('北京 · 永定门', 1.0), src='联合国教科文组织世界遗产名录 · 画面AI生成示意')
    bigcard(h, f, [(L(21), '2024年7月'), (at(21, '世界遗产'), '世界遗产'), (L(22), '不是一座宫殿'), (at(22, '一整条线'), '一整条线'), (at(22, '十五处'), '15处遗产')], small='五 · 申遗', t_small=t0)
    panel(h, 1032, 1000, '15 处', '遗产构成要素', vis(f, at(22, '十五处')))
    P.subtitle(h, f); return img, h

def s_k4b(f):                        # 收尾站队
    t = f / FPS; pl = plate('k4'); t0, t1 = L(23) - 0.3, L(26) - 0.3
    c = cam(t, t0, t1, 9, z0=1.10, z1=1.20, cx=384, cy=520, sway=0.6, walk=0.4)
    img = std(pl, c, f, 9, warm=0.06, lx=200, ly=300)
    h = hud(f, ('今天', 0.0), ('北京 · 钟鼓楼', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(23), '不在楼多高'), (at(23, '想清楚'), '早想清楚'), (at(23, '围着什么长'), '城围什么长'), (L(24), '700多年'), (at(24, '没断'), '还没断'), (L(25), '先看哪个？'), (at(25, '评论区'), '评论区站队')])
    a = vis(f, L(25))
    for k, (s, col) in enumerate([('故宫', RED), ('景山看中轴', (40, 100, 150))]):
        x0 = W / 2 - 330 + k * 340
        h.pill((x0, 1200, x0 + 310, 1290), fill=col, a=0.9 * a); h.text((x0 + 155, 1245), s, 42, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：杭州
    t = f / FPS; pl = plate('i'); t0 = L(26) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 10, warm=0.05, lx=560, ly=140, rays=0.06, mist=0.05)
    h = hud(f, ('下集', 0.0), ('杭州 · 西湖', 1.0))
    bigcard(h, f, [(L(26), '下一集'), (at(26, '杭州'), '杭州'), (at(26, '一个湖'), '一个湖'), (at(26, '一千多年'), '一千多年')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', L(3) - 0.3), ('b', L(6) - 0.3), ('k2', L(9) - 0.3), ('c', L(14) - 0.3), ('k3', L(16) - 0.3),
        ('k4', L(19) - 0.3), ('d', L(21) - 0.3), ('k4b', L(23) - 0.3), ('i', L(26) - 0.3)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'k2': s_k2, 'c': s_c, 'k3': s_k3, 'k4': s_k4, 'd': s_d, 'k4b': s_k4b, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
