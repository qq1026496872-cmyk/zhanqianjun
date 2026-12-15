# S2E20 重庆 C 版整片镜头表（第一人称穿越视角）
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

def s_open(f):                       # 角标 + 两江汇合全图俯冲（关键帧1）
    t = f / FPS; pl = plate('m'); t1 = L(5) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.20, a0=0.02, a1=0.07, cx=384, cy=620, cy1=580, sway=1.0)
    img = std(pl, c, f, 1, warm=0.04, lx=420, ly=110, rays=0.06, mist=0.06)
    h = hud(f, ('今天 · 朝天门', 0.0), ('长江 × 嘉陵江', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(0.0, '建在山上'), (L(1), '导航失灵'), (at(1, '一楼和二十楼'), '1楼和20楼'), (at(1, '马路'), '都通马路'), (L(2), '两江夹出'), (L(3), '朝天门汇合'), (at(3, '往上盖'), '顺坡往上盖'), (L(4), '一黄一绿'), (at(4, '分界线'), '两江分界线')])
    chip(h, LEFT, 1000, '长江 · 嘉陵江', vis(f, L(2)), col=SAND, sz=26)
    P.subtitle(h, f); return img, h

def s_a(f):                          # 巴国江州
    t = f / FPS; pl = plate('a'); t0, t1 = L(5) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.6)
    img = std(pl, c, f, 2, warm=0.04, lx=420, ly=110, mist=0.06)
    h = hud(f, ('战国 · 公元前316年', 0.0), ('江州', 1.0), src='《华阳国志》 · 画面AI生成示意')
    bigcard(h, f, [(L(5), '三千多年'), (L(6), '巴国建都'), (at(6, '江州'), '江州'), (L(7), '前316年'), (at(7, '秦灭巴国'), '秦灭巴'), (at(7, '张仪'), '张仪筑城')], small='一 · 巴', t_small=t0)
    panel(h, 1032, 1000, '前316', '张仪筑江州', vis(f, L(7)))
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 钓鱼城（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(8) - 0.3, L(13) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.14, cx=384, cy=600, sway=0.8, walk=0.6)
    img = std(pl, c, f, 3, warm=0.03, lx=420, ly=110, mist=0.05)
    h = hud(f, ('南宋 · 公元1259年', 0.0), ('合川 · 钓鱼城', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(8), '南宋末年'), (at(8, '钓鱼城'), '钓鱼城'), (L(9), '三面临江'), (at(9, '悬崖'), '城墙沿崖'), (L(10), '1243年'), (at(10, '一二七九'), '1279年'), (at(10, '三十六年'), '守了36年'), (L(11), '1259年'), (at(11, '蒙哥'), '蒙哥死城下'), (at(11, '一说'), '死因两说'), (L(12), '西征撤回'), (at(12, '上帝折鞭处'), '上帝折鞭处')], small='二 · 钓鱼城', t_small=t0)
    panel(h, 1032, 1000, '36', '年坚守', vis(f, at(10, '三十六年')))
    P.subtitle(h, f); return img, h

def s_b(f):                          # 陪都 · 大轰炸
    t = f / FPS; pl = plate('b'); t0, t1 = L(13) - 0.3, L(15) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.4)
    img = std(pl, c, f, 4, warm=0.02, lx=420, ly=110, mist=0.07)
    h = hud(f, ('抗战 · 1938—1944', 0.0), ('陪都重庆', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(13), '1937年西迁'), (at(13, '一九四零'), '1940年'), (at(13, '陪都'), '定为陪都'), (L(14), '1938—1944'), (at(14, '将近七年'), '轰炸近七年')], small='三 · 陪都', t_small=t0)
    panel(h, 1032, 1000, '近7', '年轰炸', vis(f, at(14, '将近七年')))
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 防空洞（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(15) - 0.3, L(18) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.10, cx=384, cy=560, sway=0.6, walk=0.4)
    img = std(pl, c, f, 5, warm=0.08, lx=384, ly=420)
    h = hud(f, ('抗战 · 1940年代', 0.0), ('重庆 · 防空洞', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(15), '没被炸垮'), (at(15, '防空洞'), '上千防空洞'), (at(15, '钻进洞里'), '钻进洞里'), (L(16), '警报解除'), (at(16, '做生意'), '照常开门'), (L(17), '越炸越强')])
    chip(h, LEFT, 1000, '越炸越强', vis(f, L(17)), col=SAND, sz=30)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 山城步道
    t = f / FPS; pl = plate('c'); t0, t1 = L(18) - 0.3, L(19) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.12, cx=384, cy=560, cy1=480, sway=1.0, walk=0.8)
    img = std(pl, c, f, 6, warm=0.06, lx=420, ly=120)
    h = hud(f, ('今天', 0.0), ('重庆 · 山城步道', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(18), '路没有平的')], small='四 · 山城', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4a(f):                        # 李子坝轻轨穿楼
    t = f / FPS; pl = plate('k4'); t0, t1 = L(19) - 0.3, L(21) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.12, cx=384, cy=520, sway=0.6, walk=0.4)
    img = std(pl, c, f, 7, warm=0.06, lx=420, ly=140)
    h = hud(f, ('今天', 0.0), ('轨道2号线 · 李子坝', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(19), '2号线'), (at(19, '李子坝'), '李子坝站'), (at(19, '居民楼'), '修进居民楼'), (at(19, '穿过去'), '列车穿楼'), (L(20), '网红景点')])
    P.subtitle(h, f); return img, h

def s_d(f):                          # 长江索道与桥
    t = f / FPS; pl = plate('d'); t0, t1 = L(21) - 0.3, L(24) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.10, cx=384, cy=560, sway=0.8, walk=0.4)
    img = std(pl, c, f, 8, warm=0.08, lx=420, ly=160)
    h = hud(f, ('1987年至今', 0.0), ('长江索道', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(21), '长江索道'), (at(21, '一九八七'), '1987年'), (at(21, '横跨'), '横跨长江'), (L(22), '一座又一座'), (at(22, '桥都'), '桥都'), (L(23), '摊大饼'), (at(23, '搭积木'), '山上搭积木')])
    panel(h, 1032, 1000, '1987', '长江索道', vis(f, at(21, '一九八七')))
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 轻轨穿楼收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(24) - 0.3, L(27) - 0.3
    c = cam(t, t0, t1, 9, z0=1.12, z1=1.0, cx=384, cy=560, sway=0.6, walk=0.4)
    img = std(pl, c, f, 9, warm=0.08, lx=420, ly=160)
    h = hud(f, ('今天', 0.0), ('重庆 · 李子坝', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(24), '地形越难'), (at(24, '办法'), '人越有办法'), (L(25), '山挡不住路'), (at(25, '新路'), '逼出新路'), (L(26), '一慢一陡'), (at(26, '哪座'), '更想去哪座？'), (at(26, '评论区'), '评论区站队')])
    a = vis(f, at(26, '成都和重庆'))
    for k, (s, col) in enumerate([('成都', (40, 120, 90)), ('重庆', (170, 60, 50))]):
        x0 = W / 2 - 290 + k * 310
        h.pill((x0, 1200, x0 + 270, 1290), fill=col, a=0.9 * a); h.text((x0 + 135, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：武汉
    t = f / FPS; pl = plate('i'); t0 = L(27) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 10, warm=0.04, lx=560, ly=140)
    h = hud(f, ('下集', 0.0), ('武汉 · 两江三镇', 1.0))
    bigcard(h, f, [(L(27), '下一集'), (at(27, '武汉'), '武汉'), (at(27, '三块'), '两江分三镇')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', L(5) - 0.3), ('k2', L(8) - 0.3), ('b', L(13) - 0.3), ('k3', L(15) - 0.3), ('c', L(18) - 0.3),
        ('k4a', L(19) - 0.3), ('d', L(21) - 0.3), ('k4', L(24) - 0.3), ('i', L(27) - 0.3)]
SHOTS = {'open': s_open, 'a': s_a, 'k2': s_k2, 'b': s_b, 'k3': s_k3, 'c': s_c, 'k4a': s_k4a, 'd': s_d, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
