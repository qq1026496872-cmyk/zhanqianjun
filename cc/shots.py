# S2E08 故宫 C 版整片镜头表（第一人称穿越视角）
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


AXIS = [(384, 1000), (384, 860), (384, 650), (384, 420), (384, 240)]

def s_open(f):                       # 角标 1420年 + 全图俯冲沿中轴推进（关键帧1：中轴光轨）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.20, a0=0.02, a1=0.07, cx=384, cy=640, cy1=560, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=384, ly=300, rays=0.10, mist=0.06)
    h = hud(f, ('1420年', 0.0), ('紫禁城 · 中轴线', 1.0), src='故宫全景 · 画面AI生成示意')
    path(h, pl, AXIS, prog(t, 0.8, at(1, '是一座城') + 0.5), AMB, vis(f, 0.8), w=7)
    bigcard(h, f, [(0.0, '一座院子'), (at(0, '住过'), '住过24位皇帝'), (L(1), '不是宫殿 · 是一座城'), (at(1, '城里住的'), '只住一家人')])
    panel(h, 1032, 1000, '24 位', '皇帝 · 明14 清10', vis(f, at(0, '住过')))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 1406 下令 · 1420 建成
    t = f / FPS; pl = plate('a'); t0, t1 = L(2) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4, walk=0.8)
    img = std(pl, c, f, 2, warm=0.06, lx=560, ly=120, rays=0.16)
    h = hud(f, ('1406年', 0.0), ('北京 · 皇宫工地', 1.0), src='1406年下诏、1420年建成为通行说法 · 画面AI生成示意')
    bigcard(h, f, [(L(2), '1406年'), (at(2, '明成祖'), '朱棣下令'), (at(2, '在北京'), '北京修新皇宫'), (L(3), '1420年建成'), (at(3, '它叫'), '紫禁城'), (L(4), '明清两代'), (at(4, '十四位'), '明14 · 清10')], small='一 · 建城', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(2), '1406 下令', MI), (L(3), '1420 建成', AMB)], sz=28)
    if f >= fr(at(4, '十四位')):
        panel(h, 1032, 1000, '24 位', '皇帝住过这里', vis(f, at(4, '十四位')))
    P.subtitle(h, f); return img, h

def s_b(f):                          # 72 万平方米 · 城墙一圈
    t = f / FPS; pl = plate('b'); t0, t1 = L(5) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=520, cx1=420, sway=1.2)
    img = std(pl, c, f, 3, warm=0.06, lx=600, ly=200, rays=0.12)
    h = hud(f, ('明清', 0.0), ('角楼 · 筒子河', 1.0))
    bigcard(h, f, [(L(5), '它有多大？'), (at(5, '占地'), '72万平方米'), (at(5, '绕城墙'), '城墙一圈 3公里多')], small='二 · 尺度', t_small=t0)
    panel(h, 1032, 1000, '72 万㎡', '占地面积', vis(f, at(5, '占地')))
    chip(h, LEFT, 1000, '城墙一圈 ≈3.4 公里', vis(f, at(5, '绕城墙')), col=AMB, sz=26)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 9999 间半 vs 8707 间
    t = f / FPS; pl = plate('c'); t0, t1 = L(6) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4, walk=1.2)
    img = std(pl, c, f, 4, warm=0.05, lx=384, ly=200, rays=0.12)
    h = hud(f, ('明清', 0.0), ('宫墙夹道', 1.0), src='现存房屋 8707 间为故宫博物院口径 · 画面AI生成示意')
    bigcard(h, f, [(L(6), '传说 9999间半'), (at(6, '实际'), '实际 8700多间'), (L(7), '光打扫 · 得多少人？')], small='二 · 尺度', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(6), '传说 9999 间半', DAI), (at(6, '实际'), '实数 8707 间', AMB)], sz=26)
    panel(h, 1032, 1000, '8707 间', '现存房屋', vis(f, at(6, '实际')))
    P.subtitle(h, f); return img, h

def s_d(f):                          # 中轴线 · 午门御路
    t = f / FPS; pl = plate('d'); t0, t1 = L(8) - 0.3, L(10) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.10, a0=0.03, a1=0.10, cx=384, cy=600, sway=1.2, walk=1.0)
    img = std(pl, c, f, 5, warm=0.02, lx=384, ly=300, dcol=(0.95, 0.9, 0.85))
    h = hud(f, ('明清', 0.0), ('午门 · 御路', 1.0))
    bigcard(h, f, [(L(8), '一条中轴线'), (at(8, '一路向北'), '一路向北'), (L(9), '正中御路'), (at(9, '只有皇帝'), '只有皇帝能走'), (at(9, '百官'), '百官走两边的门')], small='三 · 中轴', t_small=t0)
    if f < fr(L(9)):
        names = ['午门', '太和门', '太和殿', '乾清宫', '御花园']
        for i, s in enumerate(names):
            chip(h, LEFT, 1000 - i * 64, s, vis(f, at(8, s)), col=AMB if s == '太和殿' else MI, sz=26)
    else:
        path(h, pl, [(384, 1000), (384, 800), (384, 560)], prog(t, at(9, '只有皇帝'), at(9, '只有皇帝') + 1.6), AMB, vis(f, at(9, '只有皇帝')), w=7)
        list_chips(h, f, LEFT, 1000, [(at(9, '只有皇帝'), '正中 · 皇帝', AMB), (at(9, '百官'), '两侧 · 百官', MI)], sz=26)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 太和殿广场尺度（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(10) - 0.3, L(12) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.10, a0=0.03, a1=0.10, cx=384, cy=560, sway=1.2, walk=1.0)
    img = std(pl, c, f, 6, warm=0.06, lx=384, ly=180, rays=0.18)
    h = hud(f, ('明清', 0.0), ('太和殿广场', 1.0), src='皇后大婚、殿试前三名走正中门为常见说法 · 画面AI生成示意')
    bigcard(h, f, [(L(10), '皇后大婚 · 走一次'), (at(10, '殿试'), '殿试前三 · 走一次'), (L(11), '太和殿'), (at(11, '最大的殿'), '最大的殿'), (at(11, '皇帝登基'), '登基 · 大婚大典')], small='三 · 中轴', t_small=t0)
    chip(h, LEFT, 1000, '紫禁城最大的殿', vis(f, at(11, '最大的殿')), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 大雨 · 千龙吐水
    t = f / FPS; pl = plate('e'); t0, t1 = L(12) - 0.3, at(13, '雨水') - 0.2
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 7, warm=-0.02, exp=-0.01, vign=0.38, lx=384, ly=100, dcol=(0.85, 0.9, 1.0), dust=60)
    h = hud(f, ('明清', 0.0), ('三大殿台基 · 雨', 1.0))
    bigcard(h, f, [(L(12), '最厉害的'), (at(12, '是下雨'), '下雨不容易积水'), (L(13), '看着平'), (at(13, '处处有坡'), '处处有坡')], small='四 · 排水', t_small=t0)
    chip(h, LEFT, 1000, '螭首吐水', vis(f, L(12) + 0.6), col=MI, sz=28)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 排水明暗沟剖面光轨（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = at(13, '雨水') - 0.2, L(15) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.07, cx=384, cy=700, sway=1.0)
    img = std(pl, c, f, 8, warm=-0.01, vign=0.36, lx=540, ly=180, dcol=(0.85, 0.9, 1.0), dust=50)
    h = hud(f, ('明清', 0.0), ('院落 · 排水剖面', 1.0), src='剖面为示意 · 地面坡度+明沟暗沟，汇入内金水河与护城河')
    WB = (90, 170, 255)
    path(h, pl, [(120, 640), (260, 660), (380, 700), (380, 820), (380, 960)], prog(t, at(13, '明沟'), at(13, '最后') + 0.4), WB, vis(f, at(13, '雨水')), w=7)
    path(h, pl, [(470, 620), (560, 640), (620, 700), (660, 760)], prog(t, at(13, '暗沟'), at(13, '最后') + 1.0), WB, vis(f, at(13, '暗沟')), w=7)
    bigcard(h, f, [(at(13, '雨水'), '明沟 · 暗沟'), (at(13, '最后'), '排进护城河'), (L(14), '六百年前的排水'), (at(14, '今天'), '大雨也很少积水')], small='四 · 排水', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(13, '明沟'), '① 明沟', WB), (at(13, '暗沟'), '② 暗沟', WB), (at(13, '最后'), '③ 护城河', AMB)], sz=28)
    panel(h, 1032, 1000, '600 年', '排水系统仍在用', vis(f, L(14)))
    P.subtitle(h, f); return img, h

def s_f(f):                          # 1912 退位 · 1924 出宫
    t = f / FPS; pl = plate('f'); t0, t1 = L(15) - 0.3, at(16, '第二年') - 0.2
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 9, warm=0.03, lx=384, ly=200, dcol=(0.95, 0.9, 0.8))
    h = hud(f, ('1912年', 0.0), ('神武门 · 出宫', 1.0), src='1912年2月退位，1924年11月出宫 · 画面AI生成示意')
    bigcard(h, f, [(L(15), '1912年 · 清帝退位'), (at(15, '末代皇帝'), '溥仪还住后宫'), (at(15, '又住了'), '又住了十二年多'), (L(16), '1924年 · 被赶出宫')], small='五 · 易主', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(15), '1912 退位', MI), (L(16), '1924 出宫', AMB)], sz=28)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 1925 博物院 · 1987 世遗
    t = f / FPS; pl = plate('g'); t0, t1 = at(16, '第二年') - 0.2, L(18) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 10, warm=0.05, lx=600, ly=300, rays=0.12)
    h = hud(f, ('1925年', 0.0), ('故宫博物院', 1.0))
    bigcard(h, f, [(at(16, '第二年'), '1925年 · 故宫博物院'), (at(16, '皇帝的家'), '皇帝的家'), (at(16, '变成了'), '所有人的博物馆'), (L(17), '1987年 · 世界遗产')], small='五 · 易主', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(16, '第二年'), '1925 博物院', AMB), (L(17), '1987 世界遗产', GRN)], sz=28)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 1933 南迁
    t = f / FPS; pl = plate('h'); t0, t1 = L(18) - 0.3, L(21) - 0.3
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 11, warm=0.05, exp=-0.01, vign=0.40, lx=540, ly=300, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('1933年', 0.0), ('站台 · 文物南迁', 1.0), src='故宫南迁文物一万三千余箱；部分1948年后运台，部分存南京 · 画面AI生成示意')
    bigcard(h, f, [(L(18), '躲过一劫'), (at(18, '一九三三年'), '1933年 · 日军逼近'), (at(18, '一万多箱'), '一万多箱文物'), (at(18, '一路南迁'), '一路南迁'), (L(19), '辗转十几年'), (at(19, '几乎没有'), '几乎没有损失'), (L(20), '一部分去了台北'), (at(20, '一部分至今'), '一部分还在南京')], small='六 · 南迁', t_small=t0)
    if f < fr(L(20)):
        panel(h, 1032, 1000, '1 万多箱', '南迁文物', vis(f, at(18, '一万多箱')))
    else:
        list_chips(h, f, LEFT, 1000, [(L(20), '台北', MI), (at(20, '一部分至今'), '南京', AMB)], sz=28)
    P.subtitle(h, f); return img, h

def s_j(f):                          # 一台机器
    t = f / FPS; pl = plate('j'); t0, t1 = L(21) - 0.3, L(23) - 0.3
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 12, warm=0.02, exp=-0.01, vign=0.38, lx=384, ly=300, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('明清', 0.0), ('紫禁城 · 入夜', 1.0))
    path(h, pl, [(384, 1000), (384, 820), (384, 560), (384, 380)], prog(t, at(21, '中轴'), at(21, '中轴') + 1.8), AMB, vis(f, at(21, '中轴')), w=6)
    bigcard(h, f, [(L(21), '不是房子'), (at(21, '是一台机器'), '是一台机器'), (at(21, '中轴'), '中轴定秩序'), (at(21, '宫墙'), '宫墙分内外'), (at(21, '排水'), '排水护着它'), (L(22), '换了24位主人'), (at(22, '机器'), '机器没停')], small='七 · 机器', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(21, '中轴'), '中轴', AMB), (at(21, '宫墙'), '宫墙', ZHU), (at(21, '排水'), '排水', (90, 170, 255))], sz=28)
    panel(h, 1032, 1000, '600 年', '24 位皇帝', vis(f, L(22)))
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 御花园 · 收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(23) - 0.3, L(24) - 0.3
    c = cam(t, t0, t1, 13, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 13, warm=0.05, lx=560, ly=300, dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('明清', 0.0), ('御花园 · 黄昏', 1.0))
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, t0), anchor='mm')
    bigcard(h, f, [(L(23), '只能细看一处'), (at(23, '太和殿'), '太和殿？'), (at(23, '御花园'), '御花园？'), (at(23, '评论区'), '评论区站队')])
    a1, a2 = vis(f, at(23, '太和殿')), vis(f, at(23, '御花园'))
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '太和殿', 46, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 110, 80), a=0.9 * a2); h.text((W / 2 + 180, 1245), '御花园', 46, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：都江堰
    t = f / FPS; pl = plate('i'); t0 = L(24) - 0.3
    c = cam(t, t0, NF / FPS, 14, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 14, warm=0.04, lx=520, ly=200, rays=0.12, mist=0.06)
    h = hud(f, ('下集', 0.0), ('都江堰 · 鱼嘴', 1.0))
    bigcard(h, f, [(L(24), '下一集'), (at(24, '都江堰'), '都江堰'), (at(24, '两千两百'), '2200多年'), (at(24, '没有坝'), '没有坝的水利工程'), (at(24, '还在浇灌'), '还在浇灌成都平原')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', L(2) - 0.3), ('b', L(5) - 0.3), ('c', L(6) - 0.3), ('d', L(8) - 0.3), ('k2', L(10) - 0.3),
        ('e', L(12) - 0.3), ('k3', at(13, '雨水') - 0.2), ('f', L(15) - 0.3), ('g', at(16, '第二年') - 0.2), ('h', L(18) - 0.3),
        ('j', L(21) - 0.3), ('k4', L(23) - 0.3), ('i', L(24) - 0.3)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'c': s_c, 'd': s_d, 'k2': s_k2, 'e': s_e, 'k3': s_k3, 'f': s_f, 'g': s_g,
         'h': s_h, 'j': s_j, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
