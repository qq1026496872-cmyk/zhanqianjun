# S2E13 西安城墙 C 版整片镜头表（第一人称穿越视角）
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
BLU = (90, 170, 255)

def s_open(f):                       # 角标 + 城墙全图俯冲（关键帧1 光轨）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.07, cx=384, cy=640, cy1=600, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=420, ly=110, rays=0.08, mist=0.04)
    h = hud(f, ('始建 · 公元1370年', 0.0), ('西安 · 明城墙', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(0.0, '最完整的古城墙'), (at(0, '不在北京'), '不在北京'), (at(0, '在西安'), '在西安'), (L(1), '13.74公里'), (at(1, '六百多年'), '站了600多年'), (at(1, '怎么活下来'), '怎么活下来？')])
    panel(h, 1032, 1000, '13.74 公里', '城墙周长', vis(f, L(1)))
    panel(h, 1032, 1150, '600+ 年', '始建于1370年', vis(f, at(1, '六百多年')))
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 明代修墙（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(2) - 0.3, L(4) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.10, cx=384, cy=600, sway=0.8, walk=0.6)
    img = std(pl, c, f, 2, warm=0.07, lx=420, ly=120, rays=0.10)
    h = hud(f, ('公元1370年', 0.0), ('西安', 1.0), src='洪武三年至十一年扩建 · 画面AI生成示意')
    bigcard(h, f, [(L(2), '明朝初年'), (at(2, '朱樉'), '秦王朱樉'), (at(2, '镇守'), '镇守西安'), (L(3), '唐皇城旧墙'), (at(3, '扩建'), '扩建城墙'), (at(3, '八年'), '修了八年')], small='一 · 筑城', t_small=t0)
    chip(h, LEFT, 1000, '朱樉 · zhū shuǎng', vis(f, at(2, '朱樉')), col=SAND, sz=24)
    panel(h, 1032, 1000, '8 年', '1370–1378', vis(f, at(3, '八年')))
    P.subtitle(h, f); return img, h

def s_m2(f):                         # 墙高顶宽
    t = f / FPS; pl = plate('m'); t0, t1 = L(4) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 3, z0=1.20, z1=1.36, cx=420, cy=760, sway=0.8)
    img = std(pl, c, f, 3, warm=0.05, lx=420, ly=110, rays=0.06)
    h = hud(f, ('今天', 0.0), ('西安 · 明城墙', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(4), '墙高12米'), (at(4, '顶宽'), '顶宽12–14米'), (at(4, '马路'), '比马路还宽'), (at(4, '马拉松'), '墙顶马拉松'), (L(5), '护城河吊桥'), (at(5, '包在里面'), '整城包住')], small='一 · 筑城', t_small=t0)
    panel(h, 1032, 1000, '12 米', '墙高', vis(f, L(4)))
    panel(h, 1032, 1150, '12–14 米', '顶宽', vis(f, at(4, '顶宽')))
    P.subtitle(h, f); return img, h

def s_b(f):                          # 战乱 · 防空洞
    t = f / FPS; pl = plate('b'); t0, t1 = L(6) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 4, warm=0.02, exp=-0.02, vign=0.40, mist=0.04)
    h = hud(f, ('清末 · 民国', 0.0), ('西安', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(6), '火炮越来越强'), (at(6, '没了用处'), '城墙没用了'), (L(7), '城楼被炸毁'), (at(7, '抗战时'), '抗战防空洞'), (at(7, '上千个'), '上千个洞')], small='二 · 危机', t_small=t0)
    panel(h, 1032, 1000, '1000+', '抗战防空洞', vis(f, at(7, '上千个')))
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 拆墙风（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(8) - 0.3, L(10) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=600, sway=1.0, walk=0.5)
    img = std(pl, c, f, 5, warm=0.03, exp=-0.02, vign=0.36, dcol=(1.0, 0.97, 0.9))
    h = hud(f, ('1958年', 0.0), ('西安', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(8), '拆墙风'), (at(8, '北京的城墙'), '北京城墙'), (at(8, '一段段'), '一段段拆掉'), (L(9), '西安也动手'), (at(9, '垛口'), '垛口砖拆光'), (at(9, '南城墙'), '包砖被扒')], small='二 · 危机', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k3b(f):                        # 1959 通知 · 1961 国保
    t = f / FPS; pl = plate('k3'); t0, t1 = L(10) - 0.3, L(12) - 0.3
    c = cam(t, t0, t1, 6, z0=1.10, z1=1.02, cx=384, cy=520, sway=0.8)
    img = std(pl, c, f, 6, warm=0.05, vign=0.30, dcol=(1.0, 0.98, 0.92))
    h = hud(f, ('1959年', 0.0), ('西安', 1.0), src='国务院《关于保护西安城墙的通知》1959年7月 · 画面AI生成示意')
    bigcard(h, f, [(L(10), '千钧一发'), (at(10, '电报'), '急电国务院'), (at(10, '1959年'), '1959年'), (at(10, '要保护'), '要保护'), (L(11), '1961年'), (at(11, '第一批'), '首批国保')], small='三 · 保住', t_small=t0)
    panel(h, 1032, 1000, '1959', '国务院通知保护', vis(f, at(10, '1959年')))
    panel(h, 1032, 1150, '1961', '首批全国重点文保', vis(f, L(11)))
    P.subtitle(h, f); return img, h

def s_c(f):                          # 1983 全民修墙
    t = f / FPS; pl = plate('c'); t0, t1 = L(12) - 0.3, L(14) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 7, warm=0.06, lx=420, ly=120, rays=0.08)
    h = hud(f, ('1983年', at(12, '八十年代')), ('西安', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(12), '千疮百孔'), (at(12, '五千多个'), '5000多垛口'), (at(12, '九十八座'), '98座敌台'), (at(12, '八十年代'), '1983年大修'), (at(12, '张铁民'), '张铁民挂帅'), (L(13), '义务劳动'), (at(13, '烧砖'), '砖厂烧砖'), (at(13, '送了回来'), '城砖送回来')], small='四 · 修好', t_small=t0)
    panel(h, 1032, 1000, '5000+', '被毁垛口', vis(f, at(12, '五千多个')))
    panel(h, 1032, 1150, '98 座', '被毁敌台', vis(f, at(12, '九十八座')))
    P.subtitle(h, f); return img, h

def s_d(f):                          # 2004 合龙
    t = f / FPS; pl = plate('d'); t0, t1 = L(14) - 0.3, L(15) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.08, cx=384, cy=560, sway=0.8, walk=0.6)
    img = std(pl, c, f, 8, warm=0.05, lx=420, ly=120)
    h = hud(f, ('2004年', 0.0), ('西安火车站', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(14), '2004年'), (at(14, '最后一个'), '最后豁口'), (at(14, '连成了一圈'), '连成一圈'), (at(14, '环城公园'), '环城公园')], small='四 · 修好', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 墙上看钟楼 · 收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(15) - 0.3, L(19) - 0.3
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.10, cx=384, cy=600, cy1=520, sway=0.8, walk=0.8)
    img = std(pl, c, f, 9, warm=0.04, lx=384, ly=420)
    h = hud(f, ('今天', 0.0), ('西安城墙上', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(15), '600年的砖'), (at(15, '钟楼'), '一边钟楼'), (at(15, '高楼'), '一边高楼'), (L(16), '隔开又连上'), (L(17), '不是运气'), (at(17, '一次没拆'), '一次没拆'), (at(17, '一次修好'), '一次修好'), (L(18), '拆还是留？'), (at(18, '评论区'), '评论区站队')])
    a = vis(f, L(18))
    for k, (s, col) in enumerate([('该拆', (150, 60, 50)), ('该留', (40, 120, 90))]):
        x0 = W / 2 - 290 + k * 310
        h.pill((x0, 1200, x0 + 270, 1290), fill=col, a=0.9 * a); h.text((x0 + 135, 1245), s, 46, MI, a, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：南京
    t = f / FPS; pl = plate('i'); t0 = L(19) - 0.3
    c = cam(t, t0, NF / FPS, 10, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 10, warm=0.05, lx=560, ly=140, rays=0.08)
    h = hud(f, ('下集', 0.0), ('南京', 1.0))
    bigcard(h, f, [(L(19), '下一集'), (at(19, '南京'), '南京'), (at(19, '十朝都会'), '十朝都会')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('k2', L(2) - 0.3), ('m2', L(4) - 0.3), ('b', L(6) - 0.3), ('k3', L(8) - 0.3), ('k3b', L(10) - 0.3),
        ('c', L(12) - 0.3), ('d', L(14) - 0.3), ('k4', L(15) - 0.3), ('i', L(19) - 0.3)]
SHOTS = {'open': s_open, 'k2': s_k2, 'm2': s_m2, 'b': s_b, 'k3': s_k3, 'k3b': s_k3b, 'c': s_c, 'd': s_d, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
