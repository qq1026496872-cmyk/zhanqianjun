# S2E09 都江堰 C 版整片镜头表（第一人称穿越视角）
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



MAIN = [(385, 370), (340, 410), (280, 440)]
LEFTB = [(280, 440), (240, 520), (220, 640), (160, 760)]
RIGHTB = [(280, 440), (400, 520), (450, 640), (510, 760)]
WB = (90, 170, 255)
SAND = (230, 170, 90)

def s_open(f):                       # 角标 公元前256年 + 岷江全图俯冲（关键帧1：鱼嘴分水光轨）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.18, a0=0.02, a1=0.07, cx=384, cy=600, cy1=520, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=480, ly=120, rays=0.10, mist=0.06)
    h = hud(f, ('公元前256年', 0.0), ('岷江 · 鱼嘴', 1.0), src='都江堰全景 · 画面AI生成示意')
    path(h, pl, MAIN, prog(t, 0.6, 2.0), WB, vis(f, 0.6), w=7)
    path(h, pl, LEFTB, prog(t, 2.0, 4.5), WB, vis(f, 2.0), w=6)
    path(h, pl, RIGHTB, prog(t, 2.0, 4.5), AMB, vis(f, 2.0), w=6)
    bigcard(h, f, [(0.0, '2200多年'), (at(0, '一座水利'), '一座水利工程'), (at(0, '还在浇灌'), '还在浇灌'), (L(1), '没有大坝'), (at(1, '修它的人'), '偏偏不堵江')])
    panel(h, 1032, 1000, '1000 多万亩', '今天的灌溉面积', vis(f, at(0, '还在浇灌')))
    chip(h, LEFT, 1000, '2200 多年', vis(f, 0.4), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_a(f):                          # 李冰到任
    t = f / FPS; pl = plate('a'); t0, t1 = L(2) - 0.3, L(3) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 2, warm=0.02, exp=-0.01, vign=0.38, lx=420, ly=120, rays=0.12)
    h = hud(f, ('公元前256年', 0.0), ('蜀郡 · 岷江口', 1.0), src='李冰任蜀郡守约在公元前256年前后，为通行说法 · 画面AI生成示意')
    bigcard(h, f, [(L(2), '公元前256年前后'), (at(2, '秦国派'), '秦国派来李冰'), (at(2, '蜀郡'), '蜀郡郡守')], small='一 · 李冰', t_small=t0)
    chip(h, LEFT, 1000, '秦 · 蜀郡', vis(f, at(2, '秦国派')), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 西涝东旱
    t = f / FPS; pl = plate('b'); t0, t1 = L(3) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 3, warm=0.04, lx=420, ly=120, rays=0.10)
    h = hud(f, ('战国', 0.0), ('成都平原', 1.0))
    bigcard(h, f, [(L(3), '岷江出山'), (at(3, '年年'), '不是旱就是涝'), (L(4), '西边淹得没顶'), (at(4, '东边'), '东边旱得裂口')], small='一 · 李冰', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(4), '西 · 涝', WB), (at(4, '东边'), '东 · 旱', SAND)], sz=28)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 竹笼垒鱼嘴
    t = f / FPS; pl = plate('c'); t0, t1 = L(5) - 0.3, L(7) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4, walk=1.0)
    img = std(pl, c, f, 4, warm=0.05, lx=420, ly=120, rays=0.14, mist=0.05)
    h = hud(f, ('战国', 0.0), ('江心 · 鱼嘴', 1.0), src='竹笼装卵石为都江堰传统工法 · 画面AI生成示意')
    bigcard(h, f, [(L(5), '不是堵'), (at(5, '是分'), '是分'), (L(6), '江心鱼嘴'), (at(6, '把岷江'), '一劈两股'), (at(6, '内江'), '内江 · 浇地'), (at(6, '外江'), '外江 · 泄洪')], small='二 · 鱼嘴分水', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(6, '内江'), '内江 → 平原', WB), (at(6, '外江'), '外江 → 泄洪', AMB)], sz=28)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 四六分水
    t = f / FPS; pl = plate('d'); t0, t1 = L(7) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 5, warm=0.05, lx=520, ly=120, rays=0.12)
    h = hud(f, ('战国', 0.0), ('鱼嘴尖', 1.0), src='枯水期内江约六成、洪水期外江约六成，俗称「四六分水」')
    bigcard(h, f, [(L(7), '水小 · 内江多分'), (at(7, '水大'), '水大 · 外江多分'), (at(7, '不用闸门'), '不用闸门'), (at(7, '水自己算'), '水自己算')], small='二 · 鱼嘴分水', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(7), '枯水 内六 外四', WB), (at(7, '水大'), '洪水 内四 外六', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 飞沙堰
    t = f / FPS; pl = plate('e'); t0, t1 = L(8) - 0.3, at(9, '水大了') - 0.2
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 6, warm=0.06, lx=480, ly=120, rays=0.16)
    h = hud(f, ('战国', 0.0), ('内江弯道', 1.0))
    bigcard(h, f, [(L(8), '还得排沙'), (L(9), '飞沙堰')], small='三 · 飞沙堰', t_small=t0)
    chip(h, LEFT, 1000, '飞沙堰', vis(f, L(9)), col=SAND, sz=30)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 飞沙堰排沙（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = at(9, '水大了') - 0.2, L(10) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.07, cx=384, cy=600, sway=1.0)
    img = std(pl, c, f, 7, warm=0.06, lx=520, ly=150, rays=0.16)
    h = hud(f, ('战国', 0.0), ('飞沙堰 · 排沙示意', 1.0), src='弯道环流把泥沙甩向凸岸，洪水时翻过低堰进入外江')
    path(h, pl, [(80, 520), (200, 525), (330, 520), (420, 640), (560, 760)], prog(t, at(9, '洪水'), at(9, '翻出去') + 0.8), SAND, vis(f, at(9, '洪水')), w=7)
    path(h, pl, [(330, 560), (220, 600), (90, 640)], prog(t, at(9, '水小了'), at(9, '送进') + 0.6), WB, vis(f, at(9, '水小了')), w=6)
    bigcard(h, f, [(at(9, '水大了'), '水大了'), (at(9, '洪水'), '泥沙翻出去'), (at(9, '水小了'), '水小了'), (at(9, '送进'), '拦水进平原')], small='三 · 飞沙堰', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(9, '洪水'), '洪水+泥沙 → 外江', SAND), (at(9, '水小了'), '清水 → 宝瓶口', WB)], sz=26)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 宝瓶口凿山（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(10) - 0.3, L(11) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 8, warm=0.07, lx=520, ly=120, rays=0.12, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('战国', 0.0), ('玉垒山 · 宝瓶口', 1.0), src='宝瓶口宽约20米；火烧水浇为传统说法 · 画面AI生成示意')
    bigcard(h, f, [(L(10), '宝瓶口'), (at(10, '在玉垒山'), '玉垒山上凿开'), (at(10, '二十米宽'), '20米宽'), (at(10, '卡住'), '卡住进水量'), (at(10, '相传'), '火烧 · 泼冷水'), (at(10, '一点点'), '岩石崩开')], small='四 · 宝瓶口', t_small=t0)
    panel(h, 1032, 1000, '约 20 米', '宝瓶口宽度', vis(f, at(10, '二十米宽')))
    P.subtitle(h, f); return img, h

def s_m2(f):                         # 三件套
    t = f / FPS; pl = plate('m'); t0, t1 = L(11) - 0.3, L(12) - 0.3
    c = cam(t, t0, t1, 9, z0=1.12, z1=1.04, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 9, warm=0.05, lx=480, ly=120, rays=0.08, mist=0.04)
    h = hud(f, ('战国', 0.0), ('都江堰 · 全局', 1.0))
    path(h, pl, MAIN + RIGHTB[1:], 1.0, AMB, vis(f, at(11, '鱼嘴')), w=5)
    path(h, pl, LEFTB, 1.0, WB, vis(f, at(11, '鱼嘴')), w=5)
    bigcard(h, f, [(L(11), '三件套'), (at(11, '三件套'), '顺着地形运转'), (at(11, '原本'), '原本不要闸门')], small='五 · 三件套', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(11, '鱼嘴'), '① 鱼嘴 · 分水', WB), (at(11, '飞沙'), '② 飞沙堰 · 排沙', SAND), (at(11, '宝瓶口'), '③ 宝瓶口 · 控流', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 深淘滩 低作堰
    t = f / FPS; pl = plate('g'); t0, t1 = L(12) - 0.3, L(14) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 10, warm=-0.01, vign=0.36, lx=384, ly=120, mist=0.08, dcol=(0.9, 0.92, 1.0))
    h = hud(f, ('历代', 0.0), ('冬 · 枯水岁修', 1.0), src='「深淘滩，低作堰」相传为李冰所留治水要诀 · 画面AI生成示意')
    bigcard(h, f, [(L(12), '相传 · 六个字'), (at(12, '深淘滩'), '深淘滩'), (at(12, '低作'), '低作堰'), (L(13), '冬天 · 枯水期'), (at(13, '把河床'), '河床淘深'), (at(13, '这条规矩'), '守到今天')], small='六 · 岁修', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(12, '深淘滩'), '深淘滩', AMB), (at(12, '低作'), '低作堰', SAND)], sz=30)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 天府之国 · 秦粮仓
    t = f / FPS; pl = plate('h'); t0, t1 = L(14) - 0.3, L(16) - 0.3
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 11, warm=0.08, lx=560, ly=120, rays=0.16)
    h = hud(f, ('秦汉', 0.0), ('成都平原 · 秋收', 1.0), src='「水旱从人，不知饥馑」出自《华阳国志》')
    bigcard(h, f, [(L(14), '旱涝无常'), (at(14, '变成'), '水旱从人'), (at(14, '不知'), '不知饥馑'), (at(14, '天府'), '天府之国'), (L(15), '秦国的大粮仓'), (at(15, '后来'), '东出统一六国'), (at(15, '巴蜀'), '巴蜀粮食作后盾')], small='七 · 天府', t_small=t0)
    chip(h, LEFT, 1000, '《华阳国志》', vis(f, at(14, '变成')), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_j(f):                          # 一直在用 · 2000 / 2008 / 2018
    t = f / FPS; pl = plate('j'); t0, t1 = L(16) - 0.3, L(20) - 0.3
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0, walk=1.0)
    img = std(pl, c, f, 12, warm=0.03, lx=420, ly=120, mist=0.05)
    h = hud(f, ('今天', 0.0), ('都江堰 · 安澜索桥', 1.0))
    bigcard(h, f, [(L(16), '朝代换了一茬又一茬'), (at(16, '都江堰'), '一直在用'), (L(17), '2000年 · 世界遗产'), (L(18), '2008年 · 汶川地震'), (at(18, '鱼嘴'), '主体扛住了'), (L(19), '2018年 · 灌溉工程遗产')], small='八 · 两千年', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(17), '2000 世界遗产', GRN), (L(18), '2008 地震', ZHU), (L(19), '2018 灌溉遗产', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_n(f):                          # 顺水的规矩
    t = f / FPS; pl = plate('n'); t0, t1 = L(20) - 0.3, L(22) - 0.3
    c = cam(t, t0, t1, 13, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 13, warm=0.07, lx=520, ly=120, rays=0.16)
    h = hud(f, ('今天', 0.0), ('岷江 · 杩槎', 1.0))
    bigcard(h, f, [(L(20), '不是一座坝'), (at(20, '是一套'), '顺水性的规矩'), (L(21), '堵水 · 总有寿命'), (at(21, '顺水'), '顺水 · 两千多年'), (at(21, '还在用'), '还在用')], small='九 · 规矩', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(21), '堵', ZHU), (at(21, '顺水'), '疏', WB)], sz=30)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 成都平原水网 · 收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(22) - 0.3, L(23) - 0.3
    c = cam(t, t0, t1, 14, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 14, warm=0.05, lx=420, ly=160, dcol=(1.0, 0.8, 0.6))
    h = hud(f, ('今天', 0.0), ('成都平原 · 水网', 1.0))
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, t0), anchor='mm')
    bigcard(h, f, [(L(22), '治水'), (at(22, '该堵'), '该堵？'), (at(22, '还是该疏'), '还是该疏？'), (at(22, '评论区'), '评论区站队')])
    a1, a2 = vis(f, at(22, '该堵')), vis(f, at(22, '还是该疏'))
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '堵', 52, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 100, 160), a=0.9 * a2); h.text((W / 2 + 180, 1245), '疏', 52, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：敦煌
    t = f / FPS; pl = plate('i'); t0 = L(23) - 0.3
    c = cam(t, t0, NF / FPS, 15, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 15, warm=0.06, lx=420, ly=120, rays=0.10)
    h = hud(f, ('下集', 0.0), ('敦煌 · 莫高窟', 1.0))
    bigcard(h, f, [(L(23), '下一集'), (at(23, '敦煌'), '敦煌莫高窟'), (at(23, '四百多个'), '400多个洞窟'), (at(23, '藏着'), '4.5万平方米壁画')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', L(2) - 0.3), ('b', L(3) - 0.3), ('c', L(5) - 0.3), ('d', L(7) - 0.3), ('e', L(8) - 0.3),
        ('k2', at(9, '水大了') - 0.2), ('k3', L(10) - 0.3), ('m2', L(11) - 0.3), ('g', L(12) - 0.3), ('h', L(14) - 0.3),
        ('j', L(16) - 0.3), ('n', L(20) - 0.3), ('k4', L(22) - 0.3), ('i', L(23) - 0.3)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'c': s_c, 'd': s_d, 'e': s_e, 'k2': s_k2, 'k3': s_k3, 'm2': s_m2, 'g': s_g,
         'h': s_h, 'j': s_j, 'n': s_n, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
