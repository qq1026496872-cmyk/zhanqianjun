# S2E11 洛阳 C 版整片镜头表（第一人称穿越视角）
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




RIVER = [(492, 374), (360, 392), (470, 430), (330, 500), (285, 560), (330, 600), (520, 640), (760, 700)]
WB = (90, 170, 255)
SAND = (230, 170, 90)

def s_open(f):                       # 角标 公元前770年 + 洛阳盆地全图俯冲（关键帧1：盆地光轨）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.16, a0=0.02, a1=0.07, cx=384, cy=640, cy1=560, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=520, ly=110, rays=0.10, mist=0.05)
    h = hud(f, ('公元前770年', 0.0), ('洛阳盆地', 1.0), src='洛阳盆地全景 · 画面AI生成示意')
    path(h, pl, RIVER, prog(t, 0.6, 3.5), WB, vis(f, 0.6), w=7)
    bigcard(h, f, [(0.0, '一座城'), (at(0, '十三朝'), '十三朝古都'), (L(1), '夏 · 商 · 东周'), (at(1, '东汉'), '汉 · 魏 · 晋'), (at(1, '北魏'), '北魏 · 隋 · 唐'), (at(1, '再到五代'), '再到五代'), (at(1, '它叫洛阳'), '洛阳')])
    panel(h, 1032, 1000, '13 朝', '通常的说法', vis(f, at(0, '十三朝')))
    chip(h, LEFT, 1000, '夏都：二里头（学界多认为）', vis(f, L(1)), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_m2(f):                         # 盆地地形
    t = f / FPS; pl = plate('m'); t0, t1 = L(2) - 0.3, L(3) - 0.3
    c = cam(t, t0, t1, 2, z0=1.16, z1=1.06, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 2, warm=0.05, lx=520, ly=110, rays=0.10)
    h = hud(f, ('看地图', 0.0), ('洛阳盆地', 1.0))
    path(h, pl, RIVER, 1.0, WB, vis(f, t0), w=6)
    bigcard(h, f, [(L(2), '为什么选它？'), (at(2, '四面是山'), '四面是山'), (at(2, '中间'), '洛河穿城')], small='一 · 地利', t_small=t0)
    place(h, pl, 330, 560, '洛河', vis(f, at(2, '中间')))
    place(h, pl, 150, 330, '群山', vis(f, at(2, '四面是山')))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 函谷关 · 守得住养得起
    t = f / FPS; pl = plate('a'); t0, t1 = L(3) - 0.3, L(4) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 3, warm=0.06, lx=560, ly=120, rays=0.12)
    h = hud(f, ('古代', 0.0), ('函谷关', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(3), '西有函谷关'), (at(3, '东边'), '东连中原粮仓'), (at(3, '守得住'), '守得住'), (at(3, '养得起'), '养得起')], small='一 · 地利', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(3, '守得住'), '守得住', GRN), (at(3, '养得起'), '养得起', AMB)], sz=28)
    chip(h, LEFT, 1130, '函谷关 · hán gǔ guān', vis(f, L(3)), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 周平王东迁
    t = f / FPS; pl = plate('b'); t0, t1 = L(4) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=1.0)
    img = std(pl, c, f, 4, warm=0.07, lx=480, ly=120, rays=0.12)
    h = hud(f, ('公元前770年', 0.0), ('洛邑', 1.0))
    bigcard(h, f, [(L(4), '公元前770年'), (at(4, '周平王'), '周平王东迁'), (at(4, '洛阳成了'), '东周都城')], small='二 · 东周', t_small=t0)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 东汉 · 班固张衡蔡伦
    t = f / FPS; pl = plate('c'); t0, t1 = L(5) - 0.3, L(6) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 5, warm=0.08, vign=0.38, lx=200, ly=500, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('公元25年起', 0.0), ('东汉洛阳', 1.0), src='地动仪为后世复原示意 · 画面AI生成')
    bigcard(h, f, [(L(5), '近八百年后'), (at(5, '刘秀'), '刘秀建东汉'), (at(5, '班固'), '班固《汉书》'), (at(5, '张衡'), '张衡地动仪'), (at(5, '蔡伦'), '蔡伦造纸'), (at(5, '都在这座城'), '都在洛阳')], small='三 · 东汉', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(5, '班固'), '班固 · 汉书', AMB), (at(5, '张衡'), '张衡 · 地动仪', DAI), (at(5, '蔡伦'), '蔡伦 · 造纸', GRN)], sz=26)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 北魏寺庙林立（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(6) - 0.3, L(9) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.10, cx=384, cy=600, cy1=540, sway=1.0)
    img = std(pl, c, f, 6, warm=0.06, lx=400, ly=300, rays=0.12, mist=0.05)
    h = hud(f, ('公元494年', 0.0), ('北魏洛阳', 1.0), src='户数、寺数据《洛阳伽蓝记》；人口为估算 · 画面AI生成示意')
    bigcard(h, f, [(L(6), '北魏最热闹'), (at(6, '孝文帝'), '孝文帝迁都'), (at(6, '从大同'), '大同 → 洛阳'), (L(7), '10.9万户'), (at(7, '有人估算'), '估算上百万人'), (L(8), '寺庙多少？'), (at(8, '一千三百'), '1367座')], small='四 · 北魏', t_small=t0)
    panel(h, 1032, 1000, '1367 座', '北魏洛阳寺庙', vis(f, at(8, '一千三百')))
    chip(h, LEFT, 1000, '10.9 万户', vis(f, L(7)), col=AMB, sz=28)
    chip(h, LEFT, 1060, '估算 百万人', vis(f, at(7, '有人估算')), col=SAND, sz=26)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 洛阳伽蓝记
    t = f / FPS; pl = plate('d'); t0, t1 = L(9) - 0.3, L(10) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 7, warm=-0.02, exp=-0.02, vign=0.40, mist=0.06, dcol=(0.92, 0.92, 0.95))
    h = hud(f, ('公元547年', 0.0), ('北魏洛阳废墟', 1.0))
    bigcard(h, f, [(L(9), '杨衒之重回洛阳'), (at(9, '看着'), '满城废墟'), (at(9, '写下'), '《洛阳伽蓝记》')], small='四 · 北魏', t_small=t0)
    chip(h, LEFT, 1000, '伽蓝 · qié lán', vis(f, at(9, '写下')), col=SAND, sz=26)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 大运河中心
    t = f / FPS; pl = plate('e'); t0, t1 = L(10) - 0.3, L(11) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0, walk=0.8)
    img = std(pl, c, f, 8, warm=0.07, lx=500, ly=100, rays=0.14)
    h = hud(f, ('隋 · 605年起', 0.0), ('东都洛阳', 1.0))
    bigcard(h, f, [(L(10), '隋唐东都'), (at(10, '隋炀帝'), '修大运河'), (at(10, '以洛阳'), '以洛阳为中心'), (at(10, '各地的粮食'), '粮食运来')], small='五 · 隋唐', t_small=t0)
    P.subtitle(h, f); return img, h

def s_f(f):                          # 神都
    t = f / FPS; pl = plate('f'); t0, t1 = L(11) - 0.3, L(12) - 0.3
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.07, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 9, warm=0.08, lx=520, ly=120, rays=0.12)
    h = hud(f, ('公元690年', 0.0), ('神都 · 明堂', 1.0), src='画面为AI生成示意')
    bigcard(h, f, [(L(11), '武则天'), (at(11, '改名'), '东都改神都'), (at(11, '在这里'), '在这里称帝')], small='五 · 隋唐', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 卢舍那大佛（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(12) - 0.3, L(13) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.08, cx=384, cy=520, cy1=480, sway=0.8)
    img = std(pl, c, f, 10, warm=0.06, lx=520, ly=150)
    h = hud(f, ('公元675年', 0.0), ('龙门 · 奉先寺', 1.0), src='大佛造像记载皇后武氏助脂粉钱二万贯 · 画面AI生成示意')
    bigcard(h, f, [(L(12), '卢舍那大佛'), (at(12, '据题记'), '据题记'), (at(12, '当时还是皇后'), '皇后武则天'), (at(12, '捐了'), '两万贯脂粉钱')], small='五 · 隋唐', t_small=t0)
    panel(h, 1032, 1000, '2 万贯', '脂粉钱', vis(f, at(12, '捐了')))
    chip(h, LEFT, 1000, '卢舍那 · lú shě nà', vis(f, L(12)), col=SAND, sz=24)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 安静下来
    t = f / FPS; pl = plate('g'); t0, t1 = L(13) - 0.3, L(15) - 0.3
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.8)
    img = std(pl, c, f, 11, warm=0.03, lx=480, ly=120, mist=0.06)
    h = hud(f, ('五代以后', 0.0), ('洛阳', 1.0))
    bigcard(h, f, [(L(13), '后来呢？'), (at(13, '经济重心'), '经济重心南移'), (at(13, '首都一路'), '首都东移北移'), (at(13, '开封'), '开封 → 北京'), (L(14), '洛阳安静了'), (at(14, '宫殿'), '宫殿埋进地下'), (at(14, '上面盖起'), '上面是麦田')], small='六 · 沉睡', t_small=t0)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 五大都城遗址
    t = f / FPS; pl = plate('h'); t0, t1 = L(15) - 0.3, L(17) - 0.3
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 12, warm=0.06, lx=420, ly=150, rays=0.10)
    h = hud(f, ('今天', 0.0), ('洛河沿岸', 1.0), src='五都：二里头、偃师商城、东周王城、汉魏洛阳城、隋唐洛阳城')
    bigcard(h, f, [(L(15), '挖了几十年'), (at(15, '沿着洛河'), '沿着洛河'), (at(15, '五座'), '五大都城遗址'), (at(16, '一字排开'), '一字排开')], small='七 · 考古', t_small=t0)
    panel(h, 1032, 1000, '5 座', '都城遗址', vis(f, at(15, '五座')))
    list_chips(h, f, LEFT, 980, [(L(16), '二里头', SAND), (at(16, '偃师'), '偃师商城', SAND), (at(16, '东周王城'), '东周王城', AMB), (at(16, '汉魏'), '汉魏洛阳城', AMB), (at(16, '隋唐'), '隋唐洛阳城', GRN)], sz=26)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 地下分层剖面 · 收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(17) - 0.3, L(21) - 0.3
    c = cam(t, t0, t1, 13, z0=1.0, z1=1.08, cx=384, cy=620, cy1=560, sway=0.8)
    img = std(pl, c, f, 13, warm=0.06, lx=560, ly=180, rays=0.10)
    h = hud(f, ('今天', 0.0), ('洛阳 · 王城一带', 1.0), src='隋唐洛阳城与东周王城部分重叠 · 画面AI生成示意')
    bigcard(h, f, [(L(17), '一层压一层'), (at(17, '东周王城'), '东周王城'), (at(17, '压着隋唐'), '上压隋唐城'), (at(17, '就是今天'), '再上是今天'), (L(18), '两千多年都城'), (L(19), '摊开的中国史'), (at(19, '比的是家底'), '比家底'), (L(20), '西安 vs 洛阳'), (at(20, '评论区'), '评论区站队')])
    place(h, pl, 560, 300, '今天的洛阳', vis(f, at(17, '就是今天')), sz=26)
    place(h, pl, 560, 500, '隋唐洛阳城', vis(f, at(17, '压着隋唐')), sz=26)
    place(h, pl, 560, 760, '东周王城', vis(f, at(17, '东周王城')), sz=26)
    a1, a2 = vis(f, L(20)), vis(f, at(20, '洛阳'))
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=(40, 100, 160), a=0.9 * a1); h.text((W / 2 - 180, 1245), '西安', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=ZHU, a=0.9 * a2); h.text((W / 2 + 180, 1245), '洛阳', 48, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：开封
    t = f / FPS; pl = plate('i'); t0 = L(21) - 0.3
    c = cam(t, t0, NF / FPS, 14, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 14, warm=0.06, lx=420, ly=120, rays=0.10)
    h = hud(f, ('下集', 0.0), ('开封', 1.0))
    bigcard(h, f, [(L(21), '下一集'), (at(21, '开封'), '开封'), (at(21, '叠着六座城'), '城摞城 · 六座'), (at(21, '上面还住着人'), '上面还住着人')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('m2', L(2) - 0.3), ('a', L(3) - 0.3), ('b', L(4) - 0.3), ('c', L(5) - 0.3), ('k2', L(6) - 0.3),
        ('d', L(9) - 0.3), ('e', L(10) - 0.3), ('f', L(11) - 0.3), ('k3', L(12) - 0.3), ('g', L(13) - 0.3),
        ('h', L(15) - 0.3), ('k4', L(17) - 0.3), ('i', L(21) - 0.3)]
SHOTS = {'open': s_open, 'm2': s_m2, 'a': s_a, 'b': s_b, 'c': s_c, 'k2': s_k2, 'd': s_d, 'e': s_e, 'f': s_f, 'k3': s_k3,
         'g': s_g, 'h': s_h, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
