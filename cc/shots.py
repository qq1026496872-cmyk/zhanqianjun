# S2E10 敦煌 C 版整片镜头表（第一人称穿越视角）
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

def s_open(f):                       # 角标 366年 + 莫高窟崖壁全图俯冲（关键帧1：崖壁千洞）
    t = f / FPS; pl = plate('m'); t1 = L(2) - 0.3
    c = cam(t, 0.0, t1, 1, z0=1.0, z1=1.18, a0=0.02, a1=0.07, cx=384, cy=600, cy1=520, sway=1.0)
    img = std(pl, c, f, 1, warm=0.06, lx=480, ly=120, rays=0.10, mist=0.04)
    h = hud(f, ('366年', 0.0), ('敦煌 · 莫高窟', 1.0), src='莫高窟崖壁 · 画面AI生成示意')
    bigcard(h, f, [(0.0, '大漠边上'), (at(0, '一面崖壁'), '一面崖壁'), (at(0, '前前后后'), '凿了一千年'), (L(1), '735个洞'), (at(1, '洞里'), '4.5万平方米壁画'), (at(1, '连起来'), '铺满6个足球场')])
    panel(h, 1032, 1000, '735 个', '现存洞窟', vis(f, L(1)))
    chip(h, LEFT, 1000, '4.5 万㎡ 壁画', vis(f, at(1, '洞里')), col=AMB, sz=28)
    chip(h, LEFT, 1060, '≈ 6 个足球场', vis(f, at(1, '连起来')), col=SAND, sz=26)
    P.subtitle(h, f); return img, h

def s_a(f):                          # 乐僔 · 三危山金光
    t = f / FPS; pl = plate('a'); t0, t1 = L(2) - 0.3, L(4) - 0.3
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=0.8)
    img = std(pl, c, f, 2, warm=0.08, lx=384, ly=200, rays=0.18)
    h = hud(f, ('366年', 0.0), ('三危山', 1.0), src='乐僔开窟见于唐代《李君莫高窟佛龛碑》，属传说性记载 · 画面AI生成示意')
    bigcard(h, f, [(L(2), '据唐代碑文'), (at(2, '一个叫'), '和尚乐僔'), (at(2, '看见'), '三危山金光'), (at(2, '像有'), '如现千佛'), (L(3), '凿下第一个洞')], small='一 · 开窟', t_small=t0)
    chip(h, LEFT, 1000, '乐僔 · yuè zūn', vis(f, at(2, '一个叫')), col=AMB, sz=26)
    P.subtitle(h, f); return img, h

def s_b(f):                          # 一代代接着凿
    t = f / FPS; pl = plate('b'); t0, t1 = L(4) - 0.3, L(5) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 3, warm=0.06, lx=560, ly=120, rays=0.12)
    h = hud(f, ('十六国—元', 0.0), ('莫高窟崖面', 1.0))
    bigcard(h, f, [(L(4), '僧人 · 商人 · 官员'), (at(4, '一代一代'), '一代代接着凿'), (at(4, '从十六国'), '十六国 → 元')], small='一 · 开窟', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(4, '从十六国'), '十六国 · 北朝', SAND), (at(4, '隋唐'), '隋 · 唐', AMB), (at(4, '一直凿到'), '… 元', GRN)], sz=26)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 丝路岔口
    t = f / FPS; pl = plate('c'); t0, t1 = L(5) - 0.3, L(7) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2, walk=1.0)
    img = std(pl, c, f, 4, warm=0.07, lx=480, ly=120, rays=0.12)
    h = hud(f, ('唐', 0.0), ('丝路 · 敦煌', 1.0))
    bigcard(h, f, [(L(5), '为什么在敦煌？'), (at(5, '这里是'), '丝路岔路口'), (at(5, '往西'), '出阳关 · 玉门关'), (L(6), '出发前拜一拜'), (at(6, '活着回来'), '回来再还愿')], small='二 · 丝路', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(5, '往西'), '阳关 → 南道', SAND), (at(5, '玉门关'), '玉门关 → 北道', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_d(f):                          # 墙上的日子
    t = f / FPS; pl = plate('d'); t0, t1 = L(7) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.08, cx=384, cy=520, sway=1.0, walk=0.8)
    img = std(pl, c, f, 5, warm=0.08, exp=-0.01, vign=0.40, lx=384, ly=700, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('唐', 0.0), ('洞窟内', 1.0), src='画面为AI生成示意，非真实洞窟')
    bigcard(h, f, [(L(7), '洞越凿越多'), (at(7, '飞天'), '飞天 · 佛经故事'), (at(7, '商队'), '商队 · 婚嫁 · 耕田'), (at(7, '古人的日子'), '日子画在墙上')], small='三 · 壁画', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 飞天特写（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(8) - 0.3, at(9, '画工') - 0.2
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.08, cx=384, cy=520, sway=0.8)
    img = std(pl, c, f, 6, warm=0.06, vign=0.38, lx=384, ly=800, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('唐', 0.0), ('飞天', 1.0), src='飞天4500余身为统计口径 · 画面AI生成示意')
    bigcard(h, f, [(L(8), '飞天'), (at(8, '不用翅膀'), '不用翅膀'), (at(8, '靠一条'), '一条飘带就飞'), (L(9), '4500多身')], small='三 · 壁画', t_small=t0)
    panel(h, 1032, 1000, '4500 多身', '敦煌壁画中的飞天', vis(f, at(9, '飞天有')))
    P.subtitle(h, f); return img, h

def s_e(f):                          # 画工
    t = f / FPS; pl = plate('e'); t0, t1 = at(9, '画工') - 0.2, L(10) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 7, warm=0.08, vign=0.38, lx=520, ly=600, dcol=(1.0, 0.85, 0.6))
    h = hud(f, ('唐', 0.0), ('画工', 1.0))
    bigcard(h, f, [(at(9, '画工'), '一代代传'), (at(9, '线条'), '线条越画越活')], small='三 · 壁画', t_small=t0)
    P.subtitle(h, f); return img, h

def s_f(f):                          # 冷落
    t = f / FPS; pl = plate('f'); t0, t1 = L(10) - 0.3, L(11) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0, walk=0.6)
    img = std(pl, c, f, 8, warm=-0.02, exp=-0.02, vign=0.40, mist=0.08, dcol=(0.92, 0.92, 0.95))
    h = hud(f, ('明清', 0.0), ('莫高窟', 1.0))
    bigcard(h, f, [(L(10), '丝路衰落'), (at(10, '敦煌冷落'), '冷落几百年'), (at(10, '洞口'), '黄沙半埋')], small='四 · 藏经洞', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 藏经洞（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(11) - 0.3, L(13) - 0.3
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 9, warm=0.08, exp=-0.02, vign=0.42, lx=300, ly=1000, dcol=(1.0, 0.82, 0.55))
    h = hud(f, ('1900年', 0.0), ('第16窟甬道 · 藏经洞', 1.0), src='藏经洞约于11世纪封存，1900年由王圆箓发现 · 画面AI生成示意')
    bigcard(h, f, [(L(11), '1900年'), (at(11, '道士'), '道士王圆箓'), (at(11, '在一面墙'), '墙后封死的小洞'), (at(11, '藏经洞'), '藏经洞'), (L(12), '5万多件文书'), (at(12, '佛经'), '佛经 · 账本 · 契约 · 星图'), (at(12, '封存'), '封存约900年')], small='四 · 藏经洞', t_small=t0)
    panel(h, 1032, 1000, '5 万多件', '藏经洞文书', vis(f, L(12)))
    chip(h, LEFT, 1000, '封存 ≈ 900 年', vis(f, at(12, '封存')), col=AMB, sz=26)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 流散
    t = f / FPS; pl = plate('h'); t0, t1 = L(13) - 0.3, L(17) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0, walk=0.8)
    img = std(pl, c, f, 10, warm=-0.02, exp=-0.02, vign=0.40, lx=600, ly=400, dcol=(0.85, 0.9, 1.0))
    h = hud(f, ('1907年起', 0.0), ('莫高窟外', 1.0), src='斯坦因1907年、伯希和1908年先后从王圆箓手中购走大批文书')
    bigcard(h, f, [(L(13), '清政府自顾不暇'), (L(14), '大批文书卖出'), (at(14, '斯坦因'), '斯坦因 · 伯希和'), (at(14, '一箱一箱'), '一箱一箱运走'), (L(15), '流散多国'), (L(16), '敦煌在中国'), (at(16, '敦煌学'), '敦煌学在国外？')], small='五 · 流散', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(15, '英'), '英', ZHU), (at(15, '法'), '法', ZHU), (at(15, '俄'), '俄', ZHU), (at(15, '日'), '日', ZHU)], sz=26)
    P.subtitle(h, f); return img, h

def s_j(f):                          # 1944 常书鸿
    t = f / FPS; pl = plate('j'); t0, t1 = L(17) - 0.3, L(18) - 0.3
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 11, warm=0.02, lx=480, ly=120, dcol=(0.95, 0.95, 1.0))
    h = hud(f, ('1944年', 0.0), ('国立敦煌艺术研究所', 1.0), src='国立敦煌艺术研究所1944年成立，常书鸿任所长 · 画面AI生成示意')
    bigcard(h, f, [(L(17), '1944年'), (at(17, '国立'), '研究所成立'), (at(17, '常书鸿'), '常书鸿'), (at(17, '在破庙'), '住进破庙'), (at(17, '一守'), '一守几十年')], small='六 · 守窟', t_small=t0)
    P.subtitle(h, f); return img, h

def s_n(f):                          # 樊锦诗 · 世界遗产
    t = f / FPS; pl = plate('n'); t0, t1 = L(18) - 0.3, L(20) - 0.3
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.0, walk=1.0)
    img = std(pl, c, f, 12, warm=0.06, lx=520, ly=150, rays=0.12)
    h = hud(f, ('1963年起', 0.0), ('莫高窟', 1.0), src='樊锦诗1963年北大毕业到敦煌；莫高窟1987年列入世界遗产 · 画面AI生成示意')
    bigcard(h, f, [(L(18), '樊锦诗'), (at(18, '从北大'), '北大毕业来敦煌'), (at(18, '又守了'), '又守半个多世纪'), (L(19), '一代接一代'), (at(19, '守成了'), '守成世界遗产')], small='六 · 守窟', t_small=t0)
    chip(h, LEFT, 1000, '1987 世界遗产', vis(f, at(19, '守成了')), col=GRN, sz=28)
    P.subtitle(h, f); return img, h

def s_m2(f):                         # 墙上的中国史
    t = f / FPS; pl = plate('m'); t0, t1 = L(20) - 0.3, L(22) - 0.3
    c = cam(t, t0, t1, 13, z0=1.14, z1=1.04, cx=384, cy=560, sway=0.8)
    img = std(pl, c, f, 13, warm=0.08, lx=480, ly=120, rays=0.12)
    h = hud(f, ('今天', 0.0), ('莫高窟', 1.0))
    bigcard(h, f, [(L(20), '不是一座庙'), (at(20, '是一部'), '墙上的中国史'), (L(21), '纸会烂'), (at(21, '朝代'), '朝代会亡'), (at(21, '石头'), '石头和颜料'), (at(21, '把一千年'), '留下一千年')], small='七 · 结语', t_small=t0)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 守窟收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(22) - 0.3, L(23) - 0.3
    c = cam(t, t0, t1, 14, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 14, warm=0.05, lx=420, ly=160, dcol=(1.0, 0.8, 0.6))
    h = hud(f, ('1940年代', 0.0), ('莫高窟 · 守窟', 1.0), src='画面为守窟场景AI生成示意')
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, t0), anchor='mm')
    bigcard(h, f, [(L(22), '壁画'), (at(22, '和文书'), '还是文书？'), (at(22, '哪个'), '哪个更心疼？'), (at(22, '评论区'), '评论区站队')])
    a1, a2 = vis(f, L(22)), vis(f, at(22, '和文书'))
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=(40, 100, 160), a=0.9 * a1); h.text((W / 2 - 180, 1245), '壁画', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=ZHU, a=0.9 * a2); h.text((W / 2 + 180, 1245), '文书', 48, MI, a2, anchor='mm')
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：洛阳
    t = f / FPS; pl = plate('i'); t0 = L(23) - 0.3
    c = cam(t, t0, NF / FPS, 15, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 15, warm=0.06, lx=420, ly=120, rays=0.10)
    h = hud(f, ('下集', 0.0), ('洛阳', 1.0))
    bigcard(h, f, [(L(23), '下一集'), (at(23, '洛阳'), '洛阳'), (at(23, '被称作'), '十三朝古都')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', L(2) - 0.3), ('b', L(4) - 0.3), ('c', L(5) - 0.3), ('d', L(7) - 0.3), ('k2', L(8) - 0.3),
        ('e', at(9, '画工') - 0.2), ('f', L(10) - 0.3), ('k3', L(11) - 0.3), ('h', L(13) - 0.3), ('j', L(17) - 0.3),
        ('n', L(18) - 0.3), ('m2', L(20) - 0.3), ('k4', L(22) - 0.3), ('i', L(23) - 0.3)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'c': s_c, 'd': s_d, 'k2': s_k2, 'e': s_e, 'f': s_f, 'k3': s_k3, 'h': s_h,
         'j': s_j, 'n': s_n, 'm2': s_m2, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
