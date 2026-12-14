# S2E07 科举 C 版整片镜头表（第一人称穿越视角）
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

def s_open(f):                       # 角标 605年 + 贡院全图俯冲
    t = f / FPS; pl = plate('m')
    c = cam(t, 0.0, at(1, '考不上') - 0.2, 1, z0=1.0, z1=1.18, a0=0.02, a1=0.06, cx=384, cy=560, cy1=620, sway=1.0)
    img = std(pl, c, f, 1, warm=0.05, lx=384, ly=80, rays=0.12, mist=0.08)
    h = hud(f, ('605年', 0.0), ('贡院 · 全景', 1.0), src='贡院号舍 · 画面AI生成示意')
    chip(h, LEFT, 560, '605年', 1.0, col=AMB, sz=34)
    bigcard(h, f, [(0.0, '一张考卷改命'), (L(1), '考上了 · 全家翻身')])
    panel(h, 1032, 1000, '1300 年', '科举 605–1905', vis(f, 0.6))
    P.subtitle(h, f); return img, h

def s_a(f):                          # 考到白头
    t = f / FPS; pl = plate('a'); t0, t1 = at(1, '考不上') - 0.2, L(2) - 0.2
    c = cam(t, t0, t1, 2, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 2, warm=0.06, vign=0.40, lx=130, ly=420, dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('605年', 0.0), ('号舍 · 白头考生', 1.0))
    bigcard(h, f, [(t0 + 0.2, '考到白头')])
    P.subtitle(h, f); return img, h

def s_b(f):                          # 九品中正 · 门第
    t = f / FPS; pl = plate('b'); t0, t1 = L(2) - 0.2, L(6) - 0.3
    c = cam(t, t0, t1, 3, z0=1.0, z1=1.08, cx=384, cy=600, sway=1.4, walk=0.6)
    img = std(pl, c, f, 3, warm=0.06, vign=0.38, lx=380, ly=300, dcol=(1.0, 0.82, 0.6))
    h = hud(f, ('魏晋', 0.0), ('世家大族 · 门外', 1.0), src='《晋书·刘毅传》：上品无寒门，下品无势族 · 画面AI生成示意')
    bigcard(h, f, [(L(2), '当官拼出身'), (L(3), '九品中正制'), (at(3, '评着'), '只看门第'), (L(4), '上品无寒门'), (at(4, '下品'), '下品无势族'), (L(5), '穷人家 · 没门')], small='一 · 拼出身', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(3, '中正官'), '中正官评品级', MI), (at(3, '评着'), '→ 只看门第', ZHU)], sz=26)
    P.subtitle(h, f); return img, h

def s_c(f):                          # 605 进士科
    t = f / FPS; pl = plate('c'); t0, t1 = L(6) - 0.3, L(8) - 0.3
    c = cam(t, t0, t1, 4, z0=1.0, z1=1.08, a0=0.03, a1=0.09, cx=384, cy=560, sway=1.4)
    img = std(pl, c, f, 4, warm=0.06, lx=384, ly=60, rays=0.18)
    h = hud(f, ('605年', 0.0), ('隋 · 东都', 1.0), src='隋大业元年（605）设进士科，为通行说法 · 画面AI生成示意')
    bigcard(h, f, [(L(6), '公元605年'), (at(6, '隋炀帝'), '设进士科'), (at(6, '一般认为'), '科举的起点'), (L(7), '不问出身'), (at(7, '凭考卷'), '凭考卷说话')], small='二 · 开考', t_small=t0)
    panel(h, 1032, 1000, '605 年', '隋炀帝 · 进士科', vis(f, at(6, '隋炀帝')))
    P.subtitle(h, f); return img, h

def s_d(f):                          # 唐 · 殿试
    t = f / FPS; pl = plate('d'); t0, t1 = L(8) - 0.3, L(10) - 0.3
    c = cam(t, t0, t1, 5, z0=1.0, z1=1.10, a0=0.03, a1=0.10, cx=384, cy=520, sway=1.4, walk=1.0)
    img = std(pl, c, f, 5, warm=0.05, lx=384, ly=120, rays=0.16)
    h = hud(f, ('唐', 0.0), ('大殿 · 策问', 1.0))
    if f < fr(L(9)):
        bigcard(h, f, [(L(8), '唐朝把它做大'), (at(8, '进士科最难'), '进士科最难'), (at(8, '三十'), '三十老明经'), (at(8, '五十少'), '五十少进士')], small='二 · 开考', t_small=t0)
        chip(h, LEFT, 1000, '50 岁中进士 = 年轻', vis(f, at(8, '五十岁')), col=AMB, sz=28)
    else:
        h.text((W / 2, 196), '二 · 开考', 34, AMB, 1.0, anchor='mm')
        bigcard(h, f, [(L(9), '武则天殿上亲试'), (at(9, '到了宋朝'), '宋朝 · 殿试常规'), (at(9, '皇帝亲自'), '皇帝亲自出题')])
        list_chips(h, f, LEFT, 1000, [(L(9), '唐 · 武则天亲试', MI), (at(9, '到了宋朝'), '宋 · 殿试定制', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_k2(f):                         # 糊名誊录特写（关键帧2）
    t = f / FPS; pl = plate('k2'); t0, t1 = L(10) - 0.3, L(13) - 0.3
    c = cam(t, t0, t1, 6, z0=1.0, z1=1.08, cx=384, cy=700, sway=1.2)
    img = std(pl, c, f, 6, warm=0.06, vign=0.38, lx=200, ly=300, dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('宋', 0.0), ('贡院 · 封弥所', 1.0), src='糊名（弥封）+ 誊录：考官只看抄本 · 画面AI生成示意')
    bigcard(h, f, [(L(10), '防作弊到极致'), (L(11), '先把名字糊住'), (at(11, '这叫糊名'), '糊名'), (L(12), '重新誊抄一遍'), (at(12, '考官只看'), '认不出笔迹')], small='三 · 防作弊', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(11, '这叫糊名'), '① 糊名', AMB), (L(12), '② 誊录', AMB), (at(12, '考官只看'), '③ 只看抄本', ZHU)], sz=28)
    P.subtitle(h, f); return img, h

def s_e(f):                          # 田舍郎 → 天子堂
    t = f / FPS; pl = plate('e'); t0, t1 = L(13) - 0.3, L(15) - 0.3
    c = cam(t, t0, t1, 7, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4)
    img = std(pl, c, f, 7, warm=0.06, lx=384, ly=300, rays=0.15)
    h = hud(f, ('宋', 0.0), ('乡下 · 农舍', 1.0), src='据陈义彦对《宋史》列传的统计，各家算法不一 · 画面AI生成示意')
    bigcard(h, f, [(L(13), '北宋宰相'), (at(13, '平民出身'), '平民出身过半'), (L(14), '朝为田舍郎'), (at(14, '暮登'), '暮登天子堂'), (at(14, '在宋朝'), '真有人做到了')], small='三 · 防作弊', t_small=t0)
    panel(h, 1032, 1000, '过半', '一种统计 · 北宋宰相', vis(f, at(13, '平民出身')))
    P.subtitle(h, f); return img, h

def s_f(f):                          # 明清 · 八股 · 搜身
    t = f / FPS; pl = plate('f'); t0, t1 = L(15) - 0.3, L(18) - 0.3
    c = cam(t, t0, t1, 8, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.4, walk=0.8)
    img = std(pl, c, f, 8, warm=0.02, lx=384, ly=80, dcol=(0.95, 0.9, 0.85))
    h = hud(f, ('明清', 0.0), ('贡院 · 龙门', 1.0))
    bigcard(h, f, [(L(15), '明清更狠'), (L(16), '考八股文'), (at(16, '格式'), '格式全部写死'), (L(17), '进场先搜身'), (at(17, '衣服'), '衣服考篮翻个遍')], small='四 · 关进号舍', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(L(16), '八股', AMB), (L(17), '搜身', ZHU), (at(17, '考篮'), '考篮', MI)], sz=28)
    P.subtitle(h, f); return img, h

def s_k1(f):                         # 贡院号舍全景（关键帧1）
    t = f / FPS; pl = plate('k1'); t0, t1 = L(18) - 0.3, L(21) - 0.3
    c = cam(t, t0, t1, 9, z0=1.0, z1=1.12, a0=0.03, a1=0.11, cx=384, cy=520, sway=1.4, walk=1.2)
    img = std(pl, c, f, 9, warm=0.06, lx=384, ly=330, rays=0.16, mist=0.06)
    h = hud(f, ('明清', 0.0), ('贡院 · 号舍', 1.0), src='号舍约宽三尺 · 画面AI生成示意')
    bigcard(h, f, [(L(18), '一米来宽的号舍'), (at(18, '一场考'), '一场三天两夜'), (at(18, '吃喝'), '吃喝拉撒都在里面'), (L(19), '两块木板'), (at(19, '晚上'), '晚上拼成床'), (L(20), '三场 · 前后九天')], small='四 · 关进号舍', t_small=t0)
    panel(h, 1032, 1000, '三天两夜', '一场 · 不出号舍', vis(f, at(18, '一场考')))
    list_chips(h, f, LEFT, 1000, [(L(18), '≈1 米宽', AMB), (L(20), '共 3 场 · 9 天', ZHU)], sz=28)
    P.subtitle(h, f); return img, h

def s_k3(f):                         # 放榜 · 金榜题名（关键帧3）
    t = f / FPS; pl = plate('k3'); t0, t1 = L(21) - 0.3, L(23) - 0.3
    c = cam(t, t0, t1, 10, z0=1.0, z1=1.08, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 10, warm=0.06, lx=560, ly=60, rays=0.14)
    h = hud(f, ('明清', 0.0), ('放榜 · 金榜前', 1.0), src='范进中举出自《儒林外史》，为小说 · 画面AI生成示意')
    bigcard(h, f, [(L(21), '放榜那天'), (at(21, '有人一步'), '一步登天'), (at(21, '当场崩溃'), '当场崩溃'), (L(22), '范进中举'), (at(22, '是小说'), '小说 · 但不夸张')], small='五 · 放榜', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(21, '有人一步'), '中了', AMB), (at(21, '当场崩溃'), '落榜', DAI)], sz=30)
    P.subtitle(h, f); return img, h

def s_g(f):                          # 蒲松龄
    t = f / FPS; pl = plate('g'); t0, t1 = L(23) - 0.3, L(25) - 0.3
    c = cam(t, t0, t1, 11, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 11, warm=0.06, exp=-0.01, vign=0.40, lx=640, ly=1000, dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('清', 0.0), ('淄川 · 书房', 1.0))
    bigcard(h, f, [(L(23), '蒲松龄'), (at(23, '十九岁'), '19岁中秀才'), (at(23, '第一名'), '还是第一名'), (L(24), '考举人'), (at(24, '几十年'), '几十年没考上'), (at(24, '七十多岁'), '七十多岁补贡生')], small='五 · 放榜', t_small=t0)
    list_chips(h, f, LEFT, 1000, [(at(23, '十九岁'), '19 岁 · 秀才第一', AMB), (at(24, '几十年'), '举人 · 屡试不中', DAI), (at(24, '七十多岁'), '70 多岁 · 贡生', MI)], sz=26)
    P.subtitle(h, f); return img, h

def s_h(f):                          # 1905 废科举 · 总账
    t = f / FPS; pl = plate('h'); t0, t1 = L(25) - 0.3, L(28) - 0.3
    c = cam(t, t0, t1, 12, z0=1.0, z1=1.09, cx=384, cy=560, sway=1.4, walk=1.0)
    img = std(pl, c, f, 12, warm=-0.01, exp=-0.01, vign=0.40, lx=384, ly=120, dcol=(0.9, 0.9, 0.95), mist=0.06)
    h = hud(f, ('1905年', 0.0), ('废弃的贡院', 1.0), src='状元、进士人数均为约数 · 画面AI生成示意')
    bigcard(h, f, [(L(25), '1905年 · 科举废除'), (L(26), '一千三百年'), (at(26, '七百多个'), '七百多个状元'), (at(26, '十来万'), '十来万进士'), (L(27), '传到朝鲜 · 越南'), (at(27, '英国'), '英国文官考试')], small='六 · 落幕', t_small=t0)
    if f < fr(L(27)):
        panel(h, 1032, 1000, '700+', '状元 · 约数', vis(f, at(26, '七百多个')))
        chip(h, LEFT, 1000, '进士 ≈ 10 万', vis(f, at(26, '十来万')), col=AMB, sz=28)
    else:
        list_chips(h, f, LEFT, 1000, [(L(27), '朝鲜', MI), (at(27, '越南'), '越南', MI), (at(27, '英国'), '英国 · 常被认为借鉴', AMB)], sz=26)
    P.subtitle(h, f); return img, h

def s_k4(f):                         # 号舍夜里 · 收尾站队（关键帧4）
    t = f / FPS; pl = plate('k4'); t0, t1 = L(28) - 0.3, L(30) - 0.3
    c = cam(t, t0, t1, 13, z0=1.0, z1=1.06, cx=384, cy=560, sway=1.0)
    img = std(pl, c, f, 13, warm=0.03, exp=-0.01, vign=0.42, lx=600, ly=560, dcol=(1.0, 0.8, 0.55))
    h = hud(f, ('明清', 0.0), ('号舍 · 夜', 1.0))
    h.text((W / 2, 196), '评论区站队', 34, AMB, vis(f, t0), anchor='mm')
    bigcard(h, f, [(L(28), '问题来了'), (at(28, '寒门的梯子'), '寒门的梯子？'), (at(28, '读书人的牢笼'), '读书人的牢笼？'), (L(29), '你站哪边？')])
    a1, a2 = vis(f, at(28, '寒门的梯子')), vis(f, at(28, '读书人的牢笼'))
    h.pill((W / 2 - 330, 1200, W / 2 - 30, 1290), fill=ZHU, a=0.9 * a1); h.text((W / 2 - 180, 1245), '梯子', 48, MI, a1, anchor='mm')
    h.pill((W / 2 + 30, 1200, W / 2 + 330, 1290), fill=(40, 90, 140), a=0.9 * a2); h.text((W / 2 + 180, 1245), '牢笼', 48, MI, a2, anchor='mm')
    chip(h, LEFT, 1000, '评论区聊聊', vis(f, at(29, '评论区')), col=AMB, sz=28)
    P.subtitle(h, f); return img, h

def s_i(f):                          # 下集：故宫
    t = f / FPS; pl = plate('i'); t0 = L(30) - 0.3
    c = cam(t, t0, NF / FPS, 14, z0=1.0, z1=1.07, cx=384, cy=560, sway=1.2)
    img = std(pl, c, f, 14, warm=0.06, lx=384, ly=80, rays=0.12)
    h = hud(f, ('下集', 0.0), ('紫禁城 · 雪后', 1.0))
    bigcard(h, f, [(L(30), '下一集'), (at(30, '故宫'), '故宫'), (at(30, '六百年'), '六百年 · 24位皇帝'), (at(30, '住过'), '同一座院子')], small='下集预告', t_small=t0)
    P.subtitle(h, f); return img, h

_cut = [('open', 0.0), ('a', at(1, '考不上') - 0.2), ('b', L(2) - 0.2), ('c', L(6) - 0.3), ('d', L(8) - 0.3), ('k2', L(10) - 0.3),
        ('e', L(13) - 0.3), ('f', L(15) - 0.3), ('k1', L(18) - 0.3), ('k3', L(21) - 0.3), ('g', L(23) - 0.3), ('h', L(25) - 0.3),
        ('k4', L(28) - 0.3), ('i', L(30) - 0.3)]
SHOTS = {'open': s_open, 'a': s_a, 'b': s_b, 'c': s_c, 'd': s_d, 'k2': s_k2, 'e': s_e, 'f': s_f, 'k1': s_k1, 'k3': s_k3,
         'g': s_g, 'h': s_h, 'k4': s_k4, 'i': s_i}
SCHED = [(sid, int(round(t0 * FPS)), int(round(_cut[i + 1][1] * FPS)) if i + 1 < len(_cut) else NF) for i, (sid, t0) in enumerate(_cut)]
