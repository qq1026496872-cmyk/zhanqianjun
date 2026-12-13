DIG = '零一二三四五六七八九'
def cn(n):
    s0 = str(n); n = int(n)
    if n >= 10000: return ''.join(DIG[int(c)] for c in s0)
    s = ''
    if n >= 1000: s += DIG[n // 1000] + '千'; n %= 1000
    if n >= 100: s += DIG[n // 100] + '百'; n %= 100
    elif s and n: s += '零'
    if n >= 10: s += ('' if (n // 10 == 1 and not s) else DIG[n // 10]) + '十'; n %= 10
    elif s and n and not s.endswith('零'): s += '零'
    if n: s += DIG[n]
    return s or '零'
