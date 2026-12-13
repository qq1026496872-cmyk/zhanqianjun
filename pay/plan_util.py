DIG = '零一二三四五六七八九'
def cn(n):
    n = int(n); s = ''
    if n >= 100: s += DIG[n // 100] + '百'; n %= 100
    if n >= 10: s += ('' if (n // 10 == 1 and not s) else DIG[n // 10]) + '十'; n %= 10
    elif s and n: s += '零'
    if n: s += DIG[n]
    return s
