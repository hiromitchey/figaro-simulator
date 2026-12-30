"""動きの検査。python check.py [動作…]
後ろ脚の関節角を歩く猫の実測と並べ、歩きで後ろ足が前足の跡へ乗るかを測る。足の届かなさと床抜けは motion.py を直接実行。
"""
import sys
import numpy as np
import motion as m


def angle(u, v):
    return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


C = m.clips()
for n in sys.argv[1:] or C:
    r = []
    for p in C[n]:
        _, X, W = m.solve(p)
        g = lambda b: X[m.I[b]]
        for s in 'LR':
            fw = W[m.I['hips']] @ np.array([0, 1.0, 0])
            r.append((angle(fw, g('shin' + s) - g('thigh' + s)),
                      angle(g('thigh' + s) - g('shin' + s), g('foot' + s) - g('shin' + s)),
                      angle(g('shin' + s) - g('foot' + s), g('toes' + s) - g('foot' + s))))
    print(f'{n:10}', '  '.join(f'{k} {x.min():4.0f}-{x.max():4.0f}（平均{x.mean():4.0f}）' for k, x in zip(('股', '膝', 'かかと'), np.array(r).T)))
print('実測・歩き  股 82-130（102） 膝 104-144（128） かかと 104-133（117）  ※股は基準線の取り方が違い、振れ幅だけ比べる')

fr = C['walk'][:-1]
k, stride = len(fr), 315
def mark(foot):          # 接地中の足が床のどこにあるか
    q = [p[foot][1] + stride * i / k for i, p in enumerate(fr + fr) if p[foot][2] < 15.5]
    return np.median(np.array(q) % stride)
for a, b in (('FL', 'HL'), ('FR', 'HR')):
    d = (mark(b) - mark(a) + stride / 2) % stride - stride / 2
    print(f'歩き：{b} は {a} の跡の {abs(d):.0f}mm {"手前" if d < 0 else "先"}に着く')
