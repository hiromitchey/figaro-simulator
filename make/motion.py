"""動き。足先を床に置いたまま骨を解き（逆運動学）、姿勢と動作を30コマ/秒で焼き込む。

角度は度、位置はmm（x左, f前, z上）。pitch は前が上がる向き、yaw は左向き、roll は左へ倒れる向きが正。
"""
import copy
import functools
import numpy as np
from scipy.spatial.transform import Rotation as R
import rig
import shape as S
from glb import axis

I, P0, PAR = rig.INDEX, rig.POS, rig.PARENT
FPS = 30
AX = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
rad = np.radians


def rot(pitch=0, yaw=0, roll=0):
    """yaw（左へ）→ pitch（前を上げる）→ roll。"""
    a, b, c = rad(pitch), rad(yaw), rad(roll)
    ry = np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]])
    rp = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rr = np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
    return ry @ rp @ rr


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def frame(d, s):
    d = unit(d); s = unit(s - d * (s @ d))
    return np.stack([d, s, np.cross(d, s)], 1)


FEET = {k: P0[I[j]].copy() for k, j in (('FL', 'fingersL'), ('FR', 'fingersR'), ('HL', 'toesL'), ('HR', 'toesR'))}
TAILS = rig.TAILS


def stand():
    """すべての値がここから始まる。"""
    p = dict(hips=np.array([0, -128.0, 205.0]), hipsR=np.zeros(3), spine1=np.zeros(3), spine2=np.zeros(3), chest=np.zeros(3),
             neck1=np.zeros(3), neck2=np.zeros(3), head=np.zeros(3), jaw=np.zeros(1), lid=np.zeros(1), breath=np.zeros(1),
             ear=np.zeros(2), scap=np.zeros(2), scapz=np.zeros(2), scapa=np.zeros(2), scapf=np.zeros(2), scapx=np.zeros(2), grip=np.zeros(3), squash=np.ones(1), tuck=np.full(1, 0.84), belly=np.ones(3), haunch=np.ones(3), rump=np.ones(3), dome=np.zeros(3), nape=np.array([-2.0, -7.0]), flank=np.zeros(1), tail=np.zeros((TAILS, 2)),
             twist=np.zeros(2), earL=np.zeros(2), tongue=np.zeros(1), pad=np.zeros(1))      # 左前足のひねり（手のひらを内へ）と、指先の内向き、左耳だけの折れ、舌の伸び、ひげ袋の持ち上がり
    for k, v in FEET.items():
        p[k] = v.copy()
        p[k + 'r'] = np.zeros(3)      # 中手・中足の傾き、指の傾き、膝・肘の開き
    t = np.zeros((TAILS, 2)); t[:, 0] = UP
    p['tail'] = t
    # 猫は首を低く前へ出し、頭を背の高さ近くに保つ
    p['neck1'][0], p['neck2'][0], p['head'][0] = -27, -8, 33
    p['hipsR'][0], p['spine1'][0], p['spine2'][0], p['chest'][0] = 3, -4, -3, 5
    for k in FEET:
        p[k][0] *= 0.78
    return p


SPINE = ('spine1', 'spine2', 'chest')   # 背を丸めると縮む区間
NECK = ('neck2', 'head')                 # くつろぐと首をすくめ、襟巻きに埋まる


def _around():
    c = P0[I['nape']][None]
    k = rig.NAPE(c)[0]
    w = rig.weights(c)[0]; w[I['nape']] = 0
    j = np.argsort(-w)[:3]
    return [(int(i), float(w[i] / w[j].sum())) for i in j]


NAPE_BY = _around()


PAD = np.array([3.0, 0.6, 4.2])        # ひげ袋が持ち上がるときのずれ（外、前、上）。向きも前と上へ回り、ひげが扇に開く


def narrow(jaw):
    """口を大きく開くほど下顎の左右をせばめる。正面から見て、口が下すぼまりの三角になる。"""
    return 1 - 0.44 * (1 - np.exp(-np.maximum(np.asarray(jaw, float), 0) / 13.0))


def tucked(jaw):
    """口を開くほど下顎が後ろへ引ける量（頭の座標、mm）。横顔で、顎の先は鼻先より頭の長さの約3割奥に来る。"""
    return (1 - narrow(jaw))[..., None] / 0.44 * np.array([0, -8.0, 0])


def solve(p):
    """姿勢の値 → 各骨の局所回転と、腰の位置。"""
    W, X = [None] * len(P0), [None] * len(P0)
    loc = [np.eye(3)] * len(P0)

    def put(n, r):
        i = I[n]; j = PAR[i]
        if j < 0:
            W[i], X[i] = r, P0[i]
        else:
            W[i] = W[j] @ r
            k = p['squash'][0] if n in SPINE else p['tuck'][0] if n in NECK else 1.0
            X[i] = X[j] + W[j] @ (P0[i] - P0[j]) * k
        loc[i] = r

    def world(n, w):
        i = I[n]
        put(n, W[PAR[i]].T @ w)

    put('root', np.eye(3))
    put('hips', rot(*p['hipsR'])); X[I['hips']] = np.array(p['hips'], float)
    for n in ('spine1', 'spine2', 'chest', 'neck1', 'neck2', 'head'):
        put(n, rot(*p[n]))
    put('jaw', rot(-p['jaw'][0])); X[I['jaw']] = X[I['jaw']] + W[I['head']] @ tucked(p['jaw'][0]); put('tongue', np.eye(3))
    for s, k in (('L', 1), ('R', -1)):
        e = p['ear'] + (p['earL'] if s == 'L' else 0)
        put('ear' + s, rot(e[0], k * e[1]))
        put('eye' + s, np.eye(3))
        put('pad' + s, R.from_rotvec(p['pad'][0] * k * np.radians([0, -12, 20])).as_matrix()); X[I['pad' + s]] = X[I['pad' + s]] + W[I['head']] @ (PAD * [k, 1, 1]) * p['pad'][0]
    for s, k in (('L', 1), ('R', -1)):
        m = 0 if s == 'L' else 1
        put('scapula' + s, rot(p['scap'][m], 0, -k * p['scapa'][m]))      # scap：肩の関節を前へ振る。scapa：下端を外へ開く
        # 猫の鎖骨は小さなかけらで、肩甲骨は胴に筋肉で吊られているだけ。支点がなく、骨ごと 前後 scapf・上下 scapz・内外 scapx へすべる
        X[I['scapula' + s]] = X[I['scapula' + s]] + np.array([k * p['scapx'][m], p['scapf'][m], p['scapz'][m]])
        limb(p, W, X, put, world, 'F' + s, ('upperarm' + s, 'forearm' + s, 'hand' + s, 'fingers' + s), -1, k)
        limb(p, W, X, put, world, 'H' + s, ('thigh' + s, 'shin' + s, 'foot' + s, 'toes' + s), 1, k)
    for n in ('belly', 'haunchL', 'haunchR', 'rump'):
        put(n, np.eye(3))
    # 座ると腿の肉は脇腹の外側へ持ち上がる。dome は外・前・上へのずれ
    for s, k in (('L', 1), ('R', -1)):
        X[I['haunch' + s]] = X[I['haunch' + s]] + p['dome'] * [k, 1, 1]
    # 脇腹の毛先：歩くときは胴と一緒、座るほど腿について橋を渡す
    for s in 'LR':
        i, j, h, t = I['flank' + s], I['spine1'], I['haunch' + s], I['thigh' + s]
        u = float(np.clip(p['flank'][0], 0, 1))
        put('flank' + s, R.from_rotvec(u * R.from_matrix(W[j].T @ W[t]).as_rotvec()).as_matrix())
        X[i] = X[i] + u * (X[t] + W[t] @ (P0[i] - P0[t]) + 0.35 * p['dome'] * [1 if s == 'L' else -1, 1, 1] - X[i])
    # うなじは、まわりの骨が運ぶ位置から nape（前後、上下）だけずらす
    put('nape', R.from_rotvec(0.55 * R.from_matrix(loc[I['head']]).as_rotvec()).as_matrix())
    i = I['nape']
    X[i] = sum(k * (X[j] + W[j] @ (P0[i] - P0[j])) for j, k in NAPE_BY) + [0, *p['nape']]
    for i in range(TAILS):
        a = p['tail'][i]
        put(f'tail{i + 1}', rot(a[0], a[1]))
    return loc, X, W


def limb(p, W, X, put, world, key, names, pole, k):
    a, b, c, d = (I[n] for n in names)
    ball, (ft, toe, out) = np.array(p[key], float), p[key + 'r']
    tw, tin = (rad(p['twist'][0]), p['twist'][1]) if key == 'FL' else (0.0, 0.0)
    F = rot(ft, -tin) @ R.from_rotvec(tw * unit(P0[d] - P0[c])).as_matrix()
    if key == 'FL' and p['grip'][0] > 0:
        # 手首はほとんど曲がらない。前腕と手を一本の棒とみてひじと肩で届かせ、手のひら側へだけ少し折る。ねじれは前腕で受ける
        stick = (P0[c] - P0[b]) + rot(-p['grip'][1]) @ (P0[d] - P0[c])
        e, _, side, side0 = reach(p, W, X, names, pole, k, ball, stick, out)
        ax = unit(ball - e)
        N = R.from_rotvec(tw * ax).as_matrix() @ frame(ball - e, side) @ frame(stick, side0).T @ rot(-p['grip'][1])
        F = blend(F, N, p['grip'][0])
    limb_at(p, W, X, put, world, names, pole, k, ball, F, tw, out)
    world(names[3], blend(rot(toe), F @ rot(-p['grip'][2]), p['grip'][0]) if key == 'FL' else rot(toe))      # 浮いた足の指は力が抜けて軽く丸まる


def blend(A, B, u):
    if u <= 0:
        return A
    a = R.from_matrix(A)
    return (a * R.from_rotvec(min(1.0, u) * (a.inv() * R.from_matrix(B)).as_rotvec())).as_matrix()


def reach(p, W, X, names, pole, k, end, l0, out):
    """肩（股）から end へ、上の骨と棒 l0 の二本で届かせる。返り値は ひじ、先、曲がりの面、立ち姿での面。"""
    a, b = I[names[0]], I[names[1]]
    j = PAR[a]
    s = X[j] + W[j] @ (P0[a] - P0[j])
    u0 = P0[b] - P0[a]
    lu, ll = np.linalg.norm(u0), np.linalg.norm(l0)
    v = end - s
    D = np.clip(np.linalg.norm(v), abs(lu - ll) + 2, (lu + ll) * 0.997)
    dv = unit(v)
    ca = np.clip((lu**2 + D**2 - ll**2) / (2 * lu * D), -1, 1)
    # 肘は後ろ、膝は前へ曲がる。out で外へ開く
    # 足がどちらへ伸びても裏返らないよう、向きは脚の線に直角にとる
    n = unit(np.array([0, -dv[2], dv[1]])) * pole
    po = np.array([k * np.sin(rad(out)), 0, 0]) + n * np.cos(rad(out))
    po = unit(po - dv * (po @ dv))
    e = s + dv * lu * ca + po * lu * np.sqrt(1 - ca * ca)
    w = s + dv * D
    side0 = np.cross(u0, l0); side = np.cross(e - s, w - e)
    if np.linalg.norm(side) < 1e-3:
        side = side0
    return e, w, side, side0


def limb_at(p, W, X, put, world, names, pole, k, ball, F, tw, out):
    a, b, c, d = (I[n] for n in names)
    u0, l0 = P0[b] - P0[a], P0[c] - P0[b]
    e, w, side, side0 = reach(p, W, X, names, pole, k, ball - F @ (P0[d] - P0[c]), l0, out)
    j = PAR[a]; s = X[j] + W[j] @ (P0[a] - P0[j])
    world(names[0], frame(e - s, side) @ frame(u0, side0).T)
    world(names[1], R.from_rotvec(0.5 * tw * unit(w - e)).as_matrix() @ frame(w - e, side) @ frame(l0, side0).T)      # ひねりの半分は前腕で受ける
    world(names[2], F)


# --- 姿勢 -----------------------------------------------------------
def P(base=None, **k):
    p = copy.deepcopy(base or stand())
    for n, v in k.items():
        p[n] = np.array(v, float)
    return p


def tail(down, curve=0, side=0, tip=0, sidetip=0):
    t = np.zeros((TAILS, 2))
    t[0, 0] = down; t[1:7, 0] = curve; t[7:, 0] = tip
    t[1:7, 1] = side; t[7:, 1] = sidetip
    return t


def arr(p):
    return {k: np.array(v, float) for k, v in p.items()}


def sitting():
    """猫の座り方。骨盤を立てて背を弓なりに丸め、縮んだ胴の肉と毛が腰まわりへ洋梨形に張り出す。
    首は S 字に畳んで頭を胸の真上へ載せ、襟巻きに埋める。胸から腿までくびれを作らない。
    前足は後ろ足のつま先にそろえ、膝と前脚のすき間はほとんどない。"""
    h = -172.0      # 腰は立ち姿より後ろへ落ちる。後ろ足はほぼその場、前足が寄る
    p = P(hips=(0, h, 82), hipsR=(104, 0, 0), spine1=(-20, 0, 0), spine2=(-38, 0, 0), chest=(-26, 0, 0), neck1=(10, 0, 0), neck2=(-10, 0, 0), head=(-20, 0, 0), tuck=(0.70,),
          scap=(-14, -14), scapz=(-11, -11), squash=(0.78,), belly=(1.36, 1.05, 1.00), haunch=(1.16, 1.32, 1.34), dome=(-3, -12, 32), rump=(1.48, 1.2, 1.60), nape=(6, -13), flank=(1,))
    for s, k in (('L', 1), ('R', -1)):
        p['F' + s] = (k * 19, h + 134, 15); p['F' + s + 'r'] = (0, 0, 2)
        p['H' + s] = (k * 47, h + 84, 13); p['H' + s + 'r'] = (71, 0, 26)
    # 尾は床に沿って横へ流す
    t = tail(-92, 0, 6, 0, 3); t[1, 0] = -18
    p['tail'] = t
    return arr(p)


def lying():
    """香箱座り。胸も腰も床につけ、ひとつの丸い塊になる。

    ひじを床へ下ろし、前腕を前へ寝かせ、手首で折って先を胸の下へ戻す。足先は襟と脇腹の毛に隠れて見えない。"""
    h = -150.0
    p = P(hips=(0, h, 74), hipsR=(40, 0, 0), spine1=(-26, 0, 0), spine2=(-20, 0, 0), chest=(-10, 0, 0), neck1=(38, 0, 0), neck2=(-4, 0, 0), head=(-18, 0, 0), tuck=(0.66,),
          scap=(16, 16), scapz=(4, 4), squash=(0.62,), belly=(1.42, 1.24, 1.52), haunch=(1.30, 1.02, 1.10), rump=(1.28, 1.15, 1.34), flank=(0.7,))
    for s, k in (('L', 1), ('R', -1)):
        p['F' + s] = (k * 13, h + 188, 15); p['F' + s + 'r'] = (-104, -104, 12)
        p['H' + s] = (k * 40, h + 44, 13); p['H' + s + 'r'] = (68, 0, 10)
    # 尾は付け根から床へ下り、体の横へ巻きつく
    t = np.zeros((TAILS, 2)); t[0, 0] = -14; t[3, 0] = -30
    t[4:, 1] = [-30, -34, -32, -26, -18, -12, -8, -5]
    p['tail'] = t
    return arr(p)


def prone():
    """前足を前に出した伏せ。香箱の手前の姿勢で、胴はほとんど同じ。ひじから先を床へ寝かせ、足先は少し前後にずらす。まだ少し起きている。"""
    return arr(P(lying(), FL=(25, 126, 14), FR=(-23, 112, 14), FLr=(74, 0, 8), FRr=(74, 0, 8), scap=(24, 22), scapz=(4, 4), chest=(-7, 0, 0), neck1=(36, 0, 0)))


def lay_tail(p, path):
    """尾を、床の上の道筋 path（点の列）に沿わせる。"""
    from scipy.optimize import least_squares
    q = solve(p)[1][I['tail1']]
    path = np.vstack([q, path]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    goal = np.stack([np.interp(np.arange(1, TAILS) * np.linalg.norm(P0[I['tail2']] - P0[I['tail1']]), s, path[:, i]) for i in range(3)], 1)
    ix = [I[f'tail{i + 2}'] for i in range(TAILS - 1)]

    def err(y):
        p['tail'] = y.reshape(TAILS, 2)
        return np.r_[(np.array(solve(p)[1])[ix] - goal).ravel(), 0.25 * np.diff(y.reshape(TAILS, 2), axis=0).ravel(), 0.05 * y]
    y = least_squares(err, p['tail'].ravel()).x
    p['tail'] = y.reshape(TAILS, 2)
    return p


SLEEP = dict(hips=(0, -164, 58), hipsR=(6, -30, -24), spine1=(-26, 19, 2), spine2=(-8, 30, 1), chest=(-5, 27, -1), neck1=(-43, 35, 6), neck2=(-29, 29, 4), head=(23, 15, 17))


def sleeping():
    """丸まり寝。胸も腰も床につけ、尾が腿の外を回って鼻先へ届く。"""
    p = P(lying(), **SLEEP, lid=(1,), ear=(0, 6), scapz=(0, 0), squash=(0.9,), belly=(1.34, 1.24, 1.22), haunch=(1.2, 1.1, 1.05))
    p['FL'] = (92, -34, 15); p['FR'] = (56, 28, 16); p['FLr'] = (-90, -90, 20); p['FRr'] = (-90, -90, -40)
    p['HL'] = (62, -122, 13); p['HR'] = (14, -112, 13)
    p['tail'] = tail(14, -1.5, -27, 1, -16)
    return lay_tail(arr(p), [(72, -236, 30), (128, -206, 26), (156, -142, 24), (158, -76, 24), (146, -10, 24), (120, 30, 24)])


def mixp(a, b, t):
    return {k: a[k] * (1 - t) + np.asarray(b[k], float) * t for k in a}


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def carry(v, p):
    """立ち姿の点 v が姿勢 p で受ける変換。v' = A v + b（ふくらみの骨も含む。重みは書き出しと同じ上位4本）。"""
    ix, w = rig.top4(rig.weights(v))
    M_, b_ = bones(p)
    A = np.einsum('nk,nkij->nij', w, M_[ix])
    return A, np.einsum('nk,nki->ni', w, b_[ix]) + np.einsum('nij,ncj,c->ni', A, rig.fix(v), folded(p))


def folded(p):
    """形の補正の効き具合：座って腿を畳んだ度合い、前足を顔へ上げた度合い。骨だけでは皮が膜や棚になる所を直す。"""
    loc = solve(p)[0]
    knee = np.mean([np.linalg.norm(R.from_matrix(loc[I[n]]).as_rotvec(degrees=True)) for n in ('shinL', 'shinR')])
    return np.array([smooth_(p['hipsR'][0], 45, 100) * smooth_(knee, 35, 60), p['grip'][0] * smooth_(p['FL'][2], 60, 150)])


def bones(p):
    """姿勢 p での骨ごとの変換（ふくらみの骨も含む）。"""
    _, X, W = solve(p)
    size = dict(belly=p['belly'], haunchL=p['haunch'], haunchR=p['haunch'], flankL=1 + 0.35 * (p['haunch'] - 1), flankR=1 + 0.35 * (p['haunch'] - 1), rump=p['rump'])
    M_ = np.stack([W[i] * np.asarray(size.get(n, 1.0)) for i, n in enumerate(rig.NAMES)])
    b_ = np.stack([X[i] - M_[i] @ P0[i] for i in range(len(rig.NAMES))])
    return M_, b_


def posed(v, p):
    """立ち姿の点 v を姿勢 p へ動かす。"""
    A, b = carry(v, p)
    return np.einsum('nij,nj->ni', A, v) + b


def planted(p):
    """床に置いた足が届かないときは、届くまで体を下げる。"""
    for _ in range(6):
        X = solve(p)[1]
        d = [p[k] - X[I[j]] for k, j in (('FL', 'fingersL'), ('FR', 'fingersR'), ('HL', 'toesL'), ('HR', 'toesR')) if p[k][2] < 40]
        m = max(d, key=np.linalg.norm, default=np.zeros(3))
        if np.linalg.norm(m) < 1:
            break
        p['hips'] = p['hips'] + m * [0, 0.6, 1.0]
    return p


def go(a, b, dur, order=None, lift=16, hold=0.0):
    """姿勢 a→b。足は順番に一歩ずつ運び、体重は後から移す。"""
    n = int(dur * FPS)
    order = order or ['HL', 'HR', 'FL', 'FR']
    out = []
    for i in range(n + 1):
        t = i / n
        p = mixp(a, b, ease((t - hold) / (1 - hold)))
        # 頭と首は先に動き、尾は遅れる
        q = ease((t + 0.10) / 0.95)
        for k in ('neck1', 'neck2', 'head'):
            p[k] = a[k] * (1 - q) + b[k] * q
        for j in range(TAILS):
            q = ease((t - 0.018 * j) / (1 - 0.018 * TAILS))
            p['tail'][j] = a['tail'][j] * (1 - q) + b['tail'][j] * q
        # 尾の付け根は床に対する角度でつなぐ（腰の回転と合わさって床へ潜らないように）
        q = ease((t - hold) / (1 - hold))
        p['tail'][0, 0] = (a['tail'][0, 0] + a['hipsR'][0]) * (1 - q) + (b['tail'][0, 0] + b['hipsR'][0]) * q - p['hipsR'][0]
        for m, k in enumerate(order):
            s = m / len(order) * 0.55
            q = ease((t - s) / 0.45)
            d = np.linalg.norm(np.asarray(b[k]) - a[k])
            p[k] = a[k] * (1 - q) + b[k] * q
            p[k][2] += min(lift, d * 0.35) * np.sin(np.pi * q)
            p[k + 'r'] = a[k + 'r'] * (1 - q) + b[k + 'r'] * q
        out.append(planted(p))
    return out


def seat(dur=1.5):
    """立ち姿から座るまで。体重を後ろへ移して尻を後ろ下へ落とす。軽くなった前足が体の下へ歩み寄る。
    後ろ足は踏み直し、腰と一緒にかかとまで床へ下ろす。"""
    a, b = stand(), sitting()
    n = int(dur * FPS)
    ramp = lambda t, t0, t1: ease((t - t0) / (t1 - t0))
    # 足ごとの一歩：(始まり, 終わり, 行き先の割合)。いつも三本以上が床に着いている
    STEP = dict(FR=[(0.04, 0.20, 0.45), (0.52, 0.67, 1.0)], FL=[(0.20, 0.36, 0.58), (0.68, 0.83, 1.0)], HL=[(0.36, 0.47, 1.0)], HR=[(0.45, 0.56, 1.0)])
    out = []
    for i in range(n + 1):
        t = i / n
        u = ramp(t, 0.24, 0.98)                      # 腰が下り、背が丸まる
        p = mixp(a, b, u)
        for k in ('neck1', 'neck2', 'head'):         # 頭は水平のまま先に落ち着く
            q = ramp(t, 0.16, 0.86)
            p[k] = a[k] * (1 - q) + b[k] * q
        for k in ('haunch', 'rump', 'dome'):         # 肉が張り出すのは腰が床に近づいてから
            p[k] = a[k] * (1 - u * u) + b[k] * u * u
        p['nape'] = p['nape'] + np.array([2.0, -13.0]) * np.sin(np.pi * ramp(t, 0.20, 1.0))
        q = ramp(t, 0.06, 0.80)                      # 腰は下りる前に後ろへ引き始める
        p['hips'][1] = a['hips'][1] * (1 - q) + b['hips'][1] * q
        p['hips'][2] = a['hips'][2] * (1 - u) + b['hips'][2] * u - 3 * np.sin(np.pi * ramp(t, 0.88, 1.0))
        for k, steps in STEP.items():
            at, z = 0.0, 0.0
            for t0, t1, to in steps:
                q = ramp(t, t0, t1)
                last = 0.0 if to == steps[0][2] else steps[0][2]
                at += (to - last) * q
                z += (12 if k[0] == 'H' else 17) * np.sin(np.pi * q)
            p[k] = a[k] * (1 - at) + b[k] * at
            p[k][2] += z
            # 後ろ足のかかとは、腰が下りるのと一緒に下ろす。膝→足先→かかとが床につながる形で尻を受ける
            w = ramp(t, 0.36, 0.78) if k[0] == 'H' else at
            p[k + 'r'] = a[k + 'r'] * (1 - w) + b[k + 'r'] * w
            p[k + 'r'][0] -= 0.8 * z
            p[k + 'r'][1] -= 1.0 * z
        # 尾は床に対する角度で決める。腰の回転につられて跳ね上がらないように
        world = np.interp(p['hips'][2], [82, 105, 135, 165, 205], [b['hipsR'][0] + b['tail'][0, 0], 10, 13, 26, a['hipsR'][0] + a['tail'][0, 0]])
        v = ramp(t, 0.30, 0.95)
        p['tail'] = a['tail'] * (1 - v) + b['tail'] * v
        p['tail'][0, 0] = world - p['hipsR'][0]
        out.append(planted(p))
    return out


def lower(dur=1.9):
    """座りから、前足を前へ歩かせて胸を下ろす。前足は出したまま。"""
    a, b = sitting(), prone()
    n = int(round(dur * FPS))
    ramp = lambda t, t0, t1: ease((t - t0) / (t1 - t0))
    STEP = dict(FR=[(0.03, 0.22, 0.42), (0.46, 0.66, 1.0)], FL=[(0.22, 0.44, 0.62), (0.66, 0.84, 1.0)], HL=[(0.52, 0.68, 1.0)], HR=[(0.70, 0.86, 1.0)])
    out = []
    for i in range(n + 1):
        t = i / n
        u = ramp(t, 0.08, 0.98)
        p = mixp(a, b, u)
        for k in ('neck1', 'neck2', 'head'):
            q = ramp(t, 0.0, 0.88)
            p[k] = a[k] * (1 - q) + b[k] * q
        for j in range(TAILS):
            q = ease((t - 0.018 * j) / (1 - 0.018 * TAILS))
            p['tail'][j] = a['tail'][j] * (1 - q) + b['tail'][j] * q
        p['tail'][0, 0] = (a['tail'][0, 0] + a['hipsR'][0]) * (1 - u) + (b['tail'][0, 0] + b['hipsR'][0]) * u - p['hipsR'][0]
        for k, steps in STEP.items():
            at, z, was = 0.0, 0.0, 0.0
            for t0, t1, to in steps:
                q = ramp(t, t0, t1)
                at += (to - was) * q; was = to
                z += (6 if k[0] == 'H' else 15) * np.sin(np.pi * q)
            p[k] = a[k] * (1 - at) + b[k] * at
            p[k][2] += z
            # 手首は、胸が床に近づいてから寝かせる
            w = at if k[0] == 'H' else ramp(t, 0.40, 0.92)
            p[k + 'r'] = a[k + 'r'] * (1 - w) + b[k + 'r'] * w
            p[k + 'r'][1] -= 1.2 * z
        out.append(planted(p))
    return out


TUCK = dict(FR=(0.35, 2.05), FL=(2.75, 4.45), end=5.2)      # 片方ずつしまう。間に一息おく（秒）


def tucking(speed=1.0):
    """前足を片方ずつ、胸の下へそっとしまって香箱になる。

    反対のひじへ少し体重をあずけ、手首を軽く上げて足先を内へ返し、手首から先を胸の下へ敷く。ひじはほとんど動かさない。"""
    a, b = prone(), lying()
    hand = np.linalg.norm(P0[I['fingersL']] - P0[I['handL']])
    wrist = lambda p, k: p[k] - [0, hand * np.sin(rad(p[k + 'r'][0])), -hand * np.cos(rad(p[k + 'r'][0]))]
    out = []
    for i in range(int(round(TUCK['end'] / speed * FPS)) + 1):
        t = i / FPS * speed
        p = mixp(a, b, ease((t - 0.3) / (TUCK['end'] - 0.6)))
        for m, (k, side) in enumerate((('FL', 1), ('FR', -1))):
            t0, t1 = TUCK[k]
            x = np.clip((t - t0) / (t1 - t0), 0, 1)
            q, up = ease(x), np.sin(np.pi * ease(x))
            turn = a[k + 'r'] * (1 - q) + b[k + 'r'] * q
            w = wrist(a, k) * (1 - q) + wrist(b, k) * q
            tip = np.array([0, hand * np.sin(rad(turn[0])), -hand * np.cos(rad(turn[0]))])
            w[2] = max(w[2], 15 + 3 * up - tip[2])       # 返す間、足先が床をかすめる高さまで手首を上げる
            p[k] = w + tip
            p[k + 'r'] = turn; p[k + 'r'][1] = turn[1] - 14 * up
            p['scap'][m] = a['scap'][m] * (1 - q) + b['scap'][m] * q; p['scapz'][m] += 5 * up
            lean = np.sin(np.pi * smooth_(t, t0 - 0.3, t1 + 0.35))
            p['spine2'][2] += side * 1.6 * lean; p['chest'][2] += side * 2.2 * lean; p['head'][2] -= side * 2.6 * lean
        out.append(p)
    return out


def alive(p, t, period, breath=1.0, sway=1.0):
    """息づかいと尾先のゆらぎ。"""
    p = copy.deepcopy(p)
    w = 2 * np.pi * t / period
    p['breath'] = np.array([breath * (0.5 - 0.5 * np.cos(2 * w))])
    p['belly'] = p['belly'] * (1 + 0.028 * p['breath'][0])
    p['chest'][0] += 0.5 * breath * np.sin(2 * w)
    p['neck1'][0] -= 0.5 * breath * np.sin(2 * w)
    p['head'][0] += 0.4 * np.sin(w + 1); p['head'][1] += 0.8 * np.sin(w)
    for j in range(TAILS):
        p['tail'][j, 1] += sway * (0.3 + 0.24 * j) * np.sin(w - 0.36 * j)
        p['tail'][j, 0] += sway * 0.12 * j * np.sin(w - 0.50 * j + 1.2)
    return p


def loop(p, period=4.0, **k):
    n = int(period * FPS)
    return [alive(p, i / FPS, period, **k) for i in range(n + 1)]


def heel(p, k, want):
    """かかとの角度が want 度になる中足の傾きを探す。"""
    s = k[1]
    m = 1 if s == 'L' else -1
    off = lambda n: P0[I[n + s]]
    H = p['hips'] + rot(*p['hipsR']) @ (off('thigh') - P0[I['hips']])
    v = (np.array(p[k], float) - H)[1:]
    lu, ll = np.linalg.norm(off('shin') - off('thigh')), np.linalg.norm(off('foot') - off('shin'))
    c = (off('toes') - off('foot'))[1:]
    a = rad(np.arange(-75, 61.0))
    ank = v + np.stack([-(c[0] * np.cos(a) - c[1] * np.sin(a)), -(c[0] * np.sin(a) + c[1] * np.cos(a))], -1)   # 腰から見たかかと
    D = np.linalg.norm(ank, axis=1)
    d = np.clip(D, 20, (lu + ll) * 0.995)
    u = ank / D[:, None]
    ca = (lu**2 + d**2 - ll**2) / (2 * lu * d)
    knee = u * (lu * ca)[:, None] + np.stack([-u[:, 1], u[:, 0]], -1) * (lu * np.sqrt(np.maximum(0, 1 - ca**2)))[:, None]
    x, y = knee - ank, v - ank
    got = np.degrees(np.arccos(np.clip((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1), -1, 1)))
    cost = np.abs(got - want) + 3 * np.maximum(0, D - (lu + ll) * 0.985) + 0.02 * np.abs(np.degrees(a))
    i = int(np.argmin(cost))
    return float(np.degrees(a[i]))


# かかとの角度の移り変わり：着地→沈む→蹴る→運ぶ（歩く猫の実測は104〜133度）
ANKLE = dict(walk=((0, .14, .45, 1), (126, 112, 118, 134), (0, .35, .75, 1), (134, 105, 114, 126)),
             trot=((0, .3, .6, 1), (124, 104, 112, 138), (0, .35, .75, 1), (138, 96, 108, 124)),
             run=((0, .3, .6, 1), (122, 98, 112, 150), (0, .16, .5, .78, 1), (150, 152, 78, 108, 122)))


UP = np.array([-16, -20, -20, -16, -10, -3, 4, 8, 10, 9, 6, 2.0])      # ご機嫌の尾：付け根で立ち、途中から後ろへしなり、ゆるい S 字になる


def whip(shape, w, side=1.0, updown=1.0, lag=0.42):
    """しなる尾。波が付け根から先へ遅れて伝わり、先ほど大きく振れる。"""
    j = np.arange(TAILS); u = j / (TAILS - 1)
    t = np.zeros((TAILS, 2)); t[:, 0] = shape
    t[:, 1] = side * (0.3 + 7.2 * u**1.5) * np.sin(w - lag * j)
    t[:, 0] += updown * (0.3 + 1.8 * u) * np.cos(2 * w - 1.3 * lag * j)
    return t


def backbone(p, w, fl, sway, flex, tilt, dip):
    """歩く背骨の波。w は後ろ左足が着いた時を0とする位相、fl は前左足が着く位相。

    向きは床に対する角度で決め、関節の角度は隣との差で出す。
    左右：足を前へ出した側の腰・肩が前へ出る。前後の足の時間差のぶん、曲がりが腰から肩へ伝わる
    上下：後ろ足が着くたび（1周期に2回）骨盤を巻き込み、蹴ると反る。その波も腰から肩へ
    傾き：体重を受けている側の腰が上がり、足を運ぶ側が下がる
    """
    at = np.array([0, 0.30, 0.65, 1.0])
    yaw = -sway * np.array([1, 0.78, 0.72, 0.95]) * np.cos(w - fl * at)
    pitch = np.array([3, -1, -4, 1]) + flex * np.array([1, 0.80, 0.75, 0.70]) * np.cos(2 * w - 2.2 * at) + dip * np.array([0, 1, 1, 0]) * np.cos(2 * w + 0.6)
    roll = -tilt * np.array([1, 0.6, 0.35, 0.45]) * np.cos(w - 1.9 - fl * at)
    a = np.stack([pitch, yaw, roll], 1)
    a[1:] -= a[:-1].copy()
    for n, v in zip(('hipsR', 'spine1', 'spine2', 'chest'), a):
        p[n] = v


def steady(ps, keep=0.2):
    """歩いている間、首が胴の動きを打ち消し、頭は宙でほぼ止まる。"""
    from scipy.optimize import least_squares
    h = I['head']
    c = np.array([solve(p)[1][I['chest']] for p in ps]); c = c - c[:-1].mean(0)
    for p, d in zip(ps, c):      # 胸だけが振れず、腰と胸が互い違いに動く
        p['hips'] = p['hips'] - d * [0.45, 0, 0.30]
    n = [solve(p) for p in ps]
    X0 = np.mean([q[1][h] for q in n[:-1]], 0)
    base = np.mean([rot(*(p['neck1'] + p['neck2'] + p['head'] + [1, 0, 0])) for p in ps], 0)
    U, _, V = np.linalg.svd(base); base = U @ V
    y = np.zeros(7)
    for p, q in zip(ps, n):
        o = [p[k].copy() for k in ('neck1', 'neck2', 'head')]
        goal = X0 + keep * (q[1][h] - X0)

        def put(y):
            p['neck1'], p['neck2'], p['head'] = o[0] + [y[0], y[1], 0], o[1] + [y[2], y[3], 0], o[2] + y[4:]
            return p

        def err(y):
            _, X, W = solve(put(y))
            return np.r_[(X[h] - goal) / 2, R.from_matrix(base.T @ W[h]).as_rotvec() * 40, y[:4] * 0.03]
        y = least_squares(err, y).x
        put(y)
    return ps


def gait(kind, cycle, stride, duty, phase, lift, back=0, ahead=0, low=0, bob=3, lean=0, tailwave=1.0, track=0.30, sway=4.0, flex=3.0, tilt=4.0, dip=1.2, blade=9.0, reach=0.20, bounce=0.0):
    """歩容。接地中の足は床に対して等速で後ろへ、遊脚は弧を描いて前へ。"""
    n = max(8, int(round(cycle * FPS)))
    out = []
    for i in range(n + 1):
        t = i / n
        p = stand()
        w = 2 * np.pi * t
        backbone(p, w, 2 * np.pi * (1 - phase['FL']), sway, flex, tilt, dip)
        p['hips'] = p['hips'] + [4 * np.sin(w), 0, -low - bob * np.cos(2 * w - 0.9)]
        p['neck1'] = np.array([-30.0 - lean, 0, 0])
        p['neck2'] = np.array([-9 - lean * 0.4, 0, 0])
        p['head'] = np.array([37 + lean * 1.4, 0, 0])
        for k, ph in phase.items():
            u = (t + ph) % 1.0
            x, f0, z0 = FEET[k]
            fore = k[0] == 'F'
            f0 = f0 + (ahead if fore else -back)
            x = x * track
            if u < duty:
                s = u / duty
                f = stride * duty * (0.5 - s)
                z = 0
                ft = np.interp(s, [0, 0.12, 0.62, 1], [10, 0, 0, -38 if fore else -30])
                toe = np.interp(s, [0, 0.12, 1], [8, 0, 0])
            else:
                s = (u - duty) / (1 - duty)
                q = s * s * (3 - 2 * s)
                f = stride * duty * (-0.5 + q) 
                z = lift * (1.0 if fore else 0.4) * np.sin(np.pi * s**0.85) ** 1.2
                ft = np.interp(s, [0, 0.3, 0.75, 1], [-38 if fore else -30, -72 if fore else -40 - 0.8 * lift, -10 if fore else -14 - 0.5 * lift, 10])
                toe = np.interp(s, [0, 0.35, 0.8, 1], [0, -60, -5, 8])
            # かかとが上がるとき、指の付け根は床に残る
            p[k] = np.array([x, f0 + f, z0 + z])
            # 蹴り終わりは指先だけが床に残り、指の付け根が浮く
            up = max(0.0, (s - 0.72) / 0.28) if u < duty else max(0.0, 1 - s / 0.25)
            p[k] += [0, 5 * up, 11 * up**1.5]
            if not fore:
                toe = -28 * up**1.5 if u < duty else toe
                A = ANKLE[kind]
                ft = heel(p, k, np.interp(s, *(A[:2] if u < duty else A[2:])))
            p[k + 'r'] = np.array([ft, toe, 0.0])
        for m, k in enumerate(('FL', 'FR')):
            p['scap'][m] = reach * (p[k][1] - FEET[k][1])      # 足を前へ運ぶと肩の関節も前へ、接地中は後ろへ。逆にすると脚だけが動いて見える
            u = (t + phase[k]) % 1.0
            # 接地して体重が乗る間は肩甲骨が背の上へ、足を運ぶ間は下がる
            p['scapz'][m] = blade * (np.sin(np.pi * u / duty) if u < duty else -0.7 * np.sin(np.pi * (u - duty) / (1 - duty)))
        p['tail'] = whip(UP, w, tailwave, 0.4 if bounce else 1.0)
        # 骨盤の揺れをそのまま受けると棒のように倒れる。付け根で打ち消し、先だけがゆれる
        p['tail'][0, 0] -= 0.8 * (p['hipsR'][0] - 3)
        p['tail'][2:6, 1] += 0.45 * p['hipsR'][2]
        if bounce:      # 機嫌のよい小走り：尾を高く立て、体の弾みに合わせて付け根をうなずかせる
            p['tail'][0, 0] += -5 + bounce * np.cos(2 * w - 0.9)
            p['tail'][1, 0] += -3
        out.append(p)
    out = steady(out)
    return lash(out, cycle, 200.0, 1.0, 2.0) if bounce else out


WAVE = 25.0      # 走りの尾の波の大きさ（度）
RUN = dict(fps=60, cycle=0.367, stride=900, duty=dict(F=0.22, H=0.25))


def lash(ps, cycle, stiff=55.0, damp=0.35, air=1.2):
    """腰に振られた尾を、力の釣り合いから計算する。鞭のしなり。

    先ほど細く軽い 12 節の鎖の根元を、骨盤の上下・前後・傾きで動かす。腰が跳ねると根元が先に動き、
    先は重みで遅れて残り、返るときに大きく振れる。波は計算から出るもので、角度は手で決めない。
    ps の尾の形は「力を抜いたときに戻る形」。stiff は付け根の筋と腱の硬さ（rad/s）、air は毛が受ける空気。
    """
    from scipy.interpolate import CubicSpline
    N, n, sub = TAILS, len(ps) - 1, 20
    T = [I[f'tail{i + 1}'] for i in range(N)]
    bone = [P0[T[min(k + 1, N - 1)]] - P0[T[min(k + 1, N - 1) - 1]] for k in range(N)]
    l = np.linalg.norm(bone[0]) / 1000
    root, rest = [], []
    for p in ps[:n]:
        _, X, W = solve(p)
        d = np.array([W[t] @ b for t, b in zip(T, bone)])
        root.append([-X[T[0]][1] / 1000, X[T[0]][2] / 1000]); rest.append(np.unwrap(np.arctan2(d[:, 2], -d[:, 1])))
    ring = lambda a: CubicSpline(np.linspace(0, cycle, n + 1), np.concatenate([a, a[:1]]), bc_type='periodic')
    root, rest = np.array(root), np.unwrap(np.array(rest), axis=0)
    jolt, aim = ring(root).derivative(2), ring(rest); turn = aim.derivative()
    m = (1 - 0.75 * np.arange(N) / N) ** 2      # 節の重さ
    M = np.array([[m[max(i, j):].sum() for j in range(N)] for i in range(N)]) * l * l
    pull = np.array([m[i:].sum() for i in range(N)]) * l
    J = np.array([sum(m[j] * ((j - k + 1) * l) ** 2 for j in range(k, N)) for k in range(N)])      # 関節から先の回しにくさ
    B = np.eye(N) - np.eye(N, k=-1)
    K, C = B.T @ np.diag(stiff**2 * J) @ B, B.T @ np.diag(2 * damp * stiff * J) @ B
    h = cycle / n / sub; q = rest[0].copy(); v = np.zeros(N); out = []
    for i in range(6 * n):      # 5周まわして落ち着いた後の1周を使う
        if i >= 5 * n:
            out.append(q.copy())
        for s in range(sub):
            t = ((i + (s + 1) / sub) * cycle / n) % cycle
            a = jolt(t); cs, sn = np.cos(q), np.sin(q); dq = q[:, None] - q[None]
            L = np.tril(np.ones((N, N))) * (l * cs)[None]; D = air * L.T @ L
            f = -K @ (q + h * v - aim(t)) - C @ (v - turn(t)) - D @ v - (M * np.sin(dq)) @ (v * v) - pull * (cs * a[1] - sn * a[0])
            v = v + h * np.linalg.solve(M * np.cos(dq) + h * (C + D) + h * h * K, f); q = q + h * v
    for i, p in enumerate(ps):
        e = np.degrees(out[i % n] - rest[i % n])
        p['tail'][:, 0] -= np.r_[e[0], np.diff(e)]
    return ps


def gallop():
    """走り（ギャロップ）。後ろ足2本 → 伸びて浮く → 前足2本 → 縮んで浮く、の繰り返し。

    角度は猫の実写の静止画から読んだ値：
      縮み … 骨盤から胸までの曲がり 58度、後ろ足は胸の下まで前へ出る
      伸び … 腰が 22度反り、前足は前へ、後ろ足は後ろへ開き切る
      前足の着地 … ほぼ伸びた脚が鉛直から 33度前
    """
    from scipy.interpolate import CubicSpline, PchipInterpolator
    n = int(round(RUN['cycle'] * RUN['fps'])); st, du = RUN['stride'], RUN['duty']
    down = dict(HR=0.0, HL=0.08, FL=0.45, FR=0.57)      # 着地の時機。円を描く順（右後→左後→左前→右前）
    hipf, shof = P0[I['thighL']][1], P0[I['upperarmL']][1]
    # 遊脚の通り道（s, 前後, 高さ, 中手・中足の傾き, 指）。前後は肩・股関節の真下から
    swing = dict(
        F=[(0, None, 11, -44, -20), (.14, -124, 34, -80, -40), (.36, -72, 62, -104, -46), (.58, 40, 84, -56, -30), (.78, 142, 74, 30, -6), (.92, 130, 24, 26, 4), (1, None, 0, 14, 8)],
        H=[(0, None, 11, 0, -26), (.16, -196, 58, 0, -34), (.34, -142, 60, 0, -40), (.56, 26, 40, 0, -30), (.78, 160, 28, 0, -8), (.92, 172, 12, 0, 4), (1, None, 0, 0, 6)])
    lead = dict(F=97, H=140)      # 着地する所
    path = {}
    for q in 'FH':
        a, b = lead[q], lead[q] - st * du[q]
        k = np.array([[s, (b if s == 0 else a) if f is None else f, z, r, e] for s, f, z, r, e in swing[q]], float)
        v = -st * (1 - du[q])      # 床と同じ速さで離れ、同じ速さで着く
        path[q] = (CubicSpline(k[:, 0], k[:, 1], bc_type=((1, v), (1, v))), PchipInterpolator(k[:, 0], k[:, 2]), PchipInterpolator(k[:, 0], k[:, 3]), PchipInterpolator(k[:, 0], k[:, 4]))
    out = []
    for i in range(n + 1):
        t = i / n
        w = 2 * np.pi * t
        p = stand()
        # 1 で縮み切り、-1 で伸び切り。後ろ足が着く前から骨盤を引き戻し、床を蹴る間に一気に伸ばす（縮むほうが遅い）
        # 腰に近い関節ほど大きく曲がり、胸に近いほうがわずかに早い
        th = w - 2 * np.pi * 0.90
        c, c2 = np.cos(th + 0.30 * (1 - np.cos(th)) / 2), np.cos(th + 0.25 + 0.30 * (1 - np.cos(th + 0.25)) / 2)
        fold, fold2 = 14 + 31 * c, 14 + 31 * c2
        p['hips'] = p['hips'] + [0, 0.62 * fold - 6, -22 + 7 * np.cos(2 * w - 4 * np.pi * 0.90) - 5 * c]
        p['hipsR'] = np.array([3 + fold, 0, 2.2 * np.sin(w)])
        p['spine1'] = np.array([-4 - fold * 1.00, 0, -1.0 * np.sin(w)])
        p['spine2'] = np.array([-3 - fold2 * 0.60, 0, -1.0 * np.sin(w)])
        p['chest'] = np.array([5 + fold * 0.22, 0, 0])
        p['squash'][0] = 1.0 - 0.05 * c
        p['neck1'] = np.array([-31 + fold * 0.16, 0, 0])
        p['neck2'] = np.array([-10 + fold * 0.10, 0, 0])
        p['head'] = np.array([40 + fold * 0.12, 0, 0])
        p['ear'][0] = -10
        for k, td in down.items():
            u = (t - td) % 1.0
            q = k[0]; dq = du[q]
            x, f0, _ = FEET[k]
            base = shof if q == 'F' else hipf
            if u < dq:
                s = u / dq
                up = max(0.0, (s - 0.70) / 0.30)
                f, z = lead[q] - st * u, 11 * up**1.5
                ft = np.interp(s, [0, 0.14, 0.60, 1], [14, 0, 0, -44])
                toe = np.interp(s, [0, 0.14, 0.7, 1], [8, 0, 0, -20])
                if q == 'H':
                    toe = -26 * up**1.5
            else:
                s = (u - dq) / (1 - dq)
                f, z, ft, toe = (float(g(s)) for g in path[q])
            p[k] = np.array([x * 0.5, base + f, FEET[k][2] + z])
            if q == 'H':
                A = ANKLE['run']
                ft = heel(p, k, np.interp(s, *(A[:2] if u < dq else A[2:])))
            p[k + 'r'] = np.array([ft, toe, 0.0])
        for m, k in enumerate(('FL', 'FR')):
            p['scap'][m] = np.clip(0.17 * (p[k][1] - FEET[k][1]), -30, 30)
            u = (t - down[k]) % 1.0; dq = du['F']
            p['scapz'][m] = 11 * np.sin(np.pi * u / dq) if u < dq else -5 * np.sin(np.pi * (u - dq) / (1 - dq))
        a = np.zeros((TAILS, 2)); a[:4, 0] = -15, -13, -7, -2; a[4:, 0] = 4      # 斜め上へ出して後ろへ流す
        a[0, 0] -= 0.60 * fold; a[1, 0] -= 0.20 * fold      # 骨盤が傾いても尾は流れたまま
        # 付け根から波を送り出す。どの節も同じくらい上下に向きを変え、26度ずつ遅れて先へ抜ける。先だけを振り回さない
        j = np.arange(TAILS); wave = WAVE * np.array([.70, .90] + [1.0] * 7 + [.95, .90, .85]) * np.cos(w - np.radians(150 + 26 * j))
        a[:, 0] -= np.r_[wave[0], np.diff(wave)]
        a[:, 1] += 0.5 * np.sin(w - 0.40 * j)
        p['tail'] = a
        out.append(p)
    return lash(out, RUN['cycle'], 120.0, 0.60, 1.2)


def keys(ks, dur=None):
    """(時刻, 姿勢) の列をなめらかにつなぐ。"""
    out = []
    end = ks[-1][0]
    for i in range(int(round(end * FPS)) + 1):
        t = i / FPS
        for (t0, a), (t1, b) in zip(ks[:-1], ks[1:]):
            if t <= t1 + 1e-9:
                out.append(mixp(a, b, ease((t - t0) / (t1 - t0))))
                break
    return out


def flowing(ks, lag=None, soft=1.6):
    """(時刻, 姿勢) の列を、止まらずに通り抜ける曲線でつなぐ。関節ごとに少しずつ遅らせると、体から手先へ力が伝わって柔らかく見える。"""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    lag = lag or {}
    T = np.arange(int(round(ks[-1][0] * FPS)) + 1) / FPS
    t0 = [t for t, _ in ks]
    cur = {}
    for k in ks[0][1]:
        y = PchipInterpolator(t0, np.stack([np.asarray(p[k], float) for _, p in ks]))(np.clip(T - lag.get(k, 0), 0, t0[-1]))
        # 始まりと終わりは元の姿勢にぴったり合わせる
        e = np.minimum(1, np.minimum(T, T[-1] - T) / 0.25).reshape((-1,) + (1,) * (y.ndim - 1))
        end = np.where(T.reshape(e.shape) < T[-1] / 2, np.asarray(ks[0][1][k], float), np.asarray(ks[-1][1][k], float))
        w = e * e * (3 - 2 * e)
        cur[k] = gaussian_filter1d(y, soft, axis=0, mode='nearest') * w + (y if k not in lag else y * w + end * (1 - w)) * (1 - w)
    return [{k: v[i].copy() for k, v in cur.items()} for i in range(len(T))]


LAG = dict(spine1=0.02, spine2=0.04, chest=0.06, scap=0.05, neck1=0.08, neck2=0.11, head=0.14, ear=0.2, tail=0.2)


def at_head(p, q):
    """頭の座標の点 q（両目の中点が原点）が、姿勢 p でどこに来るか。"""
    _, X, W = solve(p)
    i = I['head']
    return X[i] + W[i] @ (np.asarray(q, float) + S.HEAD - P0[i])


def on_head(p, q, off=9.0):
    """頭の点 q に足の腹が触れる位置。皮膚から足の厚みの分だけ外へ。"""
    q = S.snap(S.head, np.array([q], float), 6)
    return at_head(p, q[0] + off * unit(S.gradient(S.head, q)[0]))


def grooming():
    """前足をなめ、ぬれた前足で顔を洗う。

    前足の道筋は床でなく「頭の座標」で決める。頭が動いても足は口と顔から離れない。
    なめる：人差し指側を口に当てたまま、頭を小さく上下させ、当たる所を手の甲寄りから指先へ滑らせる。
    洗う：頭のほうを低く落として傾け、足をくぐらせて耳の裏へ回し、起き上がりながら 耳 → 目 → 頬 → 口元 となでおろす。
    背・胸・肩も一緒に動く。胴が止まったまま手と頭だけ動くと、硬く見える。
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    s = sitting()
    hy = s['hips'][1]
    # 前足はひねらず、手の甲を上にして、自分の側（顔の横の前あたり）へ伸ばす。首と頭がそちらを向いて、足の内側の横（人差し指の側面）をなめる。
    # 足を体の真ん中へ寄せて口まで持ち上げると、人が手を口へ運ぶ形になる
    lick = P(s, hips=(-6, hy, 82), spine1=(-24, 1, 2), spine2=(-43, 3, 2), chest=(-28, 5, -3), neck1=(-12, 13, 3), neck2=(-15, 18, 2), head=(-4, 22, -4),
             lid=(0.96,), ear=(-4, 3), twist=(12, 0), FLr=(60, 8, 24), grip=(1, 20, 34), nape=(3, -7))
    duck = P(lick, hips=(-12, hy + 2, 80), spine1=(-24, 2, 6), spine2=(-42, 5, 9), chest=(-32, 8, -2), neck1=(-17, 8, 9), neck2=(-25, 6, 13), head=(-20, 4, 26), lid=(1.0,), nape=(-2, 4))
    over = P(lick, hips=(-11, hy + 1, 81), spine1=(-23, 1, 5), spine2=(-41, 4, 7), chest=(-31, 7, -3), neck1=(-15, 8, 8), neck2=(-24, 7, 11), head=(-22, 8, 21), lid=(1.0,), nape=(-1, 2))
    down = P(lick, hips=(-8, hy, 82), spine1=(-22, 0, 4), spine2=(-39, 3, 5), chest=(-28, 5, -4), neck1=(-10, 7, 5), neck2=(-22, 8, 7), head=(-20, 12, 12), lid=(1.0,))
    look = P(s, hips=(-4, hy, 82), chest=(-28, 2, -3), neck1=(0, 3, 0), neck2=(-14, 4, 0), head=(-18, 5, 2), lid=(0.35,), scapz=(-2, -11), twist=(25, 14), FLr=(-18, -14, 14))

    # 口に当たる点と、そこに足を横たえたときの足の向き（どちらも頭の座標）
    lip = S.snap(S.head, np.array([[2.0, 24.0, -37.0]]), 6)[0]; n = unit(S.gradient(S.head, lip[None])[0])
    rest = lip + 10.5 * n
    lick['FL'] = at_head(lick, rest)
    _, _, W = solve(lick)
    along = W[I['head']].T @ W[I['handL']] @ unit(P0[I['fingersL']] - P0[I['handL']])

    ks, way, laps = [(0.0, s), (0.45, look)], [], []      # 体の姿勢 ／ 足の道筋（時刻, 頭の座標, 顔に押しつける度合い）／ なめる時刻
    rnd = np.random.default_rng(5)

    def licks(t, n):
        ks.append((t, lick)); way.append((t, rest, 0))
        for i in range(n):
            d = 0.50 + 0.07 * rnd.uniform(-1, 1)
            laps.append((t, d, rnd.uniform(0.85, 1.15), rnd.uniform(-3, 3))); t += d
        ks.append((t, lick)); way.append((t, rest, 0))
        return t

    #        時刻   頭の座標          押す  ひねり     足の向き        体
    # 耳は続けて2回。1回目は目の横まで。頭は低いまま、足を浮かせぎみに耳の裏へ戻し、2回目で口元までなでおろす
    HIGH = [(0.20, (40, 26, -44), 0.3, (62, 0), (104, 2, 44), .45, duck), (0.44, (52, -22, -6), 0.6, (44, 0), (118, 2, 56), 1, duck), (0.66, (46, -50, 22), 1, (40, 0), (130, 4, 56), 1, duck),
            (0.88, (42, -36, 44), 1, (40, 0), (128, 6, 52), .8, over), (1.08, (41, -6, 28), 1, (40, 0), (124, 6, 46), 1, over),
            (1.26, (50, -24, 6), 0.4, (44, 0), (120, 4, 52), .7, duck), (1.46, (46, -50, 22), 1, (40, 0), (130, 4, 56), 1, duck),
            (1.70, (42, -36, 44), 1, (40, 0), (128, 6, 52), .9, over), (1.92, (41, -6, 28), 1, (40, 0), (124, 6, 46), 1, over), (2.12, (39, 12, 5), 1, (42, 0), (120, 6, 40), .5, down),
            (2.32, (29, 27, -16), 1, (50, 0), (116, 6, 34), 1, down), (2.52, (13, 34, -30), 1, (66, 0), (112, 6, 32), .5, lick)]
    LOW = [(0.24, (38, 24, -30), 0.6, (54, 34), (110, 4, 42), .5, over), (0.50, (43, 2, 6), 1, (40, 38), (122, 6, 46), 1, over), (0.74, (36, 20, -8), 1, (44, 42), (118, 6, 38), .5, down), (0.96, (22, 32, -24), 1, (58, 44), (114, 6, 34), 1, down)]

    def wipe(t, path, side=1.0):
        for dt, q, press, tw, r, k, body in path:
            prev = ks[-1][1]
            p = {x: (1 - k) * prev[x] + k * body[x] for x in prev}
            p['twist'], p['FLr'] = np.array(tw, float), np.array(r, float)
            ks.append((t + dt * side, p)); way.append((t + dt * side, np.array(q, float), press))
        return t + path[-1][0] * side + 0.22

    t = licks(1.00, 4)
    t = licks(wipe(t, LOW), 3)
    t = licks(wipe(t, HIGH), 3)
    t = licks(wipe(t, HIGH, 0.94), 2)
    end = t
    ks += [(t + 0.55, look), (t + 1.25, s)]
    late = dict(LAG, spine2=0.03, chest=0.05, neck1=0.07, neck2=0.09, head=0.12)
    out = flowing(ks, late, 2.6)

    N = len(out); T = np.arange(N) / FPS
    tw = np.array([w[0] for w in way])
    path = gaussian_filter1d(PchipInterpolator(tw, np.array([w[1] for w in way]))(np.clip(T, tw[0], tw[-1])), 1.8, axis=0, mode='nearest')
    press = np.interp(T, tw, [w[2] for w in way])
    # なめる拍。強さと向きを毎回少し変え、体の芯から頭の先へ遅れて伝える
    beat = lambda lagged: sum(a * 0.5 * (1 - np.cos(2 * np.pi * np.clip((T - lagged - t0) / d, 0, 1))) for t0, d, a, _ in laps)
    turn = sum(y * np.sin(np.pi * np.clip((T - t0) / d, 0, 1)) for t0, d, _, y in laps)
    tong = sum(np.sin(np.pi * np.clip((T - t0 - 0.10 * d) / (0.66 * d), 0, 1)) ** 0.8 for t0, d, _, _ in laps)
    slide = sum(np.interp((T - t0) / d, [0, 0.12, 0.70, 1], [0, 1, -1, 0], 0, 0) for t0, d, _, _ in laps)
    slide = gaussian_filter1d(slide, 1.2)
    b0, b1, b2, b3 = (gaussian_filter1d(beat(x), 0.8) for x in (0.0, 0.03, 0.06, 0.09))
    soft = gaussian_filter1d(np.clip(press, 0, 1), 3.0)
    for i, p in enumerate(out):
        p['spine2'][0] += 1.6 * b0[i]; p['chest'][0] += 2.4 * b0[i]; p['scapz'][0] += 3.0 * b0[i]; p['chest'][2] += 0.3 * turn[i]
        p['neck1'][0] += 4.5 * b1[i]; p['neck2'][0] += 5.0 * b2[i]; p['head'][0] += 8.0 * b3[i] - 4; p['head'][1] += turn[i]; p['head'][2] += 0.6 * turn[i]
        p['tongue'][0] = 0.62 * tong[i]; p['jaw'][0] = 7 * tong[i]
        # 足：頭の座標の道筋を、頭が動いた後の位置へ運ぶ。押しつける間は皮膚から一定の厚みに保つ
        q = path[i] + along * 11.0 * slide[i]
        if press[i] > 0.02:
            for _ in range(3):
                g = unit(S.gradient(S.head, q[None])[0]); q = q + press[i] * (8.5 - float(S.head(q[None])[0])) * g
        on = smooth_(T[i], 0.35, 0.98) * (1 - smooth_(T[i], end + 0.02, end + 0.72))
        p['FL'] = p['FL'] * (1 - on) + at_head(p, q) * on
        u = 4 * on * (1 - on); p['FL'] = p['FL'] + [2 * u, 14 * u, 26 * u]      # 上げ下ろしは胸の前を通る
        p['grip'] = np.array([smooth_(on, 0.0, 0.35), 14 + 26 * (1 - soft[i]) + 6 * slide[i] + 14 * u * (1 - 0.5 * on), 40 + 26 * (1 - soft[i])])      # 前へ出した足は手首と指の力が抜けて、足先が丸く垂れる
        # 耳は足に押されて前へ倒れる
        e = np.exp(-(np.linalg.norm(q - [40, -20, 40]) / 24) ** 2) * press[i]
        p['earL'] = np.array([-34 * e, 10 * e])
        p['lid'] = np.clip(p['lid'], 0, 1)
    ear = gaussian_filter1d(np.array([p['earL'] for p in out]), 1.5, axis=0)
    # 前腕のひねり：なめる間は足の内側の横を口へ、なでる間は内側から手のひら側にかけてを頭へ向ける。なめる時は顔のほうが足へ向くので、ひねりは少しで済む
    def turned(i, p):
        _, X, W = solve(p); H_ = W[I['head']]
        to = -H_ @ unit(S.gradient(S.head, path[i][None])[0])
        ax = unit(X[I['handL']] - X[I['forearmL']]); w = np.radians(p['twist'][0])
        n = R.from_rotvec(-w * ax).as_matrix() @ W[I['handL']] @ unit(np.array([-0.97, 0.22, 0.08]) * (1 - soft[i]) + np.array([-0.70, -0.71, 0.0]) * soft[i])      # ひねる前の、当てる面
        n, to = unit(n - ax * (n @ ax)), unit(to - ax * (to @ ax))
        return np.degrees(np.arctan2(np.cross(n, to) @ ax, n @ to))
    tws = np.full(N, 12.0)
    for _ in range(3):
        for p, x in zip(out, tws):
            p['twist'] = np.array([x, 0.0])
        new = np.unwrap(np.radians([turned(i, p) for i, p in enumerate(out)])); new = np.degrees(new)
        new = np.clip(new - 360 * np.round((np.median(new) - 20) / 360), -15, 38 + 77 * soft)
        g = np.array([p['grip'][0] for p in out])
        tws = gaussian_filter1d(new, 3.0, mode='nearest') * g + 14 * (1 - g)
    for p, x in zip(out, tws):
        p['twist'] = np.array([x, 0.0])
    # 肩甲骨：腕は肩の関節だけでは上がらない。
    # 鎖骨の支えがないので、人のように外へ開いて上げるのでなく、肩甲骨ごと前へ・上へ・内へすべらせて口元へ足を運ぶ
    def arm(p):
        _, X, W = solve(p)
        v = W[I['chest']].T @ (p['FL'] - X[I['chest']]) - (P0[I['scapulaL']] - P0[I['chest']])
        return np.degrees(np.arctan2(v[1], -v[2])), np.degrees(np.arctan2(v[0], np.hypot(v[1], v[2])))
    a = np.array([arm(p) for p in out]); a = a - a[0]
    a = gaussian_filter1d(a, 2.0, axis=0, mode='nearest')
    for i, (p, e) in enumerate(zip(out, ear)):
        p['earL'] = e
        up, side = np.clip(a[i, 0], 0, 120), np.clip(a[i, 1], -10, 40)
        on = smooth_(up, 0, 60); lap = b0[i] - 0.5 * on
        # なめる拍では、足を口へ迎えに出しては引く。支える右の肩は体重で背の上へ押し出される
        p['scap'] = np.array([s['scap'][0] + 0.20 * up + 7.0 * lap * on, s['scap'][1] - 5.0 * on - 3.0 * lap * on])
        p['scapa'] = np.array([-4.0 * on + 0.15 * side * on, 0.0])
        p['scapx'] = np.array([-5.0 * on - 1.5 * lap * on, -2.0 * on])
        p['scapf'] = np.array([10.0 * on + 6.0 * lap * on, -4.0 * on - 3.0 * lap * on])
        p['scapz'] = np.array([s['scapz'][0] + 10.0 * on + 0.06 * max(up - 60, 0) + 5.0 * lap * on, s['scapz'][1] + 14.0 * on - 3.0 * lap * on])
    # 頭を低くして耳が肩へ近づくと、腕を畳みきれない。肩甲骨ごと後ろ・下へ引いて間をあける
    for _ in range(3):
        push = np.zeros((N, 3))
        for i, p in enumerate(out):
            _, X, _ = solve(p); v = X[I['upperarmL']] - p['FL']; d = np.linalg.norm(v)
            push[i] = max(0.0, 84 - d) * unit(v * [0.25, 1, 1])
        push = gaussian_filter1d(push, 2.5, axis=0)
        for p, v in zip(out, push):
            p['scapf'][0] += v[1]; p['scapz'][0] += v[2]; p['scapx'][0] += v[0]
    # 体重を支える右足は床から離さない。腕が伸びきって届かない分だけ、肩甲骨を足のほうへ下ろす
    for _ in range(4):
        gap = np.zeros((N, 3))
        for i, p in enumerate(out):
            _, X, _ = solve(p); miss = p['FR'] - X[I['fingersR']]; v = X[I['handR']] - X[I['upperarmR']]; d = np.linalg.norm(v)
            tight = np.linalg.norm(P0[I['forearmR']] - P0[I['upperarmR']]) + np.linalg.norm(P0[I['handR']] - P0[I['forearmR']])
            gap[i] = miss + max(0.0, d - 0.985 * tight) * v / d
        gap = gaussian_filter1d(gap, 2.0, axis=0, mode='nearest')
        for p, g in zip(out, gap):
            p['scapz'][1] += g[2]; p['scapf'][1] += g[1]
    return out


def smooth_(x, a, b):
    u = min(1.0, max(0.0, (x - a) / (b - a)))
    return u * u * (3 - 2 * u)


def gape(p, jaw, h, lid, ear, up=0.0, tongue=0.0):
    """姿勢 p のまま口を jaw 度開ける。h は頭の上げ、up は胸と背のふくらみ。"""
    p = P(p, jaw=(jaw,), lid=(lid,), tongue=(tongue,), pad=(float(S.smooth(np.array(jaw * 1.0), 8, 50)),))
    for k, a in (('head', 1.55 * h), ('neck2', -0.25 * h), ('neck1', -0.45 * h), ('chest', 1.4 * up), ('spine2', 1.0 * up)):
        p[k][0] += a
    p['ear'] = p['ear'] + np.array([-ear, 0.5 * ear]); p['scapz'] = p['scapz'] + 2 * up
    p['tuck'] = p['tuck'] + 0.22 * max(0.0, h) / 30; p['nape'] = p['nape'] * (1 - 0.6 * max(0.0, h) / 30)      # 首を伸ばして顎を襟毛の上へ出す
    return p


def mouthed(out):
    for p in out:
        p['jaw'] = np.maximum(p['jaw'], 0)
        for k in ('tongue', 'lid', 'pad'):
            p[k] = np.clip(p[k], 0, 1)
    return out


def stretching(yawn=False):
    """のび。後ろ足は立てたまま、尻を高く残して前足を前へぐーっと伸ばし、胸を床へ落とす。

    背は腰から胸へ波のように反り、いちばん伸びた所でしばらく力む。戻りは背を軽く丸めて立つ。後ろ足は後ろへ伸ばさない。
    yawn：伸びきった所であくびをする。角度は正で反り、負で丸まり。
    """
    s = stand()
    paw = lambda f, r=74: dict(FL=(29, f, 15), FR=(-29, f - 10, 15), FLr=(r, 0, 8), FRr=(r, 0, 8))
    up = tail(-30, -8, 0, 6, 0)
    bow = lambda d, k=1.0, **x: P(s, hips=(0, -152 + d, 214), hipsR=(-46 * k, 0, 0), spine1=(9 * k, 0, 0), spine2=(17 * k, 0, 0), chest=(17 * k, 0, 0), neck1=(-14, 0, 0), neck2=(2, 0, 0), head=(18, 0, 0), scap=(50, 50), scapz=(8, 8), ear=(-10, 0), tail=up, **x)
    ks = [(0.0, s),
          (0.35, P(s, hips=(0, -140, 206), hipsR=(-10, 0, 0), spine1=(-2, 0, 0), chest=(8, 0, 0), FL=(24, 166, 34), FLr=(20, -20, 0), scap=(16, 4))),
          (0.70, P(s, hips=(0, -148, 210), hipsR=(-26, 0, 0), spine1=(2, 0, 0), spine2=(8, 0, 0), chest=(10, 0, 0), neck1=(-20, 0, 0), FL=(28, 212, 15), FLr=(50, 0, 6), FR=(-24, 170, 32), FRr=(24, -20, 0), scap=(34, 22), lid=(0.3,), tail=up)),
          (1.15, bow(0, 0.86, **paw(246, 66), lid=(0.7,)))]
    low, deep = bow(-9, 1.02, **paw(274), lid=(0.97,)), bow(-14, 1.10, **paw(284), lid=(1.0,))
    if yawn:
        ks += [(1.65, gape(low, 8, 1, 0.9, 4)), (2.10, gape(deep, 40, 7, 1, 10)), (2.50, gape(deep, 64, 12, 1, 16)), (2.95, gape(deep, 70, 13, 1, 18)),
               (3.35, gape(deep, 67, 12, 1, 16)), (3.58, gape(low, 38, 7, 1, 10)), (3.78, gape(low, 8, 1, 0.9, 3)), (4.05, bow(0, 0.86, **paw(268, 62), lid=(0.7,)))]
        t = 4.05
    else:
        ks += [(1.75, low), (2.35, deep), (2.95, bow(-12, 1.07, **paw(284), lid=(1.0,))), (3.35, bow(0, 0.86, **paw(268, 62), lid=(0.8,)))]
        t = 3.35
    ks += [(t + 0.35, P(s, hips=(0, -142, 211), hipsR=(-22, 0, 0), spine1=(2, 0, 0), spine2=(4, 0, 0), chest=(8, 0, 0), neck1=(-16, 0, 0), FL=(26, 206, 40), FLr=(24, -24, 0), FR=(-27, 246, 15), FRr=(52, 0, 6), scap=(26, 36), lid=(0.5,))),
           (t + 0.70, P(s, hips=(0, -132, 212), hipsR=(8, 0, 0), spine1=(-9, 0, 0), spine2=(-9, 0, 0), chest=(-2, 0, 0), neck1=(-14, 0, 0), FL=(24, 134, 15), FR=(-25, 186, 38), FRr=(20, -24, 0), scap=(2, 18), lid=(0.35,))),
           (t + 1.10, P(s, hips=(0, -127, 211), hipsR=(22, 0, 0), spine1=(-17, 0, 0), spine2=(-17, 0, 0), chest=(-8, 0, 0), neck1=(-8, 0, 0), neck2=(-10, 0, 0), head=(10, 0, 0), scapz=(3, 3), FL=(24, 126, 15), FR=(-24, 128, 15), lid=(0.4,))),
           (t + 1.90, s)]
    wave = dict(LAG, spine1=0.05, spine2=0.13, chest=0.21, neck1=0.27, neck2=0.31, head=0.36, scap=0.12)
    if yawn:      # 口・目・耳は頭と同じ拍で
        wave.update({k: 0.30 for k in ('jaw', 'pad', 'lid', 'ear', 'tuck')})
    return [planted(p) for p in mouthed(flowing(ks, wave, 2.4))]


def yawning(s):
    """あくび。ゆっくり息を吸いながら開き、いちばん開いた所で1秒あまり力み、すとんと閉じて口をなめる。胸と背も一緒にふくらんで反る。"""
    y = lambda *a: gape(s, *a)
    ks = [(0.0, s), (0.35, y(2, -3, 0.25, 2, 0.3)), (0.80, y(10, 6, 0.85, 8, 0.8)), (1.25, y(37, 16, 1, 20, 1.3)), (1.65, y(62, 26, 1, 27, 1.5)), (2.05, y(71, 31, 1, 30, 1.6)),
          (2.55, y(73, 32, 1, 31, 1.6)), (2.95, y(70, 30, 1, 30, 1.4)), (3.17, y(46, 20, 1, 24, 0.9)),
          (3.36, y(12, 5, 0.9, 10, 0.2)), (3.68, y(0, -2, 0.6, 3, -0.2)), (3.88, y(8, -4, 0.4, 0, -0.2, 0.40)), (4.10, y(3, -2, 0.3, 0, 0, 0.0)), (4.30, y(6, -2, 0.2, 0, 0, 0.32)), (4.50, y(0, 0, 0.1, 0)), (5.0, s)]
    return mouthed(flowing(ks, dict(chest=0.0, spine2=0.0, neck1=0.03, neck2=0.05, head=0.07, ear=0.05), 1.6))


JUMP = dict(fps=60, height=600.0)


def jumping():
    """跳躍。後ろ足で蹴り切り、つま先から頭まで一直線に伸びて離れ、空中で足をたたみ、前足から降りる。

    踏み切りの速さは高さから、蹴る時間は腰の持ち上がりから決まる（重力 9.8 m/s²）。
    """
    s = stand()
    g, H = 9800.0, JUMP['height']
    v0 = np.sqrt(2 * g * H)
    tv = v0 / g
    low, high = 130.0, 234.0                 # 蹴り始めと離れる瞬間の腰の高さ
    t1 = 0.74; tr = t1 - 2 * (high - low) / v0; t2 = t1 + 2 * tv
    JUMP['air'] = (t1, t2)
    HB, HA = -70.0, -100.0                  # 踏み切り足と着地足の前後位置
    z3 = (0, 0, 0)

    def both(k, x, f, z, r, **o):
        d = {}
        for q, m in (('L', 1), ('R', -1)):
            d[k + q] = (m * x, f, z); d[k + q + 'r'] = r
        d.update(o)
        return d

    def pose(hips, pitch, s1, s2, ch, n1, n2, hd, **k):
        return P(s, hips=(0,) + hips, hipsR=(pitch, 0, 0), spine1=(s1, 0, 0), spine2=(s2, 0, 0), chest=(ch, 0, 0), neck1=(n1, 0, 0), neck2=(n2, 0, 0), head=(hd, 0, 0), **k)

    def push(ft, f=HB, z=13):                # 踏み切り足。左右をわずかにずらす
        return dict(HL=(26, f, z), HR=(-26, f - 16, z), HLr=(ft, 0, 6), HRr=(ft, 0, 6))
    st = push(66)                            # 踏み込み：かかとまで床に寝かせる
    crouch = dict(ear=(8, 0), scapz=(16, 16), squash=(0.86,), haunch=(1.10, 1.06, 1.04))
    ks = [
        (0.0, s),
        # まず跳ぶ先を見る
        (0.10, pose((-126, 192), 5, -5, -4, 5, -20, 0, 34)),
        (0.20, pose((-120, 168), 14, -9, -9, 0, -14, 0, 36, HL=(26, -112, 34), HLr=(-20, -10, 0), FR=(-22, 126, 26))),
        (0.30, pose((-114, 138), 24, -13, -16, -6, -8, 0, 36, HL=st['HL'], HLr=st['HLr'], HR=(-26, -120, 34), HRr=(-20, -10, 0), FL=(22, 112, 26), FR=(-22, 104, 15))),
        # 背を丸め、前後の足を寄せて、四本とも曲げて溜める
        (0.42, pose((-112, 124), 32, -18, -24, -12, -4, 0, 40, **st, **crouch, FL=(22, 98, 15), FR=(-22, 104, 15), tail=tail(6, -3, 0, 0, 0))),
        (0.54, pose((-114, 117), 33, -19, -26, -14, -2, 0, 42, **st, **crouch, FL=(22, 98, 15), FR=(-22, 104, 15), tail=tail(4, -3, 0, 0, 0))),
        # 前足を伸ばして上体を先に押し上げる
        (0.63, pose((-110, 122), 31, -4, -6, 0, -16, -4, 16, **push(64), FL=(22, 104, 17), FR=(-22, 110, 17), FLr=(-16, 0, 0), FRr=(-16, 0, 0), scapz=(-4, -4), tail=tail(-4, -3, 0, 0, 0))),
        # 前足が離れ、体が起きる
        (tr, pose((-100, low), 45, 0, -2, 2, -14, -4, 4, **push(58), FL=(21, 124, 92), FR=(-21, 122, 74), FLr=(-34, -40, 0), FRr=(-38, -46, 0), tail=tail(-12, -3, 0, 0, 0))),
        # 離れる瞬間：つま先・腰・肩・頭が一直線。背はわずかに反る
        (t1, pose((-32, high), 56, 5, 5, 2, -16, -8, -10, **push(-40, z=15), FL=(17, 206, 406), FR=(-17, 196, 368), FLr=(24, 10, 0), FRr=(10, -10, 0), scap=(16, 12), tail=tail(6, 1, 0, 1, 0))),
        # 昇る：後ろ足はまだ後ろへ伸びたまま
        (t1 + 0.09, pose((-46, 232), 48, 2, 2, 1, -14, -6, -8, HL=(24, -168, 24), HR=(-24, -186, 38), HLr=(-74, -84, 0), HRr=(-74, -84, 0), FL=(14, 220, 362), FR=(-14, 208, 332), FLr=(10, 0, 0), FRr=(0, -16, 0), scap=(14, 10), tail=tail(4, 1, 0, 1, 0))),
        (t1 + 0.20, pose((-78, 214), 26, -5, -6, -1, -14, -6, 2, HL=(26, -190, 66), HR=(-26, -204, 78), HLr=(-66, -80, 0), HRr=(-66, -80, 0), FL=(11, 206, 226), FR=(-11, 196, 206), FLr=(-30, -46, 0), FRr=(-40, -56, 0), tail=tail(8, 1, 0, 1, 0))),
        # 頂点：背を丸めて縮み、前足は胸の前で寄せ、顔は着地点へ
        (t1 + tv, pose((-104, 214), 10, -10, -13, -5, -14, -4, 20, HL=(25, -150, 78), HR=(-25, -162, 86), HLr=(-50, -60, 0), HRr=(-54, -64, 0), FL=(5, 152, 96), FR=(-8, 142, 88), FLr=(-56, -70, 0), FRr=(-60, -74, 0), tail=tail(4, 2, 0, 1, 0))),
        # 降りる：頭から急な角度で、背を反らせ、前足を床へ伸ばす。あごは引く
        (t2 - 0.11, pose((-92, 290), -30, 3, 4, 4, -6, 0, 12, HL=(27, -128, 150), HR=(-27, -140, 160), HLr=(-34, -44, 0), HRr=(-38, -48, 0), FL=(20, 156, 6), FR=(-20, 140, 26), FLr=(-6, 0, 0), FRr=(-16, -20, 0), tail=tail(-24, 2, 0, 0, 0))),
        (t2, pose((-80, 322), -40, 5, 6, 5, -8, 0, 20, HL=(27, -104, 172), HR=(-27, -118, 184), HLr=(-24, -30, 0), HRr=(-28, -34, 0), FL=(21, 142, 15), FR=(-21, 128, 40), FRr=(-10, -14, 0), tail=tail(-26, 2, 0, 0, 0))),
        # 着地：前足→肩→胸→腰の順に沈む
        (t2 + 0.06, pose((-82, 278), -33, 2, 3, 4, -14, -2, 34, HL=(27, -96, 128), HR=(-27, -112, 144), HLr=(-10, -14, 0), HRr=(-16, -20, 0), FL=(21, 142, 15), FR=(-21, 128, 15), scapz=(24, 24), tail=tail(-24, 1, 0, 0, 0))),
        (t2 + 0.13, pose((-92, 204), -13, -6, -4, 1, -20, -4, 44, HL=(27, -92, 40), HR=(-27, -108, 60), HLr=(6, 8, 0), HRr=(0, 0, 0), FL=(21, 142, 15), FR=(-21, 128, 15), scapz=(30, 30), tail=tail(-20, 0, 0, 0, 0))),
        (t2 + 0.20, pose((-102, 158), 8, -12, -12, -2, -18, -4, 44, HL=(27, -90, 15), HR=(-27, -106, 15), HLr=(34, 0, 0), HRr=(34, 0, 0), FL=(21, 142, 15), FR=(-21, 128, 15), scapz=(24, 24), squash=(0.92,), tail=tail(-10, 0, 0, 0, 0))),
        (t2 + 0.30, pose((-110, 138), 18, -13, -14, -2, -18, -4, 38, HL=(27, -90, 15), HR=(-27, -106, 15), HLr=(40, 0, 0), HRr=(40, 0, 0), FL=(21, 142, 15), FR=(-21, 128, 15), scapz=(16, 16), squash=(0.92,), tail=tail(6, 0, 0, 1, 0))),
        # 上体から先に起きる
        (t2 + 0.44, pose((-120, 162), 12, -8, -8, 3, -22, -6, 34, HL=(24, -128, 32), HLr=(-16, -10, 0), HR=(-27, -106, 15), HRr=(16, 0, 0), FL=(21, 142, 15), FR=(-21, 128, 15), scapz=(6, 6))),
        (t2 + 0.56, pose((-125, 184), 6, -5, -4, 5, -26, -7, 34, HR=(-24, -134, 30), HRr=(-16, -10, 0), FL=(21, 128, 26), FR=(-21, 128, 15))),
        (t2 + 0.68, pose((-128, 196), 3, -4, -3, 5, -27, -8, 33, FR=(-21, 122, 24))),
        (t2 + 0.80, s),
    ]
    # 鍵の間は止まらずに通り抜ける曲線でつなぐ
    from scipy.interpolate import PchipInterpolator
    fps = JUMP['fps']
    T = np.arange(int(round(ks[-1][0] * fps)) + 1) / fps
    at = np.minimum(T, ks[-1][0])
    cur = {k: PchipInterpolator([t for t, _ in ks], np.stack([np.asarray(p[k], float) for _, p in ks]))(at) for k in s}
    out = []
    for i, t in enumerate(T):
        p = {k: v[i].copy() for k, v in cur.items()}
        if tr < t < t1:                      # 蹴る間は一定の加速
            u = ((t - tr) / (t1 - tr)) ** 2
            p['HLr'][0] = p['HRr'][0] = 58 - 98 * u ** 1.1   # かかとは伸び切る手前で一気に上がる
            p['hips'][1:] = np.array([-100, low]) * (1 - u) + np.array([-32, high]) * u
        if t1 < t < t2:                      # 空中は放物線
            h = H - 0.5 * g * (t - t1 - tv) ** 2
            for k in ('hips', 'FL', 'FR', 'HL', 'HR'):
                p[k][2] += h
        out.append(p)
    return out


HOP = dict(fps=60, drop=405.0, ahead=658.0)


def off_seat(t):
    """椅子の上（0）から床の上（1）へ、体の原点が移る割合。温室の台本も同じ式を使う。"""
    a, b = HOP['shift']
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def weight_at(X):
    """体の重心の目安（腰・胸・頭の重さの割合から）。"""
    return 0.21 * X[I['hips']] + 0.21 * X[I['spine1']] + 0.45 * X[I['chest']] + 0.13 * X[I['head']]


def hopping_off():
    """椅子から降りる。上へは跳ばない。

    縁へ寄って下をのぞく → 尻を高く残したまま、頭と前足が縁の下へ滑り出る → 後ろ足が縁を後ろへ軽く押す
    → 重力で落ちて前足から着く → 胸が沈み、後ろ足が追いついて、勢いのまま前へ出て立つ。
    重心の道すじを先に決め、姿勢をそこへ載せる。離れてから着くまでは、横は等速、縦は重力だけ。
    値は、椅子の上の立ち位置を原点にした床からの長さで書き、最後に原点の移動を引く。
    """
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
    s = stand()
    D, A = HOP['drop'], HOP['ahead']
    zf, zh, f0, h0 = s['FL'][2], s['HL'][2], s['FL'][1], s['HL'][1]
    t1, t2, end = 0.76, 0.85, 1.62           # 後ろ足が縁を離れる、前足が床に着く、立ち終わる
    HOP.update(air=(t1, t2), shift=(0.52, 1.06))
    G, T = 9810.0, t2 - t1
    c0 = weight_at(np.array(solve(s)[1])) + [0, 0, D]
    f1, z1, vf, vz = 312.0, 464.0, 1050.0, -800.0         # 離れる瞬間の重心と速さ。縦は初めから下向き
    land = f1 + vf * T, z1 + vz * T - G * T * T / 2
    # 時刻、前後、上下、前後の速さ、上下の速さ
    way = np.array([
        (0.0, c0[1], c0[2], 0, 0),
        (0.36, 126, 575, 300, -140),
        (0.56, 182, 530, 430, -300),
        (t1, f1, z1, vf, vz),
        (t2, *land, vf, vz - G * T),
        (t2 + 0.11, land[0] + 82, 234, 560, -620),
        (t2 + 0.21, land[0] + 128, 198, 420, -100),
        (t2 + 0.40, A + c0[1] - 44, 201, 250, 60),
        (end, A + c0[1], c0[2] - D, 0, 0)])
    way = CubicHermiteSpline(way[:, 0], way[:, 1:3], way[:, 3:])

    def fall(t):
        if t1 < t < t2:
            u = t - t1
            return np.array([f1 + vf * u, z1 + vz * u - G * u * u / 2])
        return way(min(t, end))

    def carried(p, t):
        """重心が道すじに載るよう、腰を動かす。"""
        p['hips'][1:] += fall(t) - weight_at(np.array(solve(p)[1]))[1:]
        return p

    up, dn = D + zh, zh
    e, c = 178, 172                          # 縁に置く前足（右、左）。座面の縁は 200
    b, r = 104, 84                           # 縁を押す後ろ足（左、右）
    n = land[0] + 98                         # 着地する前足（右。左は少し手前）
    # 時刻、背のかたち（腰・背1・背2・胸・首1・首2・頭）、前足 左右、後ろ足 左右、足の傾き 左前・右前・左後・右後、そのほか
    # 前足が ('肩', 前, 下) なら肩からの長さ
    ks = [
        (0.0, (3, -4, -3, 5, -27, -8, 33), (f0, up), (f0, up), (h0, up), (h0, up), (0, 0), (0, 0), (0, 0), (0, 0), {}),
        # 降りる先をのぞき込みながら、縁へ足を運ぶ
        (0.12, (0, -4, -3, 3, -36, -10, 18), (f0, up), (158, up + 20), (h0, up), (h0, up), (0, 0), (-12, -16), (6, 0), (6, 0), {}),
        (0.24, (-4, -5, -4, 0, -42, -12, 8), (142, up + 14), (e, up), (-20, up + 22), (h0, up), (-10, -14), (0, 0), (-20, -14), (18, 0), dict(scapz=(6, 10))),
        (0.36, (-9, -7, -5, -2, -42, -12, 4), (c, up), (e, up), (b, up), (-30, up + 24), (0, 0), (0, 0), (14, 0), (-20, -14), dict(scapz=(16, 16))),
        # 前を低く、尻は高く。体重が縁の外へ移る
        (0.47, (-20, -9, -7, -4, -36, -10, 6), (c, up), (e, up), (b, up), (r, up), (8, 0), (8, 0), (22, 0), (22, 0), dict(scapz=(26, 26), tail=tail(-8, -6, 0, 2, 0))),
        # 前足が縁を越えて下へ滑り出る
        (0.57, (-34, -9, -8, -4, -26, -6, 10), ('肩', 52, 112), ('肩', 60, 142), (b, up), (r, up), (-30, -24), (-24, -20), (20, 0), (20, 0), dict(scapz=(6, 0), tail=tail(2, -7, 0, 2, 0))),
        (0.67, (-50, -6, -5, -2, -14, -2, 14), ('肩', 62, 176), ('肩', 66, 190), (b, up), (r, up), (-40, -20), (-38, -18), (6, 0), (6, 0), dict(scapz=(-10, -12), tail=tail(14, -7, 0, 2, 0))),
        # 離れる瞬間：頭も前足も下。後ろ足は縁を後ろへ押すだけで、腰は上がらない
        (t1, (-58, 0, 1, 2, -8, 0, 20), ('肩', 50, 196), ('肩', 54, 204), (b + 2, up + 2), (r + 4, up + 5), (-36, -8), (-32, -6), (-34, -8), (-40, -16), dict(scapz=(-14, -14), tail=tail(26, -6, 0, 1, 0))),
        (t2, (-54, 2, 3, 3, -8, 0, 26), (n - 12, zf + 14), (n, zf), (b + 34, D + 14), (r + 30, D + 30), (-16, 0), (-8, 0), (-74, -58), (-80, -66), dict(scapz=(-6, -2), tail=tail(18, -7, 0, 0, 0))),
        # 着地：前足で受けて胸が沈み、腰が上から追いつく
        (t2 + 0.10, (-36, -3, 0, 3, -20, -2, 38), (n - 12, zf), (n, zf), (n - 214, 226), (n - 238, 250), (0, 0), (0, 0), (-46, -56), (-52, -62), dict(scapz=(28, 30), tail=tail(-4, -8, 0, 0, 0))),
        (t2 + 0.19, (-10, -11, -8, -2, -24, -4, 40), (n - 12, zf), (n + 12, zf + 6), (n - 92, 62), (n - 118, 88), (6, 0), (8, 0), (-6, -18), (-14, -26), dict(scapz=(28, 26), tail=tail(-20, -9, 0, 1, 0))),
        (t2 + 0.25, (2, -14, -11, -4, -24, -5, 40), (n + 8, zf + 10), (n + 70, zf + 22), (n - 58, dn), (n - 80, dn + 6), (-6, -8), (-14, -16), (18, 0), (16, 0), dict(scapz=(20, 16), squash=(0.94,), tail=tail(-20, -9, 0, 3, 0))),
        # 勢いのまま、一歩ずつ前へ出て立つ
        (t2 + 0.37, (6, -8, -7, 1, -26, -6, 36), (n + 84, zf + 22), (A + f0 - 24, zf), (n - 58, dn), (n - 80, dn), (-14, -16), (0, 0), (12, 0), (16, 0), dict(scapz=(6, 8))),
        (t2 + 0.50, (4, -5, -4, 4, -27, -8, 34), (A + f0, zf), (A + f0 - 24, zf), (A + h0 - 24, dn + 18), (n - 80, dn + 4), (0, 0), (0, 0), (-18, -14), (22, 0), {}),
        (t2 + 0.62, (3, -4, -3, 5, -27, -8, 33), (A + f0, zf), (A + f0 - 10, zf + 9), (A + h0, dn), (A + h0 - 44, dn + 20), (0, 0), (-6, -8), (0, 0), (-16, -12), {}),
        (end, (3, -4, -3, 5, -27, -8, 33), (A + f0, zf), (A + f0, zf), (A + h0, dn), (A + h0, dn), (0, 0), (0, 0), (0, 0), (0, 0), {}),
    ]
    out = []
    for t, back, FL, FR, HL, HR, a, q, g, h, more in ks:
        p = P(s, **{k: (v, 0, 0) for k, v in zip(('hipsR', 'spine1', 'spine2', 'chest', 'neck1', 'neck2', 'head'), back)},
              **{k + 'r': (*v, 0) for k, v in zip(('FL', 'FR', 'HL', 'HR'), (a, q, g, h))}, **more)
        carried(p, t)
        X = solve(p)[1]
        for k, v in zip(('FL', 'FR', 'HL', 'HR'), (FL, FR, HL, HR)):
            if v[0] == '肩':
                j = X[I['upperarm' + k[1]]]; v = j[1] + v[1], j[2] - v[2]
            p[k][1:] = v
        out.append((t, p))
    T_ = np.arange(int(round(end * HOP['fps'])) + 1) / HOP['fps']
    cur = {k: PchipInterpolator([t for t, _ in out], np.stack([np.asarray(p[k], float) for _, p in out]))(np.minimum(T_, end)) for k in s}
    fr = []
    for i, t in enumerate(T_):
        p = carried({k: v[i].copy() for k, v in cur.items()}, t)
        u = off_seat(t)
        for k in ('hips', *FEET):
            p[k][1] -= A * u; p[k][2] -= D * (1 - u)
        fr.append(p)
    return fr


# その場で向きを変える動作。左が正の角度、秒、いっしょに移る量（左、前 mm。椅子の上で体の位置を直す分）、立ってか座ってか
TURN = dict(turn_l36=(36, 1.3, (-9, -4), False), turn_l144=(144, 3.2, (30, 17), False),
            turn_r112=(-112, 2.7, (-64, -151), True), turn_l112=(112, 2.7, (116, -116), True))
TURN_SHIFT = (0.10, 0.90)      # 原点が移り、回る区間（全体に対する割合）


def twisted(p, by):
    """背と首の骨を、床に垂直な軸のまわりに回す。by は骨の名前と角度。"""
    W = solve(p)[2]
    for n, a in by.items():
        z, x, y = R.from_matrix(W[PAR[I[n]]].T @ rot(0, a) @ W[I[n]]).as_euler('ZXY', degrees=True)
        p[n] = np.array([x, -z, y])


def turning(angle, dur, move, seated=False):
    """その場でゆっくり向きを変える。

    頭が先に行き先を向き、前足が小さな歩幅で弧を描き、腰と後ろ足が後から追う。一歩の長さは変えず、回る量に合わせて歩数を決める。
    立って回る間は首を起こす。低いままだと頭が大きく外を回り、まわりの物に当たる。
    """
    s = sitting() if seated else stand()
    k = 1 if angle > 0 else -1
    near, far = ('L', 'R') if k > 0 else ('R', 'L')
    S = smooth_
    yaw = lambda a, v: rot(0, a) @ np.asarray(v, float)
    mv = np.array([*move, 0.0])
    h0 = np.array([0, s['hips'][1], 0]); h1 = yaw(angle, h0) + mv      # 腰を軸に、前から回る。腰は後ろ足の踏み替えと一緒に移る
    wide = 0 if seated else float(np.clip((abs(angle) - 60) / 84, 0, 1))
    front, hind = lambda t: S(t, 0.03, 0.80), lambda t: S(t, 0.22, 0.95)
    steps = {}
    for a, order, curve, t0, t1, stride in (('F', (near, far), front, 0.05, 0.82, 230), ('H', (far, near), hind, 0.32, 0.95, 170)):
        arc = np.linalg.norm(s[a + 'L'][:2] - h0[:2]) * abs(rad(angle)) + 0.5 * np.linalg.norm(h1 - h0) * (a == 'H')
        n = max(1, int(np.ceil(arc / stride)))
        slot = (t1 - t0) / (2 * n)
        for m, side in enumerate(order):
            ways, was = [], 0.0
            for i in range(n):
                b0 = t0 + slot * (2 * i + m)
                to = 1.0 if i == n - 1 else float(curve(b0 + slot * 1.2))      # 着く頃より少し先の体の向きへ置く
                ways.append((b0, min(b0 + slot * 1.25, 0.97), was, to)); was = to
            steps[a + side] = ways
    fr = []
    for t in np.arange(int(round(dur * 60)) + 1) / 60 / dur:
        t = min(t, 1.0)
        F, H, N = front(t), hind(t), S(t, 0.0, 0.52)
        u = S(t, *TURN_SHIFT)                             # 体の原点。動かす側も同じ式を使う
        up = S(t, 0, 0.26) * (1 - S(t, 0.76, 1))
        p = {a: np.array(b, float) for a, b in s.items()}
        if seated:                                        # 尻を少し浮かせ、前へ体重を移して回る
            p['hipsR'][0] -= 15 * up; p['spine1'][0] += 4 * up; p['spine2'][0] += 6 * up
            p['hips'][2] += 20 * up
        else:
            p['hips'][2] -= 11 * up; p['neck1'][0] += 48 * up; p['neck2'][0] += 10 * up; p['head'][0] -= 58 * up
        bend, look = angle * (F - H), float(np.clip(angle * (N - F), -42, 42))
        twisted(p, dict(spine1=0.34 * bend, spine2=0.36 * bend, chest=0.30 * bend, neck1=0.42 * look, neck2=0.26 * look, head=0.32 * look))
        p['hipsR'][1], p['hipsR'][2] = angle * H, -k * 2.5 * up
        g = S(t, 0.26, 0.93)
        p['hips'][:2] = ((1 - g) * h0 + g * h1)[:2]
        if not seated:                                    # 大きく回る時は、腰が外へふくらまないよう内を通す
            p['hips'][:2] += wide * 30 * np.sin(np.pi * S(t, 0.40, 0.97)) * yaw(angle, [-1, 0, 0])[:2]
        for foot, ways in steps.items():
            v, w = 0.0, 0.0
            for a, b, v0, v1 in ways:
                if t > a:
                    v, w = v0 + (v1 - v0) * S(t, a, b), np.clip((t - a) / (b - a), 0, 1)
            here = (1 - v) * h0 + v * h1 + yaw(angle * v, s[foot] - h0) * (1 - 0.11 * wide * (foot[0] == 'F') * np.sin(np.pi * v))      # 腰を中心に弧を描いて運ぶ
            q = np.sin(np.pi * w)
            here[2] = s[foot][2] + (20 if foot[0] == 'F' else 12 if seated else 16) * q ** 0.8
            p[foot] = here
            p[foot + 'r'] = s[foot + 'r'] + [-14 * q, -18 * q, 0]
        # 原点から見た形にする
        for n in ('hips', *FEET):
            p[n] = yaw(-angle * u, p[n] - mv * u)
        p['hipsR'][1] -= angle * u
        fr.append(p)
    return fr


@functools.lru_cache(1)      # 皮の調整・櫛入れ・書き出しで使い回す
def clips():
    st, si, ly, pr, sl = stand(), sitting(), lying(), prone(), sleeping()
    walk = gait('walk', 0.8, 315, 0.65, dict(HL=0.0, FL=0.80, HR=0.5, FR=0.30), 26, back=4, ahead=8, low=13, bob=3.5, sway=9.0, flex=4.2, tilt=3.5, dip=1.5, tailwave=0.75, blade=14, reach=0.21)
    trot = gait('trot', 0.48, 325, 0.46, dict(HL=0.0, FR=0.04, HR=0.5, FL=0.54), 26, low=18, bob=2, lean=3, sway=3.5, flex=2.4, tilt=1.8, dip=0.8, tailwave=0.08, blade=9, bounce=2.2)
    run = gallop()
    return dict(idle=loop(st), walk=walk, trot=trot, run=run,
                sit_down=seat(), sit=loop(si), sit_up=seat(1.3)[::-1],
                lie_down=lower(), lie_out=loop(pr, 4.6), tuck=tucking(), untuck=tucking(2.0)[::-1], out_up=lower(1.5)[::-1], lie=loop(ly, 4.6), lie_up=go(ly, si, 1.3, ['HL', 'HR', 'FL', 'FR']),
                sleep_in=go(ly, sl, 2.4, ['FL', 'FR', 'HL', 'HR'], 8), sleep=loop(sl, 5.6, breath=1.5, sway=0.25), sleep_out=go(ly, sl, 1.8, ['FL', 'FR', 'HL', 'HR'], 8)[::-1],
                groom=grooming(), stretch=stretching(), stretch_yawn=stretching(True), yawn=yawning(sitting()), yawn_lie=yawning(ly), yawn_out=yawning(pr), jump=jumping(), hop_off=hopping_off(), **{k: turning(*v) for k, v in TURN.items()})


SPEED = dict(walk=0, trot=0, run=0)   # m/s。write で歩幅と周期から入れる


def quat(m):
    return R.from_matrix(AX @ m @ AX.T).as_quat()


def write(g, nodes):
    mesh_nodes = [i for i, n in enumerate(g.j['nodes']) if n['name'] == 'figaro_furFace']; skin_, fur_ = [next(i for i, n in enumerate(g.j['nodes']) if n['name'] == x) for x in ('figaro_skin', 'figaro_fur')]
    SPEED.update(walk=0.315 / (round(0.8 * FPS) / FPS), trot=0.325 / (round(0.48 * FPS) / FPS), run=RUN['stride'] / 1000 / (round(RUN['cycle'] * RUN['fps']) / RUN['fps']))
    for name, fr in clips().items():
        n = len(fr)
        t = g.acc((np.arange(n) / {'jump': JUMP['fps'], 'hop_off': HOP['fps'], 'run': RUN['fps'], **dict.fromkeys(TURN, 60)}.get(name, FPS)).astype('f4'), 'SCALAR')
        q = np.empty((n, len(P0), 4)); h = np.empty((n, 3)); lid = np.empty(n); bl = np.empty((n, 2, 3)); sq = np.empty(n); tk = np.empty(n); fat = np.empty((n, 3, 3)); dome = np.empty((n, 2, 3)); nape = np.empty((n, 3)); flank = np.empty((n, 2, 3))
        for i, p in enumerate(fr):
            loc, X, W = solve(p)
            for m, s_ in enumerate('LR'):
                j, c = I['scapula' + s_], I['chest']
                bl[i, m] = W[c].T @ (X[j] - X[c])
                j, c = I['haunch' + s_], I['thigh' + s_]
                dome[i, m] = W[c].T @ (X[j] - X[c])
                j, c = I['flank' + s_], I['spine1']
                flank[i, m] = W[c].T @ (X[j] - X[c])
            j, c = I['nape'], I['neck2']
            nape[i] = W[c].T @ (X[j] - X[c])
            q[i] = quat(np.array(loc)); h[i] = X[I['hips']] - P0[I['root']]; lid[i] = p['lid'][0]; sq[i] = p['squash'][0]; tk[i] = p['tuck'][0]; fat[i] = p['belly'], p['haunch'], p['rump']
        for i in range(1, n):
            s = np.sign((q[i] * q[i - 1]).sum(-1, keepdims=True)); q[i] *= np.where(s == 0, 1, s)
        a = dict(name=name, samplers=[], channels=[])

        def ch(node, path, acc):
            a['samplers'].append(dict(input=t, output=acc, interpolation='LINEAR'))
            a['channels'].append(dict(sampler=len(a['samplers']) - 1, target=dict(node=node, path=path)))
        ch(nodes[I['hips']], 'translation', g.acc((axis(h) * 0.001).astype('f4'), 'VEC3'))
        for m, s_ in enumerate('LR'):
            ch(nodes[I['scapula' + s_]], 'translation', g.acc((axis(bl[:, m]) * 0.001).astype('f4'), 'VEC3'))
            ch(nodes[I['haunch' + s_]], 'translation', g.acc((axis(dome[:, m]) * 0.001).astype('f4'), 'VEC3'))
            ch(nodes[I['flank' + s_]], 'translation', g.acc((axis(flank[:, m]) * 0.001).astype('f4'), 'VEC3'))
        ch(nodes[I['nape']], 'translation', g.acc((axis(nape) * 0.001).astype('f4'), 'VEC3'))
        for j, nm in enumerate(rig.NAMES):
            if nm in SPINE:
                ch(nodes[j], 'translation', g.acc((axis(P0[j] - P0[PAR[j]]) * 0.001 * sq[:, None]).astype('f4'), 'VEC3'))
            if nm in NECK:
                ch(nodes[j], 'translation', g.acc((axis(P0[j] - P0[PAR[j]]) * 0.001 * tk[:, None]).astype('f4'), 'VEC3'))
            if nm in ('belly', 'haunchL', 'haunchR', 'rump', 'flankL', 'flankR'):
                ch(nodes[j], 'scale', g.acc((1 + (fat[:, dict(belly=0, rump=2).get(nm, 1)][:, [0, 2, 1]] - 1) * (0.35 if nm[:5] == 'flank' else 1)).astype('f4'), 'VEC3'))
                if nm[:5] != 'flank':
                    continue
            if nm == 'tongue':
                u = np.array([p['tongue'][0] for p in fr])
                if u.max() > 0:
                    ch(nodes[j], 'scale', g.acc(np.where(u[:, None] < 0.03, 0.001, np.c_[0.80 + 0.20 * u, np.ones(n), u]).astype('f4'), 'VEC3'))
                continue
            if nm in ('root', 'eyeL', 'eyeR'):
                continue
            if nm in ('padL', 'padR'):
                u = np.array([p['pad'][0] for p in fr])
                if u.max() > 0:
                    ch(nodes[j], 'translation', g.acc((axis(P0[j] - P0[PAR[j]] + PAD * [1 if nm[-1] == 'L' else -1, 1, 1] * u[:, None]) * 0.001).astype('f4'), 'VEC3'))
                else:
                    continue
            if nm == 'jaw':
                u = narrow([p['jaw'][0] for p in fr])
                if u.min() < 1:
                    ch(nodes[j], 'scale', g.acc(np.c_[u, np.ones(n), np.ones(n)].astype('f4'), 'VEC3'))
                    ch(nodes[j], 'translation', g.acc((axis(P0[j] - P0[PAR[j]] + tucked([p['jaw'][0] for p in fr])) * 0.001).astype('f4'), 'VEC3'))
            ch(nodes[j], 'rotation', g.acc(q[:, j].astype('f4'), 'VEC4'))
        for m in mesh_nodes:
            ch(m, 'weights', g.acc(np.repeat(lid, 2).astype('f4'), 'SCALAR'))
        k = np.array([folded(p) for p in fr])
        ch(skin_, 'weights', g.acc(np.c_[lid, lid, 0 * lid, k].astype('f4').ravel(), 'SCALAR'))
        ch(fur_, 'weights', g.acc(np.c_[0 * lid, k].astype('f4').ravel(), 'SCALAR'))
        if name in SPEED:
            a['extras'] = dict(speed=round(SPEED[name], 3))
        if name == 'jump':
            a['extras'] = dict(air=[round(x, 4) for x in JUMP['air']], height=JUMP['height'] / 1000)
        if name == 'hop_off':
            a['extras'] = dict(air=list(HOP['air']), shift=list(HOP['shift']), drop=HOP['drop'] / 1000, ahead=HOP['ahead'] / 1000)
        if name in TURN:
            d, sec, mv, sit = TURN[name]
            a['extras'] = dict(turn=d, seated=sit, move=[x / 1000 for x in mv], shift=[round(x * sec, 4) for x in TURN_SHIFT])
        g.j['animations'].append(a)
    print('clips', [x['name'] for x in g.j['animations']])


def check():
    """足が床を抜けない・滑らない、骨の長さが保たれることを数値で確かめる。"""
    for name, fr in clips().items():
        low, gap = 1e9, 0
        for p in fr:
            _, X, _ = solve(p)
            for k, j in (('FL', 'fingersL'), ('FR', 'fingersR'), ('HL', 'toesL'), ('HR', 'toesR')):
                gap = max(gap, np.linalg.norm(X[I[j]] - p[k])) if p[k][2] < 16 else gap; low = min(low, X[I[j]][2])
            low = min(low, min(x[2] for i, x in enumerate(X) if i and 'tail' not in rig.NAMES[i]))
        print(f'{name:10} frames {len(fr):4} lowest joint {low:6.1f}  foot miss {gap:6.1f}')


if __name__ == '__main__':
    check()
