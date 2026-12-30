"""毛色。頭は写真2枚（正面・横顔）を立体へ投影して作り、体は模様を式で描く。"""
import json
import os
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ni
from scipy.spatial.transform import Rotation as R
import shape as S

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTOS = os.environ.get('FIGARO_PHOTOS', os.path.join(HERE, 'photos'))
CAMS = json.load(open(os.path.join(HERE, 'cams.json')))
AXES = dict(front=np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]], float), side=np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], float))
smooth = S.smooth


def lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def hexc(h):
    return lin(np.array([h >> 16 & 255, h >> 8 & 255, h & 255]) / 255)


WHITE, CREAM = hexc(0xfaf6f0), hexc(0xe6d6c2)
# 写真の白い毛を基準に、照明の色かぶりを外して測った色
SILVER, OAT = hexc(0x98938f), hexc(0xbda796)
CHAR, SOOT = hexc(0x524e4e), hexc(0x302d2e)
PALE = hexc(0xcfc3b6)
PEACH = hexc(0xdac6b6)
PAD = hexc(0x8a544c)


def noise(p, seed=0, octaves=2):
    """なめらかな立体ノイズ -1〜1。"""
    r = np.random.default_rng(seed)
    g = r.uniform(-1, 1, (24, 24, 24))
    out, a = 0, 1.0
    for o in range(octaves):
        q = (p * 2**o + 7.3 * o + 100) % 24
        out = out + a * ni.map_coordinates(g, np.moveaxis(q, -1, 0).reshape(3, -1), order=1, mode='grid-wrap').reshape(p.shape[:-1])
        a *= 0.5
    return out


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


# 大きな斑。(f, z, 半径f, 半径z, 濃さ)。左右で違う
BLOTS = {1: [(-78, 182, 30, 26, 0.75), (12, 160, 20, 18, 0.55), (-26, 200, 24, 13, 0.45), (-30, 168, 16, 14, -0.35), (42, 205, 26, 16, -0.25), (-120, 208, 22, 14, -0.25)],
         -1: [(-62, 172, 17, 26, 0.70), (-8, 182, 18, 14, 0.50), (30, 212, 26, 12, 0.35), (-36, 200, 18, 14, -0.30), (18, 178, 14, 16, -0.45), (-105, 170, 26, 22, -0.15)]}


def body_colour(p):
    """立ち姿の世界座標 → 毛先の色（線形）。x>0 が猫の左。"""
    x, f, z = p[..., 0], p[..., 1], p[..., 2]
    ax, left = np.abs(x), smooth(x, -4, 4)
    warp = p + 16 * np.stack([noise(p / 42, 1), noise(p / 42, 2), noise(p / 42, 3)], -1)
    n = noise(p / 30, 5)
    jag = noise(p / 6.5, 21)
    wf, wz = warp[..., 1], warp[..., 2]
    # 地：背は炭色の雲、脇腹へ下りるほど淡い灰茶。毛流れ（後ろ向き）に沿って細長くにじむ
    cloud = noise(np.stack([x / 30, (f + 0.5 * (z - 190)) / 30, z / 21], -1) + 0.3 * n[..., None], 11)
    fine = noise(np.stack([x / 8, f / 34, z / 7.5], -1), 14)
    up = smooth(z - 0.25 * ax, 128, 212)
    side = smooth(ax, 8, 24)
    blot = 0
    for s, L in BLOTS.items():
        w = (left if s > 0 else 1 - left) * side
        for bf, bz, rf, rz, k in L:
            blot = blot + w * k * np.exp(-((((wf - bf) / rf) ** 2 + ((wz - bz) / rz) ** 2) ** 1.3))
    dark = np.clip(0.10 + 0.50 * up + 0.48 * cloud + 0.42 * fine + blot, 0, 1.3)
    c = mix(mix(mix(PALE, SILVER, smooth(wz, 118, 158)), CHAR, np.minimum(dark, 1)), SOOT, np.maximum(0, dark - 0.8) * 1.4)
    c = mix(c, SOOT, 0.45 * smooth(26 - ax, 0, 18) * smooth(z, 208, 234) * np.clip(0.75 + cloud, 0, 1))
    rear = 1 - smooth(f, -62, -44)
    # 左の脇腹：下半分が桃色がかった淡いクリーム。境はぼける
    low = 1 - smooth(wz + 7 * fine, 132, 172)
    c = mix(c, mix(PEACH, PALE, np.clip(0.4 + 0.8 * cloud, 0, 1)), 0.85 * low * left * (1 - 0.8 * rear) * smooth(f, -190, -160))
    # 右の脇腹：立つと灰色。白は腹の下側だけで、肘の後ろで少し上がる（寝た写真で白が広いのは、腹がこちらを向くため）
    edge = np.interp(f, [-90, -55, -10, 40, 64], [76, 80, 90, 106, 112]) + 7 * noise(np.stack([x / 20, f / 9, z / 26], -1), 33) + 5 * n
    right = (1 - left) * smooth(f, -62, -46)
    c = mix(c, mix(mix(OAT, SILVER, 0.55), PALE, np.clip(0.3 + 0.7 * cloud, 0, 1)), 0.6 * right * (1 - smooth(z, edge + 4, edge + 26)))
    c = mix(c, WHITE, right * (1 - smooth(z, edge - 4, edge + 5)))
    # 左の前脚のすぐ後ろ：縦に淡い帯
    band = np.exp(-(((wf - 44) / 15) ** 2)) * smooth(ax, 20, 32) * (1 - smooth(z, 168, 198)) * left
    c = mix(c, mix(PALE, CREAM, 0.5), 0.8 * band)
    # 肩から前脚の外側：濃い炭色の柱
    post = smooth(f, 62, 78) * (1 - smooth(f, 134, 148)) * smooth(ax, 18, 30) * (1 - smooth(z, 188, 216))
    # 写真で測ると白い毛の 6〜9%（肘から下は約17%）の明るさ。黒ではなく炭灰色で、明るい毛筋が混じる
    arm = mix(CHAR, SOOT, np.clip(0.10 + 0.6 * cloud + 0.4 * fine, 0, 0.55))
    arm = mix(arm, SILVER, np.clip(0.12 + 0.9 * fine + 0.5 * jag * np.abs(fine) + 0.22 * (1 - smooth(z, 110, 160)), 0, 0.55))
    c = mix(c, arm, 0.90 * post)
    # 襟巻き：耳の後ろから肩まで淡い灰茶。すぐ後ろの背は濃く、境がはっきり見える
    edge = S.mane(p) + 5 * n + 3 * jag
    c = mix(c, mix(CHAR, SOOT, 0.12), 0.70 * np.exp(-(((edge + 14) / 13) ** 2)) * smooth(z, 150, 180))
    nape = smooth(edge, -5, 9) * smooth(z, 122, 146)
    c = mix(c, mix(mix(OAT, SILVER, 0.45), PALE, np.clip(0.35 + 0.6 * cloud + 0.5 * fine, 0, 1)), 0.95 * nape)
    # 背中側（うなじ）は頭頂から続く灰色。灰茶なのは首の横だけ
    top = smooth(z - 0.75 * ax + 6 * n + 4 * fine, 196, 232)
    c = mix(c, mix(SILVER, CHAR, np.clip(0.30 + 0.5 * cloud + 0.6 * fine, 0, 0.9)) * np.array([0.97, 1.0, 1.05]), 0.92 * nape * top)
    # 腹・胸・喉の白
    belly = 1 - smooth(z + 10 * n + 1.7 * np.maximum(ax - 14, 0), 132, 156)
    belly = belly * smooth(f, -205, -150)
    # 座ると腿の付け根が前へ出る。内股だけ白を残し、外から見える所は灰色
    belly = belly * (1 - smooth(ax, 14, 24) * smooth(-f, 10, 38) * smooth(z, 74, 92))
    c = mix(c, mix(CREAM, WHITE, 0.6), np.clip(belly, 0, 1))
    # 前から見た角度で決まる白い前掛け。喉から胸まで
    fc = np.where(z > 222, 132 + 1.04 * (z - 222), 118 + 0.13 * (z - 110))
    ang = np.degrees(np.arctan2(ax, f - fc)) + 9 * n
    bib = (1 - smooth(ang, 44, 66)) * smooth(z, 95, 120)
    c = mix(c, WHITE, np.clip(bib, 0, 1))
    # 前脚。左は肘から下が白、右は炭色の横縞が手首の上まで続く
    fore = smooth(f, 62, 76) * (1 - smooth(z, 150, 172)) * smooth(ax, 8, 16)
    bar = smooth(np.sin((z + 0.22 * (f - 100) + 6 * n + 3 * jag) / 2.6), -0.35, 0.45)
    leg = mix(SILVER, mix(CHAR, SOOT, 0.25), np.clip(0.32 + 0.34 * bar + 0.32 * smooth(z, 108, 142) + 0.5 * fine, 0, 1))
    tan = np.exp(-(((z - 80) / 13) ** 2)) * smooth(f + 3 * jag, 98, 112) * (1 - left)       # 右の前腕の前ふち：金茶
    leg = mix(leg, mix(OAT, PEACH, 0.4), 0.85 * tan)
    cut = np.where(x > 0, 113 - 0.25 * (f - 100), 61 + 0.15 * (f - 100))
    paw = mix(WHITE, CREAM, np.clip(0.35 + 0.8 * n, 0, 0.7) * smooth(z, 30, 70) * left)
    leg = mix(leg, paw, 1 - smooth(z + 5 * jag, cut - 3.5, cut + 3.5))
    leg = mix(leg, WHITE, 1 - smooth(ax, 24, 32))
    c = mix(c, leg, fore)
    # 左前足：真ん中の指2本とその付け根だけ、灰茶に濃い炭の筋。外と内の指は白い
    spot = (1 - smooth(np.abs(x - 33.4 + 0.9 * jag), 9.4, 12.0)) * smooth(f + 3 * noise(p / 7, 8), 103, 110) * (1 - smooth(z, 26, 36))
    dab = smooth(noise(p / 6.5, 9) + 0.5 * np.exp(-(((x - 33) / 6) ** 2)), -0.15, 0.35)
    c = mix(c, mix(mix(SILVER, OAT, 0.5), mix(CHAR, SOOT, 0.4), dab), 0.92 * spot)
    # 後ろ脚：内側と前は白。左は金茶が下りて、かかとの上に細い濃い帯。右は白い靴下が高い
    hind = (1 - smooth(f, -60, -46)) * (1 - smooth(z, 104, 138)) * smooth(ax, 8, 16)
    hind = hind * (1 - smooth(ax, 20, 32) * smooth(z, 68, 84) * smooth(f, -108, -90))      # 膝の前の皮は脇腹の続き。座る・香箱で外を向くので白くしない
    axis = np.interp(z, [14, 68, 134], [-140, -158, -104])
    turn = (0.75 * (ax - 34) - 0.8 * (f - axis)) / 10 + 0.35 * jag      # 大きいほど外・後ろ
    zz = z - 0.35 * (f - axis) + 4 * n + 2 * jag
    greyL = smooth(turn - np.interp(z, [14, 34, 50, 66, 88, 108, 134], [3.4, 2.6, 1.3, -0.1, -1.6, -3.2, -4.5]), -0.25, 0.25) * smooth(ax, 15, 25)
    greyR = smooth(turn - np.interp(z, [70, 86, 100, 116, 138], [3.4, 1.0, -0.8, -2.6, -4.5]), -0.25, 0.25) * smooth(ax, 15, 25)
    warm = mix(mix(OAT, PEACH, 0.45), SILVER, np.clip(0.35 + 0.9 * fine, 0, 1))
    ink = np.exp(-(((zz - 84) / 8) ** 2)) * np.clip(0.75 + 0.8 * jag, 0, 1)
    thin = smooth(np.sin(zz / 2.3), 0.2, 0.9) * (1 - smooth(z, 66, 78))
    a = mix(warm, mix(CHAR, SOOT, 0.5), np.clip(0.95 * ink + 0.45 * thin, 0, 1))
    b = mix(mix(SILVER, CHAR, np.clip(0.55 + 0.6 * fine + 0.4 * cloud, 0, 1)), warm, 0.8 * (1 - smooth(turn, 0.2, 1.3)))
    leg = mix(mix(CREAM, WHITE, 0.8), mix(b, a, left), greyR * (1 - left) + greyL * left)
    c = mix(c, leg, hind)
    # 尾：濃い灰茶、先ほど濃い
    tail = S.tailness(p)
    t = np.clip((-f - 190) / 290, 0, 1)
    ring = 0.5 + 0.5 * np.sin((f + 5 * n) / 7.5)      # 薄い輪
    tc = mix(mix(SILVER, OAT, 0.25), CHAR, np.clip(0.42 + 0.50 * t + 0.24 * ring + 0.4 * noise(np.stack([x / 10, f / 40, z / 10], -1), 13), 0, 1))
    tc = mix(tc, SOOT, 0.75 * smooth(t, 0.35, 0.9))
    c = mix(c, tc, tail)
    # 肉球
    return c


# --- 頭：写真の投影 ---------------------------------------------------
class Photo:
    def __init__(self, name, file, detail):
        im = Image.open(os.path.join(PHOTOS, file)).convert('RGB')
        self.size = np.array(im.size, float)
        c = np.array(CAMS[name])
        self.M, self.T, self.f = R.from_rotvec(c[:3]).as_matrix() @ AXES[name], c[3:6], np.exp(c[6])
        self.pos = -self.M.T @ self.T
        a = lin(np.asarray(im) / 255.0)
        # ひげや一本ごとの毛を落とし、毛色の面だけを取り出す
        b = np.stack([ni.median_filter(a[..., i], size=detail) for i in range(3)], -1)
        self.im = ni.gaussian_filter(b, (detail * 0.22, detail * 0.22, 0))
        self.fine = a

    def uv(self, p):
        y = p @ self.M.T + self.T
        return self.size / 2 + self.f * y[..., :2] / y[..., 2:], y[..., 2]

    def sample(self, p, fine=False):
        q, _ = self.uv(p)
        im = self.fine if fine else self.im
        return np.stack([ni.map_coordinates(im[..., i], [q[..., 1], q[..., 0]], order=1, mode='nearest') for i in range(3)], -1)

    def depth(self, v, tri, k=0.25):
        q, z = self.uv(v)
        w, h = (self.size * k).astype(int)
        buf = np.full((h, w), 1e9)
        for b in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1 / 3,) * 3, (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5)):
            b = np.array(b)
            i = (np.einsum('nkc,k->nc', q[tri], b) * k).astype(int)
            d = z[tri] @ b
            ok = (i[:, 0] >= 0) & (i[:, 0] < w) & (i[:, 1] >= 0) & (i[:, 1] < h)
            np.minimum.at(buf, (i[ok, 1], i[ok, 0]), d[ok])
        self.buf, self.k = ni.minimum_filter(buf, 3), k

    def seen(self, p, n):
        q, z = self.uv(p)
        i = np.clip((q * self.k).astype(int), 0, np.array(self.buf.shape[::-1]) - 1)
        inside = ((q > 12) & (q < self.size - 12)).all(-1)
        d = self.pos - p
        face = np.einsum('...i,...i', d / np.linalg.norm(d, axis=-1, keepdims=True), n)
        return inside * (z < self.buf[i[..., 1], i[..., 0]] + 3.0) * np.clip(face, 0, 1)


class HeadCoat:
    """頭の座標（両目の中点が原点）と法線から毛色を返す。"""

    def __init__(self, v, tri):
        self.front = Photo('front', 'front.jpg', 9)
        self.side = Photo('side', 'side.jpg', 11)
        self.front.depth(v, tri)
        self.side.depth(v, tri)
        n = S.gradient(S.head, v)
        wf, ws = self.front.seen(v, n), self.side.seen(v, n)
        both = (wf > 0.35) & (ws > 0.35)
        a, b = self.front.sample(v[both]), self.side.sample(v[both])
        self.gain = np.median(a, 0) / np.median(b, 0)
        # 室内灯の黄みを抜く。鼻筋の白い毛を基準にする。
        bridge = (np.abs(v[:, 0]) < 4) & (v[:, 2] > -8) & (v[:, 2] < 2) & (wf > 0.5)
        w = np.percentile(self.front.sample(v[bridge]), 70, axis=0)
        self.balance = WHITE / w
        brow = (np.abs(v[:, 0]) < 26) & (v[:, 2] > 14) & (v[:, 2] < 26) & (wf > 0.4)
        self.brow = np.median(self.tone(self.front.sample(v[brow]) * self.balance), 0)
        print('photo overlap', both.sum(), 'gain', self.gain.round(2), 'balance', self.balance.round(2))

    @staticmethod
    def tone(c):
        """暖色の照明を抜き、黒つぶれを毛の濃さまで持ち上げる。"""
        c = np.clip(c, 0, 1)
        l = np.clip(c @ np.array([0.3, 0.55, 0.15]), 1e-4, 1)[..., None]
        grey = l * np.array([1.0, 1.0, 1.03])
        keep = 0.20 + 0.60 * smooth(c[..., :1] - c[..., 1:2], 0.10, 0.25)
        c = grey + (c - grey) * keep
        c = c + np.array([0.030, 0.027, 0.0245]) * (1 - smooth(l, 0.0, 0.12))
        # 補正で眠くなった縞の濃淡を戻す
        c = c * np.clip(l / 0.42, 0.25, 1) ** 0.38
        return np.clip(c * (l + 0.008) / (l + 0.002) * (0.66 + 0.30 * smooth(l, 0.35, 0.75)), 0, 1)

    def cover(self, p, n):
        """写真の細部を使ってよい度合い。"""
        right, nr = np.where(p[..., :1] > 0, p * [-1, 1, 1], p), np.where(n[..., :1] > 0, n * [-1, 1, 1], n)
        a = smooth(self.front.seen(p, n), 0.3, 0.6) * (1 - smooth(p[..., 2], 24, 31))
        b = smooth(self.side.seen(right, nr), 0.4, 0.7) * smooth(-right[..., 0], 20, 28) * smooth(right[..., 1], -44, -26)
        return np.maximum(a, b) * (1 - smooth(-p[..., 1] + 0.55 * p[..., 2], 20, 28) * smooth(p[..., 2], -20, -6))

    def __call__(self, p, n, fine=False):
        mirror = p * [-1, 1, 1]
        nm = n * [-1, 1, 1]
        wf = smooth(self.front.seen(p, n), 0.22, 0.6)
        wm = smooth(self.front.seen(mirror, nm), 0.3, 0.7) * 0.25
        right, nr = np.where(p[..., :1] > 0, mirror, p), np.where(n[..., :1] > 0, nm, n)
        ws = smooth(self.side.seen(right, nr), 0.25, 0.65) * smooth(-right[..., 0], 14, 26) * 0.9 * smooth(right[..., 1], -46, -26)
        # 耳や背景が写り込む所は使わない
        ear = smooth(-p[..., 1] + 0.55 * p[..., 2], 24, 32) * smooth(p[..., 2], -20, -6)
        ws = ws * (1 - ear)
        top = 1 - smooth(p[..., 2] + 5 * noise(p / 5, 29), 22, 34)
        wf, wm = wf * top * (1 - ear), wm * top * (1 - ear)
        c = self.front.sample(p, fine) * wf[..., None] + self.front.sample(mirror, fine) * wm[..., None] + self.side.sample(right, fine) * self.gain * ws[..., None]
        w = wf + wm + ws
        c = c / np.maximum(w, 1e-4)[..., None] * self.balance
        # 口まわりの影は写し取らず、毛色の白へ戻す
        # 頬の後ろの、耳の影で黒く沈んだ所は灰茶の濃さまで戻す
        c = self.tone(c)
        lum = (c @ np.array([0.3, 0.55, 0.15]))[..., None]
        back = (smooth(-p[..., 1], 14, 34) * smooth(np.abs(p[..., 0]), 24, 36))[..., None]
        c = c + back * np.maximum(0, 0.115 - lum) * np.array([1.05, 0.995, 0.93])
        m = smooth(-p[..., 2], 25, 29) * smooth(p[..., 1], -14, -2) * (1 - smooth(np.abs(p[..., 0]), 19, 27))
        c = mix(c, mix(WHITE * 0.92, CREAM, 0.22 + 0.10 * noise(p / 9, 21)), 0.72 * m)
        # 目尻の外と頬の下に金茶の斑
        a = np.abs(p[..., 0])
        tan = np.exp(-(((a - 37) / 7) ** 2) - (((p[..., 2] + 8) / 9) ** 2)) * smooth(p[..., 1], -40, -18)
        c = mix(c, OAT * np.clip(0.75 + 0.5 * noise(p / 5, 23), 0.5, 1)[..., None], 0.55 * tan)
        # 目の後ろから襟巻きへ、灰茶に少しずつ溶ける。境目を作らない
        blur = 7 * noise(p / 8, 27)
        fade = smooth(-p[..., 1] + blur, 14, 46) * smooth(a, 20, 34) * (1 - smooth(p[..., 2], 14, 30))
        ruffc = mix(SILVER, OAT, np.clip(0.30 + 0.5 * noise(p / 16, 28), 0, 1) * (1 - smooth(p[..., 2] - 0.4 * a, -18, 10)))
        c = mix(c, ruffc, 0.85 * fade)
        # 写真に写らない後頭部・喉
        x, f, z = p[..., 0], p[..., 1], p[..., 2]
        nn = noise(p / 22 + 3, 6)
        # 頭頂は額の色を引き継ぎ、濃い縞が後ろへ流れる。後ろへ行くほど襟巻きの灰茶へ
        line = 0.72 * smooth(np.sin((x + 2.4 * nn) / 1.45 + 1.5), -0.1, 0.9) * (1 - smooth(np.abs(x), 22, 32))
        rest = np.broadcast_to(self.brow, p.shape) * (1 - 0.62 * line * smooth(z, 8, 22))[..., None]
        rest = mix(rest, mix(SILVER, CHAR, np.clip(0.25 + 0.4 * nn, 0, 1)), np.maximum(smooth(-f, 48, 72), fade))
        rest = mix(rest, WHITE, (1 - smooth(z + 0.85 * np.maximum(np.abs(x) - 8, 0) + 3 * nn, -26, -14)) * smooth(f, -46, -26))
        c = mix(rest, np.clip(c, 0, 1), smooth(w, 0.02, 0.35))
        # 顎の裏は白。写真では影になって灰色に写り、口を開けると髭のように見えてしまう
        under = smooth(-z, 34, 41) * smooth(f, -40, -24) * (1 - smooth(a, 24, 38))
        c = mix(c, mix(WHITE * 0.95, CREAM, 0.18), 0.88 * under)
        return np.clip(c, 0, 1)
