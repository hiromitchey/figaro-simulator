"""毛束の絵（アルファ付き）。根元が上、毛先が下。明暗だけを持ち、毛色は頂点色で掛ける。"""
import io
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

N = 1024
# 名前: (u0, v0, u1, v1)
CELLS = {}
for i in range(4):
    CELLS[f'long{i}'] = (i / 4, 0.0, (i + 1) / 4, 0.56)
for i in range(4):
    CELLS[f'short{i}'] = (i / 4, 0.565, (i + 1) / 4, 0.885)
CELLS['hair'] = (0.0, 0.9, 1.0, 0.94)


def lock(w, h, hairs, thick, seed, gather=0.6, wave=0.05, start=0.25, short=0.45, leaf=0.35, tipn=4):
    """一房の毛。start: 生え始めのばらつき、short: 毛先のばらつき、leaf: 端の毛ほど短くする量。"""
    k = 4
    r = np.random.default_rng(seed)
    im = Image.new('L', (w * k, h * k), 0)
    lum = Image.new('L', (w * k, h * k), 150)
    d, dl = ImageDraw.Draw(im), ImageDraw.Draw(lum)
    order = r.permutation(hairs)
    tips = (np.arange(tipn) + r.uniform(0.2, 0.8, tipn)) / tipn * 1.5 - 0.75
    # 小さな房ごとの濃淡。遠目でも毛筋として残る太さにする
    tone = np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, 11), r.permutation(np.linspace(-1, 1, 11)))
    for j, i in enumerate(order):
        x0 = ((i + r.uniform(0, 1)) / hairs * 2 - 1) * 0.96
        near = tips[np.argmin(np.abs(tips - x0))]
        x1 = x0 + (near - x0) * gather * r.uniform(0.3, 1.15) + r.normal(0, 0.06)
        s0 = start * r.random() ** 1.5 * (1 - 0.5 * j / hairs)
        end = 1 - short * r.beta(1.3, 1.5) - leaf * abs(x0) ** 2.2 - 0.015
        phase, amp = r.uniform(0, 6.28), wave * r.uniform(0.3, 1.3)
        n = 30
        t = np.linspace(0, 1, n)
        g = s0 + (max(end, s0 + 0.2) - s0) * t
        x = x0 + (x1 - x0) * g**1.6 + amp * np.sin(g * 5 + phase) * g
        px = (0.5 + 0.485 * np.clip(x, -1, 1)) * w * k
        py = g * h * k
        depth = j / hairs
        lu = float(np.clip(184 + 46 * depth + 30 * tone[int((x0 + 1) / 2 * 199)] + r.normal(0, 13), 112, 255))
        for q in range(n - 1):
            body = min(1, t[q] / 0.12 + 0.35) * (1 - 0.92 * t[q] ** 1.7)
            wd = max(1, int(round(thick * k * body + 0.3 * k)))
            seg = [(px[q], py[q]), (px[q + 1], py[q + 1])]
            d.line(seg, fill=255, width=wd)
            dl.line(seg, fill=int(min(255, lu * (0.86 + 0.24 * t[q]))), width=wd)
    a = np.asarray(im.resize((w, h), Image.BOX), float) / 255
    # 毛の外の下地色が縁へ混じらないよう、毛の面積で割り戻す
    m = np.asarray(im, float) / 255
    box = lambda q: q.reshape(h, k, w, k).mean((1, 3))
    l = box(np.asarray(lum, float) / 255 * m) / np.maximum(box(m), 1e-3)
    l = np.where(a > 0.02, l, 0.8)
    edge = np.minimum(np.arange(w), np.arange(w)[::-1])[None] / 3
    return a * np.clip(edge, 0, 1), l


def atlas():
    al, lu = np.zeros((N, N)), np.full((N, N), 0.7)

    def put(name, a, l):
        u0, v0, _, _ = CELLS[name]
        y, x = int(round(v0 * N)), int(round(u0 * N))
        al[y:y + a.shape[0], x:x + a.shape[1]] = a
        lu[y:y + a.shape[0], x:x + a.shape[1]] = l

    H, h = int(0.56 * N), int(0.32 * N)
    for i, (n, th, ga, tn) in enumerate([(130, 1.5, 0.55, 6), (110, 1.5, 0.7, 5), (56, 1.35, 0.6, 5), (20, 1.3, 0.2, 7)]):
        put(f'long{i}', *lock(256, H, n, th, 11 + i, ga, 0.07, 0.22, 0.7, 0.30, tn))
    for i, (n, th) in enumerate([(60, 2.4), (52, 2.4), (42, 2.3), (15, 2.0)]):
        put(f'short{i}', *lock(256, h, n, th, 31 + i, 0.35, 0.03, 0.45, 0.45, 0.15, 6))
    y = int(0.92 * N)
    t = np.linspace(0, 1, N)
    for dy in range(-16, 17):
        al[y + dy] = np.clip(9.0 * (1 - t) ** 0.8 + 1.2 - abs(dy), 0, 1)
        lu[y + dy] = 1.0 - 0.02 * abs(dy)
    # 透明部分にも近い毛の明るさを広げ、縁の黒ずみを防ぐ
    i = ni.distance_transform_edt(al < 0.15, return_distances=False, return_indices=True)
    lu = np.where(al < 0.15, lu[tuple(i)], lu)
    # 明暗は光の量で作ってあるので、画像の約束（sRGB）へ直して書く
    lu = np.clip(lu * 1.04, 0, 1)
    lu = 1.055 * lu ** (1 / 2.4) - 0.055
    im = Image.fromarray((np.stack([lu, lu, lu, al], -1) * 255).round().astype('uint8'))
    b = io.BytesIO()
    im.save(b, 'PNG', optimize=True)
    return b.getvalue()


if __name__ == '__main__':
    im = Image.open(io.BytesIO(atlas()))
    bg = Image.new('RGBA', im.size, (60, 90, 140, 255))
    bg.alpha_composite(im)
    bg.convert('RGB').save('atlas.png')
