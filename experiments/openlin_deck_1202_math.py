"""Рисунки к формулам доклада 02.12.2026 — каждая формула со своей картинкой, посчитанной на снимке Анабара (сеть ANZ4).

Окно — сетка окон ANZ4 (не 8 окон геолога). Процессор (видеокарта — для XAI1).
    python -m experiments.openlin_deck_1202_math
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle  # noqa: E402
from scipy import ndimage as ndi                                  # noqa: E402
from scipy.special import ndtri                                   # noqa: E402

import experiments.openlin_anz4 as A4                             # noqa: E402

IMG = Path("outputs/deck_img/2026-12-02")
plt.rcParams.update({"font.size": 15, "mathtext.fontset": "cm"})
WIN = 3                                                           # окно ANZ4 №3
CROP = (150, 150, 400)                                            # кусок 4 × 4 км внутри окна: r, c, размер


def _crop_box():
    img = A4.S1.load_site("anabar")[0]
    H, W = img.shape
    i, j = (WIN - 1) // 3, (WIN - 1) % 3
    r0, c0 = int((i + 0.5) * H / 3 - 400), int((j + 0.5) * W / 3 - 400)
    a, b, n = CROP
    return img, (r0 + a, c0 + b, n)


def _show(ax, a, ttl, cmap="gray", q=(2, 98), **kw):
    lo, hi = np.nanpercentile(a, q)
    ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, extent=(0, a.shape[1] / 100, a.shape[0] / 100, 0), **kw)
    ax.set_title(ttl, fontsize=15)
    ax.set_xticks([]); ax.set_yticks([])


def ranks():
    img, (r, c, n) = _crop_box()
    v = img[np.isfinite(img)].ravel()
    rng = np.random.default_rng(0)
    v = rng.choice(v, 400000, replace=False)
    order = np.argsort(np.argsort(v))
    z = ndtri((order + 0.5) / len(v))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    axs[0].hist(v, 120, color="#5a6468"); axs[0].set_title("яркость снимка: хвосты (снег, тени)")
    axs[1].hist(z, 120, color="#c8641e"); axs[1].set_title(r"после $z=\Phi^{-1}(\mathrm{rank})$: ровно $N(0,1)$")
    for ax in axs:
        ax.set_yticks([])
    fig.tight_layout(); fig.savefig(IMG / "м_ранги.png", dpi=110); plt.close(fig)


def hessian():
    from experiments import openlin_cand1 as C1
    img, (r, c, n) = _crop_box()
    b = img[r:r + n, c:c + n].astype("float64")
    R, _th = C1.ridge_dir(b, (40, 80, 160), +1)
    X = np.load(A4.OUT / "anz4" / "_tmp_сохр" / "anabar_real_X.npy", mmap_mode="r")
    z0 = np.asarray(X[0, r:r + n, c:c + n], "float32")
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6))
    _show(axs[0], b, "снимок $I$ (4 × 4 км)")
    _show(axs[1], R, r"$R$: тёмная полоса (гессиан, $\sigma$ 40–160 м)", cmap="magma", q=(1, 99.5))
    _show(axs[2], z0, r"$\tilde R$ → ранги: местный контраст", cmap="magma", q=(1, 99.5))
    fig.tight_layout(); fig.savefig(IMG / "м_гессиан.png", dpi=110); plt.close(fig)


def oriented():
    img, (r, c, n) = _crop_box()
    b = img[r:r + n, c:c + n]
    X = np.load(A4.OUT / "anz4" / "_tmp_сохр" / "anabar_real_X.npy", mmap_mode="r")
    o2, o10 = (np.asarray(X[k, r:r + n, c:c + n], "float32") for k in (12, 13))
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.6))
    _show(axs[0], b, "лучи: среднее $\\tilde R_{10}$ вдоль отрезка длины $L$")
    cx, cy = 2.0, 2.0
    for k in range(16):
        a = np.pi * k / 16
        L = 1.0 if k != 5 else 1.0
        axs[0].plot([cx - L / 2 * np.sin(a), cx + L / 2 * np.sin(a)], [cy - L / 2 * np.cos(a), cy + L / 2 * np.cos(a)],
                    color="#ffb000" if k == 5 else "#00c8ff", lw=3 if k == 5 else 1.2)
    axs[0].text(cx, cy + 0.75, r"$\max_\theta$ — жёлтый", color="#ffb000", ha="center", fontsize=14)
    _show(axs[1], o2, r"$O_{200}$: короткие прямые", cmap="magma", q=(1, 99.5))
    _show(axs[2], o10, r"$O_{1000}$: длинные прямые", cmap="magma", q=(1, 99.5))
    fig.tight_layout(); fig.savefig(IMG / "м_направл.png", dpi=110); plt.close(fig)


def rule_geometry():
    """Выученные правила первого слоя тонкой ветви на куске: какое правило главное и его окно (эллипс) в узлах сетки."""
    import torch
    import torch.nn.functional as F
    from experiments.ext_anza.azconv import AZConv2d
    img, (r, c, n) = _crop_box()
    b = img[r:r + n, c:c + n]
    X = np.load(A4.OUT / "anz4" / "_tmp_сохр" / "anabar_real_X.npy", mmap_mode="r")
    pad = 64
    x = torch.from_numpy(np.ascontiguousarray(X[:, r - pad:r + n + pad, c - pad:c + n + pad]).astype("float32"))[None]
    x = F.pad(x, [0, (-x.shape[-1]) % 16, 0, (-x.shape[-2]) % 16])
    net = A4.load_net4(A4.OUT / "anz4" / "anz4_net.pt").cpu().eval()
    cap = {}
    for name, m in net.named_modules():
        if isinstance(m, AZConv2d) and name.startswith("fine.0"):
            m.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("x", inp[0].detach()))
            lay = m
    with torch.no_grad():
        net(x)
        xi = cap["x"]
        mu = torch.softmax(lay.gate_conv(xi), 1)[0].numpy()[:, pad:pad + n, pad:pad + n]
        th, rb, rh = torch.chunk(lay.geometry_conv(xi), 3, 1)
        th = th[0].numpy()[:, pad:pad + n, pad:pad + n]
        base = F.softplus(rb)[0].numpy()[:, pad:pad + n, pad:pad + n] + 1e-4
        hyp = F.softplus(rh).clamp_max(1.0)[0].numpy()[:, pad:pad + n, pad:pad + n]
    dom = mu.argmax(0)
    cols = np.array(["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4"])
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.6))
    _show(axs[0], b, "главное правило в клетке (6 правил — 6 цветов)")
    rgb = np.array([matplotlib.colors.to_rgb(cc) for cc in cols])[dom]
    axs[0].imshow(rgb, alpha=0.38, extent=(0, n / 100, n / 100, 0))
    _show(axs[1], b, r"окно правила $K_r$ в узлах сетки (длина и ширина ×6)")
    step = 20
    for yy in range(step // 2, n, step):
        for xx in range(step // 2, n, step):
            k = dom[yy, xx]
            su, ss = base[k, yy, xx] * np.exp(hyp[k, yy, xx]), base[k, yy, xx] * np.exp(-hyp[k, yy, xx])
            # θ — угол в осях (dx = столбец, dy = строка); на картинке строка вниз — угол со знаком минус
            ang = -np.degrees(th[k, yy, xx])
            axs[1].add_patch(Ellipse((xx / 100, yy / 100), 2 * 6 * su * 0.01, 2 * 6 * ss * 0.01, angle=ang, fill=False,
                                     ec=cols[k], lw=1.8))
    fig.tight_layout(); fig.savefig(IMG / "м_правило.png", dpi=110); plt.close(fig)


def network():
    fig, ax = plt.subplots(figsize=(15, 5.2))
    ax.set_xlim(0, 15); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#1e2b2f", lw=1.5))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=14)

    def arr(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1e2b2f"))
    box(0.2, 2.0, 2.0, 1.2, "16 карт\n$\\mathbf{z}$ (10 м)", "#eef1f1")
    box(3.2, 3.5, 4.2, 1.2, "тонкая ветвь: 3 нечётких слоя\nполе 70 м", "#cfe6f5")
    box(3.2, 0.4, 1.4, 1.2, "загрубить\n÷16", "#eef1f1")
    box(5.2, 0.4, 3.4, 1.2, "грубая ветвь: 3 слоя\nполе ≈ 1,1 км", "#cfe6f5")
    box(9.0, 0.4, 1.5, 1.2, "вернуть\n×16", "#eef1f1")
    box(9.0, 2.0, 2.3, 1.2, "слияние:\nнечёткий слой", "#fde3cc")
    box(12.0, 2.0, 2.7, 1.2, "$p(\\mathbf{x})$ — «похоже\nна линию»", "#c8641e")
    arr(2.2, 2.9, 3.2, 4.1); arr(2.2, 2.3, 3.2, 1.0); arr(4.6, 1.0, 5.2, 1.0); arr(8.6, 1.0, 9.0, 1.0)
    arr(7.4, 4.1, 9.0, 3.0); arr(9.75, 1.6, 9.9, 2.0); arr(11.3, 2.6, 12.0, 2.6)
    fig.tight_layout(); fig.savefig(IMG / "м_сеть_схема.png", dpi=110); plt.close(fig)
    # поле зрения на снимке
    img, (r, c, n) = _crop_box()
    big = img[r - 200:r + 200 + n - 200, c - 200:c + 200 + n - 200]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    _show(ax, big, "поле зрения на снимке")
    m = big.shape[0] / 100 / 2
    ax.add_patch(Rectangle((m - 0.035, m - 0.035), 0.07, 0.07, fill=False, ec="#00c8ff", lw=3))
    ax.add_patch(Rectangle((m - 0.56, m - 0.56), 1.12, 1.12, fill=False, ec="#ffb000", lw=3))
    ax.text(m, m - 0.65, "1,1 км — грубая", color="#ffb000", ha="center", fontsize=14)
    ax.text(m + 0.1, m + 0.2, "70 м", color="#00c8ff", fontsize=14)
    fig.tight_layout(); fig.savefig(IMG / "м_поле.png", dpi=110); plt.close(fig)


def threshold():
    import json
    lg = np.load(A4.OUT / "anz4" / "anz4_anabar_зоны.npz")["line_logit"]
    valid = A4.S1.load_site("anabar")[3]
    rng = np.random.default_rng(0)
    v = lg[valid].astype("float32")
    v = rng.choice(v, 2_000_000, replace=False)
    j = json.loads((A4.OUT / "anz4" / "anz4_итог.json").read_text(encoding="utf-8"))
    hi = A4.A2C.logit_of(min(j["порог"]["линия"], 1 - 1e-7))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.hist(np.clip(v, -20, 25), 200, color="#5a6468")
    ax.axvline(hi, color="#c8641e", lw=3)
    ax.text(hi + 0.4, ax.get_ylim()[1] * 0.75, f"порог $t$: logit {hi:.1f}\nправее — 2 % клеток\n4 листов обучения вместе",
            color="#c8641e",
            fontsize=15)
    ax.set_xlabel(r"$\ell(\mathbf{x})$ (logit) по клеткам листа Анабара"); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(IMG / "м_порог.png", dpi=110); plt.close(fig)


def phase_fake():
    img, (r, c, n) = _crop_box()
    b = img[r:r + n, c:c + n].astype("float64")
    b = b - b.mean()
    F = np.fft.fft2(b)
    rng = np.random.default_rng(1)
    ph = np.angle(np.fft.fft2(rng.normal(size=b.shape)))           # эрмитова случайная фаза
    f = np.real(np.fft.ifft2(np.abs(F) * np.exp(1j * ph)))

    def radial(a):
        P = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
        yy, xx = np.indices(P.shape)
        rr = np.hypot(yy - P.shape[0] / 2, xx - P.shape[1] / 2).astype(int)
        return np.bincount(rr.ravel(), P.ravel()) / np.bincount(rr.ravel())
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.4))
    _show(axs[0], b, "снимок")
    _show(axs[1], f, "фазовая подделка: те же $|\\mathcal{F}I|$, случайные фазы")
    k = np.arange(1, n // 2)
    axs[2].loglog(k / (n * 10) * 1000, radial(b)[1:n // 2], lw=3, color="#5a6468", label="снимок")
    axs[2].loglog(k / (n * 10) * 1000, radial(f)[1:n // 2], lw=1.5, ls="--", color="#c8641e", label="подделка")
    axs[2].set_xlabel("частота, 1/км"); axs[2].set_title("спектры мощности совпадают"); axs[2].legend()
    fig.tight_layout(); fig.savefig(IMG / "м_фон.png", dpi=110); plt.close(fig)


def insertion_profiles():
    t = np.linspace(-60, 60, 400)
    w = 10.0
    z = -np.exp(-t ** 2 / (2 * w ** 2))
    dz = t / w ** 2 * np.exp(-t ** 2 / (2 * w ** 2))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    axs[0].plot(t, np.exp(-t ** 2 / (2 * w ** 2)), lw=3, color="#5a6468")
    axs[0].set_title("ANZ4: полоса яркости $\\pm a\\,e^{-t^2/2w^2}$"); axs[0].set_xlabel("$t$, м поперёк линии")
    axs[1].plot(t, z, lw=3, color="#2e6aa8", label="рельеф $z(t)$")
    axs[1].plot(t, -dz / np.abs(dz).max(), lw=3, color="#c8641e", label="снимок $-\\partial z/\\partial t$")
    axs[1].axhline(0, color="#bbb", lw=1)
    axs[1].set_title("ANZ6: ложбина → тень и свет"); axs[1].set_xlabel("$t$, м поперёк линии"); axs[1].legend(fontsize=12)
    phi = np.linspace(0, 180, 200)
    axs[2].plot(phi, np.abs(np.cos(np.radians(phi))), lw=3, color="#c8641e")
    axs[2].set_title(r"контраст $\propto |\mathbf{n}\cdot\mathbf{s}_\odot|$"); axs[2].set_xlabel("угол нормали линии к солнцу, °")
    axs[2].text(90, 0.08, "вдоль солнца\nне видна", ha="center", fontsize=12)
    for ax in axs:
        ax.set_yticks([])
    fig.tight_layout(); fig.savefig(IMG / "м_линия.png", dpi=110); plt.close(fig)
    # метка: полоса 60 м и кольцо 60–127 м вокруг вставки
    from experiments import openlin_anz6_insert as I
    img, (r, c, n) = _crop_box()
    b = img[r:r + n, c:c + n].astype("float64").copy()
    rng = np.random.default_rng(5)
    ins = I.insertion6("ложбина", (n / 2, n / 2), 70.0, 2600.0, 3.0, rng, 10.0)
    from src.detection_limit import robust_sigma
    I.add_shade(b, ins, robust_sigma(b[np.isfinite(b)]), 10.0, 184.0)
    tr = I.trace6(ins, 10.0)
    m = np.zeros(b.shape, bool)
    rr, cc = np.clip(np.rint(tr).astype(int), 0, n - 1).T
    m[rr, cc] = True
    d = ndi.distance_transform_edt(~m) * 10
    lab = np.where(d <= 60, 1.0, np.where(d <= 127, 0.5, np.nan))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.4))
    _show(axs[0], b, "вставка «ложбина» 10 м, 3σ")
    _show(axs[1], b, "метка: красное — 1 (≤ 60 м), жёлтое — не учится")
    axs[1].imshow(np.where(lab == 1, 1, np.nan), cmap="autumn", alpha=0.45, extent=(0, n / 100, n / 100, 0))
    axs[1].imshow(np.where(lab == 0.5, 1, np.nan), cmap="Wistia", alpha=0.35, extent=(0, n / 100, n / 100, 0))
    fig.tight_layout(); fig.savefig(IMG / "м_метка.png", dpi=110); plt.close(fig)


def architecture():
    """Общая схема: верхний ряд — обучение (один раз), нижний — работа на листе."""
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.set_xlim(0, 16); ax.set_ylim(0, 7.2); ax.axis("off")
    ink, grey, orange, blue = "#1e2b2f", "#8a9599", "#c8641e", "#2a6f97"

    def box(x, y, w, h, t, fc, dash=False, fs=14, col=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec=grey if dash else ink,
                                    lw=1.6, ls="--" if dash else "-"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs,
                color=col or (grey if dash else ink))

    def arr(x0, y0, x1, y1, t=None, col=ink, dx=0.12):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2, color=col))
        if t:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, t, fontsize=12, color=col, va="center")
    ax.add_patch(Rectangle((0, 3.95), 16, 3.25, fc="#fbf1e6", ec="none"))
    ax.add_patch(Rectangle((0, 0), 16, 3.75, fc="#eaf3f8", ec="none"))
    ax.text(0.15, 7.0, "1. ОБУЧЕНИЕ — один раз, без ручной разметки", fontsize=15, weight="bold", color=orange,
            va="top")
    ax.text(0.15, 3.6, "2. РАБОТА — на любом листе", fontsize=15, weight="bold", color=blue, va="top")
    # обучение
    box(0.3, 4.5, 2.4, 1.6, "настоящий\nснимок\n(листы обучения)", "#ffffff")
    box(3.3, 4.5, 2.6, 1.6, "фон без линий:\nслучайные фазы\nФурье", "#fde3cc")
    box(6.5, 4.5, 2.6, 1.6, "+ «нарисованные»\nлинии: тень и свет\n(ширина, контраст)", "#fde3cc")
    box(9.7, 4.5, 2.6, 1.6, "метка:\n1 у линии,\n0 вдали", "#fde3cc")
    box(12.9, 4.5, 2.8, 1.6, "потеря\nBCE + Тверски\n→ правка весов", "#fde3cc")
    arr(2.7, 5.3, 3.3, 5.3); arr(5.9, 5.3, 6.5, 5.3); arr(9.1, 5.3, 9.7, 5.3); arr(12.3, 5.3, 12.9, 5.3)
    # работа
    box(0.3, 0.8, 2.4, 1.9, "снимок S2 10 м\n+ рельеф\nGLO-30, ALOS", "#ffffff")
    box(3.3, 0.8, 2.6, 1.9, "16 карт признаков:\nранги, гессиан,\nнаправленные", "#cfe6f5")
    box(6.5, 0.8, 3.4, 1.9, "АНФИСА\n2 ветви ×\nнечёткие правила", "#9cc9e6", fs=15)
    box(10.5, 0.8, 2.2, 1.9, "карта p\n0…1 «похоже\nна линию»", orange, col="#ffffff")
    box(13.3, 0.8, 2.4, 1.9, "порог 98 %\n→ линии (LIRA),\nследующий этап", "#ffffff", dash=True)
    arr(2.7, 1.75, 3.3, 1.75); arr(5.9, 1.75, 6.5, 1.75); arr(9.9, 1.75, 10.5, 1.75)
    arr(12.7, 1.75, 13.3, 1.75, col=grey)
    # связи между рядами
    arr(7.0, 4.5, 5.2, 2.7, "фон с линиями считается\nтеми же признаками и сетью", col=orange, dx=0.3)
    arr(14.3, 4.5, 9.6, 2.7, "выученные\nвеса правил", col=orange, dx=0.5)
    fig.tight_layout(); fig.savefig(IMG / "м_архитектура.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    import sys
    todo = (ranks, hessian, oriented, rule_geometry, network, threshold, phase_fake, insertion_profiles, architecture)
    if len(sys.argv) > 1:
        todo = [f for f in todo if f.__name__ in sys.argv[1:]]
    for fn in todo:
        fn()
        print(fn.__name__, "ok", flush=True)
