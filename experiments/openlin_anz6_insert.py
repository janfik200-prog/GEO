"""ANZ6, шаг 1 — врезки по физике освещения (без обучения): ложбина/гребень/уступ видны на снимке как тень и свет.

Что не так у прежних врезок (openlin_syn_insert): виды рельефа («ложбина», «гребень», «уступ») врезаются только в
ЦМР — на снимке их нет вовсе; виды снимка — гладкие полосы яркости без связи с освещением. На настоящем зимнем снимке
при низком солнце (азимут ~175–190°, высота 7–12°, openlin_winter) микрорельеф виден как пара «тень + свет» по стенкам;
линия вдоль направления на солнце тенью не выражается.

Новая врезка рельефа: микрорельеф z(t) поперёк линии (ложбина — гауссова канава, гребень — вал, уступ — ступень
tanh) → вклад в снимок ΔI ∝ −∂z/∂t · (n·s), где n — нормаль линии, s — горизонтальное направление на солнце
(медиана азимутов сцен композита листа). Контраст amp — для линии поперёк солнца; при другом угле — amp·(n·s).
В ЦМР врезка идёт, только если ширина ≥ 30 м (шаг GLO-30); уже — только снимок (рельеф её не видит).
Геометрия (длина, прямизна, контраст, разброс вдоль, разрывы) — та же, что у прежних врезок (числа SYN1).
Запуск (картинка для глаза): python -m experiments.openlin_anz6_insert
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from experiments import openlin_syn_insert as S

DEM_RES_M = 30.0                    # шаг GLO-30: уже — рельеф не видит
THIN_W_M = (10.0, 20.0)             # тонкие: 1 и 2 клетки снимка 10 м (предел разрешения)


def sun_dir(azimuth_deg: float) -> np.ndarray:
    """Горизонтальное направление на солнце в (строка, столбец): север = −строка, восток = +столбец."""
    a = np.radians(azimuth_deg)
    return np.array([-np.cos(a), np.sin(a)])


BEND_MIN6 = 0.98                    # почти прямые: Артур 30.11 выбрал ряд 4 картинки (хорда/дуга 0.98–1)
WIG_SD_M = 30.0                     # извилистость: σ бокового смещения = половина допуска ветки 60 м (след в полосе метки)
WIG_CORR_M = 200.0                  # длина корреляции смещения = короткая L сети (200 м)
GAP_N = (0, 3)                      # разрывов на врезку: 0–3 равновероятно
GAP_M = (20.0, 200.0)               # длина разрыва, равномерно: от 2 клеток 10 м до короткой L сети


def _wiggle(ins, res_m):
    """Гладкое боковое смещение δ(s) (м) вдоль пролёта: σ WIG_SD_M, корреляция WIG_CORR_M; (s, δ) для интерполяции."""
    from scipy.ndimage import gaussian_filter1d
    h = ins["span_m"] / 2
    s = np.arange(-h - 3 * WIG_CORR_M, h + 3 * WIG_CORR_M + res_m, res_m)
    z = gaussian_filter1d(np.random.default_rng(ins["wig_seed"]).normal(size=s.size), WIG_CORR_M / res_m, mode="reflect")
    on = np.abs(s) <= h
    z = (z - z[on].mean()) / (z[on].std() or 1.0)
    return s, WIG_SD_M * z


def insertion6(kind, center, az_deg, length_m, amp, rng, width_m):
    """Врезка ANZ6: почти прямая (хорда/дуга BEND_MIN6–1), с извилистостью и 0–3 разрывами; куски следа — без разрывов."""
    ins = S.insertion(kind, center, az_deg, length_m, amp, rng, bend=float(rng.uniform(BEND_MIN6, 1.0)),
                      curv_sign=float(rng.choice((-1.0, 1.0))), width_m=width_m)
    ins["wig_seed"] = int(rng.integers(2 ** 31))
    if kind == "смешанная":                              # требование регистратора п. 2: часть снимка — ширины снимка
        for q in ins["parts"]:
            if q["kind"] in S.IMG_KINDS:
                q["width_m"] = float(rng.choice(S.IMG_SIG_M))
    L = ins["span_m"]
    k = int(rng.integers(GAP_N[0], GAP_N[1] + 1))
    gaps = []
    for _ in range(k):
        g = float(rng.uniform(*GAP_M))
        if L < 4 * g:                                    # короткая линия: разрыв не ставится (куски ≥ g по краям)
            continue
        c = float(rng.uniform(-L / 2 + g, L / 2 - g))
        if all(c + g / 2 < a or c - g / 2 > b for a, b in gaps):
            gaps.append((c - g / 2, c + g / 2))
    gaps.sort()
    pieces, s0 = [], -L / 2
    for a, b in gaps:
        pieces.append((s0, a)); s0 = b
    pieces.append((s0, L / 2))
    ins["gaps"], ins["pieces"] = gaps, pieces
    return ins


def gap_mult(ins, s, res_m):
    """Множитель разрывов (требование регистратора п. 1): внутри разрыва линейный спад от 1 на краю до 0 на глубине
    одной клетки (res_m), независимо от ширины линии — разрыв ≥ 20 м гасит сигнал в середине полностью."""
    m = np.ones_like(s, dtype="float64")
    for a, b in ins.get("gaps", []):
        d = np.maximum(np.minimum(s - a, b - s), 0.0)
        m = m * np.clip(1.0 - d / res_m, 0.0, 1.0)
    return m


def trace6(ins, res_m, step_frac=0.25):
    """Точки следа (строка, столбец) по кускам — с извилистостью, без разрывов (для меток «линия»)."""
    u, n = S._frame(ins["az_deg"])
    k = ins["curv"]
    sw, dw = _wiggle(ins, res_m)
    out = []
    for a, b in ins["pieces"]:
        s = np.arange(a, b + res_m * step_frac / 2, res_m * step_frac)
        base = S.curve_points(ins, s, res_m)
        ns = n[None, :] * np.cos(k * s)[:, None] - u[None, :] * np.sin(k * s)[:, None]
        out.append(base + ns * np.interp(s, sw, dw)[:, None] / res_m)
    return np.concatenate(out)


def dirs6(ins, cells, res_m):
    """Местное направление врезки ANZ6 в ячейках следа — касательная следа с извилистостью (разность соседних точек
    trace6 внутри куска), в соглашении S1._dir_of."""
    from scipy.spatial import cKDTree
    from experiments.openlin_syn1 import _dir_of
    cells = np.asarray(cells, float).reshape(-1, 2)
    if not len(cells):
        return np.zeros(0)
    pts, tan = [], []
    for a, b in ins["pieces"]:
        one = dict(ins, pieces=[(a, b)])
        p = trace6(one, res_m)
        if len(p) < 2:
            continue
        t = np.gradient(p, axis=0)
        pts.append(p); tan.append(t)
    P, T = np.concatenate(pts), np.concatenate(tan)
    _d, j = cKDTree(P).query(cells)
    return _dir_of(T[j])


def truth6(ins, shape, valid, res_m):
    p = np.unique(np.rint(trace6(ins, res_m)).astype(int), axis=0)
    ok = (p[:, 0] >= 0) & (p[:, 0] < shape[0]) & (p[:, 1] >= 0) & (p[:, 1] < shape[1])
    p = p[ok]
    return p[np.asarray(valid, bool)[p[:, 0], p[:, 1]]]


def shade_field(ins: dict, part: dict, r0, c0, shape, res_m, sun_az):
    """Вклад врезки рельефа в снимок (в σ): −∂z/∂t·(n·s), пик |∂z/∂t| = 1 при n·s = 1.
    У врезки ANZ6 (есть wig_seed) — смещение поперёк δ(s) и гашение в разрывах."""
    s, t = S._coords(ins, r0, c0, shape, res_m)
    if "wig_seed" in ins:
        sw, dw = _wiggle(ins, res_m)
        t = t - np.interp(s, sw, dw)
    _u, n = S._frame(ins["az_deg"])
    ns = float(n @ sun_dir(sun_az))
    w = max(part["width_m"] / 2.0, res_m / 2.0)
    kind = part["kind"]
    if kind in ("ложбина", "гребень"):
        sign = -1.0 if kind == "ложбина" else 1.0
        dz = sign * (-t / w) * np.exp(0.5 - 0.5 * (t / w) ** 2)       # производная гаусса, пик 1
    else:                                                              # уступ: z = 0.5·tanh(t/w)
        dz = 1.0 / np.cosh(t / w) ** 2
    over = np.maximum(np.maximum(part["s0"] - s, s - part["s1"]), 0.0)
    taper = np.exp(-0.5 * (over / max(part["width_m"], res_m)) ** 2)
    sa, ma = S._along(ins, res_m)
    mult = np.interp(np.clip(s, part["s0"], part["s1"]), sa, ma)
    taper = taper * gap_mult(ins, s, res_m)
    return -dz * ns * ins["amp"] * taper * mult


def add_shade(x, ins, sigma, res_m, sun_az):
    """Врезать в снимок x на месте (окно и детренд — как S._add)."""
    from scipy.ndimage import gaussian_filter
    parts = [q for q in ins["parts"] if q["kind"] in S.DEM_KINDS]
    if not parts:
        return
    sd = S.DETREND_M / res_m / 2.0
    p = S.trace_points(ins, res_m)
    pad = int(3 * sd + 4 * max(q["width_m"] for q in parts) / res_m) + 2
    r0, c0 = max(int(p[:, 0].min()) - pad, 0), max(int(p[:, 1].min()) - pad, 0)
    r1, c1 = min(int(p[:, 0].max()) + pad + 1, x.shape[0]), min(int(p[:, 1].max()) + pad + 1, x.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    f = np.zeros((r1 - r0, c1 - c0))
    for q in parts:
        f += shade_field(ins, q, r0, c0, f.shape, res_m, sun_az)
    f *= sigma
    x[r0:r1, c0:c1] += f - gaussian_filter(f, sd, mode="nearest")


def band_field(ins: dict, part: dict, r0, c0, shape, res_m):
    """Поле полосы/ступени (в σ) как S._part_field, но со смещением δ(s) и разрывами ANZ6."""
    s, t = S._coords(ins, r0, c0, shape, res_m)
    sw, dw = _wiggle(ins, res_m)
    t = t - np.interp(s, sw, dw)
    prof, sign = S.PROFILE[part["kind"]]
    w = part["width_m"]
    half_w = max(w / 2.0, res_m / 2.0)
    if prof == "scarp":
        from scipy.special import erf
        sd_m = S.DETREND_M / 2.0
        cross = 0.5 * np.tanh(t / half_w) - 0.5 * erf(t / (np.sqrt(2.0) * sd_m))
    else:
        cross = np.exp(-0.5 * (t / half_w) ** 2)
    over = np.maximum(np.maximum(part["s0"] - s, s - part["s1"]), 0.0)
    taper = np.exp(-0.5 * (over / max(w, res_m)) ** 2)
    taper = taper * gap_mult(ins, s, res_m)
    sa, ma = S._along(ins, res_m)
    mult = np.interp(np.clip(s, part["s0"], part["s1"]), sa, ma)
    return sign * ins["amp"] * cross * taper * mult


def _add_field(x, ins, parts, sigma, res_m, fn):
    """Окно и детренд как S._add; fn(ins, part, r0, c0, shape) → поле в σ."""
    from scipy.ndimage import gaussian_filter
    if not parts:
        return
    sd = S.DETREND_M / res_m / 2.0
    p = S.trace_points(ins, res_m)
    n_sd = 6 if any(S.PROFILE[q["kind"]][0] == "scarp" for q in parts) else 3
    pad = int(n_sd * sd + 4 * max(q["width_m"] for q in parts) / res_m + 3 * WIG_SD_M / res_m) + 2
    r0, c0 = max(int(np.floor(p[:, 0].min())) - pad, 0), max(int(np.floor(p[:, 1].min())) - pad, 0)
    r1 = min(int(np.ceil(p[:, 0].max())) + pad + 1, x.shape[0])
    c1 = min(int(np.ceil(p[:, 1].max())) + pad + 1, x.shape[1])
    if r1 <= r0 or c1 <= c0:
        return
    f = np.zeros((r1 - r0, c1 - c0))
    for q in parts:
        f += fn(ins, q, r0, c0, f.shape)
    f *= sigma
    x[r0:r1, c0:c1] += f - gaussian_filter(f, sd, mode="nearest")


KINDS6 = S.IMG_KINDS + S.DEM_KINDS + ("смешанная",)   # «составная» не нужна: разрывы есть у каждой врезки ANZ6
DEM_W6 = THIN_W_M + tuple(float(w) for w in S.DEM_SIG_M)   # рельеф: тонкие 10/20 м (только тень) + прежние 60/120/240 м
SUN_AZ = {}                                            # лист → азимут солнца; заполняет прогон ANZ6 до врезок


def make_plan6(shape, valid, res_m, rng, n, sun_az=None):
    """Как S.make_plan: n предложений, центр в valid, разнос SEP_M; геометрия — insertion6 (почти прямые, извилистость,
    разрывы); виды KINDS6; ширины: снимок — S.IMG_SIG_M (в прогоне ANZ4 — 10/40/80/160), рельеф — DEM_W6."""
    from scipy.spatial import cKDTree
    valid = np.asarray(valid, bool)
    plan, acc, tree = [], np.zeros((0, 2)), None
    for _ in range(int(n)):
        kind = str(rng.choice(KINDS6))
        center = (rng.uniform(0, shape[0]), rng.uniform(0, shape[1]))
        if kind in S.DEM_KINDS or kind == "смешанная":
            w = float(rng.choice(DEM_W6))
        else:
            w = float(rng.choice(S.IMG_SIG_M))
        ins = insertion6(kind, center, rng.uniform(0.0, 360.0), S._logu(rng, *S.LEN_M), S._logu(rng, *S.AMP_SIG), rng, w)
        if not valid[int(center[0]), int(center[1])]:
            continue
        p = S.trace_points(ins, res_m)
        if tree is not None and tree.query(p)[0].min() * res_m < S.SEP_M:
            continue
        plan.append(ins)
        acc = np.vstack([acc, p])
        tree = cKDTree(acc)
    return plan


def apply_plan6(img, dem, alos, plan, sig_img, sig_dem, res_m, valid=None, sun_az=None):
    """Врезки ANZ6 (есть wig_seed): виды снимка — полоса в img; виды рельефа — тень и свет в img (σ снимка) всегда и
    в dem/alos (σ рельефа), если ширина ≥ DEM_RES_M. Штрихи зон (без wig_seed) — прежним S._add."""
    if sun_az is None:
        raise ValueError("нужен азимут солнца листа")
    img2, dem2, alos2 = (np.array(a, dtype="float64") for a in (img, dem, alos))
    if valid is None:
        valid = np.isfinite(img2) & np.isfinite(dem2) & np.isfinite(alos2)
    d_dem = np.zeros(dem2.shape)
    truth = []
    for ins in plan:
        if "wig_seed" not in ins:
            S._add(img2, ins, [q for q in ins["parts"] if q["kind"] in S.IMG_KINDS], sig_img, res_m)
            S._add(d_dem, ins, [q for q in ins["parts"] if q["kind"] in S.DEM_KINDS], sig_dem, res_m)
            truth.append(S.truth_cells(ins, img2.shape, valid, res_m))
            continue
        ip = [q for q in ins["parts"] if q["kind"] in S.IMG_KINDS]
        dp = [q for q in ins["parts"] if q["kind"] in S.DEM_KINDS]
        _add_field(img2, ins, ip, sig_img, res_m, lambda i, q, r0, c0, sh: band_field(i, q, r0, c0, sh, res_m))
        _add_field(img2, ins, dp, sig_img, res_m,
                   lambda i, q, r0, c0, sh: shade_field(i, q, r0, c0, sh, res_m, sun_az))
        _add_field(d_dem, ins, [q for q in dp if q["width_m"] >= DEM_RES_M], sig_dem, res_m,
                   lambda i, q, r0, c0, sh: band_field(i, q, r0, c0, sh, res_m))
        truth.append(truth6(ins, img2.shape, valid, res_m))
    return img2, dem2 + d_dem, alos2 + d_dem, truth


def _geologist_boxes(meta, res):
    import json
    info = json.loads(Path("outputs/разметка_анабар_8окон/окна.json").read_text(encoding="utf-8"))["окна"]
    return [((meta["y_top"] - o["y_max"]) / res, (o["x_min"] - meta["x0"]) / res,
             (meta["y_top"] - o["y_min"]) / res, (o["x_max"] - meta["x0"]) / res) for o in info]


def demo():
    """Картинка для глаза Артура: настоящие куски снимка Анабара 10 м (вне 8 окон геолога) рядом с прежними врезками
    и новыми (тень и свет) — дугой (прежняя прямизна SYN1) и почти прямыми."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.detection_limit import robust_sigma
    out = Path("outputs/fam/anz6_insert")
    out.mkdir(parents=True, exist_ok=True)
    z = np.load("datacache/s2_lowsun/composite/winter_anabar_10m_лист_родн.npz", allow_pickle=True)
    img = z["shade"].astype("float64")
    meta = {"x0": float(z["x0"]), "y_top": float(z["y_top"])}
    sun_az = float(np.median(z["azimuth"]))
    res = 10.0
    boxes = _geologist_boxes(meta, res)
    valid = np.isfinite(img)
    sig = robust_sigma(img[valid])
    rng = np.random.default_rng(6101)
    P = 250
    H, W = img.shape

    def crop():
        while True:
            r, c = int(rng.integers(0, H - P)), int(rng.integers(0, W - P))
            if any(not (r + P <= a0 or a1 <= r or c + P <= b0 or b1 <= c) for a0, b0, a1, b1 in boxes):
                continue
            b = img[r:r + P, c:c + P]
            if np.isfinite(b).all():
                return b.copy()

    rows = [("настоящий снимок Анабара, 10 м (случайные куски вне окон геолога)", [crop() for _ in range(5)])]
    old = []
    for kind in ("тёмная", "светлая", "тёмная", "светлая", "тёмная"):
        b = crop()
        ins = S.insertion(kind, (P / 2, P / 2), float(rng.uniform(0, 360)), 1800.0, 2.0, rng,
                          bend=float(rng.uniform(S.STRAIGHT_MIN, 1.0)), width_m=float(rng.choice((10.0, 20.0, 40.0))))
        S._add(b, ins, ins["parts"], sig, res)
        old.append(b)
    rows.append(("прежние врезки снимка: полоса яркости 2σ, дуга", old))
    spec = (("ложбина", 10.0, 80.0), ("ложбина", 20.0, 55.0), ("уступ", 10.0, 110.0), ("гребень", 20.0, 130.0),
            ("ложбина", 40.0, 30.0), ("уступ", 20.0, 70.0), ("ложбина", 10.0, 120.0), ("гребень", 10.0, 95.0),
            ("ложбина", 20.0, 100.0), ("уступ", 40.0, 45.0))
    marks = []
    for r_ in range(2):
        items = []
        for kind, wdt, az in spec[5 * r_:5 * r_ + 5]:
            b = crop()
            ins = insertion6(kind, (P / 2, P / 2), az, 1800.0, 2.0, rng, wdt)
            add_shade(b, ins, sig, res, sun_az)
            items.append((b, f"{kind} {wdt:.0f} м, азимут {az:.0f}°, разрывов {len(ins['gaps'])}"))
            if r_ == 0:
                marks.append((b, trace6(ins, res), f"метка «линия» (красное) — {kind} {wdt:.0f} м"))
        rows.append((f"новые врезки: тень и свет, почти прямые, извилистость, разрывы; солнце {sun_az:.0f}°, 2σ", items))
    rows.append(("те же врезки первого ряда с меткой следа (проверка, что метка идёт по линии)", marks))
    fig, axs = plt.subplots(len(rows), 5, figsize=(25, 5.6 * len(rows)))
    for i, (title, items) in enumerate(rows):
        for j, it in enumerate(items):
            tr = None
            if isinstance(it, tuple) and len(it) == 3:
                b, tr, sub = it
            else:
                b, sub = (it if isinstance(it, tuple) else (it, ""))
            lo, hi = np.nanpercentile(b, [2, 98])
            axs[i, j].imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=(0, 2.5, 2.5, 0))
            if tr is not None:
                axs[i, j].plot(tr[:, 1] * res / 1000, tr[:, 0] * res / 1000, ",", color="red", alpha=0.6)
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            axs[i, j].set_title((title if j == 0 else "") + "\n" + sub, fontsize=11, loc="left")
    fig.suptitle("Куски 2,5 × 2,5 км. Врезка — по центру, длина 1,8 км. Похожи ли новые врезки на настоящие тонкие линии?",
                 fontsize=14)
    fig.tight_layout()
    p = out / "врезки_сравнение_анабар.png"
    fig.savefig(p, dpi=70)
    plt.close(fig)
    print(p, "солнце", sun_az, "σ", sig)


if __name__ == "__main__":
    demo()
