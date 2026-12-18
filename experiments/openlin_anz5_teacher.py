"""ANZ5, шаг 1 — выбор фона учителя: отличима ли подделка от настоящего снимка (без обучения сети).

Объявление: audit/ANZ5_DECLARATION.md (часть 1). Шаг 20 м, листы обучения fam_r1..fam_r3, anabar; Утсйоки не трогается.
Входы сети — 16 карт ANZ3 + 4 карты Собеля (решение Артура 27.11: Собель во вход сети).
Генераторы фона (все — общие для [снимок, GLO-30, ALOS], чтобы сохранить взаимную связь полей):
  phase      — нынешняя фазовая подделка (SYN1.joint_fake), база сравнения;
  iaaft      — фазовая подделка + возврат распределения значений каждого поля (5 итераций IAAFT);
  vor200     — мозаика Вороного из сдвинутых кусков того же листа, клетки ~200 м, швы сглажены на 60 м;
  vor1000    — то же, клетки ~1000 м.
Мера — тест двух выборок: классификатор (градиентный бустинг) отличает участки 1 км подделки от участков снимка по
описателям всех 20 карт; AUC при проверке «лист вне обучения» (4 листа по очереди).
Запуск: python -m experiments.openlin_anz5_teacher [--crop N] [--workers K]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from experiments import openlin_anz1 as A1
from experiments import openlin_anz3 as A3
from experiments import openlin_syn1 as S1

OUT_DIR = Path("outputs/fam/anz5_teacher")
SITES = S1.SITES[:4]
assert "utsjoki" not in SITES
RES = A1.RES_IN                                    # 20 м
GENS = ("phase", "quilt")              # пробы 27.11 на кусках: iaaft 0.992, vor200 1.000, vor1000 0.923 (прямые швы) — отброшены
VOR_M = {"vor200": A3.LINE_L_M[0], "vor1000": A3.LINE_L_M[1]}   # размеры клеток = длины L сети ANZ3 (200, 1000 м)
FEATHER_M = A1.CONF_TOL_M                          # 60 м — сглаживание швов (допуск ветки)
IAAFT_ITERS = 5
PATCH_M = A3.LINE_L_M[1]                           # участок теста = поле зрения сети ~1 км
N_PATCH = 1500                                     # участков на лист и вид
SEED_GEN = 5100                                    # зерно генератора листа i: 5100 + i
SEED_PATCH = 5200


# ---------------------------------------------------------------- карты Собеля (вход сети ANZ5)
def sobel_maps(img, alos_raw, valid):
    """4 карты: |∇| снимка по Собелю, направление перепада снимка как cos 2θ и sin 2θ (с весом силы), |∇| ALOS."""
    x = np.where(valid, img, np.nanmedian(img[valid])).astype("float64")
    gx, gy = ndi.sobel(x, axis=1), ndi.sobel(x, axis=0)
    mag = np.hypot(gx, gy)
    th2 = 2.0 * np.arctan2(gy, gx)
    w = mag / (np.median(mag[valid]) + 1e-12)
    a = np.where(np.isfinite(alos_raw), alos_raw, np.nanmedian(alos_raw)).astype("float64")
    ma = np.hypot(ndi.sobel(a, axis=1), ndi.sobel(a, axis=0))
    maps = [mag, np.cos(th2) * w, np.sin(th2) * w, ma]
    return np.stack([A1._rank_normal(m, valid) for m in maps])


_feature_stack3 = A3.feature_stack3                 # исходная функция ANZ3 (ANZ5 подменяет A3.feature_stack3 на features5)


def features5(img, dem, alos_raw, valid):
    return np.concatenate([_feature_stack3(img, dem, alos_raw, valid), sobel_maps(img, alos_raw, valid)])


# ---------------------------------------------------------------- генераторы фона
def _fill(a, valid):
    a = np.asarray(a, "float64")
    med = float(np.nanmedian(a[valid & np.isfinite(a)]))
    return np.where(valid & np.isfinite(a), a, med)


def gen_iaaft(img, dem, alos_raw, valid, seed):
    miss = ~np.isfinite(alos_raw)
    fields = [_fill(img, valid), _fill(dem, valid), _fill(alos_raw, valid)]
    amps = [np.abs(np.fft.rfft2(f)) for f in fields]
    sorted_vals = [np.sort(f[valid]) for f in fields]
    rng = np.random.default_rng(seed)
    ph = rng.uniform(-np.pi, np.pi, amps[0].shape); ph[0, 0] = 0.0
    ys = [np.fft.irfft2(A * np.exp(1j * ph), s=f.shape) for A, f in zip(amps, fields)]
    for _ in range(IAAFT_ITERS):
        out = []
        for y, A, sv in zip(ys, amps, sorted_vals):
            r = np.empty(valid.sum(), "int64")
            r[np.argsort(y[valid], kind="stable")] = np.arange(valid.sum())
            z = y.copy(); z[valid] = sv[r]                      # возврат распределения значений
            F = np.fft.rfft2(z)
            out.append(np.fft.irfft2(A * np.exp(1j * np.angle(F)), s=z.shape))   # возврат спектра
        ys = out
    res = []
    for y, sv in zip(ys, sorted_vals):                          # последний шаг — распределение точно
        r = np.empty(valid.sum(), "int64")
        r[np.argsort(y[valid], kind="stable")] = np.arange(valid.sum())
        z = y.copy(); z[valid] = sv[r]
        res.append(z)
    res[2] = res[2].astype("float64"); res[2][miss] = np.nan
    return res[0].astype("float32"), res[1].astype("float32"), res[2]


def gen_voronoi(img, dem, alos_raw, valid, seed, cell_m):
    """Мозаика: точки Пуассона со средним расстоянием cell_m; каждая клетка Вороного — кусок того же листа со случайным
    сдвигом (без поворота: подсветка снимка не должна менять сторону); швы — взвешенное смешение на FEATHER_M."""
    rng = np.random.default_rng(seed)
    H, W = valid.shape
    fields = [_fill(img, valid), _fill(dem, valid), _fill(alos_raw, valid)]
    miss = ~np.isfinite(alos_raw)
    n = max(int(H * W * (RES / cell_m) ** 2), 4)
    pts = np.column_stack([rng.uniform(0, H, n), rng.uniform(0, W, n)])
    # сдвиг источника для каждой клетки: равномерно по листу, так чтобы кусок попадал в годные клетки чаще
    shifts = np.column_stack([rng.integers(-H // 2, H // 2, n), rng.integers(-W // 2, W // 2, n)])
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    rr, cc = np.mgrid[0:H, 0:W]
    q = np.column_stack([rr.ravel(), cc.ravel()]).astype("float64")
    d, idx = tree.query(q, k=2)
    d = d.reshape(H, W, 2) * RES; idx = idx.reshape(H, W, 2)
    # вес второй клетки: 0 в глубине, 0.5 на шве; ширина зоны смешения FEATHER_M
    gap = (d[..., 1] - d[..., 0]) / 2.0
    w2 = np.clip(0.5 - gap / FEATHER_M, 0.0, 0.5)
    out = []
    for f in fields:
        acc = np.zeros((H, W), "float64")
        for k, w in ((0, 1.0 - w2), (1, w2)):
            sr = (rr + shifts[idx[..., k], 0]) % H
            sc = (cc + shifts[idx[..., k], 1]) % W
            acc += w * f[sr, sc]
        out.append(acc)
    out[2][miss] = np.nan
    return out[0].astype("float32"), out[1].astype("float32"), out[2]


QUILT_P_M = A3.LINE_L_M[1]                         # кусок 1000 м — поле зрения сети
QUILT_O_M = A3.LINE_L_M[0]                         # перекрытие 200 м — короткая длина L сети
QUILT_K = 64                                       # кандидатов на место
QUILT_TOL = 0.1                                    # выбор случайно среди кандидатов с ошибкой ≤ (1 + 0.1)·минимум (Efros–Freeman)


def _seam(err):
    """Путь наименьшей суммы сверху вниз по err (P×O): маска «левая часть» (True — оставить старое)."""
    P, O = err.shape
    E = err.copy()
    back = np.zeros((P, O), "int64")
    for i in range(1, P):
        prev = np.stack([np.r_[np.inf, E[i - 1, :-1]], E[i - 1], np.r_[E[i - 1, 1:], np.inf]])
        k = prev.argmin(0)
        E[i] += prev[k, np.arange(O)]
        back[i] = np.arange(O) + k - 1
    j = int(E[-1].argmin())
    keep = np.zeros((P, O), bool)
    for i in range(P - 1, -1, -1):
        keep[i, :j] = True
        j = back[i, j]
    return keep


def gen_quilt(img, dem, alos_raw, valid, seed):
    """Лоскутное шитьё (Efros & Freeman 2001) общее для [снимок, GLO-30, ALOS]: куски того же листа без поворота,
    ошибка перекрытия по трём полям (каждое нормировано на свой разброс), шов — по пути наименьшей ошибки."""
    rng = np.random.default_rng(seed)
    H, W = valid.shape
    P, O = int(QUILT_P_M / RES), int(QUILT_O_M / RES)
    st = P - O
    miss = ~np.isfinite(alos_raw)
    F = np.stack([(lambda f: (f - f[valid].mean()) / (f[valid].std() or 1.0))(_fill(a, valid))
                  for a in (img, dem, alos_raw)])
    raw = np.stack([_fill(a, valid) for a in (img, dem, alos_raw)])
    vf = ndi.uniform_filter(valid.astype("float32"), P, mode="constant")
    src = np.argwhere(vf[P // 2:H - P // 2 + 1, P // 2:W - P // 2 + 1] > 0.999)   # верхние левые углы годных кусков
    Hp, Wp = st * int(np.ceil((H - O) / st)) + O, st * int(np.ceil((W - O) / st)) + O
    out = np.zeros((3, Hp, Wp)); outn = np.zeros((3, Hp, Wp))
    for r in range(0, Hp - O, st):
        for c in range(0, Wp - O, st):
            cand = src[rng.choice(len(src), QUILT_K, replace=False)]
            if r == 0 and c == 0:
                pick = cand[0]
            else:
                err = np.zeros(QUILT_K)
                for k, (a, b) in enumerate(cand):
                    blk = F[:, a:a + P, b:b + P]
                    if c > 0:
                        err[k] += ((blk[:, :, :O] - outn[:, r:r + P, c:c + O]) ** 2).sum()
                    if r > 0:
                        err[k] += ((blk[:, :O, :] - outn[:, r:r + O, c:c + P]) ** 2).sum()
                ok = np.flatnonzero(err <= err.min() * (1 + QUILT_TOL))
                pick = cand[rng.choice(ok)]
            a, b = pick
            blk, blkr = F[:, a:a + P, b:b + P], raw[:, a:a + P, b:b + P]
            new = np.ones((P, P), bool)
            if c > 0:
                e = ((blk[:, :, :O] - outn[:, r:r + P, c:c + O]) ** 2).sum(0)
                new[:, :O] &= ~_seam(e)
            if r > 0:
                e = ((blk[:, :O, :] - outn[:, r:r + O, c:c + P]) ** 2).sum(0)
                new[:O, :] &= ~_seam(e.T).T
            outn[:, r:r + P, c:c + P] = np.where(new, blk, outn[:, r:r + P, c:c + P])
            out[:, r:r + P, c:c + P] = np.where(new, blkr, out[:, r:r + P, c:c + P])
    out = out[:, :H, :W]
    a = out[2].astype("float64"); a[miss] = np.nan
    return out[0].astype("float32"), out[1].astype("float32"), a


def make_fake(gen, img, dem, alos_raw, valid, seed):
    if gen == "phase":
        return S1.joint_fake(img, dem, alos_raw, valid, seed)
    if gen == "iaaft":
        return gen_iaaft(img, dem, alos_raw, valid, seed)
    if gen == "quilt":
        return gen_quilt(img, dem, alos_raw, valid, seed)
    return gen_voronoi(img, dem, alos_raw, valid, seed, VOR_M[gen])


# ---------------------------------------------------------------- описатели участков
def patch_desc(X, valid, seed):
    p = int(PATCH_M / RES)
    H, W = valid.shape
    rng = np.random.default_rng(seed)
    vfrac = ndi.uniform_filter(valid.astype("float32"), p)
    ok = np.argwhere(vfrac[p // 2:H - p // 2, p // 2:W - p // 2] > 0.999)
    pick = ok[rng.choice(len(ok), min(N_PATCH, len(ok)), replace=False)]
    D = []
    for r, c in pick:
        b = X[:, r:r + p, c:c + p].reshape(X.shape[0], -1)
        q = np.percentile(b, [5, 50, 95], axis=1)
        lap = np.abs(np.diff(X[:, r:r + p, c:c + p], axis=1)).mean(axis=(1, 2))   # резкость: средний скачок соседей
        D.append(np.concatenate([b.mean(1), b.std(1), q[0], q[1], q[2], lap]))
    return np.asarray(D, "float32"), pick


def _job(args):
    site, gen, crop, out = args
    global OUT_DIR
    OUT_DIR = Path(out)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    A1.CROP = S1.CROP = crop
    t0 = time.time()
    i = S1.SITES.index(site)
    img, dem, raw, valid, _m = S1.load_site(site)
    if gen != "real":
        img, dem, raw = make_fake(gen, img, dem, raw, valid, SEED_GEN + i)
    X = features5(img, dem, raw, valid)
    D, pick = patch_desc(X, valid, SEED_PATCH + i * 10 + (0 if gen == "real" else 1 + GENS.index(gen)))
    tmp = OUT_DIR / "_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    np.save(tmp / f"{site}_{gen}_D.npy", D)
    if site == "anabar":                                     # для картинки: кусок снимка и |Собель| рядом
        r0, c0 = valid.shape[0] // 3, valid.shape[1] // 3
        sl = (slice(r0, r0 + 300), slice(c0, c0 + 300))
        np.savez_compressed(tmp / f"anabar_{gen}_кусок.npz", img=np.asarray(img)[sl], sob=X[-4][sl])
    return site, gen, time.time() - t0


def two_sample(log):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    tmp = OUT_DIR / "_tmp"
    res = {}
    nf = None
    for gen in GENS:
        aucs, aucs_sob = {}, {}
        for hold in SITES:
            def stack(sites):
                Xs, ys = [], []
                for s in sites:
                    r = np.load(tmp / f"{s}_real_D.npy"); f = np.load(tmp / f"{s}_{gen}_D.npy")
                    Xs += [r, f]; ys += [np.zeros(len(r)), np.ones(len(f))]
                return np.concatenate(Xs), np.concatenate(ys)
            Xtr, ytr = stack([s for s in SITES if s != hold]); Xte, yte = stack([hold])
            nf = Xtr.shape[1] // 6
            clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr, ytr)
            aucs[hold] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
            cols = [k * nf + j for k in range(6) for j in range(nf - 4, nf)]   # только 4 карты Собеля
            clf2 = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr[:, cols], ytr)
            aucs_sob[hold] = float(roc_auc_score(yte, clf2.predict_proba(Xte[:, cols])[:, 1]))
        res[gen] = {"AUC по листам": aucs, "AUC среднее": float(np.mean(list(aucs.values()))),
                    "AUC только Собель": aucs_sob, "AUC только Собель среднее": float(np.mean(list(aucs_sob.values())))}
        log(f"  {gen:8s}: AUC (все 20 карт) {res[gen]['AUC среднее']:.3f} "
            f"[{', '.join(f'{k} {v:.3f}' for k, v in aucs.items())}]; только Собель {res[gen]['AUC только Собель среднее']:.3f}")
    return res


def picture(log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tmp = OUT_DIR / "_tmp"
    kinds = ["real"] + list(GENS)
    fig, axs = plt.subplots(2, len(kinds), figsize=(5 * len(kinds), 10))
    for j, g in enumerate(kinds):
        z = np.load(tmp / f"anabar_{g}_кусок.npz")
        a = z["img"]; lo, hi = np.nanpercentile(a, [2, 98])
        axs[0, j].imshow(a, cmap="gray", vmin=lo, vmax=hi); axs[0, j].set_title({"real": "снимок"}.get(g, g))
        axs[1, j].imshow(z["sob"], cmap="magma", vmin=-2, vmax=2.5); axs[1, j].set_title("|Собель| снимка (ранги)")
        for ax in axs[:, j]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Анабар, кусок 6×6 км, шаг 20 м: снимок и подделки-кандидаты фона учителя", fontsize=14)
    fig.tight_layout(); fig.savefig(OUT_DIR / "фон_кандидаты_анабар.png", dpi=70); plt.close(fig)
    log(f"  {OUT_DIR / 'фон_кандидаты_анабар.png'}")


def main():
    import json
    import multiprocessing as mp
    from experiments.openlin_fam import log_to
    crop = int(sys.argv[sys.argv.index("--crop") + 1]) if "--crop" in sys.argv else None
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
    global OUT_DIR
    if crop:
        OUT_DIR = Path(f"outputs/fam/anz5_teacher_crop{crop}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = log_to(OUT_DIR / "_anz5_teacher.log")
    t0 = time.time()
    log(f"ANZ5 шаг 1 (фон учителя): листы {SITES}; генераторы {GENS}; клетки Вороного {VOR_M} м, швы {FEATHER_M} м; "
        f"IAAFT {IAAFT_ITERS} итераций; участок {PATCH_M} м, по {N_PATCH} на лист и вид; карт входа 16 + 4 Собеля"
        + (f"; КУСОК {crop}" if crop else ""))
    jobs = [(s, g, crop, str(OUT_DIR)) for s in SITES for g in ("real",) + GENS
            if not (OUT_DIR / "_tmp" / f"{s}_{g}_D.npy").exists()]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as p:
        for site, gen, dt in p.imap_unordered(_job, jobs):
            log(f"  {site} {gen}: {dt:.0f} с; {time.time() - t0:.0f} с")
    res = two_sample(log)
    picture(log)
    (OUT_DIR / "anz5_фон_итог.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  время {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
