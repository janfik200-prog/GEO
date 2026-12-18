"""ANZ5 — ANZ3 (шаг 20 м) с новым учителем: Собель во входе, реалистичный фон (лоскутное шитьё), обучение nnPU.

Объявление: audit/ANZ5_DECLARATION.md. Отличия от ANZ3 — ровно три (всё прочее — код ANZ3 без правок):
  1. вход: 16 карт ANZ3 + 4 карты Собеля (openlin_anz5_teacher.sobel_maps) — решение Артура 27.11;
  2. фон обучения (подделка А): лоскутное шитьё того же листа (openlin_anz5_teacher.gen_quilt) вместо фазовой
     подделки; подделка Б (порог низа, «реакция на бесструктурный шум») — прежняя фазовая, зёрна прежние;
  3. потеря канала «линия»: nnPU (Kiryo et al. 2017) — врезки «линия», фон «неразмечено» (в нём есть настоящие
     линии), доля линий в фоне π = PI_LINE; канал «зона» — потеря ANZ3 без изменений (зоны не оцениваются, Артур 27.11).
План врезок обучения, план врезок Утсйоки (зерно 3400), ширины, корзины, порог 98 %, построение линий — как ANZ3,
поэтому (а) на Утсйоки парное с ANZ3.
Запуск: python -m experiments.openlin_anz5 --run [--crop N] [--epochs E] | --windows | --validate
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from experiments import openlin_anz1 as A1
from experiments import openlin_anz3 as A3
from experiments import openlin_anz5_teacher as T
from experiments import openlin_syn1 as S1
from experiments.openlin_fam import OUT

OUT_DIR = OUT / "anz5"
# π: доля клеток в полосе ±60 м от линий ANZ3 на листах обучения за вычетом км подделки Б
# (Σ(км снимка − км Б) = 17238 км из anz3_итог.json × 0.12 км / 26488 км² — годные клетки листов обучения × (20 м)²; объявление п. 3).
# «Доля полосы ANZ3», не оценка снизу (ответ на требования регистратора, п. 2); одно значение, не подбирается.
PI_LINE = 0.0781
NNPU_BETA, NNPU_GAMMA = 0.0, 1.0      # значения статьи Kiryo et al. 2017

_orig_joint_fake = S1.joint_fake


def joint_fake5(img, dem, alos_raw, valid, seed: int):
    """Подделка А (зёрна SEED_FAKE_A + i) — лоскутное шитьё; остальные (Б и прочие) — прежняя фазовая."""
    if S1.SEED_FAKE_A <= seed < S1.SEED_FAKE_A + len(S1.SITES):
        return T.gen_quilt(img, dem, alos_raw, valid, seed)
    return _orig_joint_fake(img, dem, alos_raw, valid, seed)


def nnpu_loss(logit, lab):
    """nnPU с логистической потерей: lab 1 — врезка (P), 0 — фон (U), −1 — не учится."""
    import torch
    import torch.nn.functional as F
    z = logit.reshape(-1); y = lab.reshape(-1)
    P, U = y == 1, y == 0
    sp = F.softplus
    Rp_pos = sp(-z[P]).mean() if P.any() else z.sum() * 0
    Rp_neg = sp(z[P]).mean() if P.any() else z.sum() * 0
    Ru_neg = sp(z[U]).mean() if U.any() else z.sum() * 0
    neg = Ru_neg - PI_LINE * Rp_neg
    risk = PI_LINE * Rp_pos + torch.clamp(neg, min=0)
    if float(neg) < -NNPU_BETA:
        return -NNPU_GAMMA * neg, risk
    return risk, risk


def train_net5(sheets, log, epochs=A1.EPOCHS):
    """Как A3.train_net3; канал «линия» — nnPU, канал «зона» — потеря ANZ3."""
    import torch
    torch.manual_seed(A1.SEED_TORCH)
    rng = np.random.default_rng(A1.SEED_TORCH)
    dev = A1.device()
    net = A3.make_net3(sheets[0][0].shape[0]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=A1.LR, weight_decay=A1.WD)
    P = A1.PATCH
    per_epoch = sum(max(1, (X.shape[1] // P) * (X.shape[2] // P)) for X, _ in sheets)
    pos = [np.argwhere((lab[0] == 1) | (lab[1] == 1)) for _, lab in sheets]
    log(f"  сеть ANZ5 (= ANZ3, вход {sheets[0][0].shape[0]} карт): устройство {dev}; участков на эпоху {per_epoch}, эпох "
        f"{epochs}; nnPU π {PI_LINE}, β {NNPU_BETA}, γ {NNPU_GAMMA}")
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        tot, n_neg, n_it, n_noP = 0.0, 0, 0, 0
        for _it in range(0, per_epoch, A1.BATCH):
            xb, yb = [], []
            for _ in range(A1.BATCH):
                k = rng.integers(len(sheets))
                X, lab = sheets[k]
                H, W = lab.shape[-2:]
                ps = min(P, H, W) // A3.POOL * A3.POOL
                if rng.random() < A1.FG_BIAS and len(pos[k]):
                    r, c = pos[k][rng.integers(len(pos[k]))]
                    r0 = int(np.clip(r - ps // 2, 0, H - ps)); c0 = int(np.clip(c - ps // 2, 0, W - ps))
                else:
                    r0 = int(rng.integers(0, H - ps + 1)); c0 = int(rng.integers(0, W - ps + 1))
                xb.append(X[:, r0:r0 + ps, c0:c0 + ps]); yb.append(lab[:, r0:r0 + ps, c0:c0 + ps])
            x = torch.from_numpy(np.stack(xb)).to(dev)
            y = torch.from_numpy(np.stack(yb).astype("int64")).to(dev)
            lg = net(x)
            l_line, risk = nnpu_loss(lg[:, :1], y[:, :1])
            n_noP += int(not bool((y[:, :1] == 1).any()))
            n_neg += int(float(risk) != float(l_line))
            loss = l_line + A1._loss(lg[:, 1:], y[:, 1:])
            if not torch.isfinite(loss):
                raise SystemExit("потеря не конечна — стоп (без пропусков шагов)")
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(risk); n_it += 1
        log(f"    эпоха {ep + 1}/{epochs}: риск nnPU «линия» {tot / max(1, n_it):.4f}; шагов с отрицательной частью "
            f"(подъём) {n_neg} из {n_it}; шагов без врезок в батче {n_noP}; {time.time() - t0:.0f} с")
    return net


def _save5(site, mp, L, polys, Z, r, meta, log):
    A1.OUT_DIR, A1.TEACHER, A1.NAME = OUT_DIR, A3.TEACHER + " + фон-лоскуты + nnPU + Собель", "ANZ5"
    A1._save(site, A3._p(mp[0]), L, polys, r["доля шума линий"], meta, log)
    np.savez_compressed(OUT_DIR / f"anz5_{site}_зоны.npz", zone_score=A3._p(mp[1]).astype("float16"), zones=Z,
                        line_logit=mp[0].astype("float16"))


def patch():
    A3.OUT_DIR = OUT_DIR
    A3.feature_stack3 = T.features5
    A3.train_net3 = train_net5
    A3._save = _save5
    S1.joint_fake = joint_fake5


# ---------------------------------------------------------------- окна (как окна ANZ4: проверка 8 окон геолога, верный контур)
MARKUP = OUT.parent / "разметка_анабар_8окон"


def _markup_boxes_cells(meta):
    info = json.loads((MARKUP / "окна.json").read_text(encoding="utf-8"))["окна"]
    R = A1.RES_IN
    return [((meta["y_top"] - o["y_max"]) / R, (o["x_min"] - meta["x0"]) / R,
             (meta["y_top"] - o["y_min"]) / R, (o["x_max"] - meta["x0"]) / R) for o in info]


def _grid(H, W, wp):
    cells = [(i, j) for i in range(3) for j in range(3)]
    return [(k + 1, int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2)) for k, (i, j) in enumerate(cells)]


def windows5(log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for site, win_km in (("utsjoki", 6), ("anabar", 8)):
        img, _d, _r, valid, meta = S1.load_site(site)
        z = np.load(OUT_DIR / f"anz1_{site}.npz")
        zz = np.load(OUT_DIR / f"anz5_{site}_зоны.npz")
        sc, L, Z = z["score"].astype("float32"), z["lines"], zz["zones"]
        zs = zz["zone_score"].astype("float32")
        dst = OUT_DIR / f"anz5_{site}"
        dst.mkdir(exist_ok=True)
        H, Wd = img.shape
        wp = int(win_km * 1000 / A1.RES_IN)
        boxes = _markup_boxes_cells(meta) if site == "anabar" else []
        for k, r0, c0 in _grid(H, Wd, wp):
            for (a0, b0, a1, b1) in boxes:
                assert r0 + wp <= a0 or a1 <= r0 or c0 + wp <= b0 or b1 <= c0, f"окно {k} пересекает окно геолога"
            sl = (slice(r0, r0 + wp), slice(c0, c0 + wp))
            fig, axs = plt.subplots(1, 4, figsize=(36, 9.4))
            b = img[sl]
            lo, hi = np.nanpercentile(b, [2, 98])
            ext = (0, win_km, win_km, 0)
            for ax in axs:
                ax.imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=ext)
            axs[0].set_title("зимний S2, 20 м", fontsize=14)
            axs[1].imshow(sc[sl], cmap="magma", alpha=0.55, extent=ext, vmin=0, vmax=1)
            axs[1].set_title("карта «линия»", fontsize=14)
            axs[2].imshow(zs[sl], cmap="viridis", alpha=0.5, extent=ext, vmin=0, vmax=1)
            axs[2].contour(Z[sl], levels=[0.5], colors="cyan", extent=(0, win_km, win_km, 0), origin="upper")
            axs[2].set_title("карта «зона» (контур — выше порога; зоны не оцениваются)", fontsize=14)
            rr, cc = np.nonzero(L[sl])
            axs[3].plot(cc * A1.RES_IN / 1000, rr * A1.RES_IN / 1000, ".", ms=1.5, color="red")
            axs[3].set_title("линии (гребень)", fontsize=14)
            for ax in axs:
                ax.set_xlim(0, win_km); ax.set_ylim(win_km, 0)
            fig.suptitle(f"ANZ5 (20 м, новый учитель) {site}, окно {k}; описательная карта, без меры точности"
                         + ("; лист обучения" if site != "utsjoki" else ""), fontsize=12)
            fig.tight_layout()
            p_ = dst / f"окно_{k}.png"
            fig.savefig(p_, dpi=70)
            plt.close(fig)
            log(f"  {p_}")


# ---------------------------------------------------------------- У6: отметки Артура 24.11 (36 линий), ANZ5 против ANZ3
def validate5(log):
    import hashlib
    from scipy import ndimage as ndi
    h = hashlib.sha256(open(A3.MARKS, "rb").read()).hexdigest()
    assert h == A3.MARKS_SHA, f"хэш отметок изменился: {h}"
    mk = np.load(A3.MARKS)
    res = {"хэш": h, "обращение": 4, "подпись": "лист обучения; нижняя граница; не точность"}
    _img, _d, _r, valid, _m = A1._sheet("anabar")
    H, W = valid.shape
    wp = int(8 * 1000 / A1.RES_IN)
    box = {k: (int(((k - 1) // 3 + 0.5) * H / 3 - wp / 2), int(((k - 1) % 3 + 0.5) * W / 3 - wp / 2)) for k in range(1, 7)}
    lc, ll, lw = mk["line_cells"], mk["line_len"], mk["line_win"]
    ids = np.repeat(np.arange(len(ll)), ll)
    rng_s = np.random.default_rng(A1.SEED_RANDOM)
    shifts = [(int(rng_s.integers(wp)), int(rng_s.integers(wp))) for _ in range(A1.N_SHIFTS)]

    def share(L, sh=None):
        f = np.zeros(len(ll))
        for k in np.unique(lw):
            r0, c0 = box[int(k)]
            Lw = L[r0:r0 + wp, c0:c0 + wp]
            if sh is not None:
                Lw = np.roll(Lw, sh, (0, 1))
            d = ndi.distance_transform_edt(~Lw) * A1.RES_IN
            for i in np.nonzero(lw == k)[0]:
                c = lc[ids == i] - np.array([r0, c0])
                ok = (c[:, 0] >= 0) & (c[:, 0] < wp) & (c[:, 1] >= 0) & (c[:, 1] < wp)
                f[i] = float((d[c[ok, 0], c[ok, 1]] <= A1.CONF_TOL_M).mean()) if ok.any() else np.nan
        return float(np.nanmean(f >= S1.FOUND_FRAC)), f
    found = {}
    for name, path in (("ANZ5", OUT_DIR / "anz1_anabar.npz"), ("ANZ3", OUT / "anz3" / "anz1_anabar.npz")):
        L = np.load(path)["lines"]
        s_, f = share(L)
        rnd = [share(L, sh)[0] for sh in shifts]
        found[name] = f >= S1.FOUND_FRAC
        res[name] = {"найдено": s_, "сдвиги мин–макс": [min(rnd), max(rnd)], "сдвиги среднее": float(np.mean(rnd))}
        log(f"  У6 заверка линий {name}: найдено {s_:.3f} из {len(ll)}; медиана покрытия {np.nanmedian(f):.2f}; сдвиги "
            f"{min(rnd):.3f}–{max(rnd):.3f} (среднее {np.mean(rnd):.3f})")
    a5, a3 = found["ANZ5"], found["ANZ3"]
    res["парно"] = {"только ANZ5": int((a5 & ~a3).sum()), "только ANZ3": int((~a5 & a3).sum()), "обе": int((a5 & a3).sum())}
    log(f"  У6 парно: {res['парно']}")
    (OUT_DIR / "anz5_заверка.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")


# ---------------------------------------------------------------- У7: пометки Артура 27.11 (пропуски ANZ4) на шаге 20 м
MISS_SRC = OUT.parent.parent / "материалы" / "разметка_Артура" / "2026-11-27_пропуски_ANZ4_Анабар"
MISS_WINS = (1, 3, 6, 7, 8)


def _panel_box():
    """Ось панели 2 окон ANZ4 в пикселях png — тем же построением фигуры (как openlin_anz4m.panel_box)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(36, 9.4))
    titles = ["зимний S2, 10 м", "карта «линия»", "карта «зона» (контур — зоны выше порога)", "линии (гребень)"]
    for k, ax in enumerate(axs):
        ax.imshow(np.zeros((10, 10)), extent=(0, 8, 8, 0))
        ax.set_title(titles[k], fontsize=14)
        ax.set_xlim(0, 8); ax.set_ylim(8, 0)
    fig.suptitle("ANZ4 (10 м) anabar, окно 1; описательная карта, доля линий подделки ≈ 0% (оценка снизу, не точность)"
                 "; лист обучения", fontsize=12)
    fig.tight_layout()
    fig.canvas.draw()
    bb = axs[1].get_window_extent()
    H = fig.get_size_inches()[1] * 70
    s_ = 70 / fig.dpi
    plt.close(fig)
    return bb.x0 * s_, H - bb.y1 * s_, bb.x1 * s_, H - bb.y0 * s_


def misses5(log):
    import hashlib
    from PIL import Image
    from scipy import ndimage as ndi
    for line in (MISS_SRC / "SHA256.txt").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            h_, n_ = line.split(" *")
            assert hashlib.sha256((MISS_SRC / n_).read_bytes()).hexdigest() == h_, f"хэш {n_} изменился"
    j = json.loads((OUT_DIR / "anz5_итог.json").read_text(encoding="utf-8"))
    hi = A3.A2C.logit_of(min(j["порог"]["линия"], 1 - 1e-7))
    lg = np.load(OUT_DIR / "anz5_anabar_зоны.npz")["line_logit"].astype("float32")
    Lall = np.load(OUT_DIR / "anz1_anabar.npz")["lines"]
    _img, _d, _r, valid, _m = S1.load_site("anabar")
    H, W = valid.shape
    wp = int(8 * 1000 / A1.RES_IN)
    tol = int(round(A1.CONF_TOL_M / A1.RES_IN))
    x0, y0, x1, y1 = _panel_box()
    rng = np.random.default_rng(4401)
    out, cnt = {"верх logit": hi, "обращение": 2}, {}
    for k, r0, c0 in _grid(H, W, wp):
        if k not in MISS_WINS:
            continue
        im = np.asarray(Image.open(MISS_SRC / f"окно_{k}.png").convert("RGB")).astype(int)
        R, G, B = im[..., 0], im[..., 1], im[..., 2]
        blue = (B > 150) & (R < 90) & (B - R > 100) & (B - G > 30)
        sub = blue[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))]
        yy = np.clip(((np.arange(wp) + 0.5) / wp * sub.shape[0]).astype(int), 0, sub.shape[0] - 1)
        xx = np.clip(((np.arange(wp) + 0.5) / wp * sub.shape[1]).astype(int), 0, sub.shape[1] - 1)
        st = ndi.binary_dilation(sub[yy][:, xx], iterations=1)
        region = ndi.binary_fill_holes(ndi.binary_closing(st, iterations=3)) | ndi.binary_dilation(st, iterations=tol)
        lab, n = ndi.label(region)
        Lg = lg[r0:r0 + wp, c0:c0 + wp]
        done = ndi.binary_dilation(Lall[r0:r0 + wp, c0:c0 + wp] | (Lg >= hi), iterations=tol)
        free = ~done & (lab == 0)
        ow = []
        for t in range(1, n + 1):
            cand = (lab == t) & ~done
            if cand.sum() < 5:
                ow.append({"№": t, "итог": "найдена"})
                cnt["найдена"] = cnt.get("найдена", 0) + 1
                log(f"  У7 окно {k}, пометка {t}: найдена (в 60 м от проведённой линии или ≥ верх)")
                continue
            mx = float(Lg[cand].max())
            rr, cc = np.nonzero(cand)
            rr, cc = rr - rr.min(), cc - cc.min()
            null = []
            for _ in range(1000):
                if len(null) >= 200:
                    break
                y, x = rng.integers(0, wp - rr.max()), rng.integers(0, wp - cc.max())
                ok = free[rr + y, cc + x]
                if ok.mean() >= 0.8:
                    null.append(Lg[rr + y, cc + x][ok].max())
            rank = float(np.mean(np.array(null) < mx)) if null else float("nan")
            v = "видит, ниже верха" if rank >= 0.95 else "не видит"
            cnt[v] = cnt.get(v, 0) + 1
            ow.append({"№": t, "max": mx, "ранг": rank, "итог": v})
            log(f"  У7 окно {k}, пометка {t}: max logit {mx:.2f} (верх {hi:.2f}); ранг в нуле {rank:.2f} → {v}")
        out[str(k)] = ow
    out["итог"] = cnt
    log(f"  У7 итог: {cnt} (ANZ4 на 10 м: 20 из 20 «не видит»)")
    (OUT_DIR / "anz5_пропуски.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- У5: узнаёт ли сеть подделку Б (AUC по logit «линии»)
def twosample5(log):
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    dev = A1.device()
    res = {}
    for tag, path, feat in (("ANZ5", OUT_DIR / "anz5_net.pt", T.features5),
                            ("ANZ3", OUT / "anz3" / "anz3_net.pt", T._feature_stack3)):
        D = {}
        for i, site in enumerate(S1.SITES[:4]):
            img, dem, raw, valid, _m = A1._sheet(site)
            Xr = feat(img, dem, raw, valid)
            net = A3.make_net3(Xr.shape[0]).to(dev)
            net.load_state_dict(torch.load(path, map_location=dev))
            net.eval()
            mr = A3.predict3(net, Xr)[0]
            mb = A3.predict3(net, feat(*_orig_joint_fake(img, dem, raw, valid, S1.SEED_FAKE_B + i), valid))[0]
            D[site] = []
            for m, yv in ((mr, 0), (mb, 1)):
                d, _pk = T.patch_desc(m[None], valid, T.SEED_PATCH + i * 10 + yv)
                D[site].append((d, np.full(len(d), yv)))
        aucs = {}
        for hold in D:
            tr = [x for s, v in D.items() if s != hold for x in v]
            Xtr, ytr = np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr])
            Xte, yte = np.concatenate([a for a, _ in D[hold]]), np.concatenate([b for _, b in D[hold]])
            clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(Xtr, ytr)
            aucs[hold] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
        res[tag] = {"AUC": aucs, "среднее": float(np.mean(list(aucs.values())))}
        log(f"  У5 {tag}: AUC снимок/подделка Б по logit «линии» {res[tag]['среднее']:.3f} "
            f"[{', '.join(f'{k} {v:.3f}' for k, v in aucs.items())}]")
    (OUT_DIR / "anz5_у5.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def paired5(log):
    """У3: (а) на Утсйоки поштучно для ANZ5 и ANZ3 — та же постановка врезок, что в A3.run (план 3400), каждая сеть
    со своими порогами из своего итога (верх «линия», низ Утсйоки); флаги «найдено» сохраняются."""
    import torch
    from src.detection_limit import robust_sigma
    from experiments import openlin_anz2 as A2
    from experiments import openlin_syn_insert as S
    dev = A1.device()
    img, dem, raw, valid, _m = A1._sheet("utsjoki")
    old = S.IMG_SIG_M
    S.IMG_SIG_M = A2.IMG_SIG_ANZ2
    try:
        rng = np.random.default_rng(S1.SEED_PLAN_UTS)
        plan, zones, _n0 = A3.plan_with_zones(valid.shape, valid, rng)
        i2, d2, a2, truth = A3.insert_all(img, dem, raw, plan, zones, valid, robust_sigma(img[valid].astype("float64")),
                                          S.relief_sigma(dem, valid))
    finally:
        S.IMG_SIG_M = old
    a2[~np.isfinite(raw)] = np.nan
    amps = np.array([p["amp"] for p in plan])
    thin = np.array([A2._is_thin(p) for p in plan])
    flags = {}
    for tag, path, feat, js in (("ANZ5", OUT_DIR / "anz5_net.pt", T.features5, OUT_DIR / "anz5_итог.json"),
                                ("ANZ3", OUT / "anz3" / "anz3_net.pt", T._feature_stack3, OUT / "anz3" / "anz3_итог.json")):
        j = json.loads(js.read_text(encoding="utf-8"))
        hi = A3.A2C.logit_of(min(j["порог"]["линия"], 1 - 1e-7))
        lo = j["utsjoki"]["низ logit"]
        X = feat(i2, d2, a2, valid)
        net = A3.make_net3(X.shape[0]).to(dev)
        net.load_state_dict(torch.load(path, map_location=dev))
        net.eval()
        mi = A3.predict3(net, X)
        Li, _p, _s = A3.A2C.lines_crest(mi[0], valid, hi, lo, log, f"utsjoki + врезки ({tag})")
        cells, dirs = A1.line_dirs(Li)
        cov = S1.recall_of_insertions(cells, dirs, truth, plan, A1.CONF_TOL_M, A3.TAU)
        flags[tag] = np.isfinite(cov) & (cov >= S1.FOUND_FRAC)
        ok = np.isfinite(cov)
    rows = []
    for grp, gm in (("узкие 20 м", thin), ("прежние ширины", ~thin)):
        for lo_, hi_ in zip(S1.AMP_BINS[:-1], S1.AMP_BINS[1:]):
            sel = gm & (amps >= lo_) & (amps < hi_) & ok
            a5, a3 = flags["ANZ5"][sel], flags["ANZ3"][sel]
            r = {"группа": grp, "корзина": f"{lo_:g}–{hi_:g}σ", "врезок": int(sel.sum()), "ANZ5": float(a5.mean()) if sel.any()
                 else float("nan"), "ANZ3": float(a3.mean()) if sel.any() else float("nan"),
                 "только ANZ5": int((a5 & ~a3).sum()), "только ANZ3": int((~a5 & a3).sum())}
            rows.append(r)
            log(f"  У3 {grp} {r['корзина']}: врезок {r['врезок']}; ANZ5 {r['ANZ5']:.3f}, ANZ3 {r['ANZ3']:.3f}; только ANZ5 "
                f"{r['только ANZ5']}, только ANZ3 {r['только ANZ3']}")
    np.savez_compressed(OUT_DIR / "anz5_у3_флаги.npz", anz5=flags["ANZ5"], anz3=flags["ANZ3"], amps=amps, thin=thin)
    (OUT_DIR / "anz5_у3.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    global OUT_DIR
    from experiments.openlin_fam import log_to
    epochs = A1.EPOCHS
    if "--crop" in sys.argv:
        A1.CROP = int(sys.argv[sys.argv.index("--crop") + 1])          # как ANZ3: кусок режет A1._sheet
        OUT_DIR = OUT / f"anz5_crop{A1.CROP}"
    if "--epochs" in sys.argv:
        epochs = int(sys.argv[sys.argv.index("--epochs") + 1])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patch()
    if "--run" in sys.argv:
        log = log_to(OUT_DIR / "_anz5.log")
        log(f"ANZ5; audit/ANZ5_DECLARATION.md; кусок {A1.CROP or 'нет'}; эпох {epochs}; вход 20 карт; подделка А — "
            f"лоскуты (кусок {T.QUILT_P_M:.0f} м, перекрытие {T.QUILT_O_M:.0f} м, кандидатов {T.QUILT_K}); nnPU π {PI_LINE}")
        A3.run(log, epochs)
        src = OUT_DIR / "anz3_итог.json"
        j = json.loads(src.read_text(encoding="utf-8"))
        j["объявление"] = "audit/ANZ5_DECLARATION.md"
        j["учитель"] = A3.TEACHER + "; фон — лоскутное шитьё; nnPU π " + str(PI_LINE) + "; вход + Собель"
        j["код"]["anz5"] = __import__("experiments.openlin_len1", fromlist=["sha"]).sha(__file__)
        j["код"]["anz5_teacher"] = __import__("experiments.openlin_len1", fromlist=["sha"]).sha(T.__file__)
        (OUT_DIR / "anz5_итог.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float),
                                                encoding="utf-8")
        src.unlink()
        (OUT_DIR / "anz3_net.pt").replace(OUT_DIR / "anz5_net.pt")
        log(f"  {OUT_DIR / 'anz5_итог.json'}; сеть {OUT_DIR / 'anz5_net.pt'}")
    elif "--windows" in sys.argv:
        windows5(log_to(OUT_DIR / "_anz5_windows.log"))
    elif "--twosample" in sys.argv:          # У5 и У3 (после прогона, до аудитора)
        log = log_to(OUT_DIR / "_anz5_у3_у5.log")
        paired5(log)
        twosample5(log)
    elif "--validate" in sys.argv:          # У6 и У7, один раз после аудитора
        log = log_to(OUT_DIR / "_anz5_заверка.log")
        validate5(log)
        misses5(log)


if __name__ == "__main__":
    main()
