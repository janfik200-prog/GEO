"""ANZ9 — ANZ6 + настоящий фон в учителе: пары «настоящий лист / тот же лист с врезками ANZ6», потеря ранжирования.
Объявление: audit/ANZ9_DECLARATION.md. Повод — ANZ4M и диагностика 09.12: сеть ANZ6 не отличает тонкую прямую от
текстуры склона (негатив обучения — фазовая подделка А, без краёв леса и текстуры).

Что меняется против ANZ6 — только обучение (A4.train_net4 → train_net9):
  * половина участков батча — прежние (подделка А + врезки, потеря ANZ6), половина — пары на настоящем листе:
    X_real (признаки настоящего листа) и X_rins (тот же лист с врезками make_plan6, без зон, зерно 4400 + i);
  * потеря пары (канал «линия»): среднее по клеткам метки 1 от softplus(z₀ − z₁) + softplus(q − z₁),
    q = Q0,90 от z₀ по клеткам метки 0 участка; z₀ и q без градиента (регистратор п. 2) — настоящий фон негативом
    не размечается и вниз не тянется (урок ANZ5);
  * на Анабаре пары не берутся из участков, задевающих 8 окон геологов и окна отметок Артура (заверка), каждое + 1 км.
Признаки ANZ6 (13 наборов в outputs/fam/anz6/_tmp) те же — копируются в _tmp ANZ9, не пересчитываются.
Запуск: python -m experiments.openlin_anz9 --run [--crop N --epochs E] | --windows | --validate
"""
from __future__ import annotations

import json
import shutil
import sys
import time

import numpy as np

import experiments.openlin_anz6 as A6          # подмены ANZ6 (врезки, азимут, шаг 10 м) ставятся при импорте
from experiments.openlin_fam import OUT

A4, I, S = A6.A4, A6.I, A6.S
A1, A3 = A4.A1, A4.A3
OUT_DIR = OUT / "anz9"
SRC_TMP = OUT / "anz6" / "_tmp"
ANZ9_N_TESTS = 0                                   # p не считается (объявление)
ANZ9_N_TESTS_PRIOR = A6.ANZ6_N_TESTS_PRIOR + A6.ANZ6_N_TESTS + 0 + 0   # 160 + 0: ANZ6, ANZ7, ANZ8 по 0 (A8 не импорт — его подмены)
SEED_RINS = A4.S1.SEED_PLAN_UTS + 1000             # 4400 + i: не совпадает с Утсйоки 3400, подделками 3100/3300
Q_BG = 0.90                                        # объявление п. 2: выбор без замера, не подбирается
MARGIN_M = 1000.0                                  # кайма вокруг всех заверочных окон Анабара
TRAIN = ("fam_r1", "fam_r2", "fam_r3", "anabar")
_orig_train = A4.train_net4


# ---------------------------------------------------------------- данные пар
def rins_job(site, i, tmp):
    """Настоящий лист + врезки ANZ6 (без зон) → признаки и метка «линия» в tmp."""
    from src.detection_limit import robust_sigma
    t0 = time.time()
    A6._state["sun_az"] = A6.sun_az_of(site)
    img, dem, raw, valid, _m = A4.S1.load_site(site)
    old = S.IMG_SIG_M
    S.IMG_SIG_M = A4.A2.IMG_SIG_ANZ2
    try:
        rng = np.random.default_rng(SEED_RINS + i)
        plan, _zones, n0 = A3.plan_with_zones(valid.shape, valid, rng)
        i2, d2, a2, truth = A3.insert_all(img, dem, raw, plan, [], valid,
                                          robust_sigma(img[valid].astype("float64")), S.relief_sigma(dem, valid))
        a2[~np.isfinite(raw)] = np.nan
        lab = A1.label_map(truth, valid)
        X = A4.feats(i2, d2, a2, valid)
    finally:
        S.IMG_SIG_M = old
    np.save(tmp / f"{site}_rins_X.npy", X)
    np.save(tmp / f"{site}_rins_lab.npy", lab)
    return f"{site}: врезок {len(plan)} (из {n0}); клеток метки 1 {int((lab == 1).sum())}; {time.time() - t0:.0f} с"


def forbidden_anabar(shape, meta):
    """8 окон геологов, 6 окон отметок 24.11 (validate6), окна 1, 3, 6, 7, 8 пометок 27.11 (ANZ4M) — каждое + 1 км."""
    H, W = shape
    F = np.zeros(shape, bool)
    g = int(MARGIN_M / A4.RES10)

    def put(a0, b0, a1, b1):
        F[max(int(a0) - g, 0):int(np.ceil(a1)) + g, max(int(b0) - g, 0):int(np.ceil(b1)) + g] = True
    for (a0, b0, a1, b1) in A4._markup_boxes_cells(meta):
        put(a0, b0, a1, b1)
    H2, W2, wp2 = H // 2, W // 2, int(8 * 1000 / 20)          # окна отметок 24.11 — как validate6
    for k in range(1, 7):
        r0 = 2 * int(((k - 1) // 3 + 0.5) * H2 / 3 - wp2 / 2)
        c0 = 2 * int(((k - 1) % 3 + 0.5) * W2 / 3 - wp2 / 2)
        put(r0, c0, r0 + 2 * wp2, c0 + 2 * wp2)
    wp, k = int(8 * 1000 / A4.RES10), 0                       # окна пометок 27.11 — как ANZ4M
    for i in range(3):
        for j in range(3):
            k += 1
            if k in (1, 3, 6, 7, 8):
                r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2)
                put(r0, c0, r0 + wp, c0 + wp)
    return F


def load_pairs(tmp, log):
    pairs = []
    for s in TRAIN:
        Xr = np.load(tmp / f"{s}_real_X.npy", mmap_mode="r")
        Xi = np.load(tmp / f"{s}_rins_X.npy", mmap_mode="r")
        lab = np.load(tmp / f"{s}_rins_lab.npy")
        F = None
        if s == "anabar":
            _i, _d, _r, _v, meta = A4.S1.load_site(s)
            F = forbidden_anabar(lab.shape, meta)
            sat = np.pad(F.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            F = sat
            log(f"  пары {s}: запретная площадь (окна геологов и отметок, каждое + 1 км) "
                f"{sat[-1, -1] * A4.RES10 ** 2 / 1e6:.0f} км²")
        pos = np.argwhere(lab == 1)
        pairs.append((Xr, Xi, lab, pos, F))
        log(f"  пары {s}: клеток метки 1 {len(pos)}")
    return pairs


def _pair_patch(pairs, rng, ps):
    for _ in range(1000):
        Xr, Xi, lab, pos, sat = pairs[rng.integers(len(pairs))]
        H, W = lab.shape
        r, c = pos[rng.integers(len(pos))]
        r0 = int(np.clip(r - ps // 2, 0, H - ps)); c0 = int(np.clip(c - ps // 2, 0, W - ps))
        if sat is not None and sat[r0 + ps, c0 + ps] - sat[r0, c0 + ps] - sat[r0 + ps, c0] + sat[r0, c0] > 0:
            continue
        if sat is not None:                         # участок целиком вне запретного (регистратор п. 8)
            assert sat[r0 + ps, c0 + ps] - sat[r0, c0 + ps] - sat[r0 + ps, c0] + sat[r0, c0] == 0
        sl = (slice(None), slice(r0, r0 + ps), slice(c0, c0 + ps))
        return (np.ascontiguousarray(Xr[sl]), np.ascontiguousarray(Xi[sl]),
                np.ascontiguousarray(lab[r0:r0 + ps, c0:c0 + ps]))
    raise RuntimeError("нет разрешённого участка пары за 1000 попыток")


# ---------------------------------------------------------------- обучение
def pair_loss(z0, z1, y):
    import torch.nn.functional as F
    import torch
    m1, m0 = y == 1, y == 0
    if int(m1.sum()) == 0 or int(m0.sum()) < 100:
        return None
    z0 = z0.detach()                                # регистратор п. 2: фон не тянется вниз
    q = torch.quantile(z0[m0], Q_BG)
    return F.softplus(z0[m1] - z1[m1]).mean() + F.softplus(q - z1[m1]).mean()


def train_net9(sheets, log, epochs):
    """Как A4.train_net4 (те же зёрна, AdamW, пропуск нечисловых шагов), но в батче: 1 участок подделки А, 1 пара."""
    import torch
    torch.manual_seed(A1.SEED_TORCH)
    rng = np.random.default_rng(A1.SEED_TORCH)
    dev = A1.device()
    net = A4._ckpt_wrap(A3.make_net3(sheets[0][0].shape[0]).to(dev), True)
    opt = torch.optim.AdamW(net.parameters(), lr=A1.LR, weight_decay=A1.WD)
    P = A1.PATCH
    pairs = load_pairs(A4.OUT_DIR / "_tmp", log)
    per_epoch = sum(max(1, (X.shape[1] // P) * (X.shape[2] // P)) for X, _ in sheets)
    pos = [np.argwhere((lab[0] == 1) | (lab[1] == 1)) for _, lab in sheets]
    log(f"  обучение ANZ9: участок {P}; участков на эпоху {per_epoch} (половина — пары); эпох {epochs}; Q фона {Q_BG}; "
        f"устройство {dev}")
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        tot_a, tot_p, n_ok, n_skip, n_p, n_p0 = 0.0, 0.0, 0, 0, 0, 0
        stat = []
        for _it in range(0, per_epoch, A1.BATCH):
            opt.zero_grad()
            ok, part_a, part_p = True, 0.0, 0.0
            # 1) участок подделки А — как ANZ6
            k = rng.integers(len(sheets))
            X, lab = sheets[k]
            H, W = lab.shape[-2:]
            ps = min(P, H, W) // A4.POOL * A4.POOL
            if rng.random() < A1.FG_BIAS and len(pos[k]):
                r, c = pos[k][rng.integers(len(pos[k]))]
                r0 = int(np.clip(r - ps // 2, 0, H - ps)); c0 = int(np.clip(c - ps // 2, 0, W - ps))
            else:
                r0 = int(rng.integers(0, H - ps + 1)); c0 = int(rng.integers(0, W - ps + 1))
            x = torch.from_numpy(np.ascontiguousarray(X[:, r0:r0 + ps, c0:c0 + ps])[None]).to(dev).float()
            y = torch.from_numpy(np.ascontiguousarray(lab[:, r0:r0 + ps, c0:c0 + ps])[None].astype("int64")).to(dev)
            lg = net(x)
            loss = (A1._loss(lg[:, :1], y[:, :1]) + A1._loss(lg[:, 1:], y[:, 1:])) / 2
            if torch.isfinite(loss):
                loss.backward()
                part_a = float(loss.detach())
            else:
                ok = False
            # 2) пара на настоящем фоне
            if ok:
                ps2 = min(P, *pairs[0][2].shape) // A4.POOL * A4.POOL
                xr, xi, yl = _pair_patch(pairs, rng, ps2)
                y2 = torch.from_numpy(yl.astype("int64")).to(dev)
                with torch.no_grad():                   # z₀ без градиента (регистратор п. 2)
                    z0 = net(torch.from_numpy(xr[None]).to(dev).float())[0, 0]
                z1 = net(torch.from_numpy(xi[None]).to(dev).float())[0, 0]
                lp = pair_loss(z0, z1, y2)
                if lp is None:
                    n_p0 += 1
                elif torch.isfinite(lp):
                    (lp / 2).backward()
                    part_p = float(lp.detach()) / 2
                    n_p += 1
                    m1 = y2 == 1
                    stat.append(float((z1[m1] - z0[m1]).mean().detach()))
                else:
                    ok = False
            if ok:
                ok = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            if ok:
                opt.step()
                tot_a += part_a; tot_p += part_p
                n_ok += 1
            else:
                n_skip += 1
        log(f"    эпоха {ep + 1}/{epochs}: потеря А {tot_a / max(1, n_ok):.4f}, пары {tot_p / max(1, n_p):.4f} "
            f"(пар {n_p}, пустых {n_p0}); z₁−z₀ на врезке среднее {np.mean(stat) if stat else float('nan'):.2f}; "
            f"пропущено шагов {n_skip}; {time.time() - t0:.0f} с")
        if n_skip > 0.01 * (n_ok + n_skip) or not all(torch.isfinite(p).all() for p in net.parameters()):
            raise SystemExit(f"нечисловых шагов {n_skip} из {n_ok + n_skip} (> 1 %) или веса не числа — остановка")
    return A4._ckpt_wrap(net, False)


# ---------------------------------------------------------------- подмены и запуск
def patch9(out_dir):
    A4.train_net4 = train_net9
    A4.OUT_DIR = A4.A3.OUT_DIR = A6.OUT_DIR = out_dir
    A4.TEACHER = A4.TEACHER + " + пары на настоящем фоне, потеря ранжирования (ANZ9)"


def copy_anz6_tmp(tmp, log):
    """13 наборов признаков ANZ6 — те же признаки и зёрна; копия (не жёсткая ссылка: np.save не должен задеть ANZ6)."""
    n = 0
    for p in sorted(SRC_TMP.iterdir()):
        d = tmp / p.name
        if not d.exists():
            shutil.copy2(p, d)
            n += 1
    log(f"  признаки ANZ6 скопированы: {n} файлов (всего в _tmp {len(list(tmp.iterdir()))})")


def validate9(log):
    """У2 (пометки 27.11, мера ANZ4M) и У3 (отметки 24.11, мера validate6) — ANZ6 и ANZ9 одним сеансом, парно.
    Описательно (регистратор п. 4): число выше 95 % нуля, медиана ранга, парная таблица."""
    from experiments import openlin_anz4m as M
    res, rk = {}, {}
    for tag, d, net in (("ANZ6", OUT / "anz6", "anz6_net.pt"), ("ANZ9", OUT_DIR, "anz9_net.pt")):
        M.RUN_DIR, M.NET, M.RUN_JSON = d, d / net, d / f"{tag.lower()}_итог.json"
        M.DST, M.FEAT = OUT_DIR / f"пропуски_Артура_{tag}", OUT / "anz6" / "_tmp" / "anabar_real_X.npy"
        log(f"  У2: мера ANZ4M, сеть {tag}")
        M.main()
        j = json.loads((M.DST / "anz4m_итог.json").read_text(encoding="utf-8"))
        rk[tag] = {(k, w["№"]): w.get("ранг", 1.0) for k, ws in j["окна"].items() for w in ws}   # «уже найдена» = 1
        ranks = list(rk[tag].values())
        res[f"У2 {tag}"] = {"выше 95 % нуля (вкл. уже найденные)": int(sum(r >= 0.95 for r in ranks)),
                            "пометок": len(ranks), "медиана ранга": float(np.median(ranks)), "итог": j["итог"]}
        log(f"  У2 {tag}: выше 95 % нуля {res[f'У2 {tag}']['выше 95 % нуля (вкл. уже найденные)']} из {len(ranks)}; "
            f"медиана ранга {np.median(ranks):.2f}")
    keys = sorted(set(rk["ANZ6"]) & set(rk["ANZ9"]))
    a6 = np.array([rk["ANZ6"][k] >= 0.95 for k in keys]); a9 = np.array([rk["ANZ9"][k] >= 0.95 for k in keys])
    res["У2 парно"] = {"только ANZ9": int((a9 & ~a6).sum()), "только ANZ6": int((a6 & ~a9).sum()),
                       "обе": int((a6 & a9).sum()), "ни одна": int((~a6 & ~a9).sum()),
                       "ранг ANZ9 − ANZ6 медиана": float(np.median([rk["ANZ9"][k] - rk["ANZ6"][k] for k in keys]))}
    log(f"  У2 парно: {res['У2 парно']}")
    _u3(log, res)
    (OUT_DIR / "anz9_заверка.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                              encoding="utf-8")


def _u3(log, res):
    """Мера validate6 (отметки 24.11, 20 сдвигов) — копия share(), ANZ6 против ANZ9."""
    import hashlib

    from scipy import ndimage as ndi
    h = hashlib.sha256(open(A3.MARKS, "rb").read()).hexdigest()
    assert h == A3.MARKS_SHA, f"хэш отметок изменился: {h}"
    mk = np.load(A3.MARKS)
    valid = A4.S1.load_site("anabar")[3]
    H, W = valid.shape
    H2, W2, wp2 = H // 2, W // 2, int(8 * 1000 / 20)
    box = {k: (2 * int(((k - 1) // 3 + 0.5) * H2 / 3 - wp2 / 2), 2 * int(((k - 1) % 3 + 0.5) * W2 / 3 - wp2 / 2))
           for k in range(1, 7)}
    wp = 2 * wp2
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
            d = ndi.distance_transform_edt(~Lw) * A4.RES10
            for i in np.nonzero(lw == k)[0]:
                c = (2 * lc[ids == i] + 0.5) - np.array([r0, c0])
                ok = (c[:, 0] >= 0) & (c[:, 0] <= wp - 1) & (c[:, 1] >= 0) & (c[:, 1] <= wp - 1)
                if not ok.any():
                    f[i] = np.nan
                    continue
                f[i] = float((ndi.map_coordinates(d, c[ok].T, order=1, mode="nearest") <= A4.CONF_TOL_M).mean())
        return float(np.nanmean(f >= A4.S1.FOUND_FRAC)), f
    found = {}
    for tag, path in (("ANZ6", OUT / "anz6" / "anz1_anabar.npz"), ("ANZ9", OUT_DIR / "anz1_anabar.npz")):
        L = np.load(path)["lines"]
        s_, f = share(L)
        rnd = [share(L, sh)[0] for sh in shifts]
        found[tag] = f >= A4.S1.FOUND_FRAC
        res[f"У3 {tag}"] = {"найдено доля": s_, "найдено": int(found[tag].sum()), "из": len(ll),
                            "сдвиги мин–макс": [min(rnd), max(rnd)], "сдвиги среднее": float(np.mean(rnd))}
        log(f"  У3 {tag}: найдено {int(found[tag].sum())} из {len(ll)} ({s_:.3f}); сдвиги {min(rnd):.3f}–{max(rnd):.3f}")
    res["У3 парно"] = {"только ANZ9": int((found["ANZ9"] & ~found["ANZ6"]).sum()),
                       "только ANZ6": int((~found["ANZ9"] & found["ANZ6"]).sum()),
                       "обе": int((found["ANZ9"] & found["ANZ6"]).sum())}
    log(f"  У3 парно: {res['У3 парно']} (хэш отметок {h[:12]})")


def main():
    global OUT_DIR
    from experiments.openlin_fam import log_to
    from experiments.openlin_len1 import sha
    crop = None
    if "--crop" in sys.argv:
        crop = int(sys.argv[sys.argv.index("--crop") + 1])
        A1.CROP = A4.S1.CROP = crop
        OUT_DIR = OUT / f"anz9_crop{crop}"
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else A1.EPOCHS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patch9(OUT_DIR)
    if "--run" in sys.argv:
        A6._sh.rmtree = A6._keep_tmp
        log = log_to(OUT_DIR / "_anz9.log")
        tmp = OUT_DIR / "_tmp"
        tmp.mkdir(exist_ok=True)
        log(f"ANZ9; audit/ANZ9_DECLARATION.md; кусок {crop or 'нет'}; эпох {epochs}; пары на настоящем фоне, Q фона "
            f"{Q_BG}, зерно врезок пар {SEED_RINS}+i; запрет на Анабаре: окна геологов и отметок + {MARGIN_M:.0f} м")
        if crop is None:
            copy_anz6_tmp(tmp, log)
        else:                                       # проба: признаки обучения и настоящих листов на куске
            with A4._pool(1) as p:
                todo = [(s, i, k, tmp, crop) for i, s in enumerate(TRAIN) for k in ("train", "real")
                        if not (tmp / f"{s}_{k}_X.npy").exists()]
                for site, kind, msg, dt in p.imap_unordered(A4._job, todo):
                    log(f"  признаки {site} {kind}: {dt:.0f} с {msg}")
        for i, s in enumerate(TRAIN):
            if not (tmp / f"{s}_rins_X.npy").exists():
                log("  пара " + rins_job(s, i, tmp))
        A6._state["sun_az"] = A6.sun_az_of("utsjoki")
        A4.run(log, epochs)
        for a, b in (("anz4_net.pt", "anz9_net.pt"), ("anz4_итог.json", "anz9_итог.json")):
            if (OUT_DIR / a).exists():
                (OUT_DIR / a).replace(OUT_DIR / b)
        j = json.loads((OUT_DIR / "anz9_итог.json").read_text(encoding="utf-8"))
        j["объявление"] = "audit/ANZ9_DECLARATION.md"
        j["ANZ9_N_TESTS"], j["ANZ9_N_TESTS_PRIOR"] = ANZ9_N_TESTS, ANZ9_N_TESTS_PRIOR
        j["Q фона"], j["зерно пар"] = Q_BG, SEED_RINS
        j.setdefault("код", {}).update({"anz9": sha(__file__), "anz6": sha(A6.__file__), "anz6_insert": sha(I.__file__)})
        (OUT_DIR / "anz9_итог.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")
        log(f"  {OUT_DIR / 'anz9_итог.json'}; сеть {OUT_DIR / 'anz9_net.pt'}")
    elif "--windows" in sys.argv:
        A6.windows6(log_to(OUT_DIR / "_anz9_окна.log"))
    elif "--validate" in sys.argv:                  # У2, У3 — один раз, после аудитора
        validate9(log_to(OUT_DIR / "_anz9_заверка.log"))


if __name__ == "__main__":
    main()
