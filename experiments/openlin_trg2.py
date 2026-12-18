"""TRG2: мешает ли окно сети видеть широкие ложбины — проба готовой ANZ6 без обучения (Артур 08.12.2026).

Объявление audit/TRG2_DECLARATION.md. Описательно, в счётчик не входит. Функции TRG1 импортируются без изменений.
Проба А — ложбина W поперёк солнца длиной 3 км·f врезается в кусок, кусок уменьшается в f раз: для сети ширина W/f,
длина 3 км (в TRG1 длина не росла — при f = 4 оставалось пятно 750 м).
Проба Б — ложбина W/f врезается прямо в уменьшенный кусок: видит ли сеть такую ширину на уменьшенном фоне.
Проба В — сигнал/шум каждой из 16 карт признаков на оси ложбины (без сети), f = 1.

    python -m experiments.openlin_trg2 --time
    python -m experiments.openlin_trg2 --run
"""
from __future__ import annotations

from experiments import openlin_trg1 as T1                    # первым: шаг 10 м, I.WIG_SD_M = 0

import collections  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

A4, I, S = T1.A4, T1.I, T1.S
TRG2_N_TESTS = 0
OUT_DIR = Path("outputs/fam/trg2")
NET = ("ANZ6", Path("outputs/fam/anz6/anz6_net.pt"), Path("outputs/fam/anz6/anz6_итог.json"))
RES, P, P3, OFF = T1.RES, T1.P, T1.P3, T1.OFF
LEN_M, END_M, TOL_M, BIN_M = 3000.0, 200.0, 60.0, 60.0
A_W = (500.0, 1000.0)
A_F = (1, 2, 4)
AMPS = (1.0, 3.0)
C_W = (50.0, 100.0, 250.0, 500.0, 1000.0)
REF = 0.27                                          # минимум ANZ6 по кускам, 250 м поперёк, 3σ, f=1 (TRG1)
FEAT = ["отклик0", "отклик1", "отклик2", "отклик3", "отклик4", "уклон", "рельеф_окно", "снимок_окно",
        "ALOS_тёмн", "ALOS_светл", "снимок_тёмн20", "снимок_светл20",
        "ориент_тёмн200", "ориент_тёмн1000", "ориент_светл200", "ориент_светл1000"]


def log(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT_DIR / "_trg2.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def trough(center, az, w, amp, length):
    rng = np.random.default_rng(0)
    ins = S.insertion("ложбина", center, az, length, amp, rng, bend=1.0, width_m=w, cv=0.0)
    ins["wig_seed"], ins["gaps"], ins["pieces"] = 0, [], [(-length / 2, length / 2)]
    return ins


def band_score(L, center, az, length_m, half_m, f, end_m):
    """Как T1.band_score, но концы отбрасываются end_m (в метрах исходной сетки)."""
    u, n = S._frame(az)
    rr, cc = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    dr, dc = (rr * f + (f - 1) / 2 - center[0]) * RES, (cc * f + (f - 1) / 2 - center[1]) * RES
    s, t = dr * u[0] + dc * u[1], dr * n[0] + dc * n[1]
    h = length_m / 2 - end_m
    m = (np.abs(s) <= h) & (np.abs(t) <= max(half_m, RES * f))
    b = np.floor((s[m] + h) / (BIN_M * f)).astype(int)            # полосы 60 м в клетках сети
    mx = np.full(b.max() + 1, -np.inf)
    np.maximum.at(mx, b, L[m])
    return mx[np.isfinite(mx)]


def axis_mask(shape, center, az, length_m, half_m=TOL_M):
    u, n = S._frame(az)
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    dr, dc = (rr - center[0]) * RES, (cc - center[1]) * RES
    s, t = dr * u[0] + dc * u[1], dr * n[0] + dc * n[1]
    return (np.abs(s) <= length_m / 2 - END_M) & (np.abs(t) <= half_m)


def fill(a):
    return np.where(np.isfinite(a), a, np.nanmedian(a))


def run(time_only=False):
    from src.detection_limit import robust_sigma
    t0 = time.time()
    img, dem, raw, valid, meta = A4.load_site10("anabar")
    sig = {1: (robust_sigma(img[valid]), S.relief_sigma(dem, valid))}
    for f in (2, 4):
        zv = T1.block(valid.astype(float), f) > 0.999
        zi, zd = T1.block(fill(img), f), T1.block(fill(dem), f)
        sig[f] = (robust_sigma(zi[zv]), S.relief_sigma(zd, zv))
    hi = T1.thr(NET[2])
    net = A4.load_net4(NET[1])
    L_of = lambda i, d, a, v: A4.predict4(net, A4.feats(i, d, a, v))[0]  # noqa: E731
    pl = T1.places(img, valid, meta, np.random.default_rng(T1.SEED))
    az = T1.az_for(1.0)
    log(f"TRG2 {time.strftime('%d.%m.%Y %H:%M')}: {NET[0]}, порог logit {hi:.2f}; σ (снимок, рельеф) по f "
        f"{ {f: (round(a, 4), round(b, 3)) for f, (a, b) in sig.items()} }; куски {pl}; азимут {az}; "
        f"устройство {A4.A1.device()}; загрузка {time.time() - t0:.0f} с")
    rows, feat_rows = [], []
    for k, (r, c) in enumerate(pl):
        sl = (slice(r, r + P), slice(c, c + P))
        ci, cd, cr, cv = img[sl].copy(), dem[sl].copy(), raw[sl].copy(), valid[sl].copy()
        mid = (slice(OFF, OFF + P3), slice(OFF, OFF + P3))
        t1 = time.time()
        Xb = A4.feats(ci[mid], cd[mid], cr[mid], cv[mid])
        base = A4.predict4(net, Xb)[0]
        log(f"  кусок {k}: без врезки {time.time() - t1:.0f} с")
        if time_only:
            return

        def zoom(i, d, a, f):
            if f == 1:
                return i[mid], d[mid], a[mid], cv[mid]
            return T1.block(i, f), T1.block(d, f), T1.block(fill(a), f), T1.block(cv.astype(float), f) > 0.999

        def put(tag, L, center, w, length, f, end_m):
            for zone, half in (("ось", TOL_M), ("ложбина", w / 2 + TOL_M)):   # w и допуск — в метрах для сети
                mx = band_score(L, center, az, length, half * f, f, end_m)
                rows.append(dict(tag, кусок=k, где=zone, доля=float(np.mean(mx >= hi)), медиана_max=float(np.median(mx))))

        cen_mid = (P / 2 - OFF, P / 2 - OFF)
        for f in A_F:                                                # ложный фон (одинаков для обеих ширин)
            Lb = base if f == 1 else L_of(*zoom(ci, cd, cr, f))
            cen = cen_mid if f == 1 else (P / 2, P / 2)
            for w in A_W:
                put(dict(проба="А", ширина=w, f=f, контраст=0.0), Lb, cen, w / f, LEN_M * f, f, END_M * f)
                if f > 1:
                    put(dict(проба="Б", ширина=w / f, f=f, контраст=0.0), Lb, cen, w / f, LEN_M * f, f, END_M * f)
        for w in A_W + (250.0,):
            for f in (A_F if w in A_W else (1,)):
                for amp in AMPS:
                    i2, d2, a2, _t = I.apply_plan6(ci, cd, cr, [trough((P / 2, P / 2), az, w, amp, LEN_M * f)],
                                                   *sig[1], RES, cv, sun_az=T1.SUN_AZ)
                    a2[~np.isfinite(cr)] = np.nan
                    zi, zd, za, zv = zoom(i2, d2, a2, f)
                    cen = cen_mid if f == 1 else (P / 2, P / 2)
                    put(dict(проба="А", ширина=w, f=f, контраст=amp), L_of(zi, zd, za, zv), cen, w / f, LEN_M * f, f, END_M * f)
        log(f"  кусок {k}: проба А {time.time() - t1:.0f} с")
        for f in (2, 4):                                             # проба Б: врезка в уменьшенный кусок
            zi, zd, za, zv = zoom(ci, cd, cr, f)
            Pz = zi.shape[0]
            for w in A_W:
                for amp in AMPS:
                    i2, d2, a2, _t = I.apply_plan6(zi, zd, za, [trough((Pz / 2, Pz / 2), az, w / f, amp, LEN_M)],
                                                   *sig[1], RES, zv, sun_az=T1.SUN_AZ)   # σ исходного листа: та же глубина, что в А (регистратор п. 1)
                    put(dict(проба="Б", ширина=w / f, f=f, контраст=amp), L_of(i2, d2, a2, zv), (P / 2, P / 2),
                        w / f, LEN_M * f, f, END_M * f)
        log(f"  кусок {k}: проба Б {time.time() - t1:.0f} с")
        Xb32 = Xb.astype("float32")
        sd = np.array([robust_sigma(Xb32[j][cv[mid]]) for j in range(Xb32.shape[0])])
        msk = axis_mask(Xb32.shape[1:], cen_mid, az, LEN_M)
        for w in C_W:                                                # проба В: признаки, 3σ, f=1
            i2, d2, a2, _t = I.apply_plan6(ci, cd, cr, [trough((P / 2, P / 2), az, w, 3.0, LEN_M)],
                                           *sig[1], RES, cv, sun_az=T1.SUN_AZ)
            a2[~np.isfinite(cr)] = np.nan
            X2 = A4.feats(i2[mid], d2[mid], a2[mid], cv[mid]).astype("float32")
            d = np.abs(X2 - Xb32)[:, msk]
            dw = np.abs(X2 - Xb32)[:, axis_mask(Xb32.shape[1:], cen_mid, az, LEN_M, w / 2 + TOL_M)]   # вся ложбина с бортами (регистратор п. 4)
            for j in range(d.shape[0]):
                feat_rows.append(dict(кусок=k, ширина=w, признак=FEAT[j], сш=float(np.median(d[j]) / max(sd[j], 1e-9)),
                                      сш_ложбина=float(np.percentile(dw[j], 90) / max(sd[j], 1e-9))))
        log(f"  кусок {k}: проба В {time.time() - t1:.0f} с")
        (OUT_DIR / "trg2_строки.json").write_text(json.dumps({"сеть": rows, "признаки": feat_rows}, ensure_ascii=False,
                                                            indent=0), encoding="utf-8")
    summary(rows, feat_rows)
    log(f"TRG2 готово за {(time.time() - t0) / 60:.0f} мин")


def summary(rows, feat_rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["проба"], r["где"], r["ширина"], r["f"], r["контраст"])].append((r["доля"], r["медиана_max"]))
    out = [dict(проба=k[0], где=k[1], ширина=k[2], f=k[3], контраст=k[4], доля=float(np.mean([v[0] for v in vs])),
                мин=float(np.min([v[0] for v in vs])), макс=float(np.max([v[0] for v in vs])),
                медиана_logit=float(np.median([v[1] for v in vs])), кусков=len(vs)) for k, vs in sorted(g.items(), key=str)]
    gf = collections.defaultdict(list)
    for r in feat_rows:
        gf[(r["признак"], r["ширина"])].append(r["сш"])
    fo = {f"{p} {w:.0f}": float(np.median(v)) for (p, w), v in gf.items()}
    gw = collections.defaultdict(list)
    for r in feat_rows:
        gw[(r["признак"], r["ширина"])].append(r["сш_ложбина"])
    fw = {f"{p} {w:.0f}": float(np.median(v)) for (p, w), v in gw.items()}
    (OUT_DIR / "trg2_итог.json").write_text(json.dumps({"сеть": out, "признаки_сш_медиана": fo, "признаки_сш90_ложбина": fw, "ориентир": REF},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    for zone in ("ось", "ложбина"):
        log(f"\n{NET[0]}, {zone}: доля полос ≥ порога, среднее (мин–макс) по кускам; медиана logit; ориентир {REF}")
        for o in out:
            if o["где"] == zone:
                log(f"  {o['проба']} ширина {o['ширина']:6.0f} м (для сети {o['ширина'] / (o['f'] if o['проба'] == 'А' else 1):5.0f} м)"
                    f" f={o['f']} {o['контраст']:.0f}σ: {o['доля']:.2f} ({o['мин']:.2f}–{o['макс']:.2f}); logit {o['медиана_logit']:.1f}")
    log("\nПроба В: сигнал/шум признаков на оси, 3σ поперёк солнца, медиана по кускам")
    log("  " + "признак".ljust(18) + "".join(f"{w:>8.0f}" for w in C_W))
    for p in FEAT:
        log("  " + p.ljust(18) + "".join(f"{fo[f'{p} {w:.0f}']:8.2f}" for w in C_W))
    log("\nПроба В: 90-й процентиль |разности| во всей ложбине ±(w/2+60 м) / σ признака, медиана по кускам")
    log("  " + "признак".ljust(18) + "".join(f"{w:>8.0f}" for w in C_W))
    for p in FEAT:
        log("  " + p.ljust(18) + "".join(f"{fw[f'{p} {w:.0f}']:8.2f}" for w in C_W))


if __name__ == "__main__":
    if "--time" in sys.argv:
        run(time_only=True)
    elif "--run" in sys.argv:
        run()
