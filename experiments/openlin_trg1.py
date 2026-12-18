"""TRG1: почему сеть не видит ложбины — дешёвая проба готовых сетей ANZ4 и ANZ6 без обучения (Артур 07.12.2026).

Объявление audit/TRG1_DECLARATION.md. Описательная диагностика: в счётчик проверок не входит.
Вопрос (из разговора с геологами): ложбины теряются, потому что (а) таких нет в обучении — широких; (б) окно сети мало;
(в) солнце с юга — ложбина вдоль солнца тенью не выражается.

Проба 3 — искусственные ложбины. На куски настоящего снимка Анабара 10 м (вне 8 окон геолога) врезается одна прямая
ложбина 3 км тем же способом, что у учителя ANZ6 (тень и свет −∂z/∂t·(n·s) на снимке, канава в рельефе, если ширина
≥ 30 м), без извилистости, разрывов и колебаний контраста. Меняются ширина, угол к солнцу и контраст. Готовая сеть даёт
карту; для каждой полосы следа длиной 60 м берётся max logit поперёк: на оси (±60 м) и во всей ложбине (±(w/2+60 м)).
Мера — доля полос, где max ≥ рабочего порога сети (затравка линии). Тот же замер на куске без врезки — ложный фон.

Проба 4 — уменьшение снимка. Тот же кусок с широкой ложбиной уменьшается в f раз (среднее по блокам f×f), сеть
запускается так, будто шаг по-прежнему 10 м: ложбина 1000 м выглядит как 1000/f. Если при уменьшении ложбина
появляется — мешает масштаб (окно и признаки), а не то, что сеть «не знает ложбин».
Для настоящих ложбин геологов: --real x1,y1,x2,y2 [...] (UTM 47N, концы оси) — те же замеры без врезки.

    python -m experiments.openlin_trg1 --time       # время одного куска
    python -m experiments.openlin_trg1 --run
    python -m experiments.openlin_trg1 --real 512345,7891234,513345,7895234
"""
from __future__ import annotations

from experiments import openlin_anz4 as A4                    # первым: ставит шаг 10 м всей цепочке

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from experiments import openlin_anz6_insert as I  # noqa: E402
from experiments import openlin_syn_insert as S  # noqa: E402

TRG1_N_TESTS = 0                                   # описательно
I.WIG_SD_M = 0.0                                   # прямая ложбина: без извилистости (регистратор п. 1)
OUT_DIR = Path("outputs/fam/trg1")
NETS = {"ANZ4": (Path("outputs/fam/anz4/anz4_net.pt"), Path("outputs/fam/anz4/anz4_итог.json")),
        "ANZ6": (Path("outputs/fam/anz6/anz6_net.pt"), Path("outputs/fam/anz6/anz6_итог.json"))}
if "--anz7" in sys.argv:                           # У2 ANZ7: та же проба, те же куски и числа, вывод в trg1/anz7/
    NETS["ANZ7"] = (Path("outputs/fam/anz7/anz7_net.pt"), Path("outputs/fam/anz7/anz7_итог.json"))
    OUT_DIR = OUT_DIR / "anz7"
SUN_AZ = 183.9                                     # азимут солнца Анабара (anz6_итог.json)
RES = 10.0
P = 2048                                           # кусок 20,5 км: при уменьшении ×4 остаётся 512 клеток (5 км > окна 2 км)
P3 = 1024                                          # проба 3 — середина куска 10,2 км (ложбина 3 км + окно 2 км с запаса)
OFF = (P - P3) // 2
LEN_M = 3000.0                                     # длина ложбины
WIDTHS = (50.0, 100.0, 250.0, 500.0, 1000.0)       # обучение: снимок до 160 м, рельеф до 240 м — две ширины внутри, три вне
NS = {"поперёк солнца": 1.0, "45°": 0.7071, "вдоль солнца": 0.0}   # |n·s| — доля тени от полной
AMPS = (1.0, 3.0)                                  # контраст в σ: внутри диапазона учителя 0,25–8σ
ZOOM_W = (250.0, 500.0, 1000.0)
ZOOM_F = (2, 4)
N_PLACES = 4
SEED = 7120
TOL_M = 60.0                                       # допуск ветки
BIN_M = 60.0
END_M = 200.0                                      # концы ложбины не считаются (короткая L сети)


def log(msg):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(msg, flush=True)
    with open(OUT_DIR / "_trg1.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def thr(js):
    j = json.loads(Path(js).read_text(encoding="utf-8"))
    return A4.A2C.logit_of(min(j["порог"]["линия"], 1 - 1e-7))


def az_for(ns_target):
    """Азимут линии (0–180°), у которого |n·s| ближе всего к нужному."""
    s = I.sun_dir(SUN_AZ)
    az = np.arange(0.0, 180.0, 0.1)
    v = np.array([abs(float(S._frame(a)[1] @ s)) for a in az])
    return float(az[np.argmin(np.abs(v - ns_target))])


def places(img, valid, meta, rng):
    """Куски P×P без пересечения с 8 окнами геолога (с запасом 1 км), заполнены ≥ 99 %."""
    boxes = I._geologist_boxes(meta, RES)
    H, W = valid.shape
    m = int(1000 / RES)
    out = []
    for _ in range(20000):
        r, c = int(rng.integers(0, H - P)), int(rng.integers(0, W - P))
        if any(not (r + P <= a0 - m or a1 + m <= r or c + P <= b0 - m or b1 + m <= c) for a0, b0, a1, b1 in boxes):
            continue
        if valid[r:r + P, c:c + P].mean() < 0.99:
            continue
        if any(abs(r - a) < P // 2 and abs(c - b) < P // 2 for a, b in out):
            continue
        out.append((r, c))
        if len(out) == N_PLACES:
            return out
    raise RuntimeError(f"нашлось только {len(out)} кусков")


def trough(az, w, amp):
    rng = np.random.default_rng(0)
    ins = S.insertion("ложбина", (P / 2, P / 2), az, LEN_M, amp, rng, bend=1.0, width_m=w, cv=0.0)
    ins["wig_seed"], ins["gaps"], ins["pieces"] = 0, [], [(-LEN_M / 2, LEN_M / 2)]
    return ins


def band_score(L, center, az, length_m, half_m, f=1):
    """Доли полос 60 м вдоль оси: max logit поперёк в ±half_m. L — карта с шагом RES·f; center, длины — в метрах/клетках 10 м."""
    u, n = S._frame(az)
    rr, cc = np.mgrid[0:L.shape[0], 0:L.shape[1]]
    dr, dc = (rr * f + (f - 1) / 2 - center[0]) * RES, (cc * f + (f - 1) / 2 - center[1]) * RES
    s, t = dr * u[0] + dc * u[1], dr * n[0] + dc * n[1]
    h = length_m / 2 - END_M
    m = (np.abs(s) <= h) & (np.abs(t) <= max(half_m, RES * f))
    b = np.floor((s[m] + h) / BIN_M).astype(int)
    mx = np.full(b.max() + 1, -np.inf)
    np.maximum.at(mx, b, L[m])
    return mx[np.isfinite(mx)]


def block(a, f):
    H, W = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:H, :W].reshape(H // f, f, W // f, f).mean(axis=(1, 3))


def logits(nets, img, dem, raw, valid):
    X = A4.feats(img, dem, raw, valid)
    return {k: net_(X) for k, net_ in nets.items()}


def load_nets():
    out = {}
    for k, (pt, _js) in NETS.items():
        net = A4.load_net4(pt)
        out[k] = (lambda X, net=net: A4.predict4(net, X)[0])
    return out


def run(time_only=False):
    from src.detection_limit import robust_sigma
    t0 = time.time()
    img, dem, raw, valid, meta = A4.load_site10("anabar")
    sig_i, sig_d = robust_sigma(img[valid]), S.relief_sigma(dem, valid)
    hi = {k: thr(js) for k, (_p, js) in NETS.items()}
    log(f"TRG1 {time.strftime('%d.%m.%Y %H:%M')}: σ снимка {sig_i:.4g}, σ рельефа {sig_d:.4g}; пороги logit "
        f"{ {k: round(v, 2) for k, v in hi.items()} }; азимут солнца {SUN_AZ}; загрузка {time.time() - t0:.0f} с")
    nets = load_nets()
    rng = np.random.default_rng(SEED)
    pl = places(img, valid, meta, rng)
    log(f"  куски (строка, столбец) {pl}")
    az = {k: az_for(v) for k, v in NS.items()}
    log(f"  азимуты линий {az}")
    rows = []

    def measure(tag, Lmap, a, w, f=1):
        c0 = P3 / 2 if f == 1 else P / 2                            # проба 3 — середина куска, проба 4 — весь кусок
        for net, L in Lmap.items():
            for zone, half in (("ось", TOL_M), ("ложбина", w / 2 + TOL_M)):
                mx = band_score(L, (c0, c0), a, LEN_M, half, f)
                rows.append(dict(tag, сеть=net, где=zone, доля=float(np.mean(mx >= hi[net])),
                                 медиана_max=float(np.median(mx))))

    for k, (r, c) in enumerate(pl):
        sl = (slice(r, r + P), slice(c, c + P))
        ci, cd, cr, cv = img[sl].copy(), dem[sl].copy(), raw[sl].copy(), valid[sl].copy()
        mid = (slice(OFF, OFF + P3), slice(OFF, OFF + P3))
        t1 = time.time()
        base = logits(nets, ci[mid], cd[mid], cr[mid], cv[mid])
        log(f"  кусок {k}: без врезки, {time.time() - t1:.0f} с")
        if time_only:
            return
        for ang, a in az.items():                                   # ложный фон: те же полосы без врезки
            for w in WIDTHS:
                measure(dict(проба=3, кусок=k, угол=ang, ширина=w, контраст=0.0, f=1), base, a, w)
        for ang, a in az.items():
            for w in WIDTHS:
                for amp in AMPS:
                    i2, d2, a2, _t = I.apply_plan6(ci, cd, cr, [trough(a, w, amp)], sig_i, sig_d, RES, cv, sun_az=SUN_AZ)
                    a2[~np.isfinite(cr)] = np.nan
                    measure(dict(проба=3, кусок=k, угол=ang, ширина=w, контраст=amp, f=1),
                            logits(nets, i2[mid], d2[mid], a2[mid], cv[mid]), a, w)
                    if ang == "поперёк солнца" and w in ZOOM_W:
                        for f in ZOOM_F:
                            zi, zd = block(i2, f), block(d2, f)
                            za = block(np.where(np.isfinite(a2), a2, np.nanmedian(a2)), f)
                            zv = block(cv.astype(float), f) > 0.999
                            measure(dict(проба=4, кусок=k, угол=ang, ширина=w, контраст=amp, f=f),
                                    logits(nets, zi, zd, za, zv), a, w, f)
            log(f"  кусок {k}, {ang}: готово, {time.time() - t1:.0f} с")
        for f in ZOOM_F:                                            # ложный фон уменьшенного куска
            zb = logits(nets, block(ci, f), block(cd, f), block(np.where(np.isfinite(cr), cr, np.nanmedian(cr)), f),
                        block(cv.astype(float), f) > 0.999)
            for w in ZOOM_W:
                measure(dict(проба=4, кусок=k, угол="поперёк солнца", ширина=w, контраст=0.0, f=f), zb,
                        az["поперёк солнца"], w, f)
        (OUT_DIR / "trg1_строки.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    summary(rows)
    log(f"TRG1 готово за {(time.time() - t0) / 60:.0f} мин")


def summary(rows):
    """Средние по кускам: доля полос ≥ порога."""
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["проба"], r["сеть"], r["где"], r["угол"], r["ширина"], r["контраст"], r["f"])].append(r["доля"])
    out = [dict(проба=k[0], сеть=k[1], где=k[2], угол=k[3], ширина=k[4], контраст=k[5], f=k[6],
                доля=float(np.mean(v)), мин=float(np.min(v)), макс=float(np.max(v)), кусков=len(v))
           for k, v in sorted(g.items(), key=str)]
    (OUT_DIR / "trg1_итог.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for net in NETS:
        for zone in ("ось", "ложбина"):
            log(f"\nПроба 3, {net}, {zone}: доля полос ≥ порога (среднее по кускам); контраст 0 — ложный фон")
            for ang in NS:
                for amp in (0.0,) + AMPS:
                    cells = [next((f'{o["доля"]:.2f} ({o["мин"]:.2f}–{o["макс"]:.2f})' for o in out if o["проба"] == 3 and o["сеть"] == net and o["где"] == zone
                                   and o["угол"] == ang and o["ширина"] == w and o["контраст"] == amp), np.nan)
                             for w in WIDTHS]
                    log(f"  {ang:15s} {amp:3.0f}σ: " + "  ".join(f"{w:4.0f} м {v}" for w, v in zip(WIDTHS, cells)))
            log(f"Проба 4, {net}, {zone}, поперёк солнца: уменьшение f")
            for amp in (0.0,) + AMPS:
                for f in (1,) + ZOOM_F:
                    pr = 3 if f == 1 else 4
                    cells = [next((f'{o["доля"]:.2f} ({o["мин"]:.2f}–{o["макс"]:.2f})' for o in out if o["проба"] == pr and o["сеть"] == net and o["где"] == zone
                                   and o["угол"] == "поперёк солнца" and o["ширина"] == w and o["контраст"] == amp
                                   and o["f"] == f), np.nan) for w in ZOOM_W]
                    log(f"  f={f} {amp:3.0f}σ: " + "  ".join(f"{w:4.0f} м {v}" for w, v in zip(ZOOM_W, cells)))


def real(segs):
    """Настоящие ложбины: концы оси в UTM; кусок P×P вокруг середины; замер при f = 1, 2, 4 (только уже присланные)."""
    img, dem, raw, valid, meta = A4.load_site10("anabar")
    boxes = I._geologist_boxes(meta, RES)
    hi = {k: thr(js) for k, (_p, js) in NETS.items()}
    nets = load_nets()
    for x1, y1, x2, y2 in segs:
        p1 = ((meta["y_top"] - y1) / RES, (x1 - meta["x0"]) / RES)
        p2 = ((meta["y_top"] - y2) / RES, (x2 - meta["x0"]) / RES)
        mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        m = 1000 / RES                                               # запас 1 км, как в places()
        if any(a0 - P / 2 - m <= mid[0] <= a1 + P / 2 + m and b0 - P / 2 - m <= mid[1] <= b1 + P / 2 + m
               for a0, b0, a1, b1 in boxes):
            log(f"  ложбина {x1},{y1}–{x2},{y2}: кусок задевает окно геолога — пропущена")
            continue
        r, c = int(mid[0] - P / 2), int(mid[1] - P / 2)
        sl = (slice(r, r + P), slice(c, c + P))
        L_m = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]) * RES)
        a = float(np.degrees(np.arctan2(p2[1] - p1[1], -(p2[0] - p1[0])))) % 360    # u = (−cos a, sin a)
        ci, cd, cr, cv = img[sl].copy(), dem[sl].copy(), raw[sl].copy(), valid[sl].copy()
        crf = np.where(np.isfinite(cr), cr, np.nanmedian(cr))
        for f in (1,) + ZOOM_F:
            Lm = logits(nets, *(block(x, f) if f > 1 else x for x in (ci, cd, crf)),
                        block(cv.astype(float), f) > 0.999 if f > 1 else cv)
            for net, L in Lm.items():
                mx = band_score(L, (P / 2, P / 2), a, L_m, TOL_M * 3, f)
                log(f"  ложбина {x1},{y1}–{x2},{y2} ({L_m:.0f} м, азимут {a:.0f}°), f={f}, {net}: доля полос ≥ порога "
                    f"{np.mean(mx >= hi[net]):.2f}, медиана max {np.median(mx):.1f} (порог {hi[net]:.1f})")



def pics():
    """Картинка для глаза (аудитор TRG1): где сеть отвечает на широкую ложбину — по оси или по бортам.
    Куски 0 и 1, поперёк солнца, 3σ, ширины 100 / 250 / 500 / 1000 м: снимок, logit ANZ4 и ANZ6 (контур — порог),
    профиль поперёк: медиана logit по полосам вдоль оси в зависимости от расстояния до оси."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.detection_limit import robust_sigma
    img, dem, raw, valid, meta = A4.load_site10("anabar")
    sig_i, sig_d = robust_sigma(img[valid]), S.relief_sigma(dem, valid)
    hi = {k: thr(js) for k, (_p, js) in NETS.items()}
    nets = load_nets()
    pl = places(img, valid, meta, np.random.default_rng(SEED))
    a = az_for(1.0)
    u, n = S._frame(a)
    mid = (slice(OFF, OFF + P3), slice(OFF, OFF + P3))
    V = 300                                            # показ ±3 км вокруг центра
    ws = (100.0, 250.0, 500.0, 1000.0)
    for k in (0, 1):
        r, c = pl[k]
        sl = (slice(r, r + P), slice(c, c + P))
        ci, cd, cr, cv = img[sl].copy(), dem[sl].copy(), raw[sl].copy(), valid[sl].copy()
        fig, ax = plt.subplots(len(ws), 4, figsize=(20, 5 * len(ws)))
        for j, w in enumerate(ws):
            i2, d2, a2, _t = I.apply_plan6(ci, cd, cr, [trough(a, w, 3.0)], sig_i, sig_d, RES, cv, sun_az=SUN_AZ)
            a2[~np.isfinite(cr)] = np.nan
            Lm = logits(nets, i2[mid], d2[mid], a2[mid], cv[mid])
            c0 = P3 // 2
            win = (slice(c0 - V, c0 + V), slice(c0 - V, c0 + V))
            ext = (-V * RES / 1000, V * RES / 1000, V * RES / 1000, -V * RES / 1000)
            im = i2[mid][win]
            ax[j, 0].imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99), extent=ext)
            ax[j, 0].set_title(f"кусок {k}: снимок с ложбиной {w:.0f} м, 3σ, поперёк солнца")
            rr, cc = np.mgrid[0:P3, 0:P3]
            dr, dc = (rr - c0) * RES, (cc - c0) * RES
            s, t = dr * u[0] + dc * u[1], dr * n[0] + dc * n[1]
            on = np.abs(s) <= LEN_M / 2 - END_M
            for q, (net, L) in enumerate(Lm.items()):
                ax[j, 1 + q].imshow(np.clip(L[win], -10, 20), cmap="magma", vmin=-10, vmax=20, extent=ext)
                ax[j, 1 + q].contour(L[win] >= hi[net], levels=[0.5], colors="cyan", linewidths=0.8,
                                     extent=(ext[0], ext[1], ext[3], ext[2]), origin="upper")
                ax[j, 1 + q].set_title(f"{net}: logit (голубой — ≥ порога {hi[net]:.1f})")
                tb = np.arange(-1500, 1501, 20)
                idx = np.digitize(t[on], tb)
                prof = [np.median(L[on][idx == i]) if np.any(idx == i) else np.nan for i in range(1, len(tb))]
                ax[j, 3].plot((tb[:-1] + 10), prof, label=net)
            ax[j, 3].axhline(hi["ANZ4"], ls=":", c="C0"); ax[j, 3].axhline(hi["ANZ6"], ls=":", c="C1")
            for x in (-w / 2, w / 2):
                ax[j, 3].axvline(x, c="gray", ls="--")
            ax[j, 3].set_title("медиана logit поперёк ложбины (серым — борта ±w/2)")
            ax[j, 3].set_xlabel("расстояние от оси, м"); ax[j, 3].legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"ложбины_кусок{k}.png", dpi=70)
        plt.close(fig)
        log(f"  картинка {OUT_DIR / f'ложбины_кусок{k}.png'}")

if __name__ == "__main__":
    if "--time" in sys.argv:
        run(time_only=True)
    elif "--run" in sys.argv:
        run()
    elif "--pics" in sys.argv:
        pics()
    elif "--real" in sys.argv:
        real([tuple(float(v) for v in s.split(",")) for s in sys.argv[sys.argv.index("--real") + 1:]])
