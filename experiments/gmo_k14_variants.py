"""Ветка Б: К14 вдоль простирания и образ зоны меланжа по литературе.

Зачем. Карта v0.8 ветки Б вытянута на северо-запад (доля СЗ в рисунке итога
37 %). Разбор 29.11.2026: больше всего даёт К14 «магнитный дефицит в блоке»
(без него 37 → 24 %) — остаток поля `pf_mag_up1 − pf_mag_up10` повторяет
полосчатость магнитного поля, а полосы идут по простиранию гнейсов.
Магнетит, разрушенный в разломе, должен давать минимум относительно
соседей по той же полосе, а не относительно круглого окружения.

Литература (Тектоника, геодинамика и металлогения Якутии, 2001, с. 105–107):
зоны меланжа Анабарского щита (Котуйканская СЗ > 150 км, Билляхская 250 км ×
5–12 км) выражены гравитационным минимумом, а их краевые милонитовые швы —
интенсивными положительными линейными магнитными аномалиями; под чехлом
зоны прослеживаются по этим аномалиям. Это свой образ разломной зоны —
кандидат дополнить (и, по возможности, заменить) разломные зоны ВНИГНИ ⚠.

Каналы:
* `mag_deficit_strike` — `pf_mag_up1` минус среднее по отрезку вдоль
  простирания (окно L км через ячейку, азимут — главное направление
  магнитного поля по тензору структуры); меньше — лучше. С ограничением
  магнитоактивным блоком (как в базе) и без него.
* `melange` — ранг гравитационного минимума (остаток `gr_ost_35`, меньше —
  лучше) × меньший из рангов магнитного максимума (`gm_mag_ost_35`) на двух
  бортах: максимум по перпендикуляру к простиранию на расстоянии 1–W км по
  каждую сторону. Критерий К4м «образ зоны меланжа» в объекте
  «О1 разломная зона», вес 0.75 (наша оценка, не литература).

Записано до расчёта:
1. К14 вдоль простирания принимается, если (а) доля СЗ в итоге падает не
   меньше чем на 5 п. п. против v0.8 Б и (б) он устойчив к своим настройкам:
   окно 5 / 10 / 20 км и азимут ±15° — между собой ρ ≥ 0.9 и верхние 20 %
   совпадают ≥ 70 %.
2. Образ меланжа принимается, если (а) независимая сверка: канал выше в
   ячейках ближе 1 км к разломам ГГК-200, чем в остальных, AUC ≥ 0.6;
   (б) устойчив к своим настройкам: борт 4 / 6 / 8 км и азимут ±15°, то же
   правило ρ ≥ 0.9 и ≥ 70 %. Заменой зон ВНИГНИ он считается, только если
   карта без зон ВНИГНИ, но с меланжем, совпадает с картой с зонами
   (ρ ≥ 0.9, ≥ 70 %).
Сходство с картой ВНИГНИ — справочно, не критерий.

Выход: `data/processed/k14_variants_b.csv`, рисунок
`outputs/прочее/k14_variants_b.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_k14_variants``.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import mapstyle, outputs  # noqa: E402

ARGV = ["--v0-8", "--вариант-б"]
TOP, RHO_MIN, TOP_MIN = 0.2, 0.9, 0.70
GR_OST = ROOT / "data/SBORKA_DOP/geotiff/grav_mag__gr_ost_35.tif"
O7, K14 = "О7 реактивация и выщелачивание", "К14 магнитный дефицит в блоке"
O1, K4M = "О1 разломная зона", "К4м образ зоны меланжа"
VNIGNI = ("dist_tect1", "dist_tect2")


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def to_grid(df, v):
    nr, nc = int(df.row.max()) + 1, int(df.col.max()) + 1
    a = np.full((nr, nc), np.nan)
    a[df.row, df.col] = np.asarray(v, float)
    return a


def orient(a: np.ndarray) -> np.ndarray:
    """Доли рисунка С-Ю / СВ / В-З / СЗ, % (тот же способ, что в разборе 29.11)."""
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    a = ndimage.gaussian_filter(a, 1)
    gy, gx = np.gradient(a)
    gy = -gy
    J = lambda u, v: ndimage.gaussian_filter(u * v, 4)  # noqa: E731
    jxx, jyy, jxy = J(gx, gx), J(gy, gy), J(gx, gy)
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-12)
    az = (90 - (np.degrees(th) + 90)) % 180
    h, _ = np.histogram(az, bins=[0, 22.5, 67.5, 112.5, 157.5, 180], weights=coh * (jxx + jyy))
    h = np.r_[h[0] + h[4], h[1:4]]
    return 100 * h / h.sum()


def strike_of(a: np.ndarray) -> float:
    """Главный азимут простирания поля (0–180°, от севера по часовой)."""
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    gy, gx = np.gradient(ndimage.gaussian_filter(a, 2))
    gy = -gy
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    th = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))   # направление градиента от востока
    return (90 - th + 90) % 180                               # простирание ⟂ градиенту, азимут


def line_kernel(az: float, half: int) -> np.ndarray:
    k = np.zeros((2 * half + 1, 2 * half + 1))
    t = np.radians(az)
    for s in np.linspace(-half, half, 4 * half + 1):
        c, r = int(round(half + s * np.sin(t))), int(round(half - s * np.cos(t)))
        k[r, c] = 1
    return k


def nanconv(a, k):
    ok = np.isfinite(a)
    num = ndimage.convolve(np.where(ok, a, 0.0), k, mode="constant")
    den = ndimage.convolve(ok.astype(float), k, mode="constant")
    return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)


def deficit_strike(df, az, win_km, block=True):
    a = to_grid(df, df.pf_mag_up1)
    bg = nanconv(a, line_kernel(az, int(round(win_km * 1000 / 500 / 2))))
    d = pd.Series((a - bg)[df.row, df.col], index=df.index)
    if block:
        d = d.where(df.pf_mag_up10 > df.pf_mag_up10.median())
    return d


def side_max(a, az, w_km):
    """Максимум поля по перпендикуляру к простиранию на 1–w км по обе стороны."""
    t = np.radians(az + 90)
    n = int(round(w_km * 2))
    left = np.full(a.shape, -np.inf)
    right = np.full(a.shape, -np.inf)
    filled = np.where(np.isfinite(a), a, -np.inf)
    for s in range(2, n + 1):
        dc, dr = s * np.sin(t), -s * np.cos(t)
        for sign, acc in ((1, left), (-1, right)):
            sh = ndimage.shift(filled, (sign * dr, sign * dc), order=0, cval=-np.inf)
            np.maximum(acc, sh, out=acc)
    return np.where(np.isfinite(left), left, np.nan), np.where(np.isfinite(right), right, np.nan)


def melange(df, az, w_km):
    rk = lambda s: pd.Series(s).rank(pct=True).to_numpy()  # noqa: E731
    m = to_grid(df, df.gm_mag_ost_35)
    lft, rgt = side_max(m, az, w_km)
    fl = np.minimum(rk(lft[df.row, df.col]), rk(rgt[df.row, df.col]))
    g = rk(-df.gr_ost.to_numpy())
    return pd.Series(g * fl, index=df.index).where(df.gr_ost.notna() & df.gm_mag_ost_35.notna())


def build(df_extra: dict, k14=None, add_mel=False, drop_vnigni=False) -> pd.DataFrame:
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    km.configure(list(ARGV))
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
    for c, v in df_extra.items():
        df[c] = v.reindex(df.index) if isinstance(v, pd.Series) else v
    o7 = km.MODEL["М мобилизация"][O7]
    if k14 == "нет":
        o7.pop(K14, None)
    elif k14:
        o7[K14] = [(k14, "↓")]
    if add_mel:
        km.MODEL["И источник"][O1][K4M] = [("melange", "↑")]
        km.W_CRIT["К4м"] = 0.75
    if drop_vnigni:
        for l, objs in km.MODEL.items():
            for o, cr in objs.items():
                for c in cr:
                    cr[c] = [(f, h) for f, h in cr[c] if f not in VNIGNI]
        for c in VNIGNI:
            df[c] = np.nan
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(df)


def vnigni_rho(m):
    from src import criterial_target
    meta, prog = criterial_target.load_prognoz_grid()
    p = -np.asarray(prog).reshape(meta.prf, meta.pic)[m.row, m.col]
    ok = np.isfinite(p) & m.итог.notna().to_numpy()
    return spearmanr(m.итог[ok], p[ok]).statistic


def compare(a, b):
    rho = spearmanr(a, b, nan_policy="omit").statistic
    ta, tb = a.rank(pct=True) >= 1 - TOP, b.rank(pct=True) >= 1 - TOP
    return rho, (ta & tb).sum() / tb.sum()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    km = importlib.import_module("experiments.gmo_knowledge_map_v0")
    km.configure(list(ARGV))
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
    with rasterio.open(GR_OST) as r:
        df["gr_ost"] = [v[0] for v in r.sample(zip(df.x, df.y))]
    az0 = strike_of(to_grid(df, df.pf_mag_up1))
    print(f"Простирание магнитного поля по тензору структуры: {az0:.0f}°", flush=True)

    ch = {}
    for name, az, win, block in (("ds10", az0, 10, True), ("ds10_nb", az0, 10, False),
                                 ("ds5", az0, 5, True), ("ds20", az0, 20, True),
                                 ("ds10_m15", az0 - 15, 10, True), ("ds10_p15", az0 + 15, 10, True)):
        ch[name] = deficit_strike(df, az, win, block)
    for name, az, w in (("mel6", az0, 6), ("mel4", az0, 4), ("mel8", az0, 8),
                        ("mel6_m15", az0 - 15, 6), ("mel6_p15", az0 + 15, 6)):
        ch[name] = melange(df, az, w)

    # независимая сверка образа меланжа с разломами ГГК-200
    near = df.gf_dist_m < 1000
    ok = ch["mel6"].notna() & df.gf_dist_m.notna()
    auc = roc_auc_score(near[ok], ch["mel6"][ok])
    print(f"Образ меланжа против разломов ГГК-200 (ближе 1 км): AUC {auc:.3f}", flush=True)

    base = build({})
    runs = {"v0.8 Б (база)": base}
    plan = [("К14 нет", dict(k14="нет")),
            ("К14 вдоль простирания, 10 км", dict(k14="ds10")),
            ("К14 вдоль простирания, без блока", dict(k14="ds10_nb")),
            ("К14 вдоль, 5 км", dict(k14="ds5")), ("К14 вдоль, 20 км", dict(k14="ds20")),
            ("К14 вдоль, азимут −15°", dict(k14="ds10_m15")), ("К14 вдоль, азимут +15°", dict(k14="ds10_p15")),
            ("+ образ меланжа (борт 6 км)", dict(add_mel=True, mel="mel6")),
            ("+ меланж, борт 4 км", dict(add_mel=True, mel="mel4")),
            ("+ меланж, борт 8 км", dict(add_mel=True, mel="mel8")),
            ("+ меланж, азимут −15°", dict(add_mel=True, mel="mel6_m15")),
            ("+ меланж, азимут +15°", dict(add_mel=True, mel="mel6_p15")),
            ("меланж вместо зон ВНИГНИ", dict(add_mel=True, mel="mel6", drop_vnigni=True)),
            ("без зон ВНИГНИ, без меланжа", dict(drop_vnigni=True)),
            ("К14 вдоль 10 км + меланж", dict(k14="ds10", add_mel=True, mel="mel6"))]
    for name, kw in plan:
        extra = {c: ch[c] for c in ch}
        if kw.get("mel"):
            extra["melange"] = ch[kw.pop("mel")]
        runs[name] = build(extra, **kw)
        print(f"  {name}", flush=True)

    rows = []
    for name, m in runs.items():
        o = orient(to_grid(m, m.итог.rank(pct=True)))
        rho, top = compare(m.итог, base.итог)
        rows.append({"вариант": name, "СЗ, %": round(o[3]), "С-Ю, %": round(o[0]), "СВ, %": round(o[1]),
                     "В-З, %": round(o[2]), "ρ с базой": round(rho, 3), "верх 20 % с базой": f"{top:.0%}",
                     "мобилизация наблюдается, %": round(100 * m["звено М мобилизация"].notna().mean()),
                     "ρ с ВНИГНИ (справочно)": round(vnigni_rho(m), 3)})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)

    def stab(names, ref):
        out = []
        for n in names:
            rho, top = compare(runs[n].итог, runs[ref].итог)
            out.append((n, round(rho, 3), f"{top:.0%}", rho >= RHO_MIN and top >= TOP_MIN))
        return out
    st = stab(["К14 вдоль, 5 км", "К14 вдоль, 20 км", "К14 вдоль, азимут −15°", "К14 вдоль, азимут +15°"],
              "К14 вдоль простирания, 10 км")
    st += stab(["+ меланж, борт 4 км", "+ меланж, борт 8 км", "+ меланж, азимут −15°", "+ меланж, азимут +15°"],
               "+ образ меланжа (борт 6 км)")
    st += stab(["меланж вместо зон ВНИГНИ"], "v0.8 Б (база)")
    s = pd.DataFrame(st, columns=["вариант", "ρ с опорным", "верх 20 %", "устойчиво"])
    print(t.to_string(index=False))
    print("\nУстойчивость к своим настройкам (опорные: К14 вдоль 10 км; меланж борт 6 км; замена — против базы):")
    print(s.to_string(index=False))
    t.to_csv(ROOT / "data/processed/k14_variants_b.csv", index=False, encoding="utf-8-sig")
    s.to_csv(ROOT / "data/processed/k14_variants_b_stability.csv", index=False, encoding="utf-8-sig")

    show = [("v0.8 Б (база)", "итог"), ("К14 вдоль простирания, 10 км", "итог"),
            ("+ образ меланжа (борт 6 км)", "итог"), ("меланж вместо зон ВНИГНИ", "итог")]
    ext = [df.x.min() - 250, df.x.max() + 250, df.y.min() - 250, df.y.max() + 250]
    fig, ax = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
    panels = [("К14 в базе: остаток поля в блоке", to_grid(df, df.mag_deficit), "RdBu_r"),
              (f"К14 вдоль простирания {az0:.0f}°, окно 10 км", to_grid(df, ch["ds10"]), "RdBu_r"),
              (f"Образ зоны меланжа (AUC с разломами ГГК {auc:.2f})", to_grid(df, ch["mel6"]), "viridis")]
    for a, (title, g, cm) in zip(ax[0], panels):
        lo, hi = np.nanpercentile(g, [2, 98])
        im = a.imshow(g, extent=ext, cmap=cm, vmin=lo, vmax=hi)
        a.set_title(title, fontsize=11)
        fig.colorbar(im, ax=a, shrink=0.7, label="нТл (сборка полей)" if cm == "RdBu_r" else "балл 0–1")
    for a, (name, _) in zip(ax[1], show[1:]):
        m = runs[name]
        im = a.imshow(to_grid(m, m.итог.rank(pct=True)), extent=ext, cmap="magma", vmin=0, vmax=1)
        r = t.set_index("вариант").loc[name]
        a.set_title(f"{name}\nСЗ {r['СЗ, %']} % (база {t.iloc[0]['СЗ, %']} %), ρ с базой {r['ρ с базой']}", fontsize=11)
        fig.colorbar(im, ax=a, shrink=0.7, label="ранг перспективности")
    for a in ax.ravel():
        a.set_xlabel("x, м")
        a.set_ylabel("y, м")
        a.ticklabel_format(style="plain")
        a.tick_params(labelsize=7)
    fig.suptitle("Ветка Б: К14 вдоль простирания и образ зоны меланжа, лист R-48-XI,XII, 500 м", fontsize=14)
    out = outputs.png("k14_variants_b.png")
    mapstyle.save_fig(fig, out, dpi=90)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
