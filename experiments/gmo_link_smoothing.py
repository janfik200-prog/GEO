"""Ветка Б v0.10: сглаживание звеньев «путь» и «мобилизация» до свёртки — тест.

Зачем. Итог v0.10 Б рваный: в верхних 20 % — 287 пятен, 59 % из них —
одиночные ячейки (у карты ВНИГНИ — 15 пятен). Мелкий шум дают звенья
«путь» (доля шума 0.40: линеаменты видны только в части свит, близость к
разломам — узкая) и «мобилизация» (0.32: спектры только с открытых ячеек,
соседние ячейки попеременно держатся то на спектрах, то на К14). Сами
признаки описывают зону, а не ячейку 500 м, поэтому оценку звена разумно
усреднять по соседям до свёртки, а не сглаживать готовую карту.

Что делается. Оценка звена сглаживается гауссом с учётом пропусков
(`LINK_SMOOTH` в `gmo_knowledge_map_v0.py`; пропуск остаётся пропуском).
Основной вариант — П и М, σ = 1 ячейка (0.5 км). Для сравнения: σ 0.75 км;
все четыре звена; только итог (оформление).

Записано до расчёта. Сглаживание П и М принимается в рабочую ветку Б, если:
1. содержание карты не меняется: с v0.10 Б ρ ≥ 0.9 и верхние 20 %
   совпадают ≥ 70 %;
2. устойчиво к своей настройке: σ 0.5 и 0.75 км между собой — то же правило;
3. рваность уменьшается: пятен в верхних 20 % хотя бы вдвое меньше.
Сходство с ВНИГНИ и с геохимией — справочно.

Выход: `data/processed/link_smoothing_b.csv`, рисунок
`outputs/прочее/link_smoothing_b.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_link_smoothing``.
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
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gmo_k14_variants import compare, to_grid, vnigni_rho  # noqa: E402
from src import mapstyle, outputs  # noqa: E402

ARGV = ["--v0-10", "--вариант-б"]
RHO_MIN, TOP_MIN = 0.9, 0.70
П, М = "П путь", "М мобилизация"
ALL = ("И источник", М, П, "Н место накопления")


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def build(smooth: dict) -> pd.DataFrame:
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    km.configure(list(ARGV))
    km.LINK_SMOOTH = dict(smooth)
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(km.load())


def nan_gauss(g, s):
    ok = np.isfinite(g)
    w = ndimage.gaussian_filter(ok.astype(float), s)
    return np.where(ok, ndimage.gaussian_filter(np.where(ok, g, 0), s) / np.maximum(w, 1e-9), np.nan)


def patches(m, col="итог", k=0.2):
    g = to_grid(m, m[col].rank(pct=True))
    t = np.nan_to_num(g) >= 1 - k
    lab, n = ndimage.label(t)
    sz = np.bincount(lab.ravel())[1:]
    return n, float(np.mean(sz == 1))


def geochem_share(m):
    import geopandas as gpd
    from experiments import gmo_h11_svity_halos as h
    from src.anabar_inset import SHEET_CRS
    hal = gpd.read_file(h.SHP / "геохимические ореолы.shp").set_crs(SHEET_CRS, allow_override=True)
    L = hal[hal.label.astype(str).str.contains("Au")].union_all()
    near = gpd.GeoSeries(gpd.points_from_xy(m.x, m.y), crs=SHEET_CRS).distance(L).to_numpy() < 500
    return float(np.mean(m.итог.rank(pct=True).to_numpy()[near] >= 0.8))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    base = build({})
    runs = {"v0.10 Б (без сглаживания)": base,
            "П и М, σ 0.5 км": build({П: 1.0, М: 1.0}),
            "П и М, σ 0.75 км": build({П: 1.5, М: 1.5}),
            "все четыре звена, σ 0.5 км": build({l: 1.0 for l in ALL})}
    it = base.copy()
    g = nan_gauss(to_grid(base, base.итог), 1.0)
    it["итог"] = g[base.row, base.col]
    runs["только итог, σ 0.5 км (оформление)"] = it
    rows = []
    for name, m in runs.items():
        rho, top = compare(m.итог, base.итог)
        n, single = patches(m)
        rows.append({"вариант": name, "ρ с v0.10 Б": round(rho, 3), "верх 20 % с v0.10 Б": f"{top:.0%}",
                     "пятен в верхних 20 %": n, "одиночных": f"{single:.0%}",
                     **{f"пятен {l.split()[0]}": patches(m, f"звено {l}")[0] for l in (П, М)},
                     "ореолы Au в верх 20 % (справочно)": f"{geochem_share(m):.0%}",
                     "ρ с ВНИГНИ (справочно)": round(vnigni_rho(m), 3)})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    r2, t2 = compare(runs["П и М, σ 0.75 км"].итог, runs["П и М, σ 0.5 км"].итог)
    main_row = t.iloc[1]
    c1 = main_row["ρ с v0.10 Б"] >= RHO_MIN and float(main_row["верх 20 % с v0.10 Б"][:-1]) / 100 >= TOP_MIN
    c2 = r2 >= RHO_MIN and t2 >= TOP_MIN
    c3 = main_row["пятен в верхних 20 %"] * 2 <= t.iloc[0]["пятен в верхних 20 %"]
    print(t.to_string(index=False))
    print(f"\nП и М σ 0.5 км: 1) содержание {'да' if c1 else 'нет'}; 2) σ 0.5 против 0.75 км: ρ {r2:.3f}, "
          f"верх {t2:.0%} — {'да' if c2 else 'нет'}; 3) пятен вдвое меньше — {'да' if c3 else 'нет'}")
    t.to_csv(ROOT / "data/processed/link_smoothing_b.csv", index=False, encoding="utf-8-sig")

    show = ["v0.10 Б (без сглаживания)", "П и М, σ 0.5 км", "все четыре звена, σ 0.5 км"]
    ext = [base.x.min() - 250, base.x.max() + 250, base.y.min() - 250, base.y.max() + 250]
    fig, ax = plt.subplots(2, 3, figsize=(19, 12.5), constrained_layout=True)
    for j, name in enumerate(show):
        m = runs[name]
        rg = to_grid(m, m.итог.rank(pct=True))
        im = ax[0, j].imshow(rg, extent=ext, cmap="magma", vmin=0, vmax=1)
        ax[0, j].set_title(f"{name}: итог", fontsize=12)
        cat = np.where(np.isfinite(rg), (rg >= 0.8).astype(float), np.nan)
        ax[1, j].imshow(cat, extent=ext, cmap=ListedColormap(["#f2f2f2", "#7b4fa0"]), vmin=0, vmax=1,
                        interpolation="nearest")
        r = t.set_index("вариант").loc[name]
        ax[1, j].set_title(f"{name}: верхние 20 %\nпятен {r['пятен в верхних 20 %']}, ρ с v0.10 Б {r['ρ с v0.10 Б']}",
                           fontsize=12)
    fig.colorbar(im, ax=ax[0, :], shrink=0.7, label="ранг перспективности (0–1)")
    for a in ax.ravel():
        a.set_xlabel("x, м")
        a.set_ylabel("y, м")
        a.ticklabel_format(style="plain")
        a.tick_params(labelsize=7)
    fig.suptitle("Ветка Б v0.10: сглаживание звеньев до свёртки, лист R-48-XI,XII, ячейка 500 м", fontsize=14)
    out = outputs.png("link_smoothing_b.png")
    mapstyle.save_fig(fig, out, dpi=90)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
