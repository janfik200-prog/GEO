"""Где наша карта на знаниях и карта ВНИГНИ расходятся — на геологической основе.

Для геолога: зоны верхних 20 % площади («обе карты», «только наша», «только
ВНИГНИ») показаны поверх геологической карты ГГК-200 и рядом — поверх
упрощённой схемы свит с факторами формулы ВНИГНИ (разломные зоны,
палеодолины, фации) и нашим главным отличием — контактом рифея с
фундаментом (предрифейское несогласие на поверхности). Крупные пятна
пронумерованы; их геология — в записке
`docs II presentation/Почему-карты-расходятся-черновик.md`.

Карта ВНИГНИ — заверка, не мишень. Ничего не подгоняется.

Запуск::

    python -X utf8 -m experiments.gmo_zones_geology v0_3d_b
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import anabar_inset, config, criterial_target, ggk200_base, mapstyle, outputs  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TOP = 0.2
SHP = ROOT / "data/Gis-integro/shp_dbf"
SVITY = ROOT / "data/processed/svita_labeled.gpkg"
MAIN = (105.98, 70.65, 108.02, 71.35)
ZONE_COL = {1: "#2ca02c", 2: "#1f77b4", 3: "#d62728"}
ZONE_NAME = {1: "в верхних 20 % у обеих", 2: "только у нашей карты", 3: "только у карты ВНИГНИ"}
SV_COL = {"архей и нижний протерозой": "#bdbdbd", "ильинская": "#c39bd3", "бурдурская": "#f9e79f",
          "лабастахская": "#f5cba7", "усть-ильинская": "#e6b0aa", "котуйканская": "#d7bde2",
          "юсмастахская": "#aeb6bf", "кембрий (немакит-далдынская, медвежинская)": "#a9dfbf"}
SV_SHORT = {"архей и нижний протерозой": "фундамент (архей)",
            "кембрий (немакит-далдынская, медвежинская)": "кембрий"}


def zones(ver: str) -> tuple[pd.DataFrame, object]:
    m = pd.read_parquet(ROOT / f"data/processed/knowledge_map_{ver}.parquet")
    meta, prog = criterial_target.load_prognoz_grid()
    vn = -np.asarray(prog, dtype=float).reshape(meta.prf, meta.pic)[m.row, m.col]
    to = m.итог.rank(pct=True).to_numpy() >= 1 - TOP
    tv = pd.Series(vn).rank(pct=True).to_numpy() >= 1 - TOP
    m["зона"] = np.select([to & tv, to & ~tv, ~to & tv], [1, 2, 3], 0)
    return m, meta


def cell_mesh(meta, m):
    """Углы ячеек 500 м в долготе-широте для pcolormesh."""
    c0 = m.iloc[0]
    x_left = c0.x - (c0.col + 0.5) * 500.0
    y_top = c0.y + (c0.row + 0.5) * 500.0
    rr, cc = np.mgrid[0:meta.prf + 1, 0:meta.pic + 1]
    tr = Transformer.from_crs(anabar_inset.SHEET_CRS, 4326, always_xy=True)
    return tr.transform(x_left + cc * 500.0, y_top - rr * 500.0)


def spots(m, meta, n_per_zone: int = 3):
    """Крупные пятна каждой зоны: номер, центр в долготе-широте, зона."""
    tr = Transformer.from_crs(anabar_inset.SHEET_CRS, 4326, always_xy=True)
    out, k = [], 1
    for z in (1, 2, 3):
        a = np.zeros((meta.prf, meta.pic), bool)
        a[m.row[m.зона == z], m.col[m.зона == z]] = True
        lab, _ = ndimage.label(ndimage.binary_closing(a, iterations=2), structure=np.ones((3, 3)))
        ids = pd.Series(lab[a]).value_counts().head(n_per_zone)
        for i in ids.index:
            r, c = np.nonzero(lab == i)
            sel = m[(m.row.isin(r)) & a[m.row, m.col]]
            sel = sel[lab[sel.row, sel.col] == i]
            lon, lat = tr.transform(sel.x.mean(), sel.y.mean())
            out.append({"№": k, "зона": z, "ячеек": int(ids[i]), "lon": lon, "lat": lat})
            k += 1
    return pd.DataFrame(out)


def layer(name: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(SHP / f"{name}.shp")
    return ggk200_base.to_lonlat(g.set_crs(anabar_inset.SHEET_CRS, allow_override=True))


def main() -> None:
    ver = sys.argv[1] if len(sys.argv) > 1 else "v0_3d_b"
    m, meta = zones(ver)
    lon, lat = cell_mesh(meta, m)
    img = np.full((meta.prf, meta.pic), np.nan)
    img[m.row, m.col] = np.where(m.зона > 0, m.зона, np.nan)
    sp = spots(m, meta)
    cm = ListedColormap([ZONE_COL[1], ZONE_COL[2], ZONE_COL[3]])

    sv = gpd.read_file(SVITY).to_crs(4326)
    base = sv[sv.svita == "архей и нижний протерозой"].union_all()
    rif = sv[sv.svita.isin([s for s in SV_COL if s.startswith(("иль", "бур", "лаб", "усть", "кот",
                                                               "юсм"))])].union_all()
    contact = gpd.GeoSeries([base.boundary.intersection(rif.buffer(0.002))], crs=4326)
    faults = pd.concat([layer(config.LAYER_FILES["tect1"]), layer(config.LAYER_FILES["tect2"])])
    paleo = layer(config.LAYER_FILES["paleo"])
    facies = layer(config.LAYER_FILES["facies"])

    fig, ax = plt.subplots(1, 2, figsize=(22, 10.5))
    # (а) скан ГГК-200 + зоны
    ggk200_base.draw(ax[0], bounds=MAIN, decimate=2, alpha=0.9, sheets=("R-48-XI,XII",))
    ax[0].pcolormesh(lon, lat, img, cmap=cm, vmin=0.5, vmax=3.5, alpha=0.45, zorder=2,
                     shading="flat")
    ax[0].set_title("а) Геологическая карта ГГК-200 и зоны верхних 20 % площади", fontsize=13)
    # (б) схема свит + факторы формулы + наш контакт + контуры зон
    for name, col in SV_COL.items():
        g = sv[sv.svita == name]
        if len(g):
            g.plot(ax=ax[1], color=col, linewidth=0, zorder=1)
    for z in (1, 2, 3):
        mask = np.where(img == z, 1.0, np.nan)
        ax[1].contour(0.5 * (lon[:-1, :-1] + lon[1:, 1:]), 0.5 * (lat[:-1, :-1] + lat[1:, 1:]),
                      np.nan_to_num(mask), levels=[0.5], colors=[ZONE_COL[z]], linewidths=2.8 if z == 1 else 2.0,
                      zorder=5)
    faults.boundary.plot(ax=ax[1], color="#7b241c", linewidth=1.0, linestyle="--", zorder=3)
    paleo.boundary.plot(ax=ax[1], color="#1a5276", linewidth=0.8, zorder=3)
    facies.boundary.plot(ax=ax[1], color="#7d6608", linewidth=0.6, linestyle=":", zorder=3)
    contact.plot(ax=ax[1], color="k", linewidth=2.0, zorder=4)
    ax[1].set_title("б) Свиты, факторы формулы ВНИГНИ и контур зон", fontsize=13)
    # подписи пятен: если центр рядом с уже подписанным — сдвиг с выноской
    placed = []
    for i, s in sp.iterrows():
        x, y = s.lon, s.lat
        while any(abs(x - px) < 0.1 and abs(y - py) < 0.035 for px, py in placed):
            y -= 0.045
        placed.append((x, y))
        sp.loc[i, ["tx", "ty"]] = x, y
    for a in ax:
        for _, s in sp.iterrows():
            a.annotate(str(int(s["№"])), (s.lon, s.lat), xytext=(s.tx, s.ty), fontsize=13,
                       fontweight="bold", ha="center", va="center", zorder=7,
                       arrowprops=(dict(arrowstyle="-", color="k", lw=0.8)
                                   if (s.tx, s.ty) != (s.lon, s.lat) else None),
                       bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=ZONE_COL[int(s.зона)],
                                 lw=2))
        a.set_xlim(MAIN[0], MAIN[2]); a.set_ylim(MAIN[1], MAIN[3])
        a.set_aspect(1 / np.cos(np.radians(71.0)))
        a.set_xlabel("долгота, ° в.д."); a.set_ylabel("широта, ° с.ш.")
    leg_a = [Patch(facecolor=ZONE_COL[z], alpha=0.6, label=ZONE_NAME[z]) for z in (1, 2, 3)]
    leg_b = ([Patch(facecolor=c, label=SV_SHORT.get(n, n + " свита")) for n, c in SV_COL.items()]
             + [Line2D([], [], color="k", lw=2, label="контакт рифея с фундаментом (несогласие)"),
                Line2D([], [], color="#7b241c", lw=1, ls="--", label="разломные зоны формулы ВНИГНИ"),
                Line2D([], [], color="#1a5276", lw=1, label="палеодолины формулы"),
                Line2D([], [], color="#7d6608", lw=1, ls=":", label="фации формулы")]
             + [Line2D([], [], color=ZONE_COL[z], lw=2.2, label="контур: " + ZONE_NAME[z])
                for z in (1, 2, 3)])
    ax[0].legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3,
                 fontsize=11, frameon=False)
    ax[1].legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3,
                 fontsize=9.5, frameon=False)
    fig.suptitle(f"Лист R-48-XI,XII: где наша карта на знаниях ({ver.replace('_', '.')}) и карта "
                 "ВНИГНИ ставят верхние 20 % площади. Цифры — крупные пятна (см. записку)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out = outputs.png(f"gmo_zones_geology_{ver}.png")
    mapstyle.save_fig(fig, out, dpi=110)
    sp.to_csv(ROOT / f"data/processed/zones_spots_{ver}.csv", index=False, encoding="utf-8-sig")
    print(sp.drop(columns=["tx", "ty"]).to_string(index=False))
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
