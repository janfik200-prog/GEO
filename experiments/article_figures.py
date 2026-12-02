"""Рисунки статьи в «Геоинформатику» (карта статьи: ключ ``--статья``).

Рисунки, которых нет в архиве верификации, плюс сборка готовых карт в
номера статьи. Нумерация — по черновику
`docs II presentation/Статья-Геоинформатика-черновик.md` (ред. 2):

1. положение листа: щит и лист ГГК-200;
2. рудообразующая система на разрезе платформы (схема);
3. модель как система: звенья → объекты → критерии → источники данных;
4. от скана к слою: разломы, дайки, кровля фундамента;
5. схема расчёта от слоёв к карте;
6. карты звеньев (сборка из архива `верификация_v0_10_Б_статья`);
7. роли объектов: разломная зона, кровля фундамента;
8. а — изученность, б — сохранность (из архива);
9. а — итог (из архива), б — обоснование двух участков;
10. графики проверки.

Выход: `outputs/статья_геоинформатика/рис_NN*.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.article_figures``
(после ``verification_pack --статья`` и ``article_checks_v010``).
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from pyproj import Transformer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import verification_pack as vp  # noqa: E402
from src import anabar_inset, ggk200_base  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

OUT = ROOT / "outputs" / "статья_геоинформатика"
ARCH = ROOT / "outputs" / "верификация_v0_10_Б_статья"
MAP = ROOT / "data/processed/knowledge_map_v0_10_b_статья.parquet"
DPI = 200
LINKS = ["И источник", "М мобилизация", "П путь", "Н место накопления"]
TO_LL = Transformer.from_crs(SHEET_CRS, 4326, always_xy=True)
TO_XY = Transformer.from_crs(4326, SHEET_CRS, always_xy=True)

#: Источник параметра критерия в литературе (разд. 6 статьи); прочие — квантиль.
PARAM_SRC = {
    "К2": "доля 10 % — Palomera и др., 2015",
    "К3": "доля 40 %, вес 0,75 — Palomera и др., 2015",
    "К9а": "доля 48 %, вес 0,5 — Kreuzer и др., 2025",
    "К25": "доля 37 % — Palomera и др., 2015",
    "К5": "вес 1 — Rabeau, 2009",
    "К15": "вес 1 — He и др., 2010",
    "К16": "вес 0,75 — He и др., 2010",
    "К17": "вес 0,5 — He и др., 2010",
    "К14": "вес 0,75 — He и др., 2010",
}
SRC_GROUPS = {
    "скан ГГК-200": "#8c564b",
    "свиты по разрезу (ГГК-200)": "#e377c2",
    "потенциальные поля": "#1f77b4",
    "спектральная съёмка": "#2ca02c",
    "рельеф": "#7f7f7f",
    "слой ВНИГНИ ⚠": "#d62728",
}


def src_group(s: str) -> list[str]:
    out = []
    if "ГГК-200" in s:
        out.append("скан ГГК-200")
    if "свит" in s:
        out.append("свиты по разрезу (ГГК-200)")
    if any(k in s for k in ("магнитка", "гравика", "поля")):
        out.append("потенциальные поля")
    if any(k in s for k in ("ASTER", "Sentinel", "Landsat")):
        out.append("спектральная съёмка")
    if "рельеф" in s or "линеамент" in s:
        out.append("рельеф")
    if "ВНИГНИ" in s:
        out.append("слой ВНИГНИ ⚠")
    return out


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  ", p.name, flush=True)
    return p


def load_model():
    import experiments.gmo_knowledge_map_v0 as km
    km.configure(["--v0-10", "--вариант-б", "--статья"])
    with contextlib.redirect_stdout(io.StringIO()):
        df = km.load()
    return km, df


# --------------------------------------------------------------------- рис. 1
SHEET_RING = ([106, 108, 108, 106, 106], [70 + 40 / 60, 70 + 40 / 60, 71 + 20 / 60, 71 + 20 / 60, 70 + 40 / 60])


def deg_ticks(ax) -> None:
    """Подписи осей в градусах и минутах."""
    def f(v):
        d = int(np.floor(v + 1e-9))
        mnt = int(round((v - d) * 60))
        if mnt == 60:
            d, mnt = d + 1, 0
        return f"{d}°{mnt:02d}′"
    ax.set_xticks([106 + k / 3 for k in range(7)])
    ax.set_xticklabels([f(v) for v in ax.get_xticks()], fontsize=8)
    ax.set_yticks([70 + 40 / 60 + k / 6 for k in range(5)])
    ax.set_yticklabels([f(v) for v in ax.get_yticks()], fontsize=8)


def fig1() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]
    anabar_inset.draw(a, legend=False, title=False)
    a.plot(*SHEET_RING, color="k", lw=2)
    a.set_xlim(*anabar_inset.LON)
    a.set_ylim(*anabar_inset.LAT)
    a.set_aspect(1 / np.cos(np.radians(71)))
    a.set_xlabel("долгота, ° в. д.")
    a.set_ylabel("широта, ° с. ш.")
    a.set_title("а — Анабарский щит и положение листа", fontsize=11)
    a.legend(handles=[Patch(facecolor="#f5c6bf", edgecolor=anabar_inset.SHIELD, label="Анабарский щит (выходы фундамента)"),
                      Patch(color=anabar_inset.RIPHEAN, label="рифей"),
                      Line2D([], [], color="k", lw=2, label="лист R-48-XI,XII")], loc="lower left", fontsize=8)
    b = ax[1]
    bounds = (105.95, 70.63, 108.15, 71.37)
    ggk200_base.draw(b, bounds=bounds, decimate=2, sheets=("R-48-XI,XII",), frames=False)
    b.plot(*SHEET_RING, color="k", lw=1.5)
    deg_ticks(b)
    sec = pd.read_csv(ROOT / "data/processed/sections_ggk200.csv")
    for nm, g in sec.groupby("разрез"):
        g = g.sort_values("км")
        b.plot(g.долгота, g.широта, color="#c00000", lw=1.6)
        b.text(g.долгота.iloc[0], g.широта.iloc[0], nm[0], color="#c00000", fontsize=10, weight="bold")
        b.text(g.долгота.iloc[-1], g.широта.iloc[-1], nm[-1], color="#c00000", fontsize=10, weight="bold")
    b.set_xlim(bounds[0], bounds[2])
    b.set_ylim(bounds[1], bounds[3])
    b.set_aspect(1 / np.cos(np.radians(71)))
    b.set_xlabel("долгота, ° в. д.")
    b.set_ylabel("широта, ° с. ш.")
    b.set_title("б — лист Госгеолкарты-200 и линии разрезов", fontsize=11)
    b.legend(handles=[Line2D([], [], color="#c00000", lw=1.6, label="геологические разрезы А–Б, В–Г")],
             loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, "рис_01_положение_листа")


# --------------------------------------------------------------------- рис. 2
def fig2() -> None:
    fig, ax = plt.subplots(figsize=(14, 6.4))
    x = np.linspace(0, 100, 401)
    surf = 0.25 + 0.03 * np.sin(x / 7)
    base = -1.25 + 0.016 * x - 0.18 * np.exp(-((x - 38) / 5) ** 2) + 0.12 * np.exp(-((x - 60) / 4) ** 2)
    ax.fill_between(x, -1.9, np.minimum(base, surf), color="#f5c6bf", zorder=1)
    units = [(0.0, 0.18, "#e8d9b5", "ильинская"), (0.18, 0.62, "#d9c48f", "бурдурская"),
             (0.62, 0.82, "#c9b27a", "лабазтахская"), (0.82, 9.0, "#55504a", "усть-ильинская\n(черные сланцы)")]
    for lo, hi, col, nm in units:
        y0, y1 = base + lo, np.minimum(base + hi, surf)
        ok = y1 > y0
        ax.fill_between(x, y0, y1, where=ok, color=col, zorder=2, lw=0)
    cam = x < 14
    ax.fill_between(x, surf - 0.12, surf, where=cam, color="#a6c8e0", zorder=3)
    ax.plot(x, base, color="k", lw=1.6, zorder=4)
    ax.plot(x, surf, color="#555", lw=1.0, zorder=4)
    # грубообломочная линза у подошвы
    lens = Polygon([[66, base[264] + 0.02], [80, base[320] + 0.02], [80, base[320] + 0.13], [66, base[264] + 0.11]],
                   closed=True, facecolor="#f2b04b", edgecolor="k", lw=0.6, zorder=3, hatch="..")
    ax.add_patch(lens)
    # разломы
    for xf, top, lab in ((30, base[120] - 0.02, "разлом под покровом"), (72, surf[288], "разлом, подновлённый\nпосле рифея")):
        ax.plot([xf - 1.5, xf + 1.5], [-1.9, top], color="#b00000", lw=2.2, zorder=5)
    ax.text(31.5, -1.82, "разлом\nпод покровом", color="#b00000", fontsize=8.5)
    ax.text(57, -1.82, "разлом, подновлённый\nпосле рифея", color="#b00000", fontsize=8.5)
    # зона диафтореза в фундаменте
    ax.add_patch(Rectangle((86, -1.9), 7, 1.55, facecolor="none", edgecolor="#6a3d9a", hatch="//", lw=0.8, zorder=3))

    def note(txt, xy, xytext, col):
        ax.annotate(txt, xy=xy, xytext=xytext, fontsize=9.5, color=col, weight="bold", zorder=8,
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.8))
    note("И — источник:\nзоны разломов, интрузии,\nдиафторез в фундаменте", (88, -1.2), (84, -0.15), "#6a3d9a")
    note("М — мобилизация:\nвыщелачивание у подновлённых\nразломов, палеоподнятия кровли", (72.6, -0.3), (52, 0.62), "#2ca02c")
    note("П — путь:\nразломы и поверхность\nнесогласия", (45, base[180] + 0.01), (36, -1.55), "#1f77b4")
    note("Н — место накопления:\nбазальный горизонт на несогласии,\nантиформы кровли, грубообломочные\nфации, черные сланцы, узлы разломов",
         (63, base[252] + 0.03), (60, -1.45), "#d62728")
    note("С — сохранность:\nпалеопонижение кровли\nпод покровом", (38, base[152] + 0.02), (5, -1.5), "#ff7f0e")
    note("запрет: рифей размыт,\nфундамент на поверхности", (97, surf[388] - 0.04), (80, 0.62), "#555555")
    ax.text(1, 0.33, "СЗ", fontsize=11, weight="bold")
    ax.text(97, 0.33, "ЮВ", fontsize=11, weight="bold")
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.9, 0.95)
    ax.set_xlabel("расстояние вдоль разреза, км (схематично)")
    ax.set_ylabel("высота, км (вертикальный масштаб увеличен ≈ 20 раз)")
    leg = [Patch(color="#f5c6bf", label="архейский фундамент"), Patch(color="#e8d9b5", label="рифей: ильинская"),
           Patch(color="#d9c48f", label="бурдурская"), Patch(color="#c9b27a", label="лабазтахская"),
           Patch(color="#55504a", label="усть-ильинская (черные сланцы)"), Patch(color="#a6c8e0", label="кембрий"),
           Patch(facecolor="#f2b04b", hatch="..", edgecolor="k", label="грубообломочные фации"),
           Patch(facecolor="none", edgecolor="#6a3d9a", hatch="//", label="зона диафтореза"),
           Line2D([], [], color="k", lw=1.6, label="кровля фундамента (несогласие)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=8.5, frameon=False)
    ax.set_title("Рудообразующая система золота на северном склоне Анабарского щита: звенья на схематическом разрезе",
                 fontsize=12)
    save(fig, "рис_02_система_на_разрезе")


# --------------------------------------------------------------------- рис. 3
def fig3(km) -> None:
    inp = pd.read_csv(ROOT / "data/processed/v010_b_inputs.csv")
    crit_src: dict[str, set] = {}
    for _, r in inp.iterrows():
        crit_src.setdefault(r.критерий, set()).update(src_group(r.источник))
    link_obj, obj_crit = [], []
    for link, objs in km.MODEL.items():
        for o, crits in objs.items():
            link_obj.append((link, o))
            for c in crits:
                obj_crit.append((o, c))
    # сохранность
    link_obj += [("С сохранность", "О14 палеопонижение кровли фундамента"), ("С сохранность", "О1 разлом под покровом"),
                 ("С сохранность", "запрет: рифей размыт")]
    obj_crit += [("О14 палеопонижение кровли фундамента", "К28г палеопонижение кровли ≤ 500 м"),
                 ("О1 разлом под покровом", "К28д кромка поля под рифеем"),
                 ("запрет: рифей размыт", "К28а рифей размыт полностью")]
    crit_src.update({"К28г палеопонижение кровли ≤ 500 м": {"свиты по разрезу (ГГК-200)"},
                     "К28д кромка поля под рифеем": {"потенциальные поля", "свиты по разрезу (ГГК-200)"},
                     "К28а рифей размыт полностью": {"свиты по разрезу (ГГК-200)"}})
    links = list(km.MODEL) + ["С сохранность"]
    objs = list(dict.fromkeys(o for _, o in link_obj))
    crits = list(dict.fromkeys(c for o in objs for oo, c in obj_crit if oo == o))
    srcs = list(SRC_GROUPS)
    X = {"L": 0.0, "O": 1.05, "C": 2.25, "S": 3.45}
    W = {"L": 0.5, "O": 0.66, "C": 0.8, "S": 0.5}
    H = max(len(crits), len(objs)) + 1
    pos = {}
    for k, items in (("L", links), ("O", objs), ("C", crits), ("S", srcs)):
        for i, it in enumerate(items):
            pos[(k, it)] = (X[k], H - (i + 0.5) * H / len(items))
    fig, ax = plt.subplots(figsize=(18, 13.5))
    lc = {"И источник": "#6a3d9a", "М мобилизация": "#2ca02c", "П путь": "#1f77b4", "Н место накопления": "#d62728",
          "С сохранность": "#ff7f0e"}
    multi = pd.Series([o for _, o in link_obj]).value_counts()

    def edge(a, b, **kw):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.plot([x0 + W[a[0]] / 2, x1 - W[b[0]] / 2], [y0, y1], **kw)
    for l, o in link_obj:
        edge(("L", l), ("O", o), color=lc[l], lw=2.6 if multi[o] > 1 else 1.0, alpha=0.85)
    for o, c in obj_crit:
        edge(("O", o), ("C", c), color="0.6", lw=0.8)
    for c, ss in crit_src.items():
        if ("C", c) in pos:
            for s_ in ss:
                edge(("C", c), ("S", s_), color=SRC_GROUPS[s_], lw=1.0, alpha=0.75)

    def box(key, text, fc, fs, tc="k"):
        x, y = pos[key]
        w = W[key[0]]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.36), w, 0.72, boxstyle="round,pad=0.02", fc=fc, ec="0.3",
                                    lw=0.6, zorder=5))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=6, color=tc)
    for l in links:
        box(("L", l), l, lc[l], 10, "white")
    for o in objs:
        box(("O", o), o.replace(" (кандидат)", "").replace(" (усть-ильинская)", ",\nусть-ильинская свита"),
            "#fff7d6" if multi[o] > 1 else "white", 7.6)
    for c in crits:
        box(("C", c), c, "white", 7.4)
    for s_ in srcs:
        box(("S", s_), s_.replace(" (", "\n("), SRC_GROUPS[s_], 8.8, "white")
    for k, t in (("L", "звенья\nрудообразующей системы"), ("O", "геологические объекты"), ("C", "поисковые критерии"),
                 ("S", "источники данных")):
        ax.text(X[k], H + 0.6, t, ha="center", va="bottom", fontsize=11, weight="bold")
    ax.set_xlim(-0.35, 3.8)
    ax.set_ylim(-0.6, H + 1.7)
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], color="0.2", lw=2.6, label="объект в нескольких звеньях (жёлтая заливка)"),
                       Line2D([], [], color="0.6", lw=0.8, label="объект → критерий"),
                       Line2D([], [], color="#8c564b", lw=1.0, label="критерий → источник данных (цвет источника)")],
              loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=9, frameon=False)
    ax.set_title("Модель золотого оруденения листа как система: звенья, объекты, критерии и источники данных",
                 fontsize=13)
    save(fig, "рис_03_модель_как_система")


# --------------------------------------------------------------------- рис. 4
def fig4(df, m) -> None:
    G = vp.Grid(m)
    d = m[["row", "col"]].merge(df, on=["row", "col"], how="left")
    svg = pd.read_parquet(ROOT / "data/processed/svity_section_grid.parquet", columns=["row", "col", "basement_depth"])
    d = d.merge(svg, on=["row", "col"], how="left")
    win = [("разломы", (587022.0, 7898884.0), "gf_dist_m", "расстояние до разлома, м", "viridis_r"),
           ("дайки", (573522.0, 7874384.0), "dyke_dist_m", "расстояние до дайки, м", "viridis_r")]
    fig, ax = plt.subplots(2, 3, figsize=(16, 10.5))
    for j, (nm, (cx, cy), col, lab, cm) in enumerate(win):
        half = 9000.0
        lo0, la0 = TO_LL.transform(cx - half, cy - half)
        lo1, la1 = TO_LL.transform(cx + half, cy + half)
        ggk200_base.draw(ax[0, j], bounds=(lo0, la0, lo1, la1), decimate=1, sheets=("R-48-XI,XII",), frames=False)
        ax[0, j].set_aspect(1 / np.cos(np.radians(71)))
        ax[0, j].set_title(f"{'аб'[j]} — скан ГГК-200: {nm}", fontsize=11)
        ax[0, j].set_xlabel("° в. д.")
        ax[0, j].set_ylabel("° с. ш.")
        a = ax[1, j]
        im = G.show(a, d[col], cmap=cm, vmin=0, vmax=float(np.nanpercentile(d[col], 60)))
        a.set_xlim(cx - half, cx + half)
        a.set_ylim(cy - half, cy + half)
        a.set_aspect("equal")
        a.set_title(f"{'гд'[j]} — слой: {lab.split(',')[0]}", fontsize=11)
        a.set_xlabel("x, км (Гаусс–Крюгер)")
        a.set_ylabel("y, км")
        a.set_xticks(a.get_xticks())
        a.set_xticklabels([f"{v / 1000:.0f}" for v in a.get_xticks()], fontsize=8)
        a.set_yticklabels([f"{v / 1000:.0f}" for v in a.get_yticks()], fontsize=8)
        fig.colorbar(im, ax=a, shrink=0.8, label=lab)
    # кровля фундамента — весь лист
    bounds = (105.95, 70.63, 108.15, 71.37)
    ggk200_base.draw(ax[0, 2], bounds=bounds, decimate=3, sheets=("R-48-XI,XII",), frames=False)
    sec = pd.read_csv(ROOT / "data/processed/sections_ggk200.csv")
    for nm, g in sec.groupby("разрез"):
        g = g.sort_values("км")
        ax[0, 2].plot(g.долгота, g.широта, color="#c00000", lw=1.4)
    ax[0, 2].set_xlim(bounds[0], bounds[2])
    ax[0, 2].set_ylim(bounds[1], bounds[3])
    ax[0, 2].set_aspect(1 / np.cos(np.radians(71)))
    ax[0, 2].set_title("в — свиты листа и линии разрезов", fontsize=11)
    deg_ticks(ax[0, 2])
    ax[0, 2].set_xlabel("° в. д.")
    ax[0, 2].set_ylabel("° с. ш.")
    a = ax[1, 2]
    im = G.show(a, d.basement_depth, cmap="cividis_r", vmin=0, vmax=1200)
    G.contour(a, (d.basement_depth <= 500).to_numpy(), color="w", lw=0.9)
    a.set_xlim(G.ext[0], G.ext[1])
    a.set_ylim(G.ext[2], G.ext[3])
    a.set_aspect("equal")
    a.set_title("е — кровля фундамента по свитам и разрезам", fontsize=11)
    a.set_xlabel("x, км (Гаусс–Крюгер)")
    a.set_ylabel("y, км")
    a.set_xticks(a.get_xticks())
    a.set_xticklabels([f"{v / 1000:.0f}" for v in a.get_xticks()], fontsize=8)
    a.set_yticklabels([f"{v / 1000:.0f}" for v in a.get_yticks()], fontsize=8)
    fig.colorbar(im, ax=a, shrink=0.8, label="глубина кровли, м (белая линия — 500 м)")
    fig.suptitle("От скана Госгеолкарты-200 к слою ГИС: разломы, дайки, кровля фундамента", fontsize=13)
    fig.tight_layout()
    save(fig, "рис_04_скан_слой")


# --------------------------------------------------------------------- рис. 5
def fig5() -> None:
    fig, ax = plt.subplots(figsize=(17, 8.2))
    ax.axis("off")
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 8.2)

    def box(x, y, w, h, text, fc, fs=8.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="0.25", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="0.2"))
    y, h, w, dx = 4.0, 1.9, 2.1, 2.4
    steps = [("Слои ГИС\nпризнаки\nна сетке 500 м", "#e8e8e8"),
             ("Мера 0–1\nфункция\nпринадлежности;\nдоля площади —\nиз аналогов", "#fff2cc"),
             ("Критерий\nсреднее мер\nизученных\nпризнаков", "#ddebf7"),
             ("Объект\nвзвешенное\nсреднее критериев\n× вес объекта", "#ddebf7"),
             ("Звено\nмаксимум\nпо объектам («или»);\nобъект — одному\nзвену в ячейке", "#e2f0d9"),
             ("Сглаживание\nзвена\nσ = 0,5 км;\nпропуск остаётся\nпропуском", "#e2f0d9"),
             ("Итог\nсреднее\nгеометрическое\nизученных звеньев\n(мягкое «и»)", "#fce4d6")]
    xs = [0.2 + i * dx for i in range(len(steps))]
    for x, (t, c) in zip(xs, steps):
        box(x, y, w, h, t, c)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(x0 + w, y + h / 2, x1, y + h / 2)
    box(0.2, 6.6, 6.9, 1.0, "Три состояния признака: изучен (мера 0–1; 0 — проверенное отсутствие)\n"
        "не изучен (нет данных, в среднее не входит) · исключён (геологический запрет)", "#f2f2f2")
    arrow(1.25, 6.6, 1.25, y + h)
    arrow(5.3, 6.6, xs[2] + w / 2, y + h)
    box(0.2, 0.6, 4.4, 1.6, "Карта сохранности\nпалеопонижения кровли фундамента,\nразломы под покровом;\nзапрет «рифей размыт»",
        "#f2f2f2")
    box(5.6, 0.6, 5.0, 1.6, "Граф знаний\nна каждой связи — вес, функция,\nцитата источника; из него —\nобоснование любого участка",
        "#f2f2f2")
    box(11.6, 0.6, 5.0, 1.6, "Карта изученности\nдоля звеньев рудообразующей\nсистемы, обеспеченных данными", "#f2f2f2")
    arrow(xs[0] + w / 2, y, 2.4, 2.2)
    arrow(8.1, 2.2, xs[3] + w / 2, y)
    arrow(xs[4] + w / 2, y, 14.1, 2.2)
    ax.text(8.5, 8.05, "Расчёт прогнозной карты: от слоёв ГИС к итогу и сопроводительным картам", ha="center",
            fontsize=13, weight="bold")
    save(fig, "рис_05_схема_расчёта")


# ---------------------------------------------------------------- рис. 6, 8б, 9а
def compose(paths: list[Path], ncol: int, name: str, labels: list[str]) -> None:
    ims = [Image.open(p).convert("RGB") for p in paths]
    w, h = ims[0].size
    nrow = int(np.ceil(len(ims) / ncol))
    canvas = Image.new("RGB", (w * ncol, h * nrow), "white")
    for i, im in enumerate(ims):
        canvas.paste(im.resize((w, h)), ((i % ncol) * w, (i // ncol) * h))
    from PIL import ImageDraw, ImageFont
    dr = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 60)
    except OSError:
        font = ImageFont.load_default()
    for i, lab in enumerate(labels):
        dr.text(((i % ncol) * w + 30, (i // ncol) * h + 20), lab, fill="black", font=font)
    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / f"{name}.png")
    print("  ", f"{name}.png", flush=True)


def fig6() -> None:
    f = ARCH / "01_итог"
    compose([f / "04_звено_И_источник.png", f / "05_звено_М_мобилизация.png", f / "06_звено_П_путь.png",
             f / "07_звено_Н_место_накопления.png"], 2, "рис_06_звенья", ["а", "б", "в", "г"])


# --------------------------------------------------------------------- рис. 7
def fig7(m) -> None:
    G = vp.Grid(m)
    top = (m.итог.rank(pct=True) >= 0.8).to_numpy()
    for k, (col, title, order, cols) in enumerate((
            ("разлом_закрыл", "Роль разломной зоны: какому звену она отдана в ячейке",
             ["П путь", "И источник", "Н место накопления"], ["#1f77b4", "#6a3d9a", "#d62728"]),
            ("несогласие_закрыло", "Роль кровли фундамента (несогласие, складки, палеорельеф, фации)",
             ["М мобилизация", "Н место накопления", "П путь"], ["#2ca02c", "#d62728", "#1f77b4"]))):
        s = m[col]
        code = s.map({o: i for i, o in enumerate(order)}).astype(float)
        fig, ax = vp.frame(title, "в каждой ячейке объект засчитывается одному звену; контур — верхние 20 % итога")
        G.show(ax, code, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5)
        G.contour(ax, top, color="k", lw=0.8)
        vp.grid_lines(ax)
        names = {"П путь": "путь растворов", "И источник": "источник (подводящий канал)",
                 "Н место накопления": "место накопления (ловушка)", "М мобилизация": "мобилизация (палеорельеф)"}
        vp.legend(fig, [Patch(color=c, label=f"{names[o]} — {(s == o).mean():.0%}") for o, c in zip(order, cols)] +
                  [Line2D([], [], color="k", lw=0.8, label="верхние 20 % итога")], ncol=2)
        fig.savefig(OUT / f"рис_07{'аб'[k]}_роль_{'разлома' if k == 0 else 'кровли'}.png", dpi=vp.DPI)
        plt.close(fig)
        print("   рис_07", "аб"[k], flush=True)


# --------------------------------------------------------------------- рис. 8а
def fig8a(m) -> None:
    G = vp.Grid(m)
    obs = m[[f"звено {l}" for l in LINKS]].notna()
    miss = obs.apply(lambda r: ", ".join(l.split()[1] for l, v in zip(LINKS, r) if not v), axis=1)
    cats = miss.value_counts().index.tolist()
    lab = {c: ("изучены все четыре звена" if c == "" else f"не изучено: {c}") for c in cats}
    code = miss.map({c: i for i, c in enumerate(cats)}).astype(float)
    cols = ["#d9ead3", "#f6b26b", "#e06666", "#999999"][:len(cats)]
    fig, ax = vp.frame("Изученность: сколько звеньев рудообразующей системы обеспечено данными",
                       "не изучено — нет данных для звена (не «нет признака»); контур — верхние 20 % итога")
    G.show(ax, code, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5)
    G.contour(ax, (m.итог.rank(pct=True) >= 0.8).to_numpy(), color="k", lw=0.8)
    vp.grid_lines(ax)
    vp.legend(fig, [Patch(color=c, label=f"{lab[k]} — {(miss == k).mean():.0%}") for k, c in zip(cats, cols)] +
              [Line2D([], [], color="k", lw=0.8, label="верхние 20 % итога")], ncol=2)
    fig.savefig(OUT / "рис_08а_изученность.png", dpi=vp.DPI)
    plt.close(fig)
    print("   рис_08а", flush=True)
    import shutil
    shutil.copy2(ARCH / "01_итог" / "08_звено_С_сохранность.png", OUT / "рис_08б_сохранность.png")
    shutil.copy2(ARCH / "01_итог" / "01_итог_v0_10_Б_ранг.png", OUT / "рис_09а_итог.png")


# --------------------------------------------------------------------- рис. 9б
def fig9b(km, df, m) -> None:
    d = m[["row", "col", "x", "y"]].merge(df.drop(columns=["x", "y"], errors="ignore"), on=["row", "col"], how="left")
    full = m[[f"звено {l}" for l in LINKS]].notna().all(axis=1)
    south = m.y < m.y.quantile(0.4)
    nw = (m.y > m.y.quantile(0.6)) & (m.x < m.x.quantile(0.4))
    hi = m[full & south].итог.idxmax()
    lo = m[full & nw].итог.idxmin()
    rank = m.итог.rank(pct=True)
    fig, ax = plt.subplots(1, 2, figsize=(17, 8.5))
    for a, i, ttl in zip(ax, (hi, lo), ("высокий участок на юге", "низкий участок на северо-западе")):
        lon, lat = TO_LL.transform(m.x[i], m.y[i])
        lines = [f"{ttl}: {lon:.3f}".replace(".", ",") + "° в. д., " + f"{lat:.3f}".replace(".", ",") + "° с. ш.",
                 f"итог {m.итог[i]:.2f}, ранг по листу {rank[i]:.2f}".replace(".", ","), ""]
        vals = []
        for l in LINKS:
            o = m[f"объект {l}"][i]
            v = m[f"звено {l}"][i]
            vals.append(v)
            lines.append(f"{l}: {v:.2f} ← {o}".replace("0.", "0,").replace("1.", "1,"))
            if l in km.HOST:
                hv = d[km.HOST[l][1]].clip(0, 1)[i]
                lines.append(f"     условие: вмещающие свиты из списка модели — {hv:.2f}".replace(".", ",") +
                             (" → звено ограничено нулём" if hv == 0 else ""))
            for c, chans in km.MODEL[l].get(o, {}).items():
                code = c.split()[0]
                mu = np.nanmean([km.membership(d[f], h)[i] for f, h in chans])
                ch = ", ".join(f for f, _ in chans)
                src = PARAM_SRC.get(code, "своё правило: квантиль или радиус по листу")
                lines.append(f"     {c}: {mu:.2f}".replace(".", ",") + f"  [{ch}; {src}]" if np.isfinite(mu)
                             else f"     {c}: не изучен  [{ch}]")
            lines.append("")
        weakest = LINKS[int(np.nanargmin(vals))]
        lines.append(f"ограничивает итог звено «{weakest}»")
        a.barh(range(4)[::-1], vals, color=["#6a3d9a", "#2ca02c", "#1f77b4", "#d62728"], height=0.6)
        a.set_yticks(range(4)[::-1])
        a.set_yticklabels(LINKS, fontsize=9)
        a.set_xlim(0, 1)
        a.set_xlabel("оценка звена (0–1, после сглаживания)")
        a.set_title(ttl, fontsize=12)
        a.text(0.0, -0.55, "\n".join(lines), transform=a.transAxes, va="top", ha="left", fontsize=8.2,
               family="DejaVu Sans")
    fig.subplots_adjust(bottom=0.62, wspace=0.35)
    fig.suptitle("Обоснование участка: от итога к звену, объекту, критерию, слою и источнику параметра", fontsize=13)
    save(fig, "рис_09б_обоснование_участков")
    return hi, lo


# --------------------------------------------------------------------- рис. 10
def fig10() -> None:
    st = pd.read_csv(ROOT / "data/processed/v010_stability_b_статья.csv")
    ac = pd.read_csv(ROOT / "outputs/metrics/article_checks_v010.csv")
    fig, ax = plt.subplots(1, 3, figsize=(20, 7), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
    # а — устойчивость
    a = ax[0]
    gf = ac[ac.блок == "разломы"]
    names = list(st.настройка) + [f"разломы: {n}" for n in gf.карта]
    rho = list(st["ρ с базовой"]) + list(gf["ρ с рабочей"])
    top = [float(str(v).rstrip("%")) / 100 for v in st["верх 20 % совпадает"]] + list(gf["верх 20 % с рабочей"])
    yy = np.arange(len(names))[::-1]
    a.barh(yy + 0.2, rho, height=0.38, color="#1f77b4", label="ρ с рабочей картой")
    a.barh(yy - 0.2, top, height=0.38, color="#ff7f0e", label="совпадение верхних 20 %")
    a.axvline(0.9, color="#1f77b4", ls="--", lw=1)
    a.axvline(0.7, color="#ff7f0e", ls="--", lw=1)
    a.set_yticks(yy)
    a.set_yticklabels(names, fontsize=8)
    a.set_xlim(0.5, 1.0)
    a.set_xlabel("ρ Спирмена / доля площади (пунктир — пороги 0,9 и 0,7)")
    a.set_title("а — устойчивость к настройкам модели и выделению разломов", fontsize=11)
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    # б — параметры из литературы
    b = ax[1]
    sim = ac[ac.блок == "сходство"].set_index("карта")
    geo = ac[ac.блок == "геохимия"]
    g20 = geo[geo.доля == 0.2].set_index("карта")
    var = ["v0.10 Б (рабочая)", "без долей площади из литературы", "без весов-рангов из литературы",
           "без параметров из литературы"]
    lab = ["рабочая", "без долей\nплощади", "без весов-\nрангов", "без того\nи другого"]
    xx = np.arange(len(var))
    b.bar(xx - 0.2, [sim.loc[v, "ρ с рабочей"] for v in var], width=0.38, color="#1f77b4", label="ρ с рабочей картой")
    b.axhline(0.9, color="#1f77b4", ls="--", lw=1)
    b.set_ylim(0, 1.05)
    b.set_ylabel("ρ с рабочей картой (пунктир — порог 0,9)")
    b2 = b.twinx()
    b2.bar(xx + 0.2, [g20.loc[v, "отн. ореолы"] for v in var], width=0.38, color="#f5c400", edgecolor="k", lw=0.5,
           label="ореолы Au: отношение")
    b2.scatter(xx + 0.2, [g20.loc[v, "нуль q95"] for v in var], marker="_", s=600, color="k", zorder=5,
               label="порог случайного уровня (95 %)")
    b2.set_ylabel("ореолы Au в верхних 20 %: отношение Мантеля — Хензеля")
    b2.set_ylim(0, 7)
    b.set_xticks(xx)
    b.set_xticklabels(lab, fontsize=9)
    b.set_title("б — что меняют параметры из литературы", fontsize=11)
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    # в — ореолы и пробы
    c = ax[2]
    rows = geo.copy()
    rows["подпись"] = [f"{'ВНИГНИ' if k == 'ВНИГНИ' else k.replace('v0.10 Б (рабочая)', 'наша рабочая').replace('v0.10 Б ', 'наша ').replace('контроль: свои подсвиты вместо фации ВНИГНИ', 'наша без фации ВНИГНИ')}, верх {int(d * 100)} %"
                       for k, d in zip(rows.карта, rows.доля)]
    rows = rows[~rows.карта.str.startswith("без ")]
    yy = np.arange(len(rows))[::-1]
    col = ["#d62728" if k == "ВНИГНИ" else "#1f77b4" for k in rows.карта]
    c.barh(yy, rows["отн. ореолы"], color=col, height=0.6)
    c.scatter(rows["нуль q95"], yy, marker="|", s=400, color="k", zorder=5, label="порог случайного уровня (95 %)")
    c.set_yticks(yy)
    c.set_yticklabels(rows.подпись, fontsize=8.5)
    c.set_xlabel("ореолы Au: отношение Мантеля — Хензеля «верхняя доля / остальная площадь»")
    c.set_title("в — согласие с ореолами золота, не участвовавшими в построении", fontsize=11)
    c.legend(handles=[Patch(color="#1f77b4", label="наша карта"), Patch(color="#d62728", label="карта ВНИГНИ"),
                      Line2D([], [], marker="|", ls="", ms=14, color="k", label="порог случайного уровня (95 %)")],
             fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "рис_10_проверка")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(MAP)
    km, df = load_model()
    step = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
    if "1" in step:
        fig1()
    if "2" in step:
        fig2()
    if "3" in step:
        fig3(km)
    if "4" in step:
        fig4(df, m)
    if "5" in step:
        fig5()
    if "6" in step:
        fig6()
    if "7" in step:
        fig7(m)
    if "8" in step:
        fig8a(m)
    if "9" in step:
        fig9b(km, df, m)
    if "10" in step:
        fig10()


if __name__ == "__main__":
    main()
