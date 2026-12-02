"""Архив для верификации прогноза на знаниях v0.10, ветка Б (лист R-48-XI,XII).

Все карты рисуются одним шаблоном: одинаковый размер и рамка, проекция листа
(Гаусс–Крюгер, осевой 105°, эллипсоид Красовского), градусная сетка с
подписями по рамке (меридианы через 20′, параллели через 10′), рамка листа,
масштабная линейка. Поэтому любые две картинки архива можно класть друг на
друга или листать подряд — ячейка в ячейку.

Состав архива:
* `01_итог` — итог v0.10 Б, верхние 20 %, звенья И/М/П/Н/С, уверенность,
  ведущие объекты звеньев, карта ВНИГНИ (только заверка) и сравнение с ней;
* `02_проверки_29-30.11` — магнитное поле с контуром прогноза, геохимия
  (точки и ореолы) и реки поверх обоих прогнозов, v0.9 Б и v0.10 Б без
  сглаживания со сравнением;
* `03_каналы` — каждый входной канал модели отдельно, в своих единицах;
* `04_критерии` — мера соответствия каждого критерия (0–1), то, что идёт в
  свёртку;
* `05_растры` — GeoTIFF итога, звеньев и уверенности в СК листа: значения
  500 м, значения 50 м, цветные 50 м; таблица ячеек CSV;
* `06_таблицы` — входы и веса, устойчивость, тесты;
* `Описание.md` / `Описание.docx`.

Выход: `outputs/верификация_v0_10_Б/` и zip рядом.

Запуск из корня: ``python -X utf8 -u -m experiments.verification_pack``.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import re
import shutil
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from pyproj import Transformer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.anabar_inset import SHEET_BOX, SHEET_CRS  # noqa: E402

DATE = "2026-11-30"
#: Ключ --статья: та же сборка по карте статьи (О12 0.5 / О13 1.0), отдельная
#: папка и архив; без ключа — рабочая карта (черные сланцы главные).
ARTICLE = "--статья" in sys.argv
SFX = "_статья" if ARTICLE else ""
OUT = ROOT / "outputs" / f"верификация_v0_10_Б{SFX}"
ZIP = ROOT / "outputs" / f"верификация_R-48-XI_XII_v0_10_Б{SFX}_{DATE}.zip"
PROC = ROOT / "data" / "processed"
TOPO = ROOT / "data" / "SBORKA_DOP" / "ТОПО"
MAG_TIF = ROOT / "data" / "SBORKA_DOP" / "geotiff" / "grav_mag__mg_all.tif"
DPI = 130
CELL = 500.0

# --- шаблон карты ------------------------------------------------------------
MARGIN = 6000.0
X0, Y0, X1, Y1 = SHEET_BOX[0] - MARGIN, SHEET_BOX[1] - MARGIN, SHEET_BOX[2] + MARGIN, SHEET_BOX[3] + MARGIN
FIG_W, AX_L, AX_B, AX_W = 11.4, 1.05, 1.35, 8.1
AX_H = AX_W * (Y1 - Y0) / (X1 - X0)
FIG_H = AX_B + AX_H + 1.15
LON_TICKS = [105 + k / 3 for k in range(2, 11)]          # 105°40′ … 108°20′ через 20′
LAT_TICKS = [70.5 + k / 6 for k in range(0, 7)]          # 70°30′ … 71°30′ через 10′
SHEET_LL = (106.0, 70 + 40 / 60, 108.0, 71 + 20 / 60)    # рамка листа R-48-XI,XII
TO_XY = Transformer.from_crs(4326, SHEET_CRS, always_xy=True)
FOOT = ("Лист R-48-XI,XII. Проекция Гаусса–Крюгера, осевой меридиан 105°, эллипсоид Красовского; "
        "ячейка 500 м. Серая линия — рамка листа.")


def dms(v: float, lat: bool) -> str:
    d = int(np.floor(v + 1e-9))
    m = int(round((v - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    return f"{d}°{m:02d}′" + (" с. ш." if lat else " в. д.")


def _cross(xs, ys, axis_val, along_x: bool):
    """Точка, где ломаная пересекает прямую x=axis_val (along_x=False) или y=axis_val."""
    a = np.asarray(xs if not along_x else ys)
    s = np.sign(a - axis_val)
    i = np.where(s[:-1] * s[1:] <= 0)[0]
    if not len(i):
        return None
    i = i[0]
    t = (axis_val - a[i]) / (a[i + 1] - a[i] + 1e-12)
    return xs[i] + t * (xs[i + 1] - xs[i]), ys[i] + t * (ys[i + 1] - ys[i])


def frame(title: str, sub: str = ""):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([AX_L / FIG_W, AX_B / FIG_H, AX_W / FIG_W, AX_H / FIG_H])
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.4)
    fig.text(0.5, 1 - 0.32 / FIG_H, title, ha="center", va="center", fontsize=14, weight="bold")
    if sub:
        fig.text(0.5, 1 - 0.62 / FIG_H, sub, ha="center", va="center", fontsize=10.5, color="0.25")
    fig.text(AX_L / FIG_W, 0.18 / FIG_H, FOOT, ha="left", va="bottom", fontsize=8, color="0.3")
    return fig, ax


def grid_lines(ax) -> None:
    """Градусная сетка поверх данных и подписи по рамке, как на сводных картах."""
    la = np.linspace(69.8, 72.2, 300)
    lo = np.linspace(104.5, 109.5, 300)
    for lon in LON_TICKS:
        x, y = TO_XY.transform(np.full_like(la, lon), la)
        ax.plot(x, y, color="0.35", lw=0.5, zorder=8)
        for yv, va, off in ((Y0, "top", -0.012), (Y1, "bottom", 0.012)):
            p = _cross(x, y, yv, along_x=True)
            if p and X0 < p[0] < X1:
                ax.text(p[0], yv + off * (Y1 - Y0), dms(lon, False), ha="center", va=va, fontsize=8,
                        clip_on=False, zorder=9)
    for lat in LAT_TICKS:
        x, y = TO_XY.transform(lo, np.full_like(lo, lat))
        ax.plot(x, y, color="0.35", lw=0.5, zorder=8)
        for xv, ha, off in ((X0, "right", -0.008), (X1, "left", 0.008)):
            p = _cross(x, y, xv, along_x=False)
            if p and Y0 < p[1] < Y1:
                ax.text(xv + off * (X1 - X0), p[1], dms(lat, True), ha=ha, va="center", fontsize=8,
                        clip_on=False, zorder=9)
    # рамка листа (трапеция в проекции)
    a, b, c, d = SHEET_LL
    ring = ([(lon, b) for lon in np.linspace(a, c, 50)] + [(c, lat) for lat in np.linspace(b, d, 50)] +
            [(lon, d) for lon in np.linspace(c, a, 50)] + [(a, lat) for lat in np.linspace(d, b, 50)])
    x, y = TO_XY.transform(*np.array(ring).T)
    ax.plot(x, y, color="0.45", lw=1.6, zorder=8)
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_xlabel("")
    ax.set_ylabel("")
    # масштабная линейка 10 км
    sx, sy = X0 + 1500, Y0 + 1700
    for k in range(2):
        ax.add_patch(plt.Rectangle((sx + k * 5000, sy), 5000, 450, facecolor="k" if k == 0 else "w",
                                   edgecolor="k", lw=0.8, zorder=9))
    for v in (0, 5, 10):
        ax.text(sx + v * 1000, sy + 750, f"{v}", ha="center", va="bottom", fontsize=7.5, zorder=9)
    ax.text(sx + 10600, sy + 225, "км", ha="left", va="center", fontsize=7.5, zorder=9)


def colorbar(fig, im, label: str, ticks=None, ticklabels=None) -> None:
    cax = fig.add_axes([(AX_L + AX_W + 0.95) / FIG_W, (AX_B + AX_H * 0.15) / FIG_H,
                        0.28 / FIG_W, AX_H * 0.7 / FIG_H])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    if ticklabels is not None:
        cb.ax.set_yticklabels(ticklabels)
    cb.set_label(label, fontsize=10)
    cb.ax.tick_params(labelsize=8.5)


def legend(fig, handles, ncol: int = 3) -> None:
    fig.legend(handles=handles, loc="upper center", ncol=ncol, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, (AX_B - 0.33) / FIG_H), handlelength=1.6, columnspacing=1.2,
               labelspacing=0.35)


def save(fig, folder: str, name: str) -> Path:
    p = OUT / folder / f"{safe(name)}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print("  ", p.relative_to(OUT), flush=True)
    return p


def safe(s: str) -> str:
    s = re.sub(r"[\\/:*?\"<>|]", "_", s)
    s = re.sub(r"\s+", "_", s.strip())
    return s[:120]


# --- данные --------------------------------------------------------------------
class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


class Grid:
    def __init__(self, m: pd.DataFrame):
        self.m = m
        self.nr, self.nc = int(m.row.max()) + 1, int(m.col.max()) + 1
        self.ext = [m.x.min() - CELL / 2, m.x.max() + CELL / 2, m.y.min() - CELL / 2, m.y.max() + CELL / 2]
        xs = m.groupby("col").x.mean().sort_index().to_numpy()
        ys = m.groupby("row").y.mean().sort_index().to_numpy()
        self.X, self.Y = np.meshgrid(xs, ys)

    def g(self, v) -> np.ndarray:
        a = np.full((self.nr, self.nc), np.nan)
        a[self.m.row.to_numpy(), self.m.col.to_numpy()] = np.asarray(v, dtype=float)
        return a

    def show(self, ax, v, **kw):
        kw.setdefault("interpolation", "nearest")
        return ax.imshow(self.g(v), extent=self.ext, zorder=2, **kw)

    def contour(self, ax, mask, color="k", lw=1.0, ls="-"):
        ax.contour(self.X, self.Y, np.nan_to_num(self.g(mask)).astype(float), levels=[0.5], colors=color,
                   linewidths=lw, linestyles=ls, zorder=6)


def rank(s) -> pd.Series:
    return pd.Series(np.asarray(s, dtype=float)).rank(pct=True)


def vnigni_rank(m: pd.DataFrame) -> pd.Series:
    """Карта ВНИГНИ на нашей сетке; шкала исходной формулы обратная — меняем знак."""
    from src import criterial_target
    meta, prog = criterial_target.load_prognoz_grid()
    p = -np.asarray(prog, dtype=float).reshape(meta.prf, meta.pic)[m.row, m.col]
    return rank(p)


def model_and_channels():
    km = importlib.import_module("experiments.gmo_knowledge_map_v0")
    km.configure(["--v0-10", "--вариант-б"] + (["--статья"] if ARTICLE else []))
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
    return km, df


# --- рисование типовых карт -----------------------------------------------------
def map_cont(G, v, folder, name, title, sub, label, cmap="viridis", vmin=None, vmax=None, top=None,
             pct_clip=True):
    fig, ax = frame(title, sub)
    a = np.asarray(v, dtype=float)
    if vmin is None and pct_clip and np.isfinite(a).any():
        vmin, vmax = np.nanpercentile(a, [2, 98])
        if vmin == vmax:
            vmin, vmax = np.nanmin(a), np.nanmax(a)
    im = G.show(ax, a, cmap=cmap, vmin=vmin, vmax=vmax)
    hd = []
    if top is not None:
        G.contour(ax, top, color="k", lw=1.0)
        hd.append(Line2D([], [], color="k", lw=1.0, label="верхние 20 % итога v0.10 Б"))
    grid_lines(ax)
    colorbar(fig, im, label)
    obs = np.isfinite(a).mean()
    hd.append(Patch(facecolor="white", edgecolor="0.6", label=f"пусто — не наблюдается (наблюдается {obs:.0%} ячеек)"))
    legend(fig, hd, ncol=2)
    return save(fig, folder, name)


def map_cat(G, codes, labels, colors, folder, name, title, sub, extra=None, ncol=3):
    fig, ax = frame(title, sub)
    G.show(ax, codes, cmap=ListedColormap(colors), vmin=-0.5, vmax=len(colors) - 0.5)
    if extra:
        extra(ax)
    grid_lines(ax)
    hd = [Patch(color=c, label=l) for c, l in zip(colors, labels)]
    legend(fig, hd, ncol=ncol)
    return save(fig, folder, name)


def top_compare(G, a, b, la, lb, folder, name, title, sub):
    ta, tb = np.asarray(a) >= 0.8, np.asarray(b) >= 0.8
    ok = np.isfinite(np.asarray(a, float)) & np.isfinite(np.asarray(b, float))
    code = np.where(ok, 0, np.nan)
    code[ta & tb] = 3
    code[ta & ~tb] = 1
    code[~ta & tb] = 2
    share = (ta & tb).sum() / max(ta.sum(), 1)
    return map_cat(G, code, ["ни в одной", f"только {la}", f"только {lb}", f"в обеих ({share:.0%} верхних 20 %)"],
                   ["#eeeeee", "#d62728", "#1f77b4", "#2ca02c"], folder, name, title, sub, ncol=4)


# --- разделы -------------------------------------------------------------------
LINKS = ["И источник", "М мобилизация", "П путь", "Н место накопления"]


def section_results(G, m, vn) -> None:
    F = "01_итог"
    r = rank(m.итог)
    top = (r >= 0.8).to_numpy()
    map_cont(G, r, F, "01_итог_v0_10_Б_ранг", "Прогноз золота на знаниях v0.10, ветка Б",
             "ранг итога по листу; контур — верхние 20 %", "ранг перспективности (0–1)",
             cmap="magma", vmin=0, vmax=1, top=top)
    map_cont(G, m.итог, F, "02_итог_v0_10_Б_значение", "Прогноз v0.10 Б: значение свёртки",
             "мягкое И по звеньям И, М, П, Н (геометрическое среднее), до перевода в ранг",
             "итог свёртки (0–1)", cmap="magma", vmin=0, vmax=float(np.nanmax(m.итог)))
    cls = np.select([r >= 0.9, r >= 0.8, r >= 0.7, r >= 0.5], [4, 3, 2, 1], 0).astype(float)
    cls[~np.isfinite(r)] = np.nan
    map_cat(G, cls, ["ниже медианы", "50–70 %", "70–80 %", "80–90 % (верхние 20 %)", "90–100 % (верхние 10 %)"],
            ["#f2f0f7", "#cbc9e2", "#9e9ac8", "#756bb1", "#54278f"], F, "03_итог_v0_10_Б_классы",
            "Прогноз v0.10 Б: классы по доле площади", "границы классов — процентили итога по листу", ncol=3)
    for k, l in enumerate(LINKS, start=4):
        map_cont(G, m[f"звено {l}"], F, f"{k:02d}_звено_{l}", f"Звено «{l}»",
                 "максимум по объектам звена, сглажено σ 0,5 км; пусто — звено не наблюдается",
                 "оценка звена (0–1)", cmap="magma", vmin=0, vmax=1, top=top)
    map_cont(G, m["звено С сохранность"], F, "08_звено_С_сохранность", "Звено «С сохранность»",
             "в итог не входит — множитель уверенности; 0 — рифей размыт", "оценка звена (0–1)",
             cmap="magma", vmin=0, vmax=1, top=top)
    map_cont(G, m.уверенность, F, "09_уверенность", "Уверенность прогноза v0.10 Б",
             "доля наблюдённых звеньев × сохранность", "уверенность (0–1)", cmap="cividis", vmin=0, vmax=1,
             top=top)
    pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
           "#17becf"]
    for k, l in enumerate(LINKS + ["С сохранность"], start=10):
        s = m[f"объект {l}"]
        objs = [o for o in s.value_counts().index]
        code = s.map({o: i for i, o in enumerate(objs)}).astype(float)
        labels = [f"{o} ({(s == o).mean():.0%})" for o in objs]
        map_cat(G, code, labels, pal[:len(objs)], F, f"{k:02d}_ведущий_объект_{l}",
                f"Звено «{l}»: какой объект даёт оценку", "объект с наибольшей взвешенной оценкой в ячейке",
                ncol=2)
    map_cont(G, vn, F, "15_карта_ВНИГНИ_ранг", "Критериальная карта ВНИГНИ (только заверка)",
             "ранг по листу; шкала исходной формулы обратная, приведена к «больше — перспективнее»",
             "ранг перспективности (0–1)", cmap="magma", vmin=0, vmax=1)
    top_compare(G, r, vn, "наш v0.10 Б", "ВНИГНИ", F, "16_верхние_20_наш_и_ВНИГНИ",
                "Верхние 20 % площади: наш прогноз v0.10 Б и карта ВНИГНИ", "справочно — карта ВНИГНИ не мишень")


def geochem_layers():
    from experiments import gmo_h11_svity_halos as h
    pts = gpd.read_file(h.SHP / "геохимическое_опробование.shp").set_crs(SHEET_CRS, allow_override=True)
    hal = gpd.read_file(h.SHP / "геохимические ореолы.shp").set_crs(SHEET_CRS, allow_override=True)
    el = lambda l: "Au" if "Au" in str(l) else ("U" if "U" in str(l) else "прочие")  # noqa: E731
    pts["эл"], hal["эл"] = pts.label.map(el), hal.label.map(el)
    riv = gpd.read_file(TOPO / "dnl.shp").set_crs(SHEET_CRS, allow_override=True)
    lak = gpd.read_file(TOPO / "dnara.shp").set_crs(SHEET_CRS, allow_override=True)
    return pts, hal, riv, lak


KIND = {1: ("литохимия, рыхлые", "o"), 2: ("литохимия, коренные", "s"), 5: ("шлихи", "^"), 4: ("проявления", "*")}
GCOL = {"Au": "#f5c400", "U": "#00e0c0", "прочие": "#9a9a9a"}


def section_night(G, m, vn, km, df) -> None:
    F = "02_проверки_29-30.11"
    r = rank(m.итог)
    top = (r >= 0.8).to_numpy()
    # магнитное поле
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(MAG_TIF) as src:
        w = from_bounds(G.ext[0], G.ext[2], G.ext[1], G.ext[3], src.transform)
        a = src.read(1, window=w, boundless=True, fill_value=np.nan).astype(float)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
    fig, ax = frame("Магнитное поле ΔTа и прогноз v0.10 Б", "сборка магнитного поля (mg_all); контур — верхние 20 % итога")
    lo, hi = np.nanpercentile(a, [2, 98])
    im = ax.imshow(a, extent=G.ext, cmap="RdBu_r", vmin=lo, vmax=hi, zorder=2)
    G.contour(ax, top)
    grid_lines(ax)
    colorbar(fig, im, "ΔTа, отн. ед. (сборка полей)")
    legend(fig, [Line2D([], [], color="k", lw=1, label="верхние 20 % итога v0.10 Б")], ncol=1)
    save(fig, F, "01_магнитное_поле_и_прогноз")

    pts, hal, riv, lak = geochem_layers()

    def overlay(rivers: bool):
        def f(ax):
            if rivers:
                lak.plot(ax=ax, color="#4a90d9", linewidth=0, zorder=3)
                riv[riv.DNL_WID != 16].plot(ax=ax, color="#4a90d9", linewidth=0.6, zorder=3)
                riv[riv.DNL_WID == 16].plot(ax=ax, color="#1f5fa8", linewidth=1.5, zorder=3)
            for e, g in hal.groupby("эл"):
                g.plot(ax=ax, color=GCOL[e], linewidth=2.6, zorder=4)
                g.plot(ax=ax, color="k", linewidth=0.6, zorder=4)
            for code, (_, mk) in KIND.items():
                for e, g in pts[pts.code == code].groupby("эл"):
                    ax.scatter(g.geometry.x, g.geometry.y, marker=mk, s=140 if mk == "*" else 45, c=GCOL[e],
                               edgecolors="k", linewidths=0.7, zorder=7)
        return f

    hd = [Line2D([], [], marker=mk, ls="", mfc="#cccccc", mec="k", ms=11 if mk == "*" else 7, label=lab)
          for lab, mk in KIND.values()]
    hd += [Line2D([], [], marker="o", ls="", mfc=c, mec="k", ms=7, label=f"точка: {e}") for e, c in GCOL.items()]
    hd += [Line2D([], [], color=c, lw=3, label=f"ореол: {e}") for e, c in GCOL.items()]
    hd += [Patch(color="#7b4fa0", label="верхние 20 % карты")]
    k = 2
    for rivers in (False, True):
        for nm, rr in (("наш_v0_10_Б", r), ("ВНИГНИ", vn)):
            fig, ax = frame(f"Геохимия{' и реки' if rivers else ''} поверх {'нашего прогноза v0.10 Б' if nm != 'ВНИГНИ' else 'карты ВНИГНИ'}",
                            "фиолетовое — верхние 20 % площади; 76 точек опробования, 14 ореолов; справочно — не мишень")
            cat = np.where(np.isfinite(rr), (rr.to_numpy() >= 0.8).astype(float), np.nan)
            G.show(ax, cat, cmap=ListedColormap(["#f2f2f2", "#7b4fa0"]), vmin=0, vmax=1)
            overlay(rivers)(ax)
            grid_lines(ax)
            h2 = hd + ([Line2D([], [], color="#4a90d9", lw=1, label="реки и водоёмы")] if rivers else [])
            legend(fig, h2, ncol=4)
            save(fig, F, f"{k:02d}_геохимия{'_реки' if rivers else ''}_{nm}")
            k += 1

    # v0.9 Б и v0.10 Б без сглаживания
    for nm, f, t in (("v0_9_Б", "knowledge_map_v0_9_b", "Прогноз v0.9, ветка Б"),
                     ("v0_10_Б_без_сглаживания", f"knowledge_map_v0_10_b_без_сгл{SFX}",
                      "Прогноз v0.10 Б без сглаживания звеньев")):
        mm = pd.read_parquet(PROC / f"{f}.parquet")
        mm = m[["row", "col"]].merge(mm, on=["row", "col"], how="left")
        rr = rank(mm.итог)
        map_cont(G, rr, F, f"{k:02d}_итог_{nm}", t, "ранг итога; контур — верхние 20 % рабочей v0.10 Б",
                 "ранг перспективности (0–1)", cmap="magma", vmin=0, vmax=1, top=top)
        k += 1
        label = "v0.9 Б" if nm == "v0_9_Б" else "без сглаживания"
        top_compare(G, r, rr, "v0.10 Б", label,
                    F, f"{k:02d}_верхние_20_v0_10_Б_и_{nm}", f"Верхние 20 %: рабочая v0.10 Б и {label}",
                    "что ушло и что пришло в верхние 20 %")
        k += 1


UNITS = {
    "lin_dist_m": "расстояние до линеамента рельефа, м", "gf_dist_m": "расстояние до разлома ГГК-200, м",
    "pf_mag_asig": "аналитический сигнал магнитного поля, отн. ед.",
    "gm_mag_ost_35": "остаточное магнитное поле, окно 17,5 км, отн. ед.",
    "dyke_dist_m": "расстояние до дайки ГГК-200, м", "dyke_dens": "плотность даек ГГК-200, отн. ед.",
    "ast_mgoh": "ASTER, индекс Mg-OH (2,33 мкм)", "ast_carb": "ASTER, карбонатный индекс (2,33 мкм)",
    "diaph_trace_dist_m": "расстояние до зоны диафтореза, м",
    "edge_gr_m": "расстояние до кромки гравитационного поля (смена знака тилта), м",
    "edge_mag_m": "расстояние до кромки магнитного поля (смена знака тилта), м",
    "gm_gr_1G_25": "модуль градиента поля силы тяжести, окно 12,5 км, отн. ед.",
    "ast_aloh": "ASTER, индекс Al-OH (серицит-мусковит)", "ast_alter": "ASTER, индекс гидротермальных изменений",
    "ast_ferric": "ASTER, окисное железо", "s2_iron_ox": "Sentinel-2, окисное железо b04/b02 (лето + июнь)",
    "l8_iron_ox": "Landsat-8, окисное железо", "ast_ferrous": "ASTER, закисное железо (железистые силикаты)",
    "l8_ferrous": "Landsat-8, закисное железо",
    "mag_deficit_strike": "магнитный дефицит вдоль простирания 136°, окно 10 км, отн. ед.",
    "basement_resid_m": "отклонение кровли фундамента от региональной плоскости, м",
    "lin_dens": "плотность линеаментов, км/км²", "gf_dens": "плотность разломов ГГК-200, отн. ед.",
    "nw_align": "согласованность простирания линеаментов с СЗ, отн. ед.",
    "gf_nw": "доля разломов СЗ-простирания, 0–1", "unc_dist": "расстояние до несогласия, м",
    "unc_fault": "сопряжение несогласия с разломной зоной, 0–1",
    "lin_node_dens": "плотность узлов пересечения линеаментов, отн. ед.",
    "gf_node_dist_m": "расстояние до узла пересечения разломов ГГК-200, м",
    "fold_convex": "выпуклость кровли фундамента (антиформа), отн. ед.",
    "dist_facies": "ВНИГНИ ⚠: расстояние до благоприятной фации, отн. ед.",
    "geo2_facies2": "ВНИГНИ ⚠: благоприятная фация (слой формулы), отн. ед.",
    "crust_dist_m": "расстояние до коры выветривания PR1-2, м",
    "ul_in500": "доля усть-ильинской свиты в срезе до 500 м, 0–1",
    "discord_m": "несогласное залегание выходов свит, м",
    "rif_thick": "мощность рифея, м", "basement_depth": "глубина кровли фундамента, м",
}


def section_features(G, m, km, df) -> pd.DataFrame:
    """Каналы (сырые значения) и критерии (мера 0–1) так, как они идут в свёртку."""
    d = m[["row", "col"]].merge(df, on=["row", "col"], how="left")
    svg = pd.read_parquet(km.SVITY_GRID, columns=["row", "col", "rif_thick", "basement_depth"])
    d = d.merge(svg, on=["row", "col"], how="left")
    rows, seen_ch, seen_cr = [], {}, {}
    for link, objs in km.MODEL.items():
        for obj, crits in objs.items():
            for crit, chans in crits.items():
                code = crit.split()[0]
                mem = []
                for f, how in chans:
                    mu = km.membership(d[f], how)
                    mem.append(mu)
                    rows.append({"звено": link, "объект": obj, "вес объекта": km.W_OBJ.get(obj, 1.0),
                                 "критерий": crit, "вес критерия": km.W_CRIT.get(code, 1.0), "канал": f,
                                 "что это": UNITS.get(f, ""), "функция принадлежности": str(how),
                                 "наблюдается, % ячеек": round(100 * d[f].notna().mean())})
                    seen_ch.setdefault(f, (crit, how))
                if crit not in seen_cr:
                    seen_cr[crit] = (pd.concat(mem, axis=1).mean(axis=1), [c for c, _ in chans], link, obj)
    F3, F4 = "03_каналы", "04_критерии"
    for f, (crit, how) in sorted(seen_ch.items(), key=lambda kv: (_num(kv[1][0]), kv[0])):
        code = crit.split()[0]
        lab = UNITS.get(f, f)
        cm = "viridis_r" if f.endswith("_m") and "resid" not in f and "discord" not in f else "viridis"
        map_cont(G, d[f], F3, f"{pad(code)}_{f}", f"Канал {f} ({code})", f"{crit}; функция {how}", lab, cmap=cm)
    for f in ("rif_thick", "basement_depth"):
        map_cont(G, d[f], F3, f"С_{f}", f"Канал {f} (звено С)", "сохранность: рифей размыт / кровля фундамента",
                 UNITS[f])
    for crit, (mu, chans, link, obj) in sorted(seen_cr.items(), key=lambda kv: _num(kv[0])):
        map_cont(G, mu, F4, pad(crit), f"Критерий {crit}", f"{obj}, звено «{link}»; каналы: {', '.join(chans)}",
                 "мера соответствия (0–1)", cmap="magma", vmin=0, vmax=1)
    return pd.DataFrame(rows)


def pad(s: str) -> str:
    """К1 -> К01: файлы ложатся по порядку номеров."""
    return re.sub(r"^К(\d+)", lambda mt: f"К{int(mt.group(1)):02d}", s)


def _num(crit: str) -> tuple:
    mt = re.match(r"К(\d+)(\D*)", crit)
    return (int(mt.group(1)), mt.group(2)) if mt else (999, crit)


UP = 10  # 500 м -> 50 м


def _tif(path, a, cell, G, bands=1, dtype="float32", nodata=-9999):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[-2], width=a.shape[-1], count=bands,
                       dtype=dtype, crs=SHEET_CRS, transform=from_origin(G.ext[0], G.ext[3], cell, cell),
                       nodata=nodata, compress="deflate", tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(a if bands > 1 else a[None])


def section_rasters(G, m, vn) -> None:
    """GeoTIFF в трёх видах: значения 500 м (как считает модель), значения 50 м
    (та же сетка, разбитая на 10×10 — значения ячеек не меняются, интерполяции
    нет) и цветные 50 м (RGBA, открываются как картинка с привязкой)."""
    F = OUT / "05_растры"
    for sub in ("500м_значения", "50м_значения", "50м_цветные"):
        (F / sub).mkdir(parents=True, exist_ok=True)
    lay = {"итог_v0_10_Б": (m.итог, "magma", 0, float(np.nanmax(m.итог))),
           "итог_v0_10_Б_ранг": (rank(m.итог), "magma", 0, 1),
           "итог_v0_10_Б_верхние_20": ((rank(m.итог) >= 0.8).astype(float).where(m.итог.notna()), "Purples", -0.3, 1),
           **{f"звено_{l.split()[0]}": (m[f"звено {l}"], "magma", 0, 1) for l in LINKS + ["С сохранность"]},
           "уверенность": (m.уверенность, "cividis", 0, 1), "ВНИГНИ_ранг": (vn, "magma", 0, 1)}
    for name, (v, cmap, lo, hi) in lay.items():
        a = G.g(v).astype("float32")
        _tif(F / "500м_значения" / f"{name}.tif", np.where(np.isfinite(a), a, -9999).astype("float32"), CELL, G)
        b = np.kron(a, np.ones((UP, UP), "float32"))
        _tif(F / "50м_значения" / f"{name}.tif", np.where(np.isfinite(b), b, -9999).astype("float32"),
             CELL / UP, G)
        rgba = (plt.get_cmap(cmap)(np.clip((np.nan_to_num(b) - lo) / (hi - lo), 0, 1)) * 255).astype("uint8")
        rgba[..., 3] = np.where(np.isfinite(b), 255, 0)
        _tif(F / "50м_цветные" / f"{name}.tif", np.moveaxis(rgba, -1, 0), CELL / UP, G, bands=4, dtype="uint8",
             nodata=None)
    cols = ["row", "col", "x", "y", "итог"] + [f"звено {l}" for l in LINKS + ["С сохранность"]] + \
           ["уверенность"] + [f"объект {l}" for l in LINKS + ["С сохранность"]]
    t = m[cols].copy()
    t.insert(5, "ранг итога", rank(m.итог).to_numpy())
    t["ранг ВНИГНИ"] = vn.to_numpy()
    t.to_csv(F / "ячейки_v0_10_Б.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
    print("   05_растры:", len(lay), "слоёв × 3 вида GeoTIFF + CSV", flush=True)


TABLES = {
    "v010_stability_b.csv": "устойчивость_к_настройкам_v0_10_Б.csv",
    "link_smoothing_b.csv": "тест_сглаживания_звеньев.csv",
    "b_replace_vnigni.csv": "тест_замены_слоёв_ВНИГНИ.csv",
    "k14_variants_b.csv": "тест_К14_вдоль_простирания.csv",
    "june_iron_test_b.csv": "тест_июньского_железа.csv",
    "geochem_rivers_v0_10_b.csv": "геохимия_в_верхних_20_справочно.csv",
}


def section_tables(inputs: pd.DataFrame) -> None:
    F = OUT / "06_таблицы"
    F.mkdir(parents=True, exist_ok=True)
    inputs.to_csv(F / "входы_и_веса_v0_10_Б.csv", index=False, encoding="utf-8-sig")
    for src, dst in TABLES.items():
        p = PROC / src
        if p.exists():
            shutil.copy2(p, F / dst)
        else:
            print("   нет таблицы", src)
    for p in sorted(PROC.glob("b_add_objects*.csv")):
        shutil.copy2(p, F / p.name.replace("b_add_objects", "тест_добавления_объектов"))


def readme(m, vn, inputs) -> None:
    from scipy.stats import spearmanr
    r = rank(m.итог)
    ok = np.isfinite(vn)
    rho = spearmanr(r[ok], vn[ok]).statistic
    top = ((r >= 0.8) & (vn >= 0.8)).sum() / (r >= 0.8).sum()
    n_png = {d.name: len(list(d.glob("*.png"))) for d in sorted(OUT.iterdir()) if d.is_dir()}
    txt = f"""# Прогноз золота на знаниях GEO 2.0, v0.10, ветка Б — материалы для верификации

Лист R-48-XI,XII, ячейка 500 м, {len(m)} ячеек. Дата сборки — {DATE[8:10]}.{DATE[5:7]}.{DATE[:4]}.

## Как читать карты

Все карты нарисованы одним шаблоном: одинаковый размер, одна рамка и один
масштаб, поэтому их можно листать подряд или накладывать друг на друга.

- Проекция листа: Гаусса–Крюгера, осевой меридиан 105°, эллипсоид Красовского.
- Градусная сетка: меридианы через 20′, параллели через 10′, подписи по рамке.
- Серая трапеция — рамка листа R-48-XI,XII (106°–108° в. д., 70°40′–71°20′ с. ш.).
- Белое внутри рамки — нет данных (за пределами съёмки или признак не наблюдается).
- Чёрный контур на картах звеньев и каналов — верхние 20 % итога v0.10 Б.

## Что такое ветка Б

Предметная модель: звенья «источник (И) — мобилизация (М) — путь (П) — место
накопления (Н)» и отдельно «сохранность (С)». Звено собирается из объектов,
объект — из критериев, критерий — из наблюдаемых каналов. Свёртка:

1. канал переводится в меру соответствия 0–1 (функция принадлежности);
2. внутри критерия каналы усредняются;
3. внутри объекта — взвешенное среднее по наблюдённым критериям × вес объекта;
4. звено — максимум по объектам; оценка звена сглаживается гауссом σ 0,5 км (пропуск остаётся пропуском);
5. итог — геометрическое среднее наблюдённых звеньев И, М, П, Н;
6. сохранность С в итог не входит, а умножает уверенность.

В ветке Б слои формулы ВНИГНИ заменены своими данными везде, где они есть; из
слоёв ВНИГНИ осталась только фация (К25, помечена ⚠). Карта ВНИГНИ — только
для заверки, не мишень.

## Состав

| папка | что внутри | карт |
|---|---|---|
| `01_итог` | итог (ранг, значение, классы), звенья И/М/П/Н/С, уверенность, ведущие объекты звеньев, карта ВНИГНИ и сравнение верхних 20 % | {n_png.get('01_итог', 0)} |
| `02_проверки_29-30.11` | магнитное поле с контуром прогноза; геохимия (точки и ореолы) и реки поверх обоих прогнозов; v0.9 Б и v0.10 Б без сглаживания со сравнением | {n_png.get('02_проверки_29-30.11', 0)} |
| `03_каналы` | каждый входной канал отдельно, в своих единицах (имя файла — код критерия и канал) | {n_png.get('03_каналы', 0)} |
| `04_критерии` | мера соответствия каждого критерия 0–1 — то, что идёт в свёртку | {n_png.get('04_критерии', 0)} |
| `05_растры` | GeoTIFF итога, верхних 20 %, звеньев, уверенности и ранга ВНИГНИ в СК листа, три вида (см. ниже); таблица ячеек CSV | — |
| `06_таблицы` | входы и веса; устойчивость к настройкам; тесты замены слоёв ВНИГНИ, К14, июньского железа, сглаживания | — |

## Основные числа

- Входов: {inputs.канал.nunique()} каналов, {inputs.критерий.nunique()} критериев,
  {inputs.объект.nunique()} объектов (полный список с весами — `06_таблицы/входы_и_веса_v0_10_Б.csv`).
- Устойчивость к настройкам: 12 из 12, ρ 0,917–1,000 (правило: ρ ≥ 0,9 и совпадение верхних 20 % ≥ 70 %).
- Сходство с картой ВНИГНИ (справочно): ρ {rho:.2f}; верхние 20 % совпадают на {top:.0%}.

## Растры

Все GeoTIFF — в СК листа (строка PROJ: `{SHEET_CRS}`). Три вида:

- `500м_значения` — значения так, как их считает модель: ячейка 500 м, 148 × 154, пропуск −9999;
- `50м_значения` — те же значения, каждая ячейка 500 м разбита на 10 × 10 по 50 м
  (1480 × 1540); интерполяции нет, числа ячеек не меняются — удобно накладывать на
  детальные слои; подробности, которых нет в расчёте 500 м, этот вид не добавляет;
- `50м_цветные` — то же 50 м, раскрашено как карты архива (RGBA, прозрачно вне
  данных); открывается как картинка с привязкой в любой ГИС.

В `ячейки_v0_10_Б.csv` — координаты центров ячеек 500 м в той же СК.
"""
    (OUT / "Описание.md").write_text(txt, encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    m = pd.read_parquet(PROC / f"knowledge_map_v0_10_b{SFX}.parquet")
    G = Grid(m)
    vn = vnigni_rank(m)
    km, df = model_and_channels()
    print("01 итог", flush=True)
    section_results(G, m, vn)
    print("02 проверки", flush=True)
    section_night(G, m, vn, km, df)
    print("03-04 каналы и критерии", flush=True)
    inputs = section_features(G, m, km, df)
    section_rasters(G, m, vn)
    section_tables(inputs)
    readme(m, vn, inputs)
    import subprocess
    subprocess.run([sys.executable, "-X", "utf8", "-m", "experiments.md_to_docx", str(OUT / "Описание.md")],
                   cwd=ROOT, check=True)
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, Path(OUT.name) / p.relative_to(OUT))
    print(f"Архив: {ZIP} ({ZIP.stat().st_size / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
