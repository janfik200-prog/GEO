"""К15 «серицит-мусковит» против геохимии — по просьбе 01.12.2026.

Зачем. Андреев предложил больше внимания уделить мусковиту и сравнить его с
геохимией. К15 в v0.10 Б — критерий объекта «О7 реактивация и выщелачивание»
(звено «мобилизация»): среднее двух каналов ASTER, `ast_aloh` (Al-OH,
серицит-мусковит) и `ast_alter` (индекс гидротермальных изменений), каждый
переведён в ранг по листу. Наблюдается только на открытом грунте внутри съёмки
ASTER — 29 % ячеек.

Что делается. Карта К15 только от 0.6 и выше (порог задан руководителем
проекта) поверх геохимического опробования (76 точек) и ореолов (14 линий) в
шаблоне архива верификации. То же отдельно для `ast_aloh` (мусковит без индекса
изменений). Таблица: доля ячеек с мерой ≥ 0.6 там, где есть геохимия, против
фона.

Сравнение только внутри наблюдённых ячеек: вне съёмки и под растительностью К15
не «низкий», а неизвестен. Контроль на реки: пробы стоят на реках (медиана
89 м), а у рек иная обнажённость, поэтому фон считается и по всему листу, и по
ячейкам ближе 500 м к реке. Это справочная сверка, не мишень и не критерий
отбора (точки и ореолы — не эталон).

Выход: `data/processed/k15_geochem.csv`, рисунки `outputs/прочее/k15_geochem*.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_k15_geochem``.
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
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import verification_pack as vp  # noqa: E402
from src import outputs  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

THR = 0.6
NEAR = 500.0


def k15_channels():
    import experiments.gmo_knowledge_map_v0 as km
    km.configure(["--v0-10", "--вариант-б"])
    with contextlib.redirect_stdout(io.StringIO()):
        df = km.load()
    m = pd.read_parquet(vp.PROC / "knowledge_map_v0_10_b.parquet")
    d = m[["row", "col", "x", "y"]].merge(df.drop(columns=["x", "y"], errors="ignore"), on=["row", "col"],
                                         how="left")
    crit = next(c for c in km.MODEL["М мобилизация"]["О7 реактивация и выщелачивание"] if c.startswith("К15"))
    chans = km.MODEL["М мобилизация"]["О7 реактивация и выщелачивание"][crit]
    mu = {f: km.membership(d[f], h) for f, h in chans}
    k15 = pd.concat(mu.values(), axis=1).mean(axis=1)
    return m, d, k15, mu


def cells_of(G, geom) -> np.ndarray:
    col = np.floor((geom.x.to_numpy() - G.ext[0]) / vp.CELL).astype(int)
    row = np.floor((G.ext[3] - geom.y.to_numpy()) / vp.CELL).astype(int)
    idx = np.full((G.nr, G.nc), -1)
    idx[G.m.row.to_numpy(), G.m.col.to_numpy()] = np.arange(len(G.m))
    ok = (row >= 0) & (row < G.nr) & (col >= 0) & (col < G.nc)
    out = np.full(len(row), -1)
    out[ok] = idx[row[ok], col[ok]]
    return out


def stats(G, v: pd.Series, pts, hal, riv) -> pd.DataFrame:
    val = v.to_numpy()
    obs = np.isfinite(val)
    hi = obs & (val >= THR)
    xy = gpd.GeoSeries(gpd.points_from_xy(G.m.x, G.m.y), crs=SHEET_CRS)
    near_riv = xy.distance(riv.union_all()).to_numpy() < NEAR
    base_all = hi.sum() / obs.sum()
    base_riv = (hi & near_riv).sum() / (obs & near_riv).sum()
    rows = [{"где": "весь лист (наблюдённые ячейки)", "ячеек всего": len(val), "наблюдается": int(obs.sum()),
             f"≥ {THR}": int(hi.sum()), "доля ≥ порога": base_all, "p против фона у рек": np.nan},
            {"где": f"у рек, ближе {NEAR:.0f} м (контроль)", "ячеек всего": int(near_riv.sum()),
             "наблюдается": int((obs & near_riv).sum()), f"≥ {THR}": int((hi & near_riv).sum()),
             "доля ≥ порога": base_riv, "p против фона у рек": np.nan}]

    def add(name, cells):
        cells = np.unique(cells[cells >= 0])
        o = cells[obs[cells]]
        k = int(hi[o].sum())
        rows.append({"где": name, "ячеек всего": len(cells), "наблюдается": len(o), f"≥ {THR}": k,
                     "доля ≥ порога": k / len(o) if len(o) else np.nan,
                     "p против фона у рек": binomtest(k, len(o), base_riv, alternative="greater").pvalue
                     if len(o) else np.nan})
    for e in ("Au", "U", "прочие"):
        add(f"точки опробования: {e}", cells_of(G, pts[pts.эл == e].geometry))
    for e in ("Au", "U", "прочие"):
        L = hal[hal.эл == e]
        if len(L):
            near = xy.distance(L.union_all()).to_numpy() < NEAR
            add(f"ореолы {e}: ячейки ближе {NEAR:.0f} м к линии", np.where(near)[0])
    t = pd.DataFrame(rows)
    t["доля ≥ порога"] = t["доля ≥ порога"].map(lambda x: f"{x:.0%}" if pd.notna(x) else "—")
    t["p против фона у рек"] = t["p против фона у рек"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "—")
    return t


def draw(G, v: pd.Series, title: str, sub: str, name: str, pts, hal, riv, lak, top=None) -> Path:
    fig, ax = vp.frame(title, sub)
    val = v.to_numpy()
    obs = np.where(np.isfinite(val), 0.0, np.nan)
    G.show(ax, obs, cmap=ListedColormap(["#e6e6e6"]), vmin=0, vmax=1)
    hi = np.where(np.isfinite(val) & (val >= THR), val, np.nan)
    im = G.show(ax, hi, cmap="YlOrRd", vmin=THR, vmax=1)
    lak.plot(ax=ax, color="#4a90d9", linewidth=0, zorder=3)
    riv[riv.DNL_WID != 16].plot(ax=ax, color="#4a90d9", linewidth=0.45, alpha=0.7, zorder=3)
    riv[riv.DNL_WID == 16].plot(ax=ax, color="#1f5fa8", linewidth=1.2, alpha=0.8, zorder=3)
    if top is not None:
        G.contour(ax, top, color="#5b2a86", lw=1.1)
    for e, g in hal.groupby("эл"):
        g.plot(ax=ax, color=vp.GCOL[e], linewidth=2.6, zorder=4)
        g.plot(ax=ax, color="k", linewidth=0.6, zorder=4)
    for code, (_, mk) in vp.KIND.items():
        for e, g in pts[pts.code == code].groupby("эл"):
            ax.scatter(g.geometry.x, g.geometry.y, marker=mk, s=140 if mk == "*" else 45, c=vp.GCOL[e],
                       edgecolors="k", linewidths=0.7, zorder=7)
    vp.grid_lines(ax)
    vp.colorbar(fig, im, f"мера соответствия, только ≥ {THR}")
    hd = [Line2D([], [], marker=mk, ls="", mfc="#cccccc", mec="k", ms=11 if mk == "*" else 7, label=lab)
          for lab, mk in vp.KIND.values()]
    hd += [Line2D([], [], marker="o", ls="", mfc=c, mec="k", ms=7, label=f"точка: {e}") for e, c in vp.GCOL.items()]
    hd += [Line2D([], [], color=c, lw=3, label=f"ореол: {e}") for e, c in vp.GCOL.items()]
    hd += [Patch(color="#e6e6e6", label=f"наблюдается, но < {THR}"),
           Patch(facecolor="white", edgecolor="0.6", label="не наблюдается (вне ASTER / закрыто)"),
           Line2D([], [], color="#4a90d9", lw=1, label="реки и водоёмы")]
    if top is not None:
        hd.append(Line2D([], [], color="#5b2a86", lw=1.1, label="верхние 20 % итога v0.10 Б"))
    vp.legend(fig, hd, ncol=5)
    out = outputs.png(f"{name}.png")
    fig.savefig(out, dpi=vp.DPI)
    plt.close(fig)
    print("Рисунок:", out, flush=True)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    m, d, k15, mu = k15_channels()
    G = vp.Grid(m)
    pts, hal, riv, lak = vp.geochem_layers()
    top = (m.итог.rank(pct=True) >= 0.8).to_numpy()
    res = []
    for name, v, title, sub in (
            ("k15_geochem", k15, f"К15 серицит-мусковит ≥ {THR} и геохимия",
             "К15 = среднее рангов ast_aloh (Al-OH) и ast_alter (изменения), ASTER; справочно — не мишень"),
            ("k15_geochem_aloh", mu["ast_aloh"], f"Мусковит (ASTER Al-OH, ast_aloh) ≥ {THR} и геохимия",
             "только канал Al-OH 2,2 мкм — серицит-мусковит, ранг по наблюдённым ячейкам; справочно")):
        draw(G, v, title, sub, name, pts, hal, riv, lak)
        t = stats(G, v, pts, hal, riv)
        t.insert(0, "слой", "К15" if name == "k15_geochem" else "ast_aloh")
        res.append(t)
    draw(G, k15, f"К15 ≥ {THR}, геохимия и верхние 20 % прогноза", "контур — верхние 20 % итога v0.10 Б",
         "k15_geochem_top20", pts, hal, riv, lak, top=top)
    t = pd.concat(res, ignore_index=True)
    pd.set_option("display.width", 220)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "data/processed/k15_geochem.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
