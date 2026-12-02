"""К24 «углеродистые алевропелиты» против К25 «благоприятная фация» — замечание 01.12.2026.

Замечание. На К24 (черносланцевая усть-ильинская свита в срезе до 500 м —
маска да / нет / нет данных) нужные черные сланцы на западе, а благоприятная
область К25 — на востоке: карты почти обратны друг другу.

Что делается. Обе карты в одной рамке: где совпадают, где расходятся; как это
отражается на звене «место накопления» (максимум по объектам О12 и О13).
Откуда К25: слой фаций ВНИГНИ `fasii` (дельтовая CODE_F=1 и лагунная CODE_F=2
фации), полная мера ближе 37 % площади листа к контуру фаций. Контуры фаций
есть только в восточной и центральной части листа.

Выход: рисунок `outputs/прочее/k24_k25_overlay.png`, числа в консоли.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_k24_k25_overlay``.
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
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import verification_pack as vp  # noqa: E402
from src import outputs  # noqa: E402
from src.anabar_inset import SHEET_CRS  # noqa: E402

K25_HI = 0.5


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    import experiments.gmo_knowledge_map_v0 as km
    km.configure(["--v0-10", "--вариант-б"])
    with contextlib.redirect_stdout(io.StringIO()):
        df = km.load()
    m = pd.read_parquet(vp.PROC / "knowledge_map_v0_10_b.parquet")
    d = m[["row", "col"]].merge(df, on=["row", "col"], how="left")
    crits = km.MODEL["Н место накопления"]["О13 грубообломочные фации"]
    k25 = pd.concat([km.membership(d[f], h) for f, h in crits["К25 благоприятная фация"]], axis=1).mean(axis=1)
    ul = d.ul_in500
    ok = ul.notna()
    rho = spearmanr(k25[ok], ul[ok]).statistic
    hi25 = (k25 >= K25_HI).to_numpy()
    u = ul.to_numpy()
    code = np.full(len(m), np.nan)
    code[(u == 0) & ~hi25] = 0
    code[(u == 1) & ~hi25] = 1
    code[(u == 0) & hi25] = 2
    code[(u == 1) & hi25] = 3
    code[np.isnan(u)] = 4
    lab = ["нет ни того, ни другого", "только черные сланцы (К24 = да)", f"только фация ВНИГНИ (К25 ≥ {K25_HI})",
           "и то, и другое", "К24 нет данных"]
    sh = [np.mean(code == k) for k in range(5)]
    H = m["звено Н место накопления"]
    print(f"ρ(К25, К24) = {rho:.2f}; доли: " + "; ".join(f"{l} {s:.0%}" for l, s in zip(lab, sh)))
    print(f"К25 средняя: где сланцы {k25[u == 1].mean():.2f}, где нет {k25[u == 0].mean():.2f}")
    print(f"звено Н ≥ 0.5 на {np.mean(H >= 0.5):.0%} листа; медиана Н: сланцы {H[u == 1].median():.2f}, "
          f"нет {H[u == 0].median():.2f}")

    G = vp.Grid(m)
    fig, ax = vp.frame("Черные сланцы (К24) и благоприятная фация ВНИГНИ (К25)",
                       f"ρ = {rho:.2f}: карты почти обратны; контуры — фации ВНИГНИ (fasii)")
    cols = ["#f2f2f2", "#303030", "#f0a23b", "#c0392b", "#ffffff"]
    G.show(ax, code, cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5)
    fas = gpd.read_file(ROOT / "data/Gis-integro/shp_dbf/fasii.shp").set_crs(SHEET_CRS, allow_override=True)
    fas[fas.CODE_F == 1].boundary.plot(ax=ax, color="#1f77b4", lw=1.2, zorder=5)
    fas[fas.CODE_F == 2].boundary.plot(ax=ax, color="#2ca02c", lw=1.2, zorder=5)
    vp.grid_lines(ax)
    hd = [Patch(facecolor=c, edgecolor="0.6", label=f"{l} ({s:.0%})") for c, l, s in zip(cols, lab, sh)]
    hd += [Line2D([], [], color="#1f77b4", lw=1.2, label="дельтовая фация ВНИГНИ (CODE_F=1)"),
           Line2D([], [], color="#2ca02c", lw=1.2, label="лагунная фация ВНИГНИ (CODE_F=2)")]
    vp.legend(fig, hd, ncol=3)
    out = outputs.png("k24_k25_overlay.png")
    fig.savefig(out, dpi=vp.DPI)
    plt.close(fig)
    print("Рисунок:", out)


if __name__ == "__main__":
    main()
