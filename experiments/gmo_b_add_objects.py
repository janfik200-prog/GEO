"""Ветка Б: недостающие объекты предметной модели — О12, О3 и свои диафториты.

Сверка v0.9 Б с предметной моделью (30.11.2026): данные есть, но в карту не
входят О12 (углеродистые алевропелиты, К24) и О3 (локальное несогласие, К8);
О6 (диафторез) в Б держится только на ASTER (29 % листа). Своих каналов
диафторитов в ветке Б нет — они только в ветке А.

Добавляется к v0.9 Б (каждое отдельно и все вместе):
* **О12, К24** (Н/III): усть-ильинская свита не глубже 500 м по карте свит
  (`ul_in500`) — заменитель средней и верхней пачек (свита на пачки не
  разделена, контур шире в 1.3–1.9 раза; на листе это аргиллиты шельфа, а не
  турбидиты ГМО — Г9). Вес объекта 0.5 — наша оценка, аналогия слабая.
* **О3, К8** (Н/III): несогласие выходов свит с пологим залеганием по карте
  свит (`discord_m`, остаток модели, м); канал не отличает несогласие от
  разлома со смещением и смены мощности — кандидат. Вес 0.5.
* **О6, К13а** (И/I): близость к зоне диафтореза, полная мера до 5 км, спад
  до 10 км (как в ветке А). Два источника: по геологической карте соседнего
  листа (`diaph_dist_m`) и продолжение по полям (`diaph_trace_dist_m`).

Записано до расчёта. Добавление принимается в тест ветки Б, если:
1. оно устойчиво к своим настройкам — между собой ρ ≥ 0.9 и верхние 20 %
   совпадают ≥ 70 %:
   О12 — `ul_in500` / доля свиты на поверхности `svk_ul` / кровля свиты не
   глубже 300 м, вес 0.5 / 0.75; О3 — ранг / доля площади 0.1 и 0.3; О6 —
   радиус 3–6 и 8–15 км;
2. проходит независимую проверку, где она есть:
   О3 — не дублирует разломы: |ρ| с расстоянием до разломов ГГК-200 < 0.5;
   справочно — 14 знаков залегания ГГК-200: ρ канала с расхождением угла
   падения (карта − модель) > 0;
   О6 — там, где диафторез близко (< 5 км), ASTER видит хлорит-эпидотовую
   полосу 2.33 мкм (`ast_mgoh`) чаще, чем далеко (> 10 км): AUC ≥ 0.6;
   О12 — независимой проверки нет (точки заверки — не мишень), только п. 1.
Изменение против v0.9 Б показывается, но не критерий. Сходство с ВНИГНИ —
справочно.

Выход: `data/processed/b_add_objects.csv`, рисунок
`outputs/прочее/b_add_objects.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_b_add_objects``.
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gmo_k14_variants import compare, to_grid, vnigni_rho  # noqa: E402
from src import mapstyle, outputs  # noqa: E402

ARGV = ["--v0-9", "--вариант-б"]
RHO_MIN, TOP_MIN = 0.9, 0.70
O12 = "О12 углеродистые алевропелиты (усть-ильинская)"
O3 = "О3 локальные несогласия (кандидат)"
O6 = "О6 диафторез"


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def extra_channels(df: pd.DataFrame) -> pd.DataFrame:
    g = pd.read_parquet(ROOT / "data/processed/svity_section_grid.parquet",
                        columns=["row", "col", "ul_in500", "ul_present", "ul_top_depth"])
    g["ul_in300"] = np.where(g.ul_present == 1, (g.ul_top_depth <= 300).astype(float),
                             np.where(g.ul_present == 0, 0.0, np.nan))
    df = df.merge(g[["row", "col", "ul_in500", "ul_in300"]], on=["row", "col"], how="left")
    df = df.merge(pd.read_parquet(ROOT / "data/processed/k23_svity_grid.parquet", columns=["row", "col", "svk_ul"]),
                  on=["row", "col"], how="left")
    if "discord_m" not in df:
        df = df.merge(pd.read_parquet(ROOT / "data/processed/section_channels.parquet",
                                      columns=["row", "col", "discord_m"]), on=["row", "col"], how="left")
    df = df.merge(pd.read_parquet(ROOT / "data/processed/diaphthorite_channel.parquet"), on=["row", "col"], how="left")
    return df


def build(o12=None, o3=None, o6=None):
    """o12 = (канал, вес); o3 = функция принадлежности; o6 = (канал, полная мера, предел), м."""
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    km.configure(list(ARGV))
    with contextlib.redirect_stdout(_Quiet()):
        df = extra_channels(km.load())
    if o12:
        km.MODEL["Н место накопления"][O12] = {"К24 углеродистые алевропелиты III.7": [(o12[0], "доля")]}
        km.W_OBJ[O12] = o12[1]
    if o3:
        km.MODEL["Н место накопления"][O3] = {"К8 несогласное залегание выходов свит": [("discord_m", o3)]}
        km.W_OBJ[O3] = 0.5
    if o6:
        km.MODEL["И источник"].setdefault(O6, {})["К13а близость к зоне диафтореза"] = [
            (o6[0], ("радиус", o6[1], o6[2]))]
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(df), df


def bedding_check(df: pd.DataFrame) -> tuple[float, int]:
    import geopandas as gpd
    from src.anabar_inset import SHEET_CRS
    b = pd.read_csv(ROOT / "data/processed/bedding_ggk200.csv")
    p = gpd.GeoSeries(gpd.points_from_xy(b.долгота, b.широта), crs=4326).to_crs(SHEET_CRS)
    d = df.dropna(subset=["discord_m"])
    idx = [((d.x - q.x) ** 2 + (d.y - q.y) ** 2).idxmin() for q in p]
    v = d.loc[idx, "discord_m"].to_numpy()
    diff = (b.угол_карта - b.угол_модель).abs().to_numpy()
    return spearmanr(v, diff).statistic, len(b)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    base, df = build()
    checks = {}
    ok = df.discord_m.notna() & df.gf_dist_m.notna()
    checks["О3: |ρ| с расстоянием до разломов ГГК (< 0.5)"] = round(spearmanr(df.discord_m[ok], df.gf_dist_m[ok]).statistic, 3)
    rb, nb = bedding_check(df)
    checks[f"О3: ρ с расхождением угла падения, {nb} знаков (> 0, справочно)"] = round(rb, 3)
    for c in ("diaph_dist_m", "diaph_trace_dist_m"):
        s = df[[c, "ast_mgoh"]].dropna()
        s = s[(s[c] < 5000) | (s[c] > 10000)]
        n_near = int((s[c] < 5000).sum())
        auc = roc_auc_score(s[c] < 5000, s.ast_mgoh) if 0 < n_near < len(s) else np.nan
        checks[f"О6 {c}: AUC ast_mgoh близко/далеко (≥ 0.6); ячеек близко с ASTER {n_near}"] = round(auc, 3)
    for k, v in checks.items():
        print(k, v, flush=True)

    plan = {
        "О12 ul_in500, вес 0.5": dict(o12=("ul_in500", 0.5)),
        "О12 доля на поверхности": dict(o12=("svk_ul", 0.5)),
        "О12 кровля ≤ 300 м": dict(o12=("ul_in300", 0.5)),
        "О12 вес 0.75": dict(o12=("ul_in500", 0.75)),
        "О3 ранг": dict(o3="↑"),
        "О3 доля площади 0.1": dict(o3=("площадь", 0.1, "↑")),
        "О3 доля площади 0.3": dict(o3=("площадь", 0.3, "↑")),
        "О6 по карте, 5–10 км": dict(o6=("diaph_dist_m", 5000.0, 10000.0)),
        "О6 по полям, 5–10 км": dict(o6=("diaph_trace_dist_m", 5000.0, 10000.0)),
        "О6 по полям, 3–6 км": dict(o6=("diaph_trace_dist_m", 3000.0, 6000.0)),
        "О6 по полям, 8–15 км": dict(o6=("diaph_trace_dist_m", 8000.0, 15000.0)),
        "все три вместе (О12, О3 ранг, О6 по полям)": dict(o12=("ul_in500", 0.5), o3="↑",
                                                         o6=("diaph_trace_dist_m", 5000.0, 10000.0)),
    }
    runs = {"v0.9 Б (база)": base}
    for name, kw in plan.items():
        runs[name] = build(**kw)[0]
        print(f"  {name}", flush=True)
    rows = []
    for name, m in runs.items():
        rho, top = compare(m.итог, base.итог)
        lead = m["объект Н место накопления"].value_counts(normalize=True)
        rows.append({"вариант": name, "ρ с v0.9 Б": round(rho, 3), "верх 20 % с v0.9 Б": f"{top:.0%}",
                     "О12 ведёт Н, %": round(100 * lead.get(O12, 0)), "О3 ведёт Н, %": round(100 * lead.get(O3, 0)),
                     "О6 ведёт И, %": round(100 * m["объект И источник"].value_counts(normalize=True).get(O6, 0)),
                     "ρ с ВНИГНИ (справочно)": round(vnigni_rho(m), 3)})
    t = pd.DataFrame(rows)
    st = []
    for ref, others in (("О12 ul_in500, вес 0.5", ["О12 доля на поверхности", "О12 кровля ≤ 300 м", "О12 вес 0.75"]),
                        ("О3 ранг", ["О3 доля площади 0.1", "О3 доля площади 0.3"]),
                        ("О6 по полям, 5–10 км", ["О6 по полям, 3–6 км", "О6 по полям, 8–15 км"])):
        for n in others:
            rho, top = compare(runs[n].итог, runs[ref].итог)
            st.append({"опорный": ref, "вариант": n, "ρ": round(rho, 3), "верх 20 %": f"{top:.0%}",
                       "устойчиво": "да" if rho >= RHO_MIN and top >= TOP_MIN else "нет"})
    s = pd.DataFrame(st)
    print(t.to_string(index=False))
    print(s.to_string(index=False))
    t.to_csv(ROOT / "data/processed/b_add_objects.csv", index=False, encoding="utf-8-sig")
    s.to_csv(ROOT / "data/processed/b_add_objects_stability.csv", index=False, encoding="utf-8-sig")
    pd.Series(checks).to_csv(ROOT / "data/processed/b_add_objects_checks.csv", encoding="utf-8-sig")

    ext = [df.x.min() - 250, df.x.max() + 250, df.y.min() - 250, df.y.max() + 250]
    fig, ax = plt.subplots(2, 4, figsize=(22, 11), constrained_layout=True)
    chans = [("О12: усть-ильинская не глубже 500 м", df.ul_in500, "Greys"),
             ("О3: несогласие выходов свит, м", df.discord_m.clip(upper=df.discord_m.quantile(0.95)), "magma_r"),
             ("О6: до диафторитов по карте, км", df.diaph_dist_m / 1000, "viridis_r"),
             ("О6: до диафторитов по полям, км", df.diaph_trace_dist_m / 1000, "viridis_r")]
    for a, (title, v, cm) in zip(ax[0], chans):
        im = a.imshow(to_grid(df, v), extent=ext, cmap=cm)
        a.set_title(title, fontsize=11)
        fig.colorbar(im, ax=a, shrink=0.7)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cm4 = ListedColormap(["#eeeeee", "#d62728", "#1f77b4", "#2ca02c"])
    tb = np.nan_to_num(to_grid(base, base.итог.rank(pct=True))) >= 0.8
    for a, name in zip(ax[1], ["О12 ul_in500, вес 0.5", "О3 ранг", "О6 по полям, 5–10 км",
                               "все три вместе (О12, О3 ранг, О6 по полям)"]):
        r = to_grid(runs[name], runs[name].итог.rank(pct=True))
        tm = np.nan_to_num(r) >= 0.8
        cat = np.where(np.isfinite(r), 0, np.nan)
        cat[tb & tm], cat[tb & ~tm], cat[~tb & tm] = 3, 1, 2
        a.imshow(cat, extent=ext, cmap=cm4, vmin=0, vmax=3, interpolation="nearest")
        rr = t.set_index("вариант").loc[name]
        a.set_title(f"{name}\nρ {rr['ρ с v0.9 Б']}, верх {rr['верх 20 % с v0.9 Б']}", fontsize=11)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.legend(handles=[Patch(color="#2ca02c", label="верх 20 % в обеих"), Patch(color="#d62728", label="ушло из верха"),
                        Patch(color="#1f77b4", label="пришло в верх")], loc="lower center", ncol=3, fontsize=11)
    fig.suptitle("Ветка Б: О12, О3 и свои диафториты поверх v0.9 Б, лист R-48-XI,XII, 500 м", fontsize=14)
    out = outputs.png("b_add_objects.png")
    mapstyle.save_fig(fig, out, dpi=85)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
