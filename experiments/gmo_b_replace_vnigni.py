"""Ветка Б: заменить оставшиеся слои формулы ВНИГНИ ⚠ своими данными.

Цель ветки Б (решение руководителя): дополнить данные ВНИГНИ своими, а по
возможности заменить. В v0.9 Б разломные зоны `dist_tect1/2` уже сняты —
карта без них та же (ρ 0.986). Осталось 9 слоёв формулы. По каждой группе —
снять слой ВНИГНИ и поставить на его место свой канал, где он есть:

| группа | слои ВНИГНИ ⚠ | свои каналы |
|---|---|---|
| разломы | `dens_tect` (К3), `geo2_fault_node` (К1) | уже в карте: разломы ГГК-200 и линеаменты — только снять |
| дайки | `dist_magm` (К9), `dens_magm` (К10) | дайки ГГК-200: `dyke_dist_m` (К9а, доля площади 0.06), `dyke_dens` (К10а), веса как у К9/К10 |
| коры | `dist_struct` (К19) | коры PR1-2 ГГК-200: `crust_dist_m` (К19а) |
| фации | `dist_facies`, `geo2_facies2` (К25) | грубообломочные подсвиты по разрезу `fac_coarse` (К25а, объект О13а, как в рабочей ветке А) |
| несогласие | `geo2_contact` (К7) | своё несогласие `unc_dist` уже в карте — только снять |
| палеодолины | `dist_paleo` (К26) | своего нет — только снять (проверка, несёт ли слой своё) |

Записано до расчёта (то же правило, что для зон 30.11.2026):
* замена принимается, если карта с заменой совпадает с v0.9 Б: ρ ≥ 0.9 и
  верхние 20 % совпадают ≥ 70 %; тогда слой ВНИГНИ в ветке Б не нужен —
  его работу делают свои данные;
* если нет — слой ВНИГНИ несёт то, чего в своих данных нет; он остаётся, а
  расхождение показывается на карте;
* все принятые замены вместе — тем же правилом против v0.9 Б.
Сходство с картой ВНИГНИ — справочно.

Выход: `data/processed/b_replace_vnigni.csv`, рисунок
`outputs/прочее/b_replace_vnigni.png`.

Запуск из корня: ``python -X utf8 -u -m experiments.gmo_b_replace_vnigni``.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gmo_k14_variants import compare, orient, to_grid, vnigni_rho  # noqa: E402
from src import mapstyle, outputs  # noqa: E402

ARGV = ["--v0-9", "--вариант-б"]
RHO_MIN, TOP_MIN = 0.9, 0.70
GROUPS = {
    "разломы": ("dens_tect", "geo2_fault_node"),
    "дайки": ("dist_magm", "dens_magm"),
    "коры": ("dist_struct",),
    "фации": ("dist_facies", "geo2_facies2"),
    "несогласие": ("geo2_contact",),
    "палеодолины": ("dist_paleo",),
}


class _Quiet(io.StringIO):
    def reconfigure(self, **_):
        pass


def build(groups: tuple[str, ...], add_own: bool = True) -> pd.DataFrame:
    km = importlib.reload(importlib.import_module("experiments.gmo_knowledge_map_v0"))
    km.configure(list(ARGV))
    with contextlib.redirect_stdout(_Quiet()):
        df = km.load()
    drop = {f for g in groups for f in GROUPS[g]}
    for objs in km.MODEL.values():
        for o in list(objs):
            for c in list(objs[o]):
                objs[o][c] = [(f, h) for f, h in objs[o][c] if f not in drop]
                if not objs[o][c]:
                    del objs[o][c]
            if not objs[o]:
                del objs[o]
    if add_own:
        if "дайки" in groups or "коры" in groups:
            df = df.merge(pd.read_parquet(km.CRUST_CH, columns=["row", "col", "crust_dist_m", "dyke_dist_m",
                                                                 "dyke_dens"]), on=["row", "col"], how="left")
        if "дайки" in groups:
            o4 = km.MODEL["И источник"].setdefault("О4 интрузии", {})
            o4["К9а близость к дайке (ГГК-200)"] = [("dyke_dist_m", ("площадь", 0.06))]
            o4["К10а плотность даек (ГГК-200)"] = [("dyke_dens", "↑")]
            km.W_CRIT.update({"К9а": km.W_CRIT.get("К9", 1.0), "К10а": km.W_CRIT.get("К10", 1.0)})
        if "коры" in groups:
            km.MODEL["Н место накопления"].setdefault("О10 коры выветривания", {})[
                "К19а близость к коре PR1-2"] = [("crust_dist_m", "↓")]
        if "фации" in groups:
            df = df.merge(pd.read_parquet(km.FACIES_CH, columns=["row", "col", "fac_coarse"]),
                          on=["row", "col"], how="left")
            km.MODEL["Н место накопления"][km.COARSE] = {
                "К25а грубообломочная подсвита у поверхности": [("fac_coarse", "↑")]}
            km.W_OBJ[km.COARSE] = km.W_OBJ.get("О13 грубообломочные фации", 1.0)
    with contextlib.redirect_stdout(_Quiet()):
        return km.build(df)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    base = build(())
    runs = {"v0.9 Б (база)": base}
    for g in GROUPS:
        runs[f"{g}: свои вместо ВНИГНИ"] = build((g,))
        print(f"  {g}", flush=True)
    rows = []

    def row(name, m):
        rho, top = compare(m.итог, base.итог)
        return {"вариант": name, "ρ с v0.9 Б": round(rho, 3), "верх 20 % с v0.9 Б": f"{top:.0%}",
                "замена принята": "да" if rho >= RHO_MIN and top >= TOP_MIN else "нет",
                "СЗ, %": round(orient(to_grid(m, m.итог.rank(pct=True)))[3]),
                "Н наблюдается, %": round(100 * m["звено Н место накопления"].notna().mean()),
                "ρ с ВНИГНИ (справочно)": round(vnigni_rho(m), 3)}
    for name, m in runs.items():
        rows.append(row(name, m))
        print(rows[-1], flush=True)
    ok = tuple(g for g in GROUPS if rows[list(GROUPS).index(g) + 1]["замена принята"] == "да")
    if ok:
        runs["все принятые замены вместе"] = build(ok)
        rows.append(row(f"все принятые вместе ({', '.join(ok)})", runs["все принятые замены вместе"]))
    runs["все 9 слоёв сняты, свои где есть"] = build(tuple(GROUPS))
    rows.append(row("все 9 слоёв сняты, свои где есть", runs["все 9 слоёв сняты, свои где есть"]))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(ROOT / "data/processed/b_replace_vnigni.csv", index=False, encoding="utf-8-sig")

    names = list(GROUPS)
    fig, ax = plt.subplots(2, 4, figsize=(22, 11), constrained_layout=True)
    ext = [base.x.min() - 250, base.x.max() + 250, base.y.min() - 250, base.y.max() + 250]
    show = [("v0.9 Б (база)", None)] + [(f"{g}: свои вместо ВНИГНИ", g) for g in names] + \
           [("все 9 слоёв сняты, свои где есть", None)]
    tb = np.nan_to_num(to_grid(base, base.итог.rank(pct=True))) >= 0.8
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(["#eeeeee", "#d62728", "#1f77b4", "#2ca02c"])
    for a, (name, _) in zip(ax.ravel(), show):
        m = runs[name]
        r = to_grid(m, m.итог.rank(pct=True))
        if name == "v0.9 Б (база)":
            im = a.imshow(r, extent=ext, cmap="magma", vmin=0, vmax=1)
            fig.colorbar(im, ax=a, shrink=0.7, label="ранг перспективности")
            a.set_title("v0.9 Б: итог", fontsize=11)
        else:
            tm = np.nan_to_num(r) >= 0.8
            cat = np.where(np.isfinite(r), 0, np.nan)
            cat[tb & tm], cat[tb & ~tm], cat[~tb & tm] = 3, 1, 2
            a.imshow(cat, extent=ext, cmap=cm, vmin=0, vmax=3, interpolation="nearest")
            rr = t.set_index("вариант").loc[name] if name in set(t.вариант) else None
            sub = f"ρ {rr['ρ с v0.9 Б']}, верх {rr['верх 20 % с v0.9 Б']}" if rr is not None else ""
            a.set_title(f"{name}\n{sub}", fontsize=11)
        a.set_xticks([])
        a.set_yticks([])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#2ca02c", label="верх 20 % в обеих"), Patch(color="#d62728", label="ушло из верха"),
                        Patch(color="#1f77b4", label="пришло в верх"), Patch(color="#eeeeee", label="ни в одной")],
               loc="lower center", ncol=4, fontsize=11)
    fig.suptitle("Ветка Б: слои формулы ВНИГНИ ⚠ заменены своими данными — что меняется в верхних 20 %, "
                 "лист R-48-XI,XII, 500 м", fontsize=14)
    out = outputs.png("b_replace_vnigni.png")
    mapstyle.save_fig(fig, out, dpi=85)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
