"""Снимок Sentinel-2 листа и выделенные линеаменты поверх него — для показа.

Линеаменты проекта выделяются не по снимку, а по рельефу (`src/lineaments.py`):
под тундрой оптический «линеамент» чаще граница растительности или тень
облака. Здесь они наложены на летний снимок только для наглядности — видно,
что линии идут по уступам и спрямлённым долинам, а не по пятнам покрова.

Снимок — попиксельная медиана летних сцен Sentinel-2 L2A из кэша
(`datacache/s2_anabar`, 100 м, каналы B4-B3-B2), растяжка 2–98 %.
Линеаменты — те же отрезки, что в карте на знаниях: отмывка рельефа по 8
азимутам → края Кэнни → отрезки Хафа → деление на «вдоль долин» и «вне долин»
(`experiments/gmo_lineaments_clean.py`).

Запуск из корня: ``python -m experiments.lineaments_on_image``.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import gmo_lineaments_clean as lc  # noqa: E402
from src import config, integro_grid, lineaments, mapstyle, outputs, terrain_v2  # noqa: E402


def s2_rgb(shape: tuple[int, int]) -> np.ndarray:
    stack = {b: [] for b in ("b04", "b03", "b02")}
    for f in sorted(glob.glob(str(ROOT / "datacache/s2_anabar/*_100m_*.npz"))):
        try:
            z = np.load(f)
            if z["b04"].shape != shape:
                continue
            for b in stack:
                stack[b].append(z[b].astype("float32"))
        except (OSError, ValueError, KeyError):
            continue
    rgb = np.dstack([np.nanmedian(np.stack(stack[b]), axis=0) for b in ("b04", "b03", "b02")])
    lo, hi = np.nanpercentile(rgb, 2), np.nanpercentile(rgb, 98)
    out = np.clip((rgb - lo) / (hi - lo), 0, 1)
    return np.where(np.isfinite(out), out, 1.0), len(stack["b04"])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    meta = integro_grid.read_pgrid(config.GOLD_TARGET_PGRID)
    raw = terrain_v2.projected_dem(meta)
    valid = np.isfinite(raw)
    elev = np.where(valid, raw, np.nanmedian(raw))
    acc, ang = lc.thalwegs(raw, valid)
    v = lc.Valleys(acc, ang, lc.A0_KM2)
    segs = lineaments.extract_lines(lineaments.edge_map(elev, res_m=lc.RES))
    valley = lc.classify(segs, v, lc.W_M)
    pad = config.TER_PAD_PX
    h, w = meta.prf * 5, meta.pic * 5
    rgb, n = s2_rgb((h, w))
    print(f"Сцен в медиане: {n}; отрезков {len(segs)}: вне долин {int((~valley).sum())}, вдоль долин {int(valley.sum())}")

    fig, ax = plt.subplots(1, 2, figsize=(19, 9.6))
    for a in ax:
        a.imshow(rgb, extent=(pad, pad + w, pad + h, pad))
        a.set_xlim(pad, pad + w)
        a.set_ylim(pad + h, pad)
        a.set_xticks([])
        a.set_yticks([])
    ax[0].set_title(f"Sentinel-2, лето 2021–2024 (медиана {n} сцен), 100 м, естественные цвета", fontsize=13)
    for flag, col, lw in ((True, "#1e88e5", 0.9), (False, "#ff1744", 1.2)):
        ax[1].add_collection(LineCollection([[p, q] for (p, q), f in zip(segs, valley) if f == flag],
                                            colors=col, linewidths=lw))
    ax[1].set_title("То же + линеаменты, выделенные по рельефу", fontsize=13)
    ax[1].legend(handles=[Line2D([0], [0], color="#ff1744", lw=2.5,
                                 label=f"вне долин — {int((~valley).sum())} (идут в модель)"),
                          Line2D([0], [0], color="#1e88e5", lw=2.5,
                                 label=f"вдоль долин — {int(valley.sum())} (отдельный канал)")],
                 loc="lower left", fontsize=12, framealpha=0.92)
    fig.suptitle("Лист R-48-XI,XII (≈ 74 × 77 км), север сверху", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = outputs.png("lineaments_on_s2.png")
    mapstyle.save_fig(fig, out, dpi=110)
    print(f"Рисунок: {out}")


if __name__ == "__main__":
    main()
