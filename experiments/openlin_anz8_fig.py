"""ANZ8 против ANZ6: линии в тех же 9 окнах листа, для глаза (описательно, без меры точности).

Окна — та же сетка 3 × 3, что в A6.windows6; на Анабаре проверка, что окно не задевает 8 окон геолога.
Запуск: python -m experiments.openlin_anz8_fig
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import experiments.openlin_anz6 as A6

A4 = A6.A4
OUT = Path("outputs/fam/anz8/сравнение_ANZ6_ANZ8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for site, win_km in (("utsjoki", 6), ("anabar", 8)):
        img, _d, _r, _valid, meta = A4.S1.load_site(site)
        L6 = np.load(f"outputs/fam/anz6/anz1_{site}.npz")["lines"]
        L8 = np.load(f"outputs/fam/anz8/anz1_{site}.npz")["lines"]
        H, Wd = img.shape
        wp = int(win_km * 1000 / A4.RES10)
        boxes = A4._markup_boxes_cells(meta) if site == "anabar" else []
        k = 0
        for i in range(3):
            for j in range(3):
                k += 1
                r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * Wd / 3 - wp / 2)
                for (a0, b0, a1, b1) in boxes:
                    assert r0 + wp <= a0 or a1 <= r0 or c0 + wp <= b0 or b1 <= c0, f"окно {k} пересекает окно геолога"
                sl = (slice(r0, r0 + wp), slice(c0, c0 + wp))
                b = img[sl]
                lo, hi = np.nanpercentile(b, [2, 98])
                ext = (0, win_km, win_km, 0)
                fig, axs = plt.subplots(1, 3, figsize=(27, 9.4))
                for ax in axs:
                    ax.imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=ext)
                    ax.set_xlim(0, win_km); ax.set_ylim(win_km, 0)
                axs[0].set_title("зимний S2, 10 м", fontsize=14)
                f = A4.RES10 / 1000
                for ax, L, name in ((axs[1], L6, "ANZ6"), (axs[2], L8, "ANZ8")):
                    rr, cc = np.nonzero(L[sl])
                    ax.plot(cc * f, rr * f, ".", ms=1.2, color="red")
                    ax.set_title(f"{name}: {L[sl].sum() * f:.0f} км (по клеткам)", fontsize=14)
                fig.suptitle(f"{site}, окно {k}: линии ANZ6 и ANZ8; описательно, без меры точности", fontsize=14)
                fig.tight_layout()
                fig.savefig(OUT / f"{site}_окно_{k}.png", dpi=80)
                plt.close(fig)
                print(f"{site} окно {k}")


if __name__ == "__main__":
    main()
