"""LIN1: картинки Утсйоки для глаза — опора против правок, на фоне logit ANZ6.

Описательно, без нового вывода. Окна 6 × 6 км в фиксированных долях листа (не подобраны).
Запуск: python -m experiments.openlin_lin1_fig
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("outputs/fam/lin1/картинки")
LG = Path("outputs/fam/lin1/logits/utsjoki_real.npy")
NAMES = ["опора", "только 1", "только 3", "LIN1"]
FRAC = [(0.25, 0.25), (0.25, 0.75), (0.5, 0.5), (0.75, 0.25), (0.75, 0.75)]  # доли (строка, столбец)
W = 600  # клеток по 10 м = 6 км


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lg = np.load(LG, mmap_mode="r")
    sets = {n: np.load(f"outputs/fam/lin1/линии_utsjoki_{n}.npy", allow_pickle=True) for n in NAMES}
    H, Wd = lg.shape
    for k, (fr, fc) in enumerate(FRAC, 1):
        r0, c0 = int(fr * H) - W // 2, int(fc * Wd) - W // 2
        bg = np.asarray(lg[r0:r0 + W, c0:c0 + W], dtype=np.float32)
        fig, axs = plt.subplots(1, len(NAMES), figsize=(5 * len(NAMES), 5.3))
        for ax, n in zip(axs, NAMES):
            ax.imshow(np.clip(bg, -5, 15), cmap="gray", vmin=-5, vmax=15)
            km = 0.0
            for p in sets[n]:
                p = np.asarray(p)
                m = (p[:, 0] >= r0) & (p[:, 0] < r0 + W) & (p[:, 1] >= c0) & (p[:, 1] < c0 + W)
                if m.sum() < 2:
                    continue
                q = p[m]
                ax.plot(q[:, 1] - c0, q[:, 0] - r0, "-", color="red", lw=0.9)
                km += np.hypot(*np.diff(q, axis=0).T).sum() * 0.01
            ax.set_title(f"{n}: {km:.0f} км", fontsize=12)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"Утсйоки, окно {k} (6 × 6 км), фон — logit ANZ6", fontsize=13)
        fig.tight_layout()
        fig.savefig(OUT / f"окно_{k}.png", dpi=110)
        plt.close(fig)
        print(f"окно {k}: строка {r0}, столбец {c0}")


if __name__ == "__main__":
    main()
