"""ANZ4M — где теряются линии, пропущенные ANZ4 (пометки Артура 27.11.2026). Описательная диагностика.

Объявление: audit/ANZ4M_DECLARATION.md. Третье обращение к отметкам Артура по Анабару; без порогов и p.
Запуск: python -m experiments.openlin_anz4m
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import experiments.openlin_anz4 as A4

SRC = Path("материалы/разметка_Артура/2026-11-27_пропуски_ANZ4_Анабар")
from experiments.openlin_fam import OUT as _OUT  # noqa: E402
# папка прогона, сеть и итог — параметры (по умолчанию ANZ4; ANZ6 подставляет свои, объявление ANZ6 У5)
RUN_DIR = _OUT / "anz4"
NET = RUN_DIR / "anz4_net.pt"
RUN_JSON = RUN_DIR / "anz4_итог.json"
DST = RUN_DIR / "пропуски_Артура"
FEAT = RUN_DIR / "_tmp_сохр" / "anabar_real_X.npy"
WINS = (1, 3, 6, 7, 8)
WIN_KM = 8
TOL = 6                     # 60 м = допуск ветки, клеток 10 м
N_NULL = 200
PAD = 64                    # как predict4


def check_hashes():
    for line in (SRC / "SHA256.txt").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            h, n = line.split(" *")
            assert hashlib.sha256((SRC / n).read_bytes()).hexdigest() == h, f"хэш {n} изменился"


def panel_box():
    """Положение оси панели 2 в пикселях png — тем же построением фигуры, что windows()."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(36, 9.4))
    for k, ax in enumerate(axs):
        ax.imshow(np.zeros((10, 10)), extent=(0, WIN_KM, WIN_KM, 0))
        ax.set_title(["зимний S2, 10 м", "карта «линия»", "карта «зона» (контур — зоны выше порога)",
                      "линии (гребень)"][k], fontsize=14)
        ax.set_xlim(0, WIN_KM); ax.set_ylim(WIN_KM, 0)
    fig.suptitle("ANZ4 (10 м) anabar, окно 1; описательная карта, доля линий подделки ≈ 0% (оценка снизу, не точность)"
                 "; лист обучения", fontsize=12)
    fig.tight_layout()
    fig.canvas.draw()
    bb = axs[1].get_window_extent()
    H = fig.get_size_inches()[1] * 70
    s = 70 / fig.dpi
    plt.close(fig)
    return bb.x0 * s, H - bb.y1 * s, bb.x1 * s, H - bb.y0 * s     # x0, y0(верх), x1, y1


def marks(win, box, wp):
    im = np.asarray(Image.open(SRC / f"окно_{win}.png").convert("RGB")).astype(int)
    x0, y0, x1, y1 = box
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    blue = (B > 150) & (R < 90) & (B - R > 100) & (B - G > 30)
    sub = blue[int(round(y0)):int(round(y1)), int(round(x0)):int(round(x1))]
    # в клетки окна (wp × wp)
    yy = (np.arange(wp) + 0.5) / wp * sub.shape[0]
    xx = (np.arange(wp) + 0.5) / wp * sub.shape[1]
    st = sub[np.clip(yy.astype(int), 0, sub.shape[0] - 1)][:, np.clip(xx.astype(int), 0, sub.shape[1] - 1)]
    st = ndi.binary_dilation(st, iterations=2)
    closed = ndi.binary_closing(st, iterations=6)
    filled = ndi.binary_fill_holes(closed)
    region = filled | ndi.binary_dilation(st, iterations=TOL)
    lab, n = ndi.label(region)
    return lab, n, int(sub.sum())


def main():
    import torch
    DST.mkdir(exist_ok=True)
    log = A4.log_to(DST / "_anz4m.log") if hasattr(A4, "log_to") else print
    check_hashes()
    res_run = json.loads((RUN_JSON).read_text(encoding="utf-8"))
    hi = A4.A2C.logit_of(res_run["порог"]["линия"])
    lo = res_run["anabar"]["низ logit"]
    log(f"ANZ4M: верх logit {hi:.3f}, низ logit Анабара {lo:.3f}; пометки sha256 сверены")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = A4.load_net4(NET).to(dev)
    log(f"  сеть sha1 {hashlib.sha1(NET.read_bytes()).hexdigest()[:12]}; устройство {dev}")
    X = np.load(FEAT, mmap_mode="r")
    _C, H, W = X.shape
    Lall = np.load(RUN_DIR / "anz1_anabar.npz")["lines"]
    wp = int(WIN_KM * 1000 / A4.RES10)
    box = panel_box()
    log(f"  панель 2 в png: x {box[0]:.1f}–{box[2]:.1f}, y {box[1]:.1f}–{box[3]:.1f} пикс")
    rng = np.random.default_rng(4401)
    rows, out = [], {"верх": hi, "низ": lo, "окна": {}}
    k = 0
    for i in range(3):
        for j in range(3):
            k += 1
            if k not in WINS:
                continue
            r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2)
            a0, b0 = max(r0 - PAD, 0), max(c0 - PAD, 0)
            a1, b1 = min(r0 + wp + PAD, H), min(c0 + wp + PAD, W)
            m = A4.predict4(net, np.ascontiguousarray(X[:, a0:a1, b0:b1]))[0]
            Lg = m[r0 - a0:r0 - a0 + wp, c0 - b0:c0 - b0 + wp]
            lines = Lall[r0:r0 + wp, c0:c0 + wp]
            done = ndi.binary_dilation(lines | (Lg >= hi), iterations=TOL)
            lab, n, npx = marks(k, box, wp)
            anym = lab > 0
            free = ~done & ~anym
            qs = np.percentile(Lg, [50, 90, 98])
            log(f"окно {k}: пометок {n} (синих пикс {npx}); logit окна медиана {qs[0]:.2f}, q90 {qs[1]:.2f}, "
                f"q98 {qs[2]:.2f}; доля клеток ≥ верх {np.mean(Lg >= hi):.3f}")
            ow = []
            for t in range(1, n + 1):
                reg = lab == t
                cand = reg & ~done
                ncells = int(cand.sum())
                if ncells < 20:
                    log(f"  пометка {k}.{t}: вся в 60 м от проведённого ({int(reg.sum())} клеток) — уже найдена")
                    ow.append({"№": t, "клеток": int(reg.sum()), "итог": "уже найдена"})
                    continue
                v = Lg[cand]
                mx, q95 = float(v.max()), float(np.percentile(v, 95))
                rr, cc = np.nonzero(cand)
                rr = rr - rr.min(); cc = cc - cc.min()
                hh, ww = rr.max() + 1, cc.max() + 1
                null = []
                for _ in range(N_NULL * 5):
                    if len(null) >= N_NULL:
                        break
                    y, x = rng.integers(0, wp - hh + 1), rng.integers(0, wp - ww + 1)
                    ok = free[rr + y, cc + x]
                    if ok.mean() < 0.8:
                        continue
                    null.append(Lg[rr + y, cc + x][ok].max())
                null = np.array(null)
                rank = float(np.mean(null < mx)) if len(null) else float("nan")
                if mx >= hi:
                    verdict = "затравка есть — потеря на построении линий"
                elif rank >= 0.95 and mx >= lo:
                    verdict = "видит, но ниже верхнего порога"
                else:
                    verdict = "не видит (на уровне случайного места)"
                log(f"  пометка {k}.{t}: клеток {ncells}; max logit {mx:.2f}, q95 {q95:.2f}; нуль (n {len(null)}) "
                    f"медиана max {np.median(null):.2f}, q95 {np.percentile(null, 95):.2f}; ранг {rank:.2f} → {verdict}")
                ow.append({"№": t, "клеток": ncells, "max": mx, "q95": q95, "нуль_медиана": float(np.median(null)),
                           "нуль_q95": float(np.percentile(null, 95)), "ранг": rank, "итог": verdict})
                rows.append(verdict)
            out["окна"][k] = ow
            _picture(k, Lg, lab, done, hi, lo)
    from collections import Counter
    c = Counter(rows)
    log("ИТОГ по пометкам (без уже найденных): " + "; ".join(f"{a}: {b}" for a, b in c.items()))
    out["итог"] = dict(c)
    (DST / "anz4m_итог.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def _picture(k, Lg, lab, done, hi, lo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(18, 9))
    ext = (0, WIN_KM, WIN_KM, 0)
    im = axs[0].imshow(np.clip(Lg, -8, hi + 2), cmap="magma", extent=ext)
    plt.colorbar(im, ax=axs[0], fraction=0.04, label="logit «линии»")
    axs[0].contour(lab > 0, levels=[0.5], colors="cyan", extent=(0, WIN_KM, WIN_KM, 0), origin="upper")
    axs[0].set_title(f"окно {k}: logit сети (верх {hi:.1f}); голубым — пометки Артура")
    axs[1].imshow(done, cmap="gray", extent=ext)
    axs[1].contour(lab > 0, levels=[0.5], colors="cyan", extent=(0, WIN_KM, WIN_KM, 0), origin="upper")
    axs[1].set_title("белое — в 60 м от проведённого или ≥ верх (исключено)")
    fig.tight_layout()
    fig.savefig(DST / f"окно_{k}_logit.png", dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    main()
