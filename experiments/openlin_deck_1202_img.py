"""Картинки к докладу геологам 02.12.2026: Анфиса и карта «похоже на линию» (перспективность линий).

Сеть ANZ4 (10 м; по глазу Артура лучшая на 30.11). Окна — сетка окон ANZ4 (не 8 окон геолога).
    python -m experiments.openlin_deck_1202_img
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.patches import Ellipse                # noqa: E402

import experiments.openlin_anz4 as A4                 # noqa: E402

IMG = Path("outputs/deck_img/2026-12-02")
plt.rcParams.update({"font.size": 15})


def windows_maps():
    img = A4.S1.load_site("anabar")[0]
    z = np.load(A4.OUT / "anz4" / "anz4_anabar_зоны.npz")
    lg = z["line_logit"]
    H, W = img.shape
    wp = 800
    for k in (1, 3, 5, 6, 8):
        i, j = (k - 1) // 3, (k - 1) % 3
        r0, c0 = int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2)
        sl = (slice(r0, r0 + wp), slice(c0, c0 + wp))
        b = img[sl]
        lo, hi = np.nanpercentile(b, [2, 98])
        p = 1 / (1 + np.exp(-np.clip(lg[sl].astype("float32"), -30, 30)))
        fig, axs = plt.subplots(1, 2, figsize=(16, 8.2))
        for ax in axs:
            ax.imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=(0, 8, 8, 0))
            ax.set_xticks([0, 2, 4, 6, 8]); ax.set_yticks([0, 2, 4, 6, 8])
        im = axs[1].imshow(np.ma.masked_less(p, 0.5), cmap="inferno", vmin=0.5, vmax=1.0, alpha=0.75,
                           extent=(0, 8, 8, 0))
        axs[0].set_title("зимний снимок Sentinel-2, 10 м")
        axs[1].set_title("Анфиса: «похоже на линию» (показано > 0,5)")
        cb = fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.02)
        cb.set_label("оценка")
        for ax in axs:
            ax.set_xlabel("км")
        fig.tight_layout()
        fig.savefig(IMG / f"окно_{k}.png", dpi=110)
        plt.close(fig)


def rules_sketch():
    """Схема двух правил на куске снимка: окно вдоль линии и окно поперёк."""
    img = A4.S1.load_site("anabar")[0]
    H, W = img.shape
    r0, c0 = int(0.5 * H / 3 - 400) + 80, int(2.5 * W / 3 - 400) + 330
    b = img[r0:r0 + 220, c0:c0 + 220]
    lo, hi = np.nanpercentile(b, [2, 98])
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (ttl, w, h, col) in zip(axs, (("правило «вдоль»: собирает линию по длине", 26, 120, "#00c8ff"),
                                          ("правило «поперёк»: меряет тень/свет через линию", 90, 22, "#ffb000"))):
        ax.imshow(b, cmap="gray", vmin=lo, vmax=hi, extent=(0, 2.2, 2.2, 0))
        e = Ellipse((1.08, 1.2), w / 100, h / 100, angle=17, fill=False, lw=4, color=col)
        ax.add_patch(e)
        ax.set_title(ttl, fontsize=15)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(IMG / "правила_схема.png", dpi=110)
    plt.close(fig)


def insert_crop():
    """Из готовой картинки сравнения врезок — ряд «настоящий снимок», «прежние», «новые» (по 3 куска)."""
    from PIL import Image
    src = Image.open("outputs/fam/anz6_insert/врезки_сравнение_анабар.png")
    src.save(IMG / "врезки_полная.png")


def sheet_overview():
    """Весь лист Анабара: снимок с сеткой окон ANZ4 (1–9) и 8 окнами разметки геолога (контур, без карт внутри);
    карта Анфисы по листу — 8 окон геолога закрыты серым (карты внутри них не показываются до разметки)."""
    from matplotlib.patches import Rectangle
    img, _d, _r, valid, meta = A4.S1.load_site("anabar")
    z = np.load(A4.OUT / "anz4" / "anz4_anabar_зоны.npz")
    lg = z["line_logit"]
    f = 8                                                  # 80 м на точку картинки
    H, W = img.shape
    Hs, Ws = H // f, W // f
    small = np.nanmean(img[:Hs * f, :Ws * f].reshape(Hs, f, Ws, f), axis=(1, 3))
    p = 1 / (1 + np.exp(-np.clip(lg[:Hs * f, :Ws * f].astype("float32"), -30, 30)))
    pmax = p.reshape(Hs, f, Ws, f).max(axis=(1, 3))
    boxes = A4._markup_boxes_cells(meta)
    km = A4.RES10 / 1000
    ext = (0, W * km, H * km, 0)
    fig, axs = plt.subplots(1, 2, figsize=(18, 8.6))
    lo, hi = np.nanpercentile(small, [2, 98])
    for ax in axs:
        ax.imshow(small, cmap="gray", vmin=lo, vmax=hi, extent=ext)
    # чистые картинки без рамок; внутри 8 окон разметки геолога карта не накладывается (там только снимок):
    # разметка геологов не должна видеть карту Анфисы (независимая заверка)
    hide = np.zeros_like(pmax, bool)
    for (a0, b0, a1, b1) in boxes:
        hide[max(int(a0 // f), 0):int(np.ceil(a1 / f)), max(int(b0 // f), 0):int(np.ceil(b1 / f))] = True
    m = np.ma.masked_where((pmax < 0.5) | hide, pmax)
    axs[1].imshow(m, cmap="YlOrRd", vmin=0.5, vmax=1.0, alpha=0.75, extent=ext)
    axs[0].set_title("Анабар, зимний Sentinel-2 (≈ 77 × 86 км)")
    axs[1].set_title("Анфиса: карта «похоже на линию» (> 0,5)")
    for ax in axs:
        ax.set_xlabel("км"); ax.set_ylabel("км")
        ax.set_xlim(0, W * km); ax.set_ylim(H * km, 0)
    fig.tight_layout()
    fig.savefig(IMG / "анабар_весь.png", dpi=100)
    plt.close(fig)


def formulas():
    """Формулы Анфисы картинками (mathtext) — для слайдов «математика»."""
    plt.rcParams.update({"mathtext.fontset": "cm"})
    blocks = {
        "ф_ранги": [
            r"$z_k(\mathbf{x}) = \Phi^{-1}\!\left(\frac{\mathrm{rank}_k(\mathbf{x}) - 1/2}{N}\right)$"
            r"   — ранги по листу $\to$ нормальное распределение",
        ],
        "ф_гессиан": [
            r"$R(\mathbf{x}) = \max_{\sigma}\,\sigma^2 \max\!\left(\pm\lambda_{\pm}\!\left[\nabla^2 (G_\sigma * I)\right]"
            r"(\mathbf{x}),\,0\right),\; \sigma \in \{40, 80, 160\}$ м",
            r"$\tilde R = (\ln R - m_W)\,/\,s_W$, окно $W$ = 2 км   — местный контраст",
        ],
        "ф_направл": [
            r"$O_L(\mathbf{x}) = \max_\theta \frac{1}{L}\int_{-L/2}^{L/2} \tilde R_{10}(\mathbf{x}+t\,\mathbf{e}_\theta)\,dt"
            r" \;-\; \mathrm{med}_\theta(\cdot),\; L \in \{200, 1000\}$ м, 64 направления",
        ],
        "ф_правило1": [
            r"$\mu_r(\mathbf{x}) = \frac{\exp(\mathbf{g}_r^{\top}\mathbf{f}(\mathbf{x}) + c_r)}"
            r"{\sum_{q=1}^{6}\exp(\mathbf{g}_q^{\top}\mathbf{f}(\mathbf{x}) + c_q)}$   — «ЕСЛИ»: принадлежность правилу $r$",
            r"$K_r(\mathbf{x},\boldsymbol{\delta}) = \exp\!\left(-\frac{(\boldsymbol{\delta}\cdot\mathbf{u}_r)^2}{\sigma_u^2}"
            r"-\frac{(\boldsymbol{\delta}\cdot\mathbf{s}_r)^2}{\sigma_s^2}\right),\;"
            r"\mathbf{u}_r=(\cos\theta_r,\sin\theta_r),\;\sigma_{u,s}=b_r\,e^{\pm h_r}$   — «ТО»: окно",
        ],
        "ф_правило2": [
            r"$w_r(\mathbf{x},\boldsymbol{\delta}) = \frac{\mu_r(\mathbf{x})\,\mu_r(\mathbf{x}+\boldsymbol{\delta})\,"
            r"K_r(\mathbf{x},\boldsymbol{\delta})}{\sum_{q,\boldsymbol{\delta}'}\mu_q(\mathbf{x})\,\mu_q(\mathbf{x}+\boldsymbol{\delta}')"
            r"\,K_q(\mathbf{x},\boldsymbol{\delta}')}$   — сила правила",
            r"$\mathbf{y}(\mathbf{x}) = P\,\left[\sum_{\boldsymbol{\delta}} w_r(\mathbf{x},\boldsymbol{\delta})\,"
            r"V\,\mathbf{f}(\mathbf{x}+\boldsymbol{\delta})\right]_{r=1..6}$   — вывод",
        ],
        "ф_сеть2": [
            r"$\mathbf{y}_F = \mathcal{A}_3\circ\mathcal{A}_2\circ\mathcal{A}_1(\mathbf{z}),\quad"
            r"\mathbf{y}_C = \uparrow\!\left(\mathcal{A}'_3\circ\mathcal{A}'_2\circ\mathcal{A}'_1(\downarrow_{16}\mathbf{z})\right)$",
            r"$\ell(\mathbf{x}) = \mathbf{w}^{\top}\mathcal{A}_{F}\,\left([\mathbf{y}_F,\mathbf{y}_C]\right)(\mathbf{x}),"
            r"\qquad p(\mathbf{x}) = 1/(1+e^{-\ell(\mathbf{x})})$",
        ],
        "ф_порог": [
            r"$t = Q_{0.98}\{\,p(\mathbf{x}) : \mathbf{x}$ — клетки настоящих снимков листов обучения$\,\}$",
        ],
        "ф_фон": [
            r"$\hat F(\mathbf{k}) = |\mathcal{F}I(\mathbf{k})|\,e^{i\varphi(\mathbf{k})},\;\varphi\sim U(-\pi,\pi)$",
        ],
        "ф_линия": [
            r"ANZ4 (карты доклада): $\Delta I = \pm a\,e^{-t^2/2w^2}$;   ANZ6 (в работе): $z(t) = -a\,e^{-t^2/2w^2},\;"
            r"\Delta I = -\frac{\partial z}{\partial t}\,(\mathbf{n}\cdot\mathbf{s}_{\odot})$",
        ],
        "ф_метка": [
            r"$y(\mathbf{x}) = 1$ при $d(\mathbf{x},\mathrm{след}) \leq 60$ м; не учится при 60–127 м; иначе 0",
            r"$\mathcal{L} = \mathrm{BCE}_{w_+=6}(\ell, y) + 1 - \frac{TP}{TP + 0.35\,FP + 0.6\,FN}$",
        ],
        "ф_входы": [
            r"$z_k(\mathbf{x}) = \Phi^{-1}\!\left(\frac{\mathrm{rank}_k(\mathbf{x}) - 1/2}{N}\right)$"
            r"   — ранги по листу $\to$ нормальное распределение",
            r"$R(\mathbf{x}) = \max_{\sigma}\,\sigma^2 \max\!\left(\pm\lambda_{\pm}\!\left[\nabla^2 (G_\sigma * I)\right]"
            r"(\mathbf{x}),\,0\right),\; \sigma \in \{40, 80, 160\}$ м   — тёмная/светлая полоса по гессиану",
            r"$\tilde R = (\ln R - m_W)\,/\,s_W$   — нормировка логарифма в окне $W$ = 2 км (местный контраст)",
            r"$O_L(\mathbf{x}) = \max_\theta \frac{1}{L}\int_{-L/2}^{L/2} \tilde R_{10}(\mathbf{x}+t\,\mathbf{e}_\theta)\,dt"
            r" \;-\; \mathrm{med}_\theta(\cdot),\; L \in \{200, 1000\}$ м, 64 направления; $\tilde R_{10}$ — полоса при σ = 10 м",
        ],
        "ф_правило": [
            r"$\mu_r(\mathbf{x}) = \frac{\exp(\mathbf{g}_r^{\top}\mathbf{f}(\mathbf{x}) + c_r)}"
            r"{\sum_{q=1}^{6}\exp(\mathbf{g}_q^{\top}\mathbf{f}(\mathbf{x}) + c_q)}$"
            r"   — принадлежность клетки правилу $r$ («ЕСЛИ»)",
            r"$K_r(\mathbf{x},\boldsymbol{\delta}) = \exp\!\left(-\frac{(\boldsymbol{\delta}\cdot\mathbf{u}_r)^2}{\sigma_u^2}"
            r"-\frac{(\boldsymbol{\delta}\cdot\mathbf{s}_r)^2}{\sigma_s^2}\right),\;"
            r"\mathbf{u}_r=(\cos\theta_r,\sin\theta_r),\;\sigma_{u,s}=b_r\,e^{\pm h_r}$"
            r"   — вытянутое окно («ТО»)",
            r"$\theta_r,\,b_r,\,h_r$ — функции признаков в каждой клетке; вытянутость $\sigma_u/\sigma_s = e^{2h_r} \leq e^2$",
            r"$w_r(\mathbf{x},\boldsymbol{\delta}) = \frac{\mu_r(\mathbf{x})\,\mu_r(\mathbf{x}+\boldsymbol{\delta})\,"
            r"K_r(\mathbf{x},\boldsymbol{\delta})}{\sum_{q,\boldsymbol{\delta}'}\mu_q(\mathbf{x})\,\mu_q(\mathbf{x}+\boldsymbol{\delta}')"
            r"\,K_q(\mathbf{x},\boldsymbol{\delta}')}$   — сила правила, нормировка по всем правилам",
            r"$\mathbf{y}(\mathbf{x}) = P\,\left[\sum_{\boldsymbol{\delta}} w_r(\mathbf{x},\boldsymbol{\delta})\,"
            r"V\,\mathbf{f}(\mathbf{x}+\boldsymbol{\delta})\right]_{r=1..6}$   — вывод: взвешенное среднее соседей",
        ],
        "ф_сеть": [
            r"тонкая ветвь: $\mathbf{y}_F = \mathcal{A}_3\circ\mathcal{A}_2\circ\mathcal{A}_1(\mathbf{z})$,"
            r" окно $3\times3$ клетки 10 м $\Rightarrow$ поле 70 м",
            r"грубая ветвь: $\mathbf{y}_C = \uparrow\!\left(\mathcal{A}'_3\circ\mathcal{A}'_2\circ\mathcal{A}'_1"
            r"(\downarrow_{16}\mathbf{z})\right)$ $\Rightarrow$ поле $7\cdot16\cdot10 \approx 1100$ м",
            r"$\ell(\mathbf{x}) = \mathbf{w}^{\top}\mathcal{A}_{F}\,\left([\mathbf{y}_F,\mathbf{y}_C]\right)(\mathbf{x}),"
            r"\qquad p(\mathbf{x}) = \frac{1}{1+e^{-\ell(\mathbf{x})}}$   — оценка «похоже на линию»",
            r"порог: $t = Q_{0.98}\{\,p(\mathbf{x}) : \mathbf{x}$ — клетки настоящих снимков листов обучения$\,\}$",
        ],
        "ф_учитель": [
            r"фон: $\hat F(\mathbf{k}) = |\mathcal{F}I(\mathbf{k})|\,e^{i\varphi(\mathbf{k})},\;\varphi\sim U(-\pi,\pi)$"
            r"   — спектр (автокорреляция) снимка сохранён, линии разрушены",
            r"линия (ANZ4, на ней карты доклада): $\Delta I(\mathbf{x}) = \pm a\,e^{-t^2/2w^2}$ — полоса яркости шириной $w$",
            r"линия-ложбина (ANZ6, в работе): $z(t) = -a\,e^{-t^2/2w^2}$,  "
            r"$\Delta I(\mathbf{x}) = -\frac{\partial z}{\partial t}\,(\mathbf{n}\cdot\mathbf{s}_{\odot})$"
            r"   — тень и свет при солнце $\mathbf{s}_{\odot}$ (азимут ≈ 184°)",
            r"метка: $y(\mathbf{x}) = 1$ при $d(\mathbf{x},\mathrm{след}) \leq 60$ м; не учится при 60–127 м; иначе 0",
            r"$\mathcal{L} = \mathrm{BCE}_{w_+=6}(\ell, y) + 1 - \frac{TP}{TP + 0.35\,FP + 0.6\,FN}$"
            r"   — потеря (перекрёстная энтропия + Тверски)",
        ],
    }
    for name, lines in blocks.items():
        fig = plt.figure(figsize=(16, 0.95 * len(lines) + 0.3))
        for i, ln in enumerate(lines):
            fig.text(0.01, 1 - (i + 0.6) / (len(lines) + 0.3), ln, fontsize=19, va="center")
        fig.savefig(IMG / f"{name}.png", dpi=130, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    windows_maps()
    rules_sketch()
    insert_crop()
    sheet_overview()
    formulas()
    print(sorted(p.name for p in IMG.iterdir()))
