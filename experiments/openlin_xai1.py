"""XAI1 — объяснимость Анфисы-сети ANZ4: Gradient SHAP (ч. 1) и контрфактуальные правила для линий (ч. 2а).

Объявление: audit/XAI1_DECLARATION.md (с требованиями регистратора). Описательно, без p.
Запуск: python -m experiments.openlin_xai1 [--windows 3] [--per-win 15] [--samples 32] [--threads 8] [--cpu]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy import ndimage as ndi

import experiments.openlin_anz4 as A4           # шаг 10 м, POOL 16 — до прочих импортов

OUT_DIR = A4.OUT / "xai1"
A4DIR = A4.OUT / "anz4"
NET = A4DIR / "anz4_net.pt"
FEAT, BASE = A4DIR / "_tmp_сохр" / "anabar_real_X.npy", A4DIR / "_tmp_сохр" / "anabar_fakeB_X.npy"
# группы входов (требование регистратора п. 1): цель — канал 0 «линия» из 2
GROUPS = {"снимок S2": [0, 1, 2, 7, 10, 11, 12, 13, 14, 15], "рельеф GLO-30": [3, 4, 5, 6], "рельеф ALOS": [8, 9]}
CH_NAMES = ["тёмная полоса", "светлая полоса", "перепад снимка", "ложбина GLO-30", "гребень GLO-30", "уклон GLO-30",
            "отн. высота GLO-30", "отн. яркость снимка", "ложбина ALOS", "гребень ALOS", "тонкая тёмная 10 м",
            "тонкая светлая 10 м", "направл. тёмная L200", "направл. тёмная L1000", "направл. светлая L200",
            "направл. светлая L1000"]
MIN_LEN_M = 300.0                                   # порог выбора: линии 200–300 м не объясняются (ограничение)
MARGIN = int(A4.A3.LINE_L_M[1] / A4.RES10)         # 1000 м: SEP_M = LOCAL_WIN/2; POOL 16 · 7 слоёв · 10 м ≥ 1000 м
N_BASE_SHIFT = 4
SEED_PICK, SEED_SHAP = 7100, 7300
SEEDS_RAND = (7200, 7201, 7202)                     # П2: 3 случайные сети
DEL_FR = (0.05, 0.10, 0.20, 0.40)
N_DEL_RAND = 5
BISECT = 12                                         # 2⁻¹² ≈ 2.4·10⁻⁴; достаточно 8 (регистратор), оставлено 12
DEV = "cpu"
COMBOS = {"снимок S2": ["снимок S2"], "рельеф GLO-30": ["рельеф GLO-30"], "рельеф ALOS": ["рельеф ALOS"],
          "снимок + GLO-30": ["снимок S2", "рельеф GLO-30"], "снимок + ALOS": ["снимок S2", "рельеф ALOS"],
          "GLO-30 + ALOS": ["рельеф GLO-30", "рельеф ALOS"], "все группы": list(GROUPS)}


def _arg(name, default, cast=int):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def windows_boxes(H, W):
    wp = 800
    return {k + 1: (int((i + 0.5) * H / 3 - wp / 2), int((j + 0.5) * W / 3 - wp / 2), wp)
            for k, (i, j) in enumerate((i, j) for i in range(3) for j in range(3))}


def pick_lines(L, box, rng, n):
    r0, c0, wp = box
    lab, nl = ndi.label(L[r0:r0 + wp, c0:c0 + wp], structure=np.ones((3, 3)))
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1))
    ok = [i + 1 for i, s in enumerate(sizes) if s * A4.RES10 >= MIN_LEN_M]
    pick = rng.choice(ok, min(n, len(ok)), replace=False) if ok else []
    out = []
    for t in pick:
        rr, cc = np.nonzero(lab == t)
        out.append(np.column_stack([rr + r0, cc + c0]))
    return out


class Crop:
    """Кусок вокруг линии: рамка + MARGIN, до кратного POOL; признаки, 5 фонов, клетки линии в координатах куска."""

    def __init__(self, cells, X, B, H, W, rng):
        P = A4.POOL
        a0, b0 = np.maximum(cells.min(0) - MARGIN, 0)
        a1, b1 = np.minimum(cells.max(0) + MARGIN + 1, [H, W])
        a1 = a0 + (a1 - a0) // P * P
        b1 = b0 + (b1 - b0) // P * P
        self.sl = (slice(a0, a1), slice(b0, b1))
        self.x = np.ascontiguousarray(X[:, a0:a1, b0:b1]).astype("float32")
        h, w = a1 - a0, b1 - b0
        bases = [np.ascontiguousarray(B[:, a0:a1, b0:b1]).astype("float32")]
        taken = [(a0, b0)]
        while len(taken) < N_BASE_SHIFT + 1:     # другие места подделки Б: ≥ размер куска + 1000 м от места и друг от друга
            ra, rb = int(rng.integers(0, H - h)), int(rng.integers(0, W - w))
            if all(abs(ra - p) >= h + MARGIN or abs(rb - q) >= w + MARGIN for p, q in taken):
                taken.append((ra, rb))
                bases.append(np.ascontiguousarray(B[:, ra:ra + h, rb:rb + w]).astype("float32"))
        self.base_at = taken
        self.b = np.stack(bases)
        c = cells - np.array([a0, b0])
        c = c[(c[:, 0] < h) & (c[:, 1] < w)]
        self.cells = c
        m = np.zeros((h, w), bool)
        m[c[:, 0], c[:, 1]] = True
        self.Lmask = m
        self.band = ndi.binary_dilation(m, iterations=int(A4.CONF_TOL_M / A4.RES10))
        c_all, d_all = A4.A1.line_dirs(m)
        pos = {tuple(cc): i for i, cc in enumerate(c_all)}
        self.dirs = np.array([d_all[pos[tuple(cc)]] if tuple(cc) in pos else 0.0 for cc in c])


def f_of(net, x, cells):
    """Сумма logit «линии» по клеткам линии; x — тензор (N, C, h, w)."""
    out = net(x)[:, 0]
    return out[:, cells[:, 0], cells[:, 1]].sum(1)


def gshap(net, cr, n, rng):
    """GradientSHAP: E_{b, α}[(x − b)·∇f(b + α(x − b))]; также средний |∇f| (для П2) и σ одной выборки (для П1)."""
    import torch
    x = torch.from_numpy(cr.x)[None].to(DEV)
    acc = torch.zeros_like(x)
    gacc = torch.zeros_like(x)
    sums = []
    for k in range(n):
        b = torch.from_numpy(cr.b[k % len(cr.b)])[None].to(DEV)
        a = float(rng.uniform())
        z = (b + a * (x - b)).requires_grad_(True)
        f = f_of(net, z, cr.cells)
        g, = torch.autograd.grad(f.sum(), z)
        acc += (x - b) * g
        gacc += g.abs()
        sums.append(float(((x - b) * g).sum()))
    attr = (acc / n)[0].cpu().numpy()
    with torch.no_grad():
        fx = float(f_of(net, x, cr.cells))
        fb = float(np.mean([float(f_of(net, torch.from_numpy(bb)[None].to(DEV), cr.cells)) for bb in cr.b]))
    sig1 = float(np.std(sums) / (abs(fx - fb) + 1e-9))
    return attr, fx, fb, (gacc / n)[0].cpu().numpy(), sig1


def deletion(net, cr, attr, rng, fx, fb):
    """П3: падение цели при замене доли клеток×каналов фоном b0 — по |SHAP| и в 5 случайных порядках;
    «SHAP лучше» = падение по SHAP > максимума из 5 случайных (требование регистратора п. 6)."""
    import torch
    x, b = cr.x, cr.b[0]
    flat = np.abs(attr).ravel()
    order = np.argsort(-flat)
    res = {}
    for fr in DEL_FR:
        k = int(fr * flat.size)
        drops = []
        for idx in [order[:k]] + [rng.choice(flat.size, k, replace=False) for _ in range(N_DEL_RAND)]:
            z = x.copy().ravel()
            z[idx] = b.ravel()[idx]
            with torch.no_grad():
                fz = float(f_of(net, torch.from_numpy(z.reshape(x.shape))[None].to(DEV), cr.cells))
            drops.append((fx - fz) / (abs(fx - fb) + 1e-9))
        res[fr] = {"по SHAP": drops[0], "случайно макс": float(np.max(drops[1:])),
                   "случайно сред": float(np.mean(drops[1:]))}
    return res


def _lines_on(net, z, valid, hi, lo):
    import torch
    with torch.no_grad():
        lg = net(torch.from_numpy(z)[None].to(DEV))[0, 0].cpu().numpy()
    L, _p, _s = A4.A2C.lines_crest(lg, valid, hi, lo, lambda *a, **k: None, "")
    return L


def _covered(L, cr):
    """Доля клеток исходной линии, у которых в 60 м есть клетка новой линии с направлением ±22.5° (правило (а))."""
    from scipy.spatial import cKDTree
    if not L.any():
        return 0.0
    cells, dirs = A4.A1.line_dirs(L)
    tree = cKDTree(cells)
    nb = tree.query_ball_point(cr.cells.astype(float), A4.CONF_TOL_M / A4.RES10 + 1e-6)
    hit = [len(js) > 0 and bool((A4.S1.angdiff(dirs[js], cr.dirs[i]) <= A4.TAU).any()) for i, js in enumerate(nb)]
    return float(np.mean(hit))


def counterfactual(net, cr, hi, lo):
    """2а (требование регистратора п. 7): после ослабления к фону пересчитываются линии по гребню на куске (листовые
    пороги); «линия исчезла» — покрыто < 50 % её следа в 60 м с направлением ±22.5°. Группы и пары групп; наименьшее
    ослабление p — бисекция; монотонность — по p = 0.25, 0.5, 0.75, 1."""
    x, b = cr.x, cr.b[0]
    valid = np.ones(x.shape[1:], bool)

    def found(p, chs):
        z = x.copy()
        if chs:
            z[chs] = b[chs] + (1 - p) * (x[chs] - b[chs])
        return _covered(_lines_on(net, z, valid, hi, lo), cr) >= A4.S1.FOUND_FRAC
    if not found(0.0, []):
        return None                                             # на куске линия не воспроизводится — отброшена
    out = {}
    for name, gs in COMBOS.items():
        chs = sorted(c for g in gs for c in GROUPS[g])
        grid = [found(q, chs) for q in (0.25, 0.5, 0.75, 1.0)]
        mono = all((not grid[i]) or grid[i - 1] for i in range(1, 4))
        if grid[-1]:
            out[name] = {"p": None, "монотонно": mono}           # не гасит даже полное ослабление
            continue
        lo_, hi_ = 0.0, 1.0
        for _ in range(BISECT):
            m = 0.5 * (lo_ + hi_)
            if found(m, chs):
                lo_ = m
            else:
                hi_ = m
        out[name] = {"p": hi_, "монотонно": mono}
    singles = [n for n in ("снимок S2", "рельеф GLO-30", "рельеф ALOS") if out[n]["p"] is not None]
    pairs = [n for n in ("снимок + GLO-30", "снимок + ALOS", "GLO-30 + ALOS") if out[n]["p"] is not None]
    if singles:
        out["держит"] = ", ".join(singles)
    elif pairs:
        out["держит"] = "только сочетание: " + ", ".join(pairs)
    elif out["все группы"]["p"] is not None:
        out["держит"] = "только все вместе"
    else:
        out["держит"] = "не гасится"
    return out


def main():
    import torch
    global DEV
    from scipy.stats import spearmanr
    from experiments.openlin_fam import log_to
    torch.set_num_threads(_arg("--threads", 8))
    DEV = "cuda" if (torch.cuda.is_available() and "--cpu" not in sys.argv) else "cpu"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = log_to(OUT_DIR / "_xai1.log")
    t0 = time.time()
    wins = [int(w) for w in sys.argv[sys.argv.index("--windows") + 1].split(",")] if "--windows" in sys.argv \
        else list(range(1, 10))
    per_win, n_s = _arg("--per-win", 15), _arg("--samples", 32)
    net = A4.load_net4(NET).to(DEV).eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    rnd_nets = []
    for sd in SEEDS_RAND:
        torch.manual_seed(sd)
        rn = A4.A3.make_net3(16).to(DEV).eval()                 # BatchNorm в eval со случайной инициализацией
        for p_ in rn.parameters():
            p_.requires_grad_(False)
        rnd_nets.append(rn)
    j = json.loads((A4DIR / "anz4_итог.json").read_text(encoding="utf-8"))
    hi = A4.A2C.logit_of(min(j["порог"]["линия"], 1 - 1e-7))
    lo = j["anabar"]["низ logit"]
    X, B = np.load(FEAT, mmap_mode="r"), np.load(BASE, mmap_mode="r")
    _c, H, W = X.shape
    L = np.load(A4DIR / "anz1_anabar.npz")["lines"]
    sheet_lg = np.load(A4DIR / "anz4_anabar_зоны.npz")["line_logit"]
    meta = A4.S1.load_site("anabar")[4]
    boxes_g = A4._markup_boxes_cells(meta)
    log(f"XAI1: сеть ANZ4 sha1 {__import__('hashlib').sha1(NET.read_bytes()).hexdigest()[:12]}; устройство {DEV}; окна {wins}; "
        f"линий на окно ≤ {per_win} (≥ {MIN_LEN_M:.0f} м); выборок SHAP {n_s}; фон — подделка Б (+{N_BASE_SHIFT} места); "
        f"верх {hi:.3f}, низ {lo:.3f}; случайных сетей {len(rnd_nets)}")
    rng = np.random.default_rng(SEED_PICK)
    rng_s = np.random.default_rng(SEED_SHAP)
    rows = []
    for k, box in windows_boxes(H, W).items():
        if k not in wins:
            continue
        r0, c0, wp = box
        for (a0, b0, a1, b1) in boxes_g:
            assert r0 + wp <= a0 or a1 <= r0 or c0 + wp <= b0 or b1 <= c0, f"окно {k} пересекает окно геолога"
        for li, cells in enumerate(pick_lines(L, box, rng, per_win)):
            t1 = time.time()
            cr = Crop(cells, X, B, H, W, rng)
            with torch.no_grad():                               # сверка куска с листом (требование п. 3)
                lg_c = net(torch.from_numpy(cr.x)[None].to(DEV))[0, 0].cpu().numpy()
            cc = cr.cells
            d_edge = float(np.median(np.abs(lg_c[cc[:, 0], cc[:, 1]] - sheet_lg[cr.sl][cc[:, 0], cc[:, 1]].astype("float32"))))
            attr, fx, fb, gmean, sig1 = gshap(net, cr, n_s, rng_s)
            comp = abs(attr.sum() - (fx - fb)) / (abs(fx - fb) + 1e-9)
            band = {g: float(attr[chs][:, cr.band].sum()) for g, chs in GROUPS.items()}
            whole = {g: float(attr[chs].sum()) for g, chs in GROUPS.items()}
            per_ch = [float(attr[c][cr.band].sum()) for c in range(16)]
            rhos, rhos_sp, dfr = [], [], []
            v_tr = gmean[:, cr.band].mean(1)                    # важность 16 каналов: средний |∇f| в полосе 60 м
            for rn in rnd_nets:                                 # П2 (поправка 1): каналы и место внутри полосы
                _a, fxr, fbr, g_r, _s = gshap(rn, cr, n_s, rng_s)
                rhos.append(float(spearmanr(v_tr, g_r[:, cr.band].mean(1))[0]))
                rhos_sp.append(float(spearmanr(gmean.sum(0)[cr.band], g_r.sum(0)[cr.band])[0]))
                dfr.append(fxr - fbr)
            xb = np.abs(cr.x - cr.b.mean(0)).sum(0).ravel()
            rho_in = float(spearmanr(xb, np.abs(attr).sum(0).ravel())[0])
            dele = deletion(net, cr, attr, rng_s, fx, fb)
            cf = counterfactual(net, cr, hi, lo)
            row = {"окно": k, "линия": li, "клеток": int(len(cc)), "км": len(cc) * A4.RES10 / 1000,
                   "сверка с листом, медиана |Δlogit|": d_edge, "f(x)": fx, "E f(фон)": fb,
                   "П1 ошибка полноты": comp, "П1 σ одной выборки": sig1, "вклад в полосе 60 м": band,
                   "вклад по куску": whole, "по картам (полоса)": per_ch,
                   "П2 Спирмен важности каналов со случайными": rhos, "П2 Спирмен места в полосе со случайными": rhos_sp, "П2 f(x)−Ef(b) случайных": dfr,
                   "П2 Спирмен |x−b| с |вкладом|": rho_in,
                   "П3 удаление": {str(a_): v for a_, v in dele.items()}, "2а": cf}
            rows.append(row)
            tot = sum(band.values())
            log(f"  окно {k} линия {li}: {row['км']:.2f} км; сверка {d_edge:.2f}; доли (полоса) "
                + ", ".join(f"{g} {v / tot:+.2f}" for g, v in band.items())
                + f"; П1 {comp:.3f} (σ1 {sig1:.2f}); П2 ρ каналы {np.median(rhos):.2f}, место {np.median(rhos_sp):.2f} (вход {rho_in:.2f}); П3 10 % SHAP "
                  f"{dele[0.10]['по SHAP']:.2f} / случ. макс {dele[0.10]['случайно макс']:.2f}; 2а "
                + (cf["держит"] if cf else "на куске не воспроизводится") + f"; {time.time() - t1:.0f} с")
            (OUT_DIR / "xai1_линии.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=float),
                                                     encoding="utf-8")
            if li == 0:
                _picture(k, li, cr, attr)
    summary(rows, log)
    log(f"  время {time.time() - t0:.0f} с")


def summary(rows, log):
    if not rows:
        return
    p1 = float(np.median([r["П1 ошибка полноты"] for r in rows]))
    s1 = float(np.median([r["П1 σ одной выборки"] for r in rows]))
    p2 = float(np.median([np.median(r["П2 Спирмен важности каналов со случайными"]) for r in rows]))
    p2s = float(np.median([np.median(r["П2 Спирмен места в полосе со случайными"]) for r in rows]))
    pin = float(np.median([r["П2 Спирмен |x−b| с |вкладом|"] for r in rows]))
    p3 = {fr: float(np.mean([r["П3 удаление"][str(fr)]["по SHAP"] > r["П3 удаление"][str(fr)]["случайно макс"]
                             for r in rows])) for fr in (0.10, 0.20)}
    log(f"=== П1 полнота: медиана ошибки {p1:.3f} (порог 0.1, соглашение); σ одной выборки {s1:.2f} → σ/√n "
        f"{s1 / np.sqrt(32):.3f} при 32 → {'выполнено' if p1 <= 0.1 else 'НЕ выполнено'}")
    ok2 = p2 < 0.5 and p2s < 0.5
    log(f"=== П2 случайные сети (поправка 1): медиана ρ важности каналов {p2:.2f}, места в полосе {p2s:.2f} (порог < 0.5 "
        f"для обоих, соглашение) → {'выполнено' if ok2 else 'НЕ выполнено'}; ρ(|x−b|, |вклад|) {pin:.2f} — «свойство входа»")
    log(f"=== П3 удаление: доля линий, где SHAP > макс. из 5 случайных: 10 % — {p3[0.10]:.2f}, 20 % — {p3[0.20]:.2f} "
        f"(порог ≥ 2/3, соглашение) → {'выполнено' if min(p3.values()) >= 2 / 3 else 'НЕ выполнено'}")
    shares = {g: [] for g in GROUPS}
    for r in rows:
        tot = sum(r["вклад в полосе 60 м"].values())
        for g in GROUPS:
            shares[g].append(r["вклад в полосе 60 м"][g] / tot if tot else np.nan)
    log("=== доли групп (полоса 60 м), медиана по линиям: "
        + ", ".join(f"{g} {np.nanmedian(v):+.2f}" for g, v in shares.items()))
    cfs = [r["2а"] for r in rows if r["2а"]]
    log(f"=== 2а: линий воспроизведено на куске {len(cfs)} из {len(rows)}")
    from collections import Counter
    log("=== 2а «что держит линию»: " + "; ".join(f"{k}: {v}" for k, v in Counter(c["держит"] for c in cfs).items()))
    for name in COMBOS:
        ps = [c[name]["p"] for c in cfs if c[name]["p"] is not None]
        nm = sum(not c[name]["монотонно"] for c in cfs)
        log(f"=== 2а {name}: гасит {len(ps)} из {len(cfs)}" + (f"; медиана нужного ослабления {np.median(ps):.2f}" if ps else "")
            + f"; немонотонно {nm}")
    ch = np.array([r["по картам (полоса)"] for r in rows])
    tot = ch.sum(1, keepdims=True)
    med = np.nanmedian(ch / np.where(tot == 0, np.nan, tot), 0)
    log("=== карты (медиана доли): " + "; ".join(f"{CH_NAMES[i]} {med[i]:+.2f}" for i in np.argsort(-med)))


def _picture(k, li, cr, attr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = A4.S1.load_site("anabar")[0][cr.sl]
    fig, axs = plt.subplots(1, 4, figsize=(28, 7.5))
    lo, hi = np.nanpercentile(img, [2, 98])
    axs[0].imshow(img, cmap="gray", vmin=lo, vmax=hi)
    axs[0].plot(cr.cells[:, 1], cr.cells[:, 0], ",", color="red")
    axs[0].set_title("снимок 10 м и линия ANZ4 (красное)")
    sums = {g: attr[chs].sum(0) for g, chs in GROUPS.items()}
    v = max(float(np.nanpercentile(np.abs(a), 99.5)) for a in sums.values()) or 1.0   # общая шкала для групп
    tot = sum(float(a[cr.band].sum()) for a in sums.values()) or 1.0
    for ax, (g, a) in zip(axs[1:], sums.items()):
        ax.imshow(a, cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_title(f"вклад: {g} — {100 * float(a[cr.band].sum()) / tot:.0f} % (общая шкала)")
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"XAI1, Gradient SHAP: окно {k}, линия {li}", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"shap_окно{k}_линия{li}.png", dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    main()
