"""ANZ8 — ANZ7 (учитель с широкими ложбинами 480/960 м) + 6 широких «линейных» карт снимка на входе сети.
Объявление: audit/ANZ8_DECLARATION.md. Повод — TRG3 (08.12.2026): нынешние линейные карты (σ 10 м, интегралы
200/1000 м) на ложбине 500–1000 м пусты по построению; широкие карты снимка выделяют ложбину 500 м (частично).
ANZ7 учили на широких ложбинах без широких карт — вопрос: помогает ли сочетание.

Что меняется против ANZ7 — только вход: к 16 картам A3.feature_stack3 добавляются 6 (итого 22):
  * снимок, тёмная и светлая полоса, σ 125 и 250 м (`ridge_dir`, `local_norm_nz` с окном max(2000 м, 8σ)) — 4 карты, как TRG3;
  * направленный интеграл L = 2000 м (max − медиана по направлениям) тёмной и светлой полосы σ 125 м — 2 карты;
    считается на сетке 40 м (среднее блоком 4×4, ядро L/4 в клетках 10 м = 51 клетка 40 м) и возвращается билинейно —
    на 10 м ядро 201×201 по 64 направлениям на весь лист слишком дорого. В TRG3 — на 10 м (оговорка объявления).
  * каждая — ранги по годным клеткам → нормальное (`_rank_normal`, как остальные 16).
Подмены при импорте (главный процесс и фоновые, spawn: A4._job → _job8 этого модуля): A3.feature_stack3, A4.load_net4.
Запуск: python -m experiments.openlin_anz8 --run [--crop N --epochs E] | --windows | --trg1 | --time
"""
from __future__ import annotations

import sys

import numpy as np

import experiments.openlin_anz7 as A7          # ANZ6 + ANZ7 подмены (шаг 10 м, врезки, широкие, метка)
from experiments.openlin_fam import OUT

A6, A4, I, S = A7.A6, A7.A4, A7.I, A7.S
A3 = A4.A3
OUT_DIR = OUT / "anz8"
ANZ8_N_TESTS = 0                                  # p не считается (объявление)
ANZ8_N_TESTS_PRIOR = A7.ANZ7_N_TESTS_PRIOR + A7.ANZ7_N_TESTS     # 160 + 0
WIDE_SIG_M = (125.0, 250.0)
WIDE_L_M = 2000.0
COARSE = 4
N_IN = 22
_orig_stack3, _job7 = A3.feature_stack3, A7._job7


def _oriented_coarse(m, valid):
    import torch
    import torch.nn.functional as F
    from scipy.ndimage import zoom
    H, W = m.shape
    Hc, Wc = -(-H // COARSE), -(-W // COARSE)
    pad = np.pad(m, ((0, Hc * COARSE - H), (0, Wc * COARSE - W)), mode="edge")
    c = pad.reshape(Hc, COARSE, Wc, COARSE).mean(axis=(1, 3)).astype("float32")
    dev = A3.A1.device()
    x = torch.from_numpy(c)[None, None].to(dev)
    k = torch.from_numpy(A3._line_kernels(WIDE_L_M / COARSE)).to(dev)   # n = L/(4·10 м) клеток 40 м
    p = k.shape[-1] // 2
    xp = F.pad(x, [p] * 4, mode="reflect")
    parts = []
    for a in range(0, Hc, 512):
        y = F.conv2d(xp[:, :, a:min(a + 512, Hc) + 2 * p], k)[0]
        parts.append((y.max(0).values - y.median(0).values).cpu().numpy())
    o = np.concatenate(parts, 0)
    up = zoom(o, COARSE, order=1)[:H, :W]
    return up


def wide_maps8(img, valid):
    img = np.asarray(img, "float64")
    out, keep = [], {}
    for s_m in WIDE_SIG_M:
        for sg in (+1, -1):
            r = A3.C1.ridge_dir(img, (s_m,), sg)[0]
            m = np.asarray(A3.C2.local_norm_nz(r, valid, A4.RES10, max(2000.0, 8 * s_m)), "float64")
            m = np.where(valid & np.isfinite(m), m, np.nanmin(m[valid]))
            out.append(m)
            if s_m == WIDE_SIG_M[0]:
                keep[sg] = m
    for sg in (+1, -1):
        out.append(_oriented_coarse(keep[sg], valid))
    return [A3.A1._rank_normal(np.asarray(m, "float64"), valid) for m in out]


def feature_stack8(img, dem, alos_raw, valid):
    X = _orig_stack3(img, dem, alos_raw, valid)
    return np.concatenate([X, np.stack(wide_maps8(img, valid))]).astype("float32")


def load_net8(path):
    import torch
    net = A3.make_net3(N_IN).to(A3.A1.device())
    sd = torch.load(path, map_location=A3.A1.device())
    net.load_state_dict({k.replace(".m.", "."): v for k, v in sd.items()})
    return net


def _job8(args):
    return _job7(args)                            # подмены этого модуля уже стоят (импорт в фоновом процессе)


def patch8():
    if getattr(A4, "_anz8_patched", False):
        return
    A4._anz8_patched = True
    A3.feature_stack3 = feature_stack8            # A4.feats и A4.check зовут A3.feature_stack3 при вызове
    A4.load_net4 = load_net8
    A4._job = _job8
    A4.OUT_DIR = A4.A3.OUT_DIR = A6.OUT_DIR = A7.OUT_DIR = OUT_DIR
    A4.TEACHER = A4.TEACHER + " + 6 широких карт снимка на входе (ANZ8)"


patch8()


def main():
    global OUT_DIR
    import json
    import time
    from experiments.openlin_fam import log_to
    if "--crop" in sys.argv:
        A4.A1.CROP = A4.S1.CROP = int(sys.argv[sys.argv.index("--crop") + 1])
        OUT_DIR = OUT / f"anz8_crop{A4.A1.CROP}"
        A4.OUT_DIR = A4.A3.OUT_DIR = A6.OUT_DIR = A7.OUT_DIR = OUT_DIR
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else A4.A1.EPOCHS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--time" in sys.argv:                      # время признаков на целом листе
        img, dem, raw, valid, _m = A4.load_site10("anabar")
        t = time.time()
        W = wide_maps8(img, valid)
        print(f"широкие карты, Анабар целиком {img.shape}: {time.time() - t:.0f} с; "
              + "; ".join(f"{np.percentile(w[valid], [1, 50, 99]).round(2)}" for w in W))
    elif "--run" in sys.argv:
        log = log_to(OUT_DIR / "_anz8.log")
        az = {s: round(A6.sun_az_of(s), 1) for s in A4.S1.SITES}
        log(f"ANZ8; audit/ANZ8_DECLARATION.md; кусок {A4.A1.CROP or 'нет'}; эпох {epochs}; учитель ANZ7 (рельеф {I.DEM_W6} м, "
            f"метка широких); вход {N_IN} карт: 16 + снимок σ {WIDE_SIG_M} тёмн/светл + интеграл {WIDE_L_M:.0f} м σ "
            f"{WIDE_SIG_M[0]:.0f} (сетка {COARSE * 10} м); азимут солнца {az}")
        A6._state["sun_az"] = A6.sun_az_of("utsjoki")
        A4.run(log, epochs)
        for a, b in (("anz4_net.pt", "anz8_net.pt"), ("anz4_итог.json", "anz8_итог.json")):
            if (OUT_DIR / a).exists():
                (OUT_DIR / a).replace(OUT_DIR / b)
        from experiments.openlin_len1 import sha
        j = json.loads((OUT_DIR / "anz8_итог.json").read_text(encoding="utf-8"))
        j["объявление"] = "audit/ANZ8_DECLARATION.md"
        j["ANZ8_N_TESTS"], j["ANZ8_N_TESTS_PRIOR"] = ANZ8_N_TESTS, ANZ8_N_TESTS_PRIOR
        j["азимут солнца"], j["ширины рельефа"], j["вход"] = az, list(I.DEM_W6), N_IN
        j.setdefault("код", {}).update({"anz8": sha(__file__), "anz7": sha(A7.__file__), "anz6": sha(A6.__file__),
                                        "anz6_insert": sha(I.__file__)})
        (OUT_DIR / "anz8_итог.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")
        log(f"  {OUT_DIR / 'anz8_итог.json'}; сеть {OUT_DIR / 'anz8_net.pt'}")
    elif "--trg1" in sys.argv:                    # У2: та же проба TRG1 для ANZ8 (ANZ6/ANZ7 — из прежних логов)
        from experiments import openlin_trg1 as T1
        T1.NETS = {"ANZ8": (OUT_DIR / "anz8_net.pt", OUT_DIR / "anz8_итог.json")}
        T1.OUT_DIR = T1.OUT_DIR / "anz8"
        T1.run()
    elif "--windows" in sys.argv:
        A6.windows6(log_to(OUT_DIR / "_anz8_окна.log"))     # пишет в anz8/anz6_<лист> (имя папки унаследовано)


if __name__ == "__main__":
    main()
