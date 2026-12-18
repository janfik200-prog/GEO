"""ANZ7 — ANZ6 (снимок 10 м, врезки «тень и свет») с широкими врезками рельефа 480 и 960 м. Объявление:
audit/ANZ7_DECLARATION.md. Повод — TRG1 (07.12.2026): отклик ANZ4/ANZ6 плавно падает с шириной ложбины и ниже порога
уже при 500 м; ANZ6 (учитель до 240 м) держит 250 м, ANZ4 — нет.

Что меняется против ANZ6 — только две вещи, всё остальное — код ANZ6/ANZ4 без правок:
  * ширины рельефа I.DEM_W6 → DEM_W7 = 10/20/60/120/240/480/960 м (продолжение удвоения 60→120→240; верх — окно
    детренда 2 км: врезка 960 м сохраняет ≈ 55 % контраста, шире — меньше);
  * метка «линия»: у врезки рельефа ширины w клетки ближе w/2 + 60 м к следу, но дальше 60 м, не учатся (−1), если
    w/2 + 60 > 127 м (кольцо ANZ4). TRG1, картинки `outputs/fam/trg1/ложбины_кусок*.png`: сеть отвечает сплошной
    полосой на всю ширину ложбины — метка «0» внутри ложбины наказывала бы ровно этот ответ. Положительная метка
    (≤ 60 м от оси) — прежняя.
Подмены ставятся при импорте (главный процесс и фоновые процессы признаков, spawn: A4._job → _job7 этого модуля).
Запуск: python -m experiments.openlin_anz7 --run [--crop N --epochs E] | --windows | --labels-pic
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import experiments.openlin_anz6 as A6          # ставит шаг 10 м и подмены ANZ6 (врезки тень/свет)
from experiments.openlin_fam import OUT

A4, I, S = A6.A4, A6.I, A6.S
OUT_DIR = OUT / "anz7"
ANZ7_N_TESTS = 0                                  # p не считается (объявление)
ANZ7_N_TESTS_PRIOR = A6.ANZ6_N_TESTS_PRIOR + A6.ANZ6_N_TESTS     # 160 + 0
DEM_W7 = tuple(I.DEM_W6) + (480.0, 960.0)
_orig_insert_all, _orig_labels, _job6 = A4.A3.insert_all, A4.A3.labels, A6._job6
_state = {"plan": None}


def _insert_all7(img, dem, alos, plan, zones, valid, sig_i, sig_d):
    _state["plan"] = list(plan)                   # для метки: ширины врезок рядом со следами (тот же процесс)
    return _orig_insert_all(img, dem, alos, plan, zones, valid, sig_i, sig_d)


def wide_radius_m(ins):
    """Радиус «не учится» для врезки рельефа: w/2 + 60 м; None, если не шире кольца ANZ4 (127 м) или видов рельефа нет."""
    ws = [float(q["width_m"]) for q in ins.get("parts", []) if q["kind"] in S.DEM_KINDS]
    if not ws:
        return None
    r = max(ws) / 2.0 + A4.CONF_TOL_M
    return r if r > A4.A1.TWIN_OFFSET_M else None


def _labels7(truth, zones, valid):
    lab = _orig_labels(truth, zones, valid)
    plan = _state["plan"]
    if plan is None or len(plan) != len(truth):
        raise RuntimeError("ANZ7: план врезок не совпадает со следами — метка широких не построена")
    from scipy import ndimage as ndi
    groups = {}
    for ins, tr in zip(plan, truth):
        r = wide_radius_m(ins)
        if r is not None and len(tr):
            groups.setdefault(r, []).append(np.asarray(tr, int).reshape(-1, 2))
    n0 = int((lab[0] == -1).sum())
    for r, cells in groups.items():
        m = np.ones(valid.shape, bool)
        c = np.concatenate(cells)
        m[c[:, 0], c[:, 1]] = False
        d = ndi.distance_transform_edt(m) * A4.RES10
        lab[0][(d <= r) & (lab[0] == 0)] = -1
    _state["лог"] = (f"ANZ7 метка: широких врезок {sum(len(v) for v in groups.values())} (радиусы "
                     f"{sorted(groups)} м), клеток «не учится» {n0} → {int((lab[0] == -1).sum())}")
    _state["plan"] = None
    return lab


def _job7(args):
    out = _job6(args)
    if "лог" in _state:
        out = (out[0], out[1], (out[2] + "; " if out[2] else "") + _state.pop("лог"), out[3])
    return out


def patch7():
    if getattr(A4, "_anz7_patched", False):           # защита от двойной подмены (регистратор п. 6)
        return
    A4._anz7_patched = True
    I.DEM_W6 = DEM_W7                              # make_plan6 читает I.DEM_W6 при вызове
    A4.A3.insert_all = _insert_all7
    A4.A3.labels = _labels7
    A4._job = _job7
    A4.OUT_DIR = A4.A3.OUT_DIR = OUT_DIR
    A6.OUT_DIR = OUT_DIR
    A4.TEACHER = A4.TEACHER.replace(" + врезки ANZ6", " + врезки ANZ6") + " + широкие 480/960 м (ANZ7)"


patch7()


def labels_pic():
    """Картинка для глаза: кусок fam_r1 с врезками ANZ7 и метка (1 / не учится / 0) — до прогона."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.detection_limit import robust_sigma
    A4.A1.CROP = A4.S1.CROP = 1500
    A6._state["sun_az"] = A6.sun_az_of("fam_r1")
    img, dem, raw, valid, _m = A4.S1.load_site("fam_r1")
    f_img, f_dem, f_alos = A4.S1.joint_fake(img, dem, raw, valid, A4.S1.SEED_FAKE_A)
    rng = np.random.default_rng(A4.S1.SEED_FAKE_A + A4.S1.SEED_PLAN_SHIFT)
    plan, zones, n0 = A4.A3.plan_with_zones(valid.shape, valid, rng)
    sig_i, sig_d = robust_sigma(f_img[valid].astype("float64")), S.relief_sigma(f_dem, valid)
    i2, d2, a2, truth = A4.A3.insert_all(f_img, f_dem, f_alos, plan, zones, valid, sig_i, sig_d)
    lab = A4.A3.labels(truth, zones, valid)
    print(_state.pop("лог", ""), "; ширины рельефа в плане:",
          sorted({q["width_m"] for p in plan for q in p["parts"] if q["kind"] in S.DEM_KINDS}))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(20, 10))
    ax[0].imshow(i2, cmap="gray", vmin=np.percentile(i2[valid], 1), vmax=np.percentile(i2[valid], 99))
    ax[0].set_title("fam_r1, кусок 15 км: подделка А + врезки ANZ7")
    ax[1].imshow(lab[0], cmap="coolwarm", vmin=-1, vmax=1)
    ax[1].set_title("метка «линия»: красный 1, синий — не учится (кольцо, широкие, зоны, вне листа), белый 0")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "метка_ANZ7_проба.png", dpi=60)
    print(OUT_DIR / "метка_ANZ7_проба.png")


def main():
    global OUT_DIR
    from experiments.openlin_fam import log_to
    if "--labels-pic" in sys.argv:
        return labels_pic()
    if "--crop" in sys.argv:
        A4.A1.CROP = A4.S1.CROP = int(sys.argv[sys.argv.index("--crop") + 1])
        OUT_DIR = OUT / f"anz7_crop{A4.A1.CROP}"
        A4.OUT_DIR = A4.A3.OUT_DIR = A6.OUT_DIR = OUT_DIR
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else A4.A1.EPOCHS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--run" in sys.argv:
        log = log_to(OUT_DIR / "_anz7.log")
        az = {s: round(A6.sun_az_of(s), 1) for s in A4.S1.SITES}
        log(f"ANZ7; audit/ANZ7_DECLARATION.md; кусок {A4.A1.CROP or 'нет'}; эпох {epochs}; врезки ANZ6, ширины рельефа "
            f"{I.DEM_W6} м; метка: «не учится» до w/2 + {A4.CONF_TOL_M:.0f} м у врезок шире кольца "
            f"{A4.A1.TWIN_OFFSET_M:.0f} м; азимут солнца {az}")
        A6._state["sun_az"] = A6.sun_az_of("utsjoki")
        A4.run(log, epochs)
        for a, b in (("anz4_net.pt", "anz7_net.pt"), ("anz4_итог.json", "anz7_итог.json")):
            if (OUT_DIR / a).exists():
                (OUT_DIR / a).replace(OUT_DIR / b)
        import json
        from experiments.openlin_len1 import sha
        j = json.loads((OUT_DIR / "anz7_итог.json").read_text(encoding="utf-8"))
        j["объявление"] = "audit/ANZ7_DECLARATION.md"
        j["ANZ7_N_TESTS"], j["ANZ7_N_TESTS_PRIOR"] = ANZ7_N_TESTS, ANZ7_N_TESTS_PRIOR
        j["азимут солнца"], j["ширины рельефа"] = az, list(DEM_W7)
        j.setdefault("код", {}).update({"anz7": sha(__file__), "anz6": sha(A6.__file__), "anz6_insert": sha(I.__file__)})
        (OUT_DIR / "anz7_итог.json").write_text(json.dumps(j, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")
        log(f"  {OUT_DIR / 'anz7_итог.json'}; сеть {OUT_DIR / 'anz7_net.pt'}")
    elif "--windows" in sys.argv:
        A6.windows6(log_to(OUT_DIR / "_anz7_окна.log"))     # пишет в anz7/anz6_<лист> (имя папки унаследовано)


if __name__ == "__main__":
    main()
