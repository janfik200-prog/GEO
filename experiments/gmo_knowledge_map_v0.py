"""Пробная карта на знаниях v0, вариант А: только свои каналы, без слоёв формулы.

Цель: впервые пройти цепочку предметной модели целиком — признак → критерий →
объект → звено → итог ячейки с уверенностью и объяснением. Это НЕ итоговая
карта: направления влияния — наше предложение (ВНИГНИ ещё не ответили на пять
вопросов по объектам), веса не заданы, звено «сохранность» не наблюдается
(этап IV пишется по литературе). Модель — черновик
`docs II presentation/Предметная-модель-v1-черновик.md`.

Входные данные: `data/processed/dataset_v5_rebuilt.parquet` (каналы),
`data/processed/k23_svity_grid.parquet` (свиты, К23). Слоёв формулы ⚠ нет.

Правила свёртки (раздел 6 черновика):
* признак → доля 0–1 по рангу среди наблюдённых ячеек с направлением
  (↑ — больше лучше, ↓ — меньше лучше, ◇ — ближе к нулю лучше: кромка по
  тилт-производной); спектральные каналы — только на обнажённых ячейках
  (`spectral_mask`), под растительностью «не наблюдается», а не ноль;
* критерий — среднее своих признаков, объект — среднее своих критериев;
* звено — нечёткое «или» (максимум) по объектам: места накопления и
  источники — альтернативы;
* итог — мягкое «и»: среднее геометрическое наблюдённых звеньев; ненаблюдённое
  звено не обнуляет ячейку, а снижает уверенность (доля наблюдённых звеньев);
* Ог1: разломная зона закрывает не больше одного звена — для каждой ячейки
  она отдаётся тому из звеньев И, П, Н, где даёт наибольший итог, из двух
  других убирается.

Ожидаемый результат: `data/processed/knowledge_map_v0.parquet`,
`outputs/13_генетическая_модель/gmo_knowledge_map_v0.png`, объяснение
верхних ячеек и сверка — только как заверка, не мишень: с критериальной
картой ВНИГНИ и с золотом (5 ореолов, 45 проб без шлиховых).

Запуск::

    python -X utf8 -m experiments.gmo_knowledge_map_v0
    python -X utf8 -m experiments.gmo_knowledge_map_v0 --чистые-линеаменты   # v0.2
    python -X utf8 -m experiments.gmo_knowledge_map_v0 --вариант-б           # v0.2, вариант Б
    python -X utf8 -m experiments.gmo_knowledge_map_v0 --чистые-линеаменты --сохранность

Ключ --v0-3 — v0.2 с сохранностью плюс К14 и вмещающая среда по разрезу
(`V03_NOTE`), выход `knowledge_map_v0_3.parquet`; v0.2 не меняется.

Ключ --сохранность добавляет звено С (`preservation`, выход с суффиксом `_s`);
с 22.11.2026 — по ответу ВНИГНИ 19.11: палеопонижения и разломы под покровом.

Вариант Б — v0.2 плюс слои формулы ⚠ (`FORMULA`); с картой ВНИГНИ не
сверяется (Ог2), выход `knowledge_map_v0_2_b.parquet`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import mapstyle, outputs, spectral_mask  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATA = ROOT / "data/processed/dataset_v5_rebuilt.parquet"
K23 = ROOT / "data/processed/k23_svity_grid.parquet"
LINC = ROOT / "data/processed/lineament_clean.parquet"
CLEAN = False   # --чистые-линеаменты: lin_* заменяются на linc_* (вне долин)
OUT = ROOT / "data/processed/knowledge_map_v0.parquet"
TAG = "_v0"
FAULT = "О1 разломная зона"

#: Предметная модель в виде данных: звено → объект → критерий → [(признак, направление)].
#: «доля» — признак уже доля 0–1 со смыслом, ранг не нужен.
MODEL = {
    "И источник": {
        FAULT: {"К2 близость к разломной зоне": [("lin_dist", "↓")],
                "К4 разломные границы в полях": [("pf_gr_tdr", "◇"), ("pf_mag_tdr", "◇"),
                                                 ("gm_gr_1G_25", "↑")]},
        "О4 интрузии": {"К11 приповерхностные магнитные тела": [("pf_mag_asig", "↑"),
                                                               ("gm_mag_ost_35", "↑")]},
        "О6 диафторез": {"К13 полоса 2.33 мкм": [("ast_mgoh", "↑"), ("ast_carb", "↑")]},
    },
    "М мобилизация": {
        "О7 реактивация и выщелачивание": {
            "К15 серицит-мусковит": [("ast_aloh", "↑"), ("ast_alter", "↑")],
            "К16 окисное железо": [("ast_ferric", "↑"), ("s2_iron_ox", "↑"), ("l8_iron_ox", "↑")],
            "К17 железистые силикаты": [("ast_ferrous", "↑"), ("l8_ferrous", "↑")]},
    },
    "П путь": {
        FAULT: {"К3 раздробленность блока": [("lin_dens", "↑")],
                "К5 простирание вдоль СЗ": [("nw_align", "↑")]},
    },
    "Н место накопления": {
        FAULT: {"К1 узлы пересечения": [("lin_node_dens", "↑")]},
        "О9 складки": {"К21 согласованность линеаментов": [("lin_aniso_r", "↑")]},
        "О14 впадины": {"К26 долины разломного заложения": [("dist_dnara", "↓")]},
    },
    "С сохранность": {},     # этап IV — по литературе, канала пока нет
}
SPECTRAL = ("ast_", "s2_", "l8_")

#: Вмещающая среда звена: не альтернатива местам накопления, а условие для
#: них (О11, ответ ВНИГНИ 4: места накопления — в этих свитах). Поэтому
#: место накопления = min(доля свит из списка, лучшее из мест) — нечёткое «и».
#: В первой сборке О11 стоял в «или» и насыщал звено: свиты — 86% листа.
HOST = {"Н место накопления": ("О11 свиты из списка", "svk_list")}

#: Вариант Б (ключ --вариант-б, поверх v0.2): к своим каналам добавлены слои
#: критериальной формулы ⚠ — ровно там, где они записаны в таблице критериев
#: черновика (разд. 5). Ог2: вариант Б с картой ВНИГНИ не сверяется — это
#: были бы её же входы. Не добавлены: ⚠`geo2_strike_*` в К5 и К21 — это
#: азимут несогласия, а не простирание разломов (выяснено на Г4, 05.11.2026);
#: К6 (несогласие × разломная зона) — производный, ждёт решения по Ог1.
FORMULA = {
    ("И источник", FAULT, "К2 близость к разломной зоне"): [("dist_tect1", "↓"), ("dist_tect2", "↓")],
    ("П путь", FAULT, "К3 раздробленность блока"): [("dens_tect", "↑")],
    ("Н место накопления", FAULT, "К1 узлы пересечения"): [("geo2_fault_node", "↓")],
    ("П путь", "О2 региональное несогласие", "К7 близость к несогласию"): [("geo2_contact", "↓")],
    ("И источник", "О4 интрузии", "К9 близость к дайке"): [("dist_magm", "↓")],
    ("И источник", "О4 интрузии", "К10 насыщенность магматитами"): [("dens_magm", "↑")],
    ("Н место накопления", "О10 коры выветривания", "К19 близость к коре"): [("dist_struct", "↓")],
    ("Н место накопления", "О13 грубообломочные фации", "К25 благоприятная фация"): [("dist_facies", "↓"),
                                                                             ("geo2_facies2", "↓")],
    ("Н место накопления", "О14 впадины", "К26 палеодолины"): [("dist_paleo", "↓")],
}
VARIANT = "А"

#: Звено «С сохранность» (ключ --сохранность). Редакция 22.11.2026 по ответу
#: ВНИГНИ 19.11 (вопрос 2): золото сохраннее «там, где были понижения и
#: лакуны, в которые легли рифейские породы. рядом с разломами, которые были
#: резко и плотно перекрыты более молодыми отложениями»; вопрос 1: там, где
#: рифей полностью размыт, золота нет. Прежние К28а (уровень среза по шкале)
#: и К28б (близость к эрозионному краю рифея) ответу не отвечают и сняты
#: (решение руководителя 22.11). Источник — карта распределения свит
#: (`experiments/gmo_svity_section.py`, срез 500 м). С — фильтр площади:
#: в мягкое «и» не входит, итог не меняет, умножает уверенность.
#: * К28а запрет: рифей полностью размыт (фундамент на поверхности) — С = 0;
#: * К28г палеопонижение кровли фундамента (О14 на этапе III): чем ниже
#:   кровля региональной плоскости, тем лучше (ранг); наблюдается, где кровля
#:   не глубже 500 м; масштаб — десятки км, мелкие лакуны не видны;
#: * К28д разлом под сплошным покровом (О1): кромка в потенциальных полях
#:   (К4, тилт около нуля) там, где фундамент перекрыт рифеем; в варианте Б
#:   ещё ⚠ близость к разломным зонам формулы;
#: * два места сохранности — альтернативы, «или» (максимум) К28г и К28д.
#: Кембрий над рифеем сохранности не мешает (К29а «рифей сохранён»).
PRESERVE = False
#: v0.3 (ключ --v0-3, 22.11.2026) — v0.2 с сохранностью плюс то, что модель
#: может заполнить сама, без ответов ВНИГНИ:
#: * К14 магнитный дефицит в магнитоактивном блоке (О7, М/I–II; Г5): внутри
#:   блока, где региональное поле `pf_mag_up10` выше медианы листа, —
#:   остаток `pf_mag_up1` − `pf_mag_up10`, меньше — лучше; вне блока
#:   разрушать нечего — «не наблюдается»;
#: * К23 по разрезу: вмещающая свита из списка ВНИГНИ не глубже 500 м
#:   (`*_in500` карты свит; ответ ВНИГНИ 19.11 о глубине), а не только на
#:   поверхности: под чехлом, кембрием и юсмастахской свитой свита
#:   списка теперь видна. Где разрез не восстановлен — прежняя доля по
#:   поверхности `svk_list`.
#: * линеаменты с поправкой на фон (`experiments/gmo_lineaments_background.py`,
#:   способ Г: без отрезков вдоль контактов + ранг в страте «свита ×
#:   расчленённость»; принято руководителем 22.11.2026): К3 плотность —
#:   прошла все критерии; К1 узлы — с пометкой «промах на пороге η²
#:   0.055 при 0.05»; К2 близость и К5 простирание — тем же способом. Вне
#:   страт, где линии видны (половина листа), — «не наблюдается».
#:   К21 согласованность снят: не воспроизводится по половинам азимутов
#:   (0.30 при стоп-правиле 0.5) — О9 складки в варианте А не наблюдаются;
#: * О2 региональное несогласие своим каналом (раньше — только слой формулы
#:   ⚠): К7 — насколько несогласие (кровля фундамента) далеко от
#:   поверхности ячейки: под рифеем — глубина кровли по карте свит (не
#:   глубже 500 м), на выходах фундамента — расстояние до ближайшего рифея;
#:   К6 — сопряжение несогласия с разломной зоной (ранг К7 × ранг К2).
#:   Ог1: К6 несёт разломную зону, поэтому считается только там, где
#:   разломная зона отдана звену «путь».
V03 = False
#: v0.3a (ключ --v0-3a): v0.3 плюс радиусы критериев по мировой литературе
#: (`Параметры-критериев-по-литературе-черновик.md`, 22.11.2026, надёжность
#: низкая) и О2 кандидатом в место накопления (базальный горизонт на
#: несогласии; решение руководителя 22.11.2026). Радиус — полная мера до
#: первого числа, линейный спад до второго:
#: * К2 (линеаменты как малые разломы): 1 → 2 км по метрическому расстоянию,
#:   только в стратах, где линии видны (иначе «не наблюдается», Ог4);
#: * К4 и К28д (кромки потенциальных полей): 5 → 10 км от смены знака тилта;
#: * К7 (несогласие, в путях и в местах накопления): 1 → 2 км.
#: Правило «одна поверхность — одно звено» для О2, как Ог1 для разломной зоны.
V03A = False
#: v0.3b (ключ --v0-3b): форма спада из литературы (полная мера, затем
#: линейный спад до вдвое большего расстояния — как 4.5 → 9 км у К2), а
#: масштаб — свой для листа: полная мера в ближайших `Q_CORE` ячейках по
#: распределению канала, но не меньше ячейки (500 м). Литературные радиусы на ячейке 500 м насыщают
#: каналы (кромки магнитного поля — мера 1 в 100 % ячеек).
V03B = False
Q_CORE = 0.25
SPREAD = 2.0          # во сколько раз предел спада дальше полной меры
R_K2, R_K4, R_K7 = ("радиус", 1000.0, 2000.0), ("радиус", 5000.0, 10000.0), ("радиус", 1000.0, 2000.0)
UNC = "О2 региональное несогласие"
FOLDS = "О9 складки"
EDGE = "О1п кромки потенциальных полей"
#: v0.3c (ключ --v0-3c, решения руководителя 22.11.2026) — v0.3b плюс:
#: * К4 (кромки гравитационного и магнитного полей) вынесен из О1 в
#:   отдельный объект «О1п»: внутри О1 он усреднялся с близостью к
#:   линеаментам и не влиял на карту ни при каком радиусе. Это второе,
#:   независимое от рельефа наблюдение разломов (по полям, а не по
#:   линеаментам) — роли И и П; как и О1, закрывает одно звено;
#: * кровля фундамента — одна поверхность: несогласие (О2) и складки (О9)
#:   построены по ней (глубина и выпуклость) и вместе закрывают одно
#:   звено — «путь» или «место накопления». Палеопонижения (К28г) с той же
#:   поверхности остаются в звене «сохранность»: оно фильтр и в итог не
#:   входит.
V03C = False
#: v0.4 (ключ --v0-4, на основе v0.3c): параметры критериев по литературе из
#: базы знаний (25.11.2026). `AREA` — доля площади буфера максимального
#: контраста в статье, по критерию; `W_CRIT` — вес критерия внутри объекта,
#: `W_OBJ` — вес объекта внутри звена (ранги 1 / 0.75 / 0.5). Звенья между
#: собой равны: по литературе минеральных систем обязательны все.
V04 = False
AREA: dict = {}
W_CRIT: dict = {}
W_OBJ: dict = {}
#: v0.3d (ключ --v0-3d, 23.11.2026) — v0.3c плюс то, что модель заполнила сама:
#: * О8 палеорельеф, К20 (М/II): кровля фундамента из карты свит — это рельеф
#:   перед отложением рифея. Г6 доказала лишь, что современный рельеф его не
#:   повторяет. Денудация высвобождает золото на палеоподнятиях: канал —
#:   превышение кровли над региональной плоскостью (`basement_resid_m`, ↑),
#:   только где кровля не глубже 500 м. Та же поверхность, что у несогласия и
#:   складок, — входит в ту же группу Ог1а (одно звено на поверхность);
#: * О3 локальные несогласия, К8 (Н/III) — кандидат: несогласие выходов свит с
#:   согласным пологим залеганием (`discord_m`, ↑). Не отличает несогласие от
#:   разлома со смещением и от смены мощности (вопрос к ВНИГНИ).
#: Кварцевые жилы по индексам ASTER TIR не добавлены: `astir_qi/ci` проверены
#: 06.08.2026 (src/aster_tir.py) — повторяют растительность и уклон, геологии нет.
V03D = False
#: v0.5 (ключ --v0-5, 26.11.2026) — v0.4 плюс два своих канала со сканов
#: ГГК-200. Решение руководителя 26.11: для ветки А — рабочая версия; для
#: ветки Б рабочей остаётся v0.4, v0.5.б — тестовая.
#: * О6 диафторез, К13а «близость к зоне диафтореза» — расстояние до полигонов
#:   PR1vl (повторно метаморфизованные породы Котуйкан-Монхолинской зоны) на
#:   южном листе R-48-XVII,XVIII (`experiments/digitize_diaphthorites.py`);
#:   полная мера до 5 км, ноль с 10 км — зоны влияния 10 км (Минаев 2026:
#:   25 из 33 точек золота Анабара); вес О6 — 1 (записка R-48, с. 254, 318);
#: * О13 фации, К25а «грубообломочная подсвита у поверхности» — по колонке
#:   листа и карте свит по разрезу (`experiments/coarse_facies_channel.py`);
#:   работает и в варианте А, где своего канала фаций не было.
V05T = False
#: Ключ --диафторез-поля (тест 26.11.2026): К13а — расстояние до зоны или её
#: продолжения под рифеем по минимуму гравитационного и магнитного полей
#: (`experiments/diaphthorite_field_trace.py`, кандидат), а не только до выхода.
DIAPH_COL = "diaph_dist_m"
DIAPH_CH = ROOT / "data/processed/diaphthorite_channel.parquet"
FACIES_CH = ROOT / "data/processed/coarse_facies_channel.parquet"
COARSE = "О13а грубообломочные подсвиты (по разрезу)"
#: v0.6-тест (ключ --v0-6-тест, 26.11.2026) — v0.5 плюс свои каналы кор и даек со
#: скана ГГК-200 (`experiments/digitize_crusts_intrusions.py`): К19а близость к
#: коре PR1-2 (отрезки контакта у знаков коры; у формулы линии кор шире — 37 %
#: их длины там, где на ГГК-200 коры нет), К9а близость к дайке (доля площади
#: 6 %, как К9), К10а плотность даек. Дайки на 95 % те же, что в буферах формулы.
V06T = False
#: Ключ --разломы-ггк (тест 26.11.2026): разломы, снятые со скана ГГК-200
#: (`experiments/digitize_faults.py`), — свои каналы О1 в обеих ветках:
#: К2 близость, К3 плотность, К1 узлы пересечения, К5 доля СЗ-простирания.
GGK_FAULTS = False
#: v0.7 (ключ --v0-7, решение руководителя 26.11.2026) — рабочая версия обеих
#: веток: разломы ГГК-200 добавлены к рабочим. Ветка А = v0.5 + разломы ГГК;
#: ветка Б = v0.4.б + разломы ГГК (подсвиты, свои коры и дайки, продолжение
#: диафтореза в Б — тестовые). Устойчивость к выделению разломов:
#: `experiments/gmo_faults_stability.py`, 12 из 12.
V07 = False
#: v0.8 (ключ --v0-8, решение руководителя 28.11.2026) — v0.7 плюс К20
#: палеоподнятие кровли фундамента в звене «мобилизация» (О8, как в v0.3d;
#: группа «поверхность» Ог1а). Закрывает треть пропуска мобилизации под
#: растительностью: звено наблюдается на 76 % листа вместо 66 %.
V08 = False
#: v0.9 (ключ --v0-9, 30.11.2026, сборка для ветки Б) — v0.8 плюс три
#: изменения, прошедшие проверки с записанными до расчёта правилами:
#: * К14 вдоль простирания (`experiments/gmo_k14_variants.py`): дефицит поля
#:   `pf_mag_up1` против среднего по отрезку 10 км вдоль главного простирания
#:   магнитного поля (тензор структуры, ~136°), в магнитоактивном блоке, как
#:   прежде. Полосчатость гнейсов больше не переходит в прогноз (доля СЗ в
#:   рисунке итога Б 37 → 15 %), устойчив к окну 5/20 км и азимуту ±15°;
#: * июньское окисное железо (`experiments/gmo_june_iron_test.py`): `s2_iron_ox`
#:   (К16) там, где летнего значения нет, — июньское b04/b02 по пикселям с
#:   NDVI < 0.3 (≥ 2 % ячейки), шкала приведена к летней квантилями;
#:   глинистый и закисные индексы июня не берутся (подпись ветоши,
#:   `experiments/s2_june_spectra_check.py`);
#: * ветка Б: разломные зоны ВНИГНИ ⚠ (`dist_tect1/2`) сняты из К2 и из
#:   сохранности — карта без них та же (ρ 0.986, верх 20 % на 95 %), их
#:   работу делают свои разломы ГГК-200, линеаменты и кромки полей.
V09 = False
V09_ZONES = ("dist_tect1", "dist_tect2")
#: v0.10 (ключ --v0-10, только ветка Б; состав принят руководителем
#: 30.11.2026) — v0.9 Б плюс:
#: * замена слоёв формулы ВНИГНИ ⚠ своими (`experiments/gmo_b_replace_vnigni.py`,
#:   по одной группе все прошли ρ ≥ 0.9 и верх ≥ 70 %): плотность и узлы
#:   разломов (свои — разломы ГГК-200 и линеаменты, уже в карте), дайки
#:   (дайки ГГК-200: К9а, К10а с весами К9, К10), коры (коры PR1-2 ГГК-200,
#:   К19а), несогласие (своё К7 уже в карте), палеодолины (своего нет —
#:   слой снят). Фации ВНИГНИ ⚠ остаются (решение руководителя): замена
#:   подсвитами на пороге правила и перестраивает юг карты;
#: * недостающие объекты (`experiments/gmo_b_add_objects.py`, все прошли как
#:   тест): О12 углеродистые алевропелиты — К24 усть-ильинская не глубже
#:   500 м, вес 0.5; О3 локальное несогласие — К8 несогласие выходов свит,
#:   вес 0.5; О6 — К13а близость к диафторитам, продолженным по полям, 5–10 км
#:   (AUC с хлорит-эпидотовой полосой ASTER 0.62).
V010 = False
V010_LAYERS = ("dens_tect", "geo2_fault_node", "dist_magm", "dens_magm", "dist_struct",
               "geo2_contact", "dist_paleo")
O12_OBJ = "О12 углеродистые алевропелиты (усть-ильинская)"
GF_CH =ROOT / "data/processed/ggk_faults_channels.parquet"
CRUST_CH = ROOT / "data/processed/crusts_intrusions_channels.parquet"
PALEO = "О8 палеорельеф"
LOCAL_UNC = "О3 локальные несогласия (кандидат)"
LBG = ROOT / "data/processed/lineament_bg.parquet"
SECTION_CH = ROOT / "data/processed/section_channels.parquet"
LBG_MAP = {"lin_dens": "lincxrank_dens", "lin_node_dens": "lincxrank_node_dens",
           "lin_dist": "lincxrank_dist", "lin_dir_sin": "lincb_dir_sin"}
SECTION_HOST = False
SVITY_GRID = ROOT / "data/processed/svity_section_grid.parquet"
MAX_DEPTH_M = 500.0


def load() -> pd.DataFrame:
    feats = sorted({f for objs in MODEL.values() for crits in objs.values()
                    for fl in crits.values() for f, _ in fl}
                   - {"nw_align", "mag_deficit", "unc_dist", "unc_fault", "fold_convex", "discord_m",
                      "basement_resid_m",
                      "lin_dist_m", "edge_gr_m", "edge_mag_m", "diaph_dist_m", "diaph_trace_dist_m",
                      "fac_coarse",
                      "crust_dist_m", "dyke_dist_m", "dyke_dens",
                      "gf_dist_m", "gf_dens", "gf_node_dist_m", "gf_nw", "mag_deficit_strike", "ul_in500"})
    if V03A:
        feats = sorted(set(feats) | {"pf_gr_tdr", "pf_mag_tdr"})
    if V03:
        feats = sorted(set(feats) | {"pf_mag_up1", "pf_mag_up10"})
    df = pd.read_parquet(DATA, columns=["row", "col", "x", "y", spectral_mask.BARE_COL,
                                        "lin_dir_cos", "lin_dir_sin"] + feats)
    df = df.merge(pd.read_parquet(K23, columns=["row", "col", "svk_cover", "svk_list"]),
                  on=["row", "col"], how="left")
    lc = pd.read_parquet(LINC)
    df = df.merge(lc[["row", "col", "dist_thalweg"]], on=["row", "col"], how="left")
    if CLEAN:
        # Отрезки вдоль тальвегов убраны (experiments/gmo_lineaments_clean.py)
        lin = [c for c in df.columns if c.startswith("lin_")]
        df = df.drop(columns=lin).merge(
            lc[["row", "col"] + [c.replace("lin_", "linc_") for c in lin]]
            .rename(columns=lambda c: c.replace("linc_", "lin_")), on=["row", "col"], how="left")
    # Северо-запад. Угол линеамента в `src/lineaments.py` — от востока в кадре
    # со строкой 0 на севере, а не азимут: lin_dir_sin = sin 2θ = −sin(2·азимут).
    # Отрезок СЗ–ЮВ даёт lin_dir_sin = +1 (проверено синтетическим отрезком
    # 05.11.2026). В v0–v0.2 стояло −lin_dir_sin — К5 поощрял северо-восток.
    if V03:
        bg = pd.read_parquet(LBG, columns=["row", "col"] + list(LBG_MAP.values()))
        df = df.drop(columns=[c for c in LBG_MAP if c in df.columns]).merge(
            bg.rename(columns={v: k for k, v in LBG_MAP.items()}), on=["row", "col"], how="left")
        df = df.merge(unconformity(df[["row", "col"]]), on=["row", "col"], how="left")
        df["unc_fault"] = (membership(df.unc_dist, "↓") * membership(df.lin_dist, "↓"))
        df = df.merge(pd.read_parquet(SECTION_CH, columns=["row", "col", "fold_convex",
                                                           "discord_m"]),
                      on=["row", "col"], how="left")
        df = df.merge(pd.read_parquet(SVITY_GRID, columns=["row", "col", "basement_resid_m"]),
                      on=["row", "col"], how="left")
        if V03A:
            obs = pd.read_parquet(LBG, columns=["row", "col", "bg_observed_x"])
            dm = lc[["row", "col", "linc_dist"]].merge(obs, on=["row", "col"])
            dm["lin_dist_m"] = dm.linc_dist.where(dm.bg_observed_x)
            df = df.merge(dm[["row", "col", "lin_dist_m"]], on=["row", "col"], how="left")
            for c, out in (("pf_gr_tdr", "edge_gr_m"), ("pf_mag_tdr", "edge_mag_m")):
                df[out] = edge_distance(df, c)
            df["unc_fault"] = membership(df.unc_dist, R_K7) * membership(df.lin_dist_m, R_K2)
    df["nw_align"] = df.lin_dir_sin
    if GGK_FAULTS:
        df = df.merge(pd.read_parquet(GF_CH), on=["row", "col"], how="left")
    if V06T:
        df = df.merge(pd.read_parquet(CRUST_CH, columns=["row", "col", "crust_dist_m", "dyke_dist_m",
                                                          "dyke_dens"]), on=["row", "col"], how="left")
    if V010:
        df = df.merge(pd.read_parquet(CRUST_CH, columns=["row", "col", "crust_dist_m", "dyke_dist_m",
                                                          "dyke_dens"]), on=["row", "col"], how="left")
        df = df.merge(pd.read_parquet(DIAPH_CH), on=["row", "col"], how="left")
        df = df.merge(pd.read_parquet(SVITY_GRID, columns=["row", "col", "ul_in500"]), on=["row", "col"], how="left")
    if V05T:
        df = df.merge(pd.read_parquet(DIAPH_CH), on=["row", "col"], how="left")
        df = df.merge(pd.read_parquet(FACIES_CH, columns=["row", "col", "fac_coarse"]),
                      on=["row", "col"], how="left")
    if V03:
        # К14: дефицит только внутри магнитоактивного блока (медиана — по листу)
        act = df.pf_mag_up10 > df.pf_mag_up10.median()
        df["mag_deficit"] = (df.pf_mag_up1 - df.pf_mag_up10).where(act)
    if SECTION_HOST:
        keys = ("il", "br", "lb", "ul", "kt")
        sg = pd.read_parquet(SVITY_GRID, columns=["row", "col"] + [f"{k}_in500" for k in keys])
        v = sg[[f"{k}_in500" for k in keys]]
        sg["svk_sec"] = np.where((v == 1).any(axis=1), 1.0, np.where((v == 0).all(axis=1), 0.0, np.nan))
        df = df.merge(sg[["row", "col", "svk_sec"]], on=["row", "col"], how="left")
        df["svk_list_surface"] = df.svk_list
        df["svk_list"] = df.svk_sec.fillna(df.svk_list)
    exposed = spectral_mask.exposure_mask(df)
    for c in df.columns:
        if c.startswith(SPECTRAL) and c != spectral_mask.BARE_COL:
            df.loc[~exposed, c] = np.nan
    df = df[df.svk_cover.fillna(0) >= 0.5].reset_index(drop=True)
    if V09:
        df = v09_channels(df)
    return df


def v09_channels(df: pd.DataFrame) -> pd.DataFrame:
    """К14 вдоль простирания и июньское окисное железо (v0.9) — как в проверках."""
    from experiments.gmo_june_iron_test import june_cells, quantile_map
    from experiments.gmo_k14_variants import deficit_strike, strike_of, to_grid
    az = strike_of(to_grid(df, df.pf_mag_up1))
    df["mag_deficit_strike"] = deficit_strike(df, az, 10, True)
    h, w = int(df.row.max()) + 1, int(df.col.max()) + 1
    j = june_cells(h, w, 0.3, 0.02)[df.row, df.col]
    s = df.s2_iron_ox.to_numpy(dtype=float)
    both = np.isfinite(j) & np.isfinite(s)
    jm = quantile_map(j, j[both], s[both])
    add = np.isnan(s) & np.isfinite(jm)
    df["s2_iron_ox"] = np.where(add, jm, s)
    print(f"v0.9: простирание поля {az:.0f}°; июньское железо добавлено в {int(add.sum())} ячеек")
    return df


def edge_distance(df: pd.DataFrame, col: str) -> pd.Series:
    """Расстояние до кромки в поле — смены знака тилт-производной, м."""
    from scipy.ndimage import distance_transform_edt
    nrow, ncol = int(df.row.max()) + 1, int(df.col.max()) + 1
    a = np.full((nrow, ncol), np.nan)
    a[df.row, df.col] = df[col]
    s = np.sign(a)
    edge = np.zeros_like(a, bool)
    for dr, dc in ((0, 1), (1, 0)):
        x, y = s[:nrow - dr, :ncol - dc], s[dr:, dc:]
        hit = (x * y) < 0
        edge[:nrow - dr, :ncol - dc] |= hit
        edge[dr:, dc:] |= hit
    d = distance_transform_edt(~edge) * 500.0
    return pd.Series(d[df.row, df.col], index=df.index).where(df[col].notna())


def unconformity(cells: pd.DataFrame) -> pd.DataFrame:
    """К7 своим каналом: насколько региональное несогласие далеко от поверхности, м."""
    from scipy.ndimage import distance_transform_edt
    g = cells.merge(pd.read_parquet(SVITY_GRID, columns=["row", "col", "rif_thick",
                                                         "basement_depth", "reliab"]),
                    on=["row", "col"], how="left")
    ok = g.reliab == 1
    rif, base = ok & (g.rif_thick > 1), ok & (g.rif_thick <= 1)
    nrow, ncol = int(g.row.max()) + 1, int(g.col.max()) + 1
    grid = np.ones((nrow, ncol), bool)
    grid[g.row[rif], g.col[rif]] = False
    d = distance_transform_edt(grid) * 500.0
    out = pd.Series(np.nan, index=g.index)
    out[rif] = g.basement_depth[rif].where(g.basement_depth[rif] <= MAX_DEPTH_M)
    out[base] = d[g.row[base], g.col[base]]
    return pd.DataFrame({"row": g.row, "col": g.col, "unc_dist": out})


def membership(s: pd.Series, how) -> pd.Series:
    if isinstance(how, tuple) and how[0] == "площадь":
        # v0.4: радиус переносится из литературы долей площади: в статье буфер
        # максимального контраста занимает долю `a` площади — у нас полная мера
        # там, где расстояние в пределах той же доли листа, спад до нуля к доле 2a.
        # Для канала «больше — лучше» (третий элемент «↑») — верхняя доля `a`.
        a = how[1]
        if len(how) > 2 and how[2] == "↑":
            s = -s
        core = float(s.quantile(a))
        far = float(s.quantile(min(0.95, 2 * a)))
        how = ("радиус", core, max(far, core + 1.0))
    if isinstance(how, tuple) and how[0] == "квантиль":
        # не меньше ячейки: у магнитного поля смена знака тилта — больше чем в
        # четверти ячеек, и квантиль даёт 0
        core = max(float(s.quantile(how[1])), how[3])
        how = ("радиус", core, core * how[2])
    if isinstance(how, tuple):
        # («радиус», полная, предел): 1 до полной, линейный спад до 0 к пределу (м);
        # дальше предела — 0 («наблюдается, но далеко»), пропуск остаётся пропуском
        _, core, rmax = how
        return (1 - (s - core) / (rmax - core)).clip(0, 1).where(s.notna())
    if how == "доля":
        return s.clip(0, 1)
    if how == "◇":
        s = -s.abs()
    elif how == "↓":
        s = -s
    return s.rank(pct=True)


def link_scores(df: pd.DataFrame, skip_fault: set[str],
                skip_unc: frozenset = frozenset(),
                skip: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Оценки звеньев; `skip_fault` / `skip_unc` — звенья, где разломная зона /
    несогласие не считается (одна поверхность — одно звено); `skip` —
    объект → звенья, где он не считается (общий случай для v0.3c)."""
    skip = dict(skip or {})
    skip.setdefault(FAULT, set()).update(skip_fault)
    skip.setdefault(UNC, set()).update(skip_unc)
    scores, parts = {}, {}
    for link, objs in MODEL.items():
        obj_vals = {}
        for obj, crits in objs.items():
            if link in skip.get(obj, ()):
                continue
            # Ог1: К6 несёт разломную зону — только там, где она отдана этому звену
            names = [c for c in crits if not (c.startswith("К6") and link in skip[FAULT])]
            crit_vals = [pd.concat([membership(df[f], h) for f, h in crits[c]], axis=1).mean(axis=1)
                         for c in names]
            w = np.array([W_CRIT.get(c.split()[0], 1.0) for c in names])
            cv = pd.concat(crit_vals, axis=1)
            # взвешенное среднее по наблюдённым критериям (v0.4; без весов — обычное)
            num = (cv * w).sum(axis=1, min_count=1)
            den = cv.notna().mul(w).sum(axis=1).replace(0, np.nan)
            obj_vals[obj] = (num / den) * W_OBJ.get(obj, 1.0)
        if obj_vals:
            t = pd.DataFrame(obj_vals)
            scores[link] = t.max(axis=1)
            if link in HOST:
                scores[link] = np.fmin(scores[link], df[HOST[link][1]].clip(0, 1))
                if V03:
                    # np.fmin отбрасывает пропуск: без наблюдённого места звено
                    # получало оценку одной вмещающей свиты. Ог4: не наблюдается.
                    scores[link] = scores[link].where(t.notna().any(axis=1))
            seen = t.notna().any(axis=1)
            lead = pd.Series(None, index=df.index, dtype=object)
            lead[seen] = t[seen].idxmax(axis=1)
            parts[link] = lead
        else:
            scores[link] = pd.Series(np.nan, index=df.index)
            parts[link] = pd.Series(None, index=df.index, dtype=object)
    return pd.DataFrame(scores), parts


def soft_and(sc: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    obs = sc.notna()
    logm = np.log(sc.clip(lower=1e-3)).where(obs)
    return np.exp(logm.mean(axis=1)), obs.sum(axis=1) / sc.shape[1]


def preservation(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Звено С: оценка, ведущий объект и множитель уверенности.

    Множитель определён и там, где С не наблюдается (разрез не восстановлен,
    кровля фундамента глубже среза и нет полей): берётся у ближайшей ячейки,
    где С посчитано, — иначе закрытые ячейки выходили бы увереннее соседей.
    """
    from scipy.ndimage import distance_transform_edt
    g = df[["row", "col"]].merge(
        pd.read_parquet(SVITY_GRID, columns=["row", "col", "rif_thick", "basement_depth",
                                             "basement_resid_m", "reliab"]),
        on=["row", "col"], how="left")
    g.index = df.index
    ok = g.reliab == 1
    rif = ok & (g.rif_thick > 1)                 # рифей сохранился, в т.ч. под чехлом
    gone = ok & (g.rif_thick <= 1)               # К28а: рифей размыт — запрет
    k28g = (-g.basement_resid_m).where(rif & (g.basement_depth <= MAX_DEPTH_M)).rank(pct=True)
    edge = ([membership(df[c], R_K4) for c in ("edge_gr_m", "edge_mag_m")] if V03A
            else [membership(df[c], "◇") for c in ("pf_gr_tdr", "pf_mag_tdr")])
    if VARIANT == "Б" and not V09:
        edge += [membership(df[c], "↓") for c in ("dist_tect1", "dist_tect2")]
    k28d = pd.concat(edge, axis=1).mean(axis=1).where(rif)
    s = pd.concat([k28g, k28d], axis=1).max(axis=1)
    s[gone] = 0.0
    lead = pd.Series(None, index=df.index, dtype=object)
    lead[k28g.notna() & (k28g >= k28d.fillna(-1))] = "О14 палеопонижение кровли фундамента"
    lead[k28d.notna() & (k28d > k28g.fillna(-1))] = "О1 разлом под покровом"
    lead[gone] = "запрет: рифей размыт"
    nrow, ncol = int(df.row.max()) + 1, int(df.col.max()) + 1
    known = np.zeros((nrow, ncol), bool)
    known[df.row[s.notna()], df.col[s.notna()]] = True
    filled = np.zeros((nrow, ncol))
    filled[df.row, df.col] = s.fillna(0.0)
    ir, ic = distance_transform_edt(~known, return_distances=False, return_indices=True)
    mult = pd.Series(filled[ir, ic][df.row, df.col], index=df.index)
    print(f"   С: запрет (рифей размыт) {gone.mean():.1%}; К28г наблюдается {k28g.notna().mean():.0%}, "
          f"К28д {k28d.notna().mean():.0%}; ведущий: {lead.value_counts().to_dict()}")
    return s, lead, mult


#: Сглаживание оценки звена до свёртки, {звено: σ в ячейках} (тест 30.11.2026,
#: `experiments/gmo_link_smoothing.py`). Гаусс с учётом пропусков: пропуск
#: остаётся пропуском, наблюдённые соседи усредняются. По умолчанию — нет.
LINK_SMOOTH: dict[str, float] = {}


def smooth_links(df: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    if not LINK_SMOOTH:
        return sc
    from scipy.ndimage import gaussian_filter
    nrow, ncol = int(df.row.max()) + 1, int(df.col.max()) + 1
    sc = sc.copy()
    for link, sigma in LINK_SMOOTH.items():
        if link not in sc or not sigma:
            continue
        a = np.full((nrow, ncol), np.nan)
        a[df.row, df.col] = sc[link].to_numpy()
        ok = np.isfinite(a)
        w = gaussian_filter(ok.astype(float), sigma)
        s = gaussian_filter(np.where(ok, a, 0.0), sigma) / np.maximum(w, 1e-9)
        sc[link] = pd.Series(s[df.row, df.col], index=sc.index).where(sc[link].notna())
    return sc


def build(df: pd.DataFrame) -> pd.DataFrame:
    import itertools
    # Группы «один объект (одна поверхность) — одно звено»: Ог1 для разломной
    # зоны; в v0.3a — несогласие; в v0.3c — кромки полей отдельно и кровля
    # фундамента (несогласие + складки) как одна поверхность.
    groups = {"разлом": {FAULT}, "несогласие": {UNC}}
    if V03C:
        groups = {"разлом": {FAULT}, "кромки": {EDGE}, "поверхность": {UNC, FOLDS, PALEO, COARSE}}
    opts = {}
    for gname, objs in groups.items():
        links = [l for l, o in MODEL.items() if objs & set(o)]
        opts[gname] = (links, links if (gname == "разлом" or len(links) > 1) else [None])
    best = None
    for combo in itertools.product(*[o[1] or [None] for o in opts.values()]):
        skip = {}
        for (gname, (links, _)), keep in zip(opts.items(), combo):
            if keep is None:
                continue
            for obj in groups[gname]:
                skip.setdefault(obj, set()).update(set(links) - {keep})
        sc, parts = link_scores(df, skip_fault=skip.get(FAULT, set()), skip=skip)
        sc = smooth_links(df, sc)
        tot, conf = soft_and(sc)
        names = dict(zip(opts, combo))
        cand = sc.add_prefix("звено ").assign(итог=tot, уверенность=conf,
                                              разлом_закрыл=names.get("разлом"),
                                              несогласие_закрыло=names.get("несогласие",
                                                                           names.get("поверхность")),
                                              кромки_закрыли=names.get("кромки"))
        for l in MODEL:
            cand[f"объект {l}"] = parts[l]
        if best is None:
            best = cand
        else:
            if V03:
                # Ог1 выбирает звено для разломной зоны сначала по числу
                # наблюдённых звеньев, потом по итогу: итог — среднее по
                # наблюдённым, и иначе выгодно оставить звено пустым (в v0.3
                # без складок место накопления держится только на узлах).
                more = cand.уверенность > best.уверенность + 1e-9
                same = (cand.уверенность - best.уверенность).abs() <= 1e-9
                better = more | (same & (cand.итог > best.итог))
            else:
                better = cand.итог > best.итог
            best[better] = cand[better]
    if PRESERVE:
        s, lead, mult = preservation(df)
        best["звено С сохранность"], best["объект С сохранность"] = s, lead
        links = [f"звено {l}" for l in MODEL]
        observed = best[links].notna().sum(axis=1) / len(links)
        best["уверенность"] = observed * mult
    return pd.concat([df[["row", "col", "x", "y", "dist_thalweg"]], best], axis=1)


def verify(m: pd.DataFrame) -> None:
    """Только заверка: с критериальной картой и с золотом. Не мишень."""
    from scipy.stats import spearmanr as sp
    print("\nПовторяет ли карта речную сеть: ρ с расстоянием до тальвега — "
          + ", ".join(f"{c.replace('звено ', '')} {sp(m[c], m.dist_thalweg, nan_policy='omit').statistic:+.2f}"
                      for c in m.columns if c.startswith("звено ") and m[c].notna().any())
          + f", итог {sp(m.итог, m.dist_thalweg, nan_policy='omit').statistic:+.2f}")
    if VARIANT == "Б":
        print("\nВариант Б с картой ВНИГНИ не сверяется (Ог2): слои формулы — её же входы.")
        return
    from src import criterial_target
    meta, prog = criterial_target.load_prognoz_grid()
    p = np.asarray(prog).reshape(meta.prf, meta.pic)[m.row, m.col]
    ok = np.isfinite(p) & m.итог.notna().to_numpy()
    from scipy.stats import spearmanr
    rho = spearmanr(m.итог[ok], p[ok]).statistic
    top_k = m.итог[ok] >= m.итог[ok].quantile(0.9)
    top_p = p[ok] >= np.quantile(p[ok], 0.9)
    print(f"\nЗаверка с картой ВНИГНИ (не мишень): ранговая корреляция {rho:+.2f}; "
          f"верхние 10% совпадают на {np.mean(top_p[top_k.to_numpy()]):.0%} "
          f"(случайно — 10%)")

    import geopandas as gpd
    import shapely
    from experiments import gmo_h11_svity_halos as h
    from src import anabar_inset
    crs = anabar_inset.SHEET_CRS
    pts = gpd.read_file(h.SHP / "геохимическое_опробование.shp").set_crs(crs, allow_override=True)
    au = pts[pts.code.isin([1, 2]) & pts.label.astype(str).str.contains("Au")]
    halos = gpd.read_file(h.SHP / "геохимические ореолы.shp").set_crs(crs, allow_override=True)
    hp = [shapely.Polygon(g.coords) for g in halos[halos.label == "Au"].geometry]
    cells = m.assign(svk_cover=1.0, svk_list=1.0, s2_bare_frac=0.0)
    pos_p = h.point_cells(au, cells)
    pos_h = h.halo_fraction(hp, cells) >= 0.1
    r = m.итог.rank(pct=True)
    for name, pos in (("пробы Au", pos_p), ("ореолы Au", pos_h)):
        print(f"   {name}: {int(pos.sum())} ячеек; доля в верхних 20% карты "
              f"{np.mean(r[pos] >= 0.8):.0%} (случайно — 20%), средний ранг {r[pos].mean():.2f}")


def explain(m: pd.DataFrame, n: int = 3) -> None:
    print("\nОбъяснение верхних ячеек:")
    for _, c in m.nlargest(n, "итог").iterrows():
        parts = [f"{l.split()[0]} {c['звено ' + l]:.2f} ({c['объект ' + l]})"
                 for l in MODEL if pd.notna(c["звено " + l])]
        print(f"   ячейка {int(c.row)},{int(c.col)}: итог {c.итог:.2f}, уверенность "
              f"{c.уверенность:.1f}; разломная зона закрыла «{c.разлом_закрыл}»")
        print("      " + "; ".join(parts))


def draw(m: pd.DataFrame) -> None:
    nrow, ncol = int(m.row.max()) + 1, int(m.col.max()) + 1
    panels = ([f"звено {l}" for l in MODEL if PRESERVE or l != "С сохранность"]
              + ["итог", "уверенность"])
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.5)) if PRESERVE else plt.subplots(2, 3, figsize=(15, 9.5))
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    for ax, col in zip(axs.ravel(), panels):
        a = np.full((nrow, ncol), np.nan)
        a[m.row, m.col] = m[col]
        im = ax.imshow(a, cmap="viridis" if col != "уверенность" else "Greys",
                       vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(col.replace("звено ", "звено: "), fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.75, label="доля 0–1")
    ver = TAG.lstrip("_").replace("_", ".")
    kind = "А (свои каналы)" if VARIANT == "А" else "Б (свои каналы и слои формулы ⚠)"
    fig.suptitle(f"Пробная карта на знаниях {ver}, вариант {kind}, лист R-48-XI,XII, "
                 "сетка 500 м. " + ("Сохранность — фильтр: умножает уверенность, итог не меняет"
                                   if PRESERVE else "Звено «сохранность» не наблюдается"), fontsize=11)
    fig.tight_layout()
    out = outputs.png(f"gmo_knowledge_map{TAG}.png")
    mapstyle.save_fig(fig, out, dpi=130)
    print(f"\nКарта: {out}")


# v0.4: параметры по литературе (заполняются по полным текстам из базы знаний;
# каждое число — с дословной цитатой в базе данных, ответы ВНИГНИ их заменят).
# Выписки — scratchpad kbtexts/params_full.json (85 записей, 13 статей), сводка
# в «Параметры-критериев-по-литературе-черновик.md», разд. v0.4.
# Доля площади буфера максимального контраста: код критерия → доля 0..1.
LIT_AREA: dict[str, float] = {
    # Дезеадо (Palomera 2015, табл. 4): разломы 0–2 км — 35 % месторождений
    # на 10.1 % площади; Carranza 2005, ССЗ 0–2 км — 39.6 % на 9.5 %
    "К2": 0.10,
    # Дезеадо (Palomera 2015, табл. 5): плотность линеаментов, процентили
    # 60–100 — 88 % месторождений на 40 % площади, C 2.42, Stud(C) 3.22
    "К3": 0.40,
    # Восточный Куньлунь (He 2010, разд. 4.1.2): граниты 4 км — 26 %
    # месторождений на 6 % площади, Stud(C) > 3 (Абитиби — связи нет)
    "К9": 0.06,
    # Дезеадо (Palomera 2015): благоприятная литология — 78 % на 36.6 %
    "К25": 0.37,
    # К1, К4, К7, К19, К26: доли площади в литературе нет — свой квантиль v0.3b
}
# Ранг: 1 — связь с золотом подтверждена числами, 0.75 — качественно или
# слабее соседнего, 0.5 — противоречиво или не найдено. Вес критерия — внутри
# объекта (взвешенное среднее), вес объекта — множитель перед «или» в звене.
LIT_W_CRIT: dict[str, float] = {
    "К5": 1.0, "К3": 0.75,      # простирание решает (Rabeau 2009; Carranza 2005)
    "К9": 0.75, "К10": 0.5, "К11": 0.5,   # интрузии: Куньлунь да, Абитиби нет
    "К15": 1.0, "К16": 0.75, "К17": 0.5, "К14": 0.75,  # He 2010: OH сильнее Fe
    "К7": 1.0, "К6": 0.75,
}
LIT_W_OBJ: dict[str, float] = {
    FAULT: 1.0,                 # Rabeau: разломы 0.5 > узлы 0.25; Минаев: 76 % в 10 км
    "О1п кромки потенциальных полей": 0.75,   # только косвенно (Harris: плотность)
    "О4 интрузии": 0.5,         # противоречиво; на Анабаре золото вдали от массива
    "О6 диафторез": 0.75,       # только качественно (Олондо)
    "О7 реактивация и выщелачивание": 1.0,
    "О2 региональное несогласие": 0.75,       # Гетан, палеоплацеры — качественно
    "О9 складки": 0.75,
    "О13 грубообломочные фации": 1.0,         # Palomera: литология сильнее всех
    "О14 впадины": 0.75,        # Garayp: рифы по руслам — качественно
    "О10 коры выветривания": 0.5,             # связи с золотом в статьях нет
}


def _area_how(how, a: float):
    """Канал расстояния или «больше — лучше» → функция по доле площади; прочие
    («доля», «◇») остаются как есть."""
    if how == "↑":
        return ("площадь", a, "↑")
    if how == "↓" or (isinstance(how, tuple) and how[0] in ("квантиль", "радиус")):
        return ("площадь", a)
    return how


def apply_literature() -> None:
    AREA.update(LIT_AREA)
    W_CRIT.update(LIT_W_CRIT)
    W_OBJ.update(LIT_W_OBJ)
    for objs in MODEL.values():
        for crits in objs.values():
            for c, chans in crits.items():
                a = AREA.get(c.split()[0])
                if a is not None:
                    crits[c] = [(f, _area_how(h, a)) for f, h in chans]


def configure(argv: list[str]) -> None:
    """Версия карты по ключам: флаги и правки MODEL (без расчёта)."""
    # Ключ --без-долин: v0.1 без dist_dnara. В v0 он вёл звено «место
    # накопления», и карта повторяла современную речную сеть (Г6: палеорельеф
    # не наблюдается; пробы по рыхлым отбирают в долинах — совпадение с ними
    # ложное).
    global TAG, CLEAN, VARIANT, PRESERVE, V03, SECTION_HOST, V03A, V03B, V03C, V03D, R_K2, R_K4, R_K7
    global V04, V05T, V06T, DIAPH_COL, GGK_FAULTS, V07, V08, V09, V010
    argv = list(argv)
    if "--v0-10" in argv:
        if "--вариант-б" not in argv:
            raise SystemExit("v0.10 собрана только для ветки Б: добавьте --вариант-б")
        V010 = True
        argv.append("--v0-9")
    if "--v0-9" in argv:
        V09 = True
        argv.append("--v0-8")
    if "--v0-8" in argv:
        V08 = True
        argv.append("--v0-7")
    if "--v0-7" in argv:
        V07 = True
        argv += ["--разломы-ггк", "--v0-4" if "--вариант-б" in argv else "--v0-5"]
    GGK_FAULTS = "--разломы-ггк" in argv
    dpf = "--диафторез-поля" in argv
    if dpf:
        DIAPH_COL = "diaph_trace_dist_m"
    if "--v0-6-тест" in argv:
        V06T = True
        argv.append("--v0-5")
    if "--v0-5" in argv or "--v0-5-тест" in argv:
        V05T = True
        argv.append("--v0-4")
    if "--v0-4" in argv:
        # v0.4 = v0.3c + радиусы долей площади и веса рангами по литературе
        V04 = True
        argv.append("--v0-3c")
    if "--v0-3d" in argv:
        V03D = True
        argv.append("--v0-3c")
    if "--v0-3c" in argv:
        V03C = True
        argv.append("--v0-3b")
    PRESERVE = "--сохранность" in argv
    if "--v0-3b" in argv:
        V03B = True
        argv.append("--v0-3a")
    if "--v0-3a" in argv:
        V03A = True
        argv.append("--v0-3")
    if "--v0-3" in argv:
        V03 = SECTION_HOST = PRESERVE = True
        argv.append("--чистые-линеаменты")
        MODEL["М мобилизация"]["О7 реактивация и выщелачивание"][
            "К14 магнитный дефицит в блоке"] = [("mag_deficit", "↓")]
        MODEL["П путь"]["О2 региональное несогласие"] = {
            "К7 близость к несогласию": [("unc_dist", "↓")],
            "К6 сопряжение с разломной зоной": [("unc_fault", "доля")]}
        # К21 по линеаментам снят (не воспроизводится); складки — по форме
        # кровли фундамента из карты свит (experiments/gmo_section_channels.py):
        # выпуклость вверх — антиформа. Направление «замок лучше крыла» —
        # предварительное, ждёт литературы и ответа ВНИГНИ.
        MODEL["Н место накопления"]["О9 складки"] = {
            "К21 антиформа кровли фундамента": [("fold_convex", "↑")]}
    b = "--вариант-б" in argv
    if "--без-долин" in argv or "--чистые-линеаменты" in argv or b:
        del MODEL["Н место накопления"]["О14 впадины"]
        TAG = "_v0_1"
    if "--чистые-линеаменты" in argv or b:
        # v0.2: v0.1 + линеаменты без отрезков вдоль долин
        CLEAN, TAG = True, "_v0_2"
    if b:
        # Вариант Б поверх v0.2; О14 возвращается только с палеодолинами формулы.
        # Слои формулы добавляются в конце — после радиусов v0.3a, иначе те
        # затёрли бы ⚠-признаки в К2 и К7.
        VARIANT, TAG = "Б", "_v0_2_b"
    if V03B:
        # нижний предел — ячейка для горизонтальных расстояний; у К7 канал под
        # рифеем — глубина кровли (до 500 м), предел в ячейку его насыщал бы
        R_K2 = R_K4 = ("квантиль", Q_CORE, SPREAD, 500.0)
        R_K7 = ("квантиль", Q_CORE, SPREAD, 0.0)
    if V03A:
        f = MODEL["И источник"][FAULT]
        f["К2 близость к разломной зоне"] = [("lin_dist_m", R_K2)]
        f["К4 разломные границы в полях"] = [("edge_gr_m", R_K4), ("edge_mag_m", R_K4),
                                             ("gm_gr_1G_25", "↑")]
        MODEL["П путь"][UNC]["К7 близость к несогласию"] = [("unc_dist", R_K7)]
        MODEL["Н место накопления"][UNC] = {
            "К7 базальный горизонт на несогласии": [("unc_dist", R_K7)]}
    if V03D:
        MODEL["М мобилизация"][PALEO] = {"К20 палеоподнятие кровли фундамента":
                                         [("basement_resid_m", "↑")]}
        MODEL["Н место накопления"][LOCAL_UNC] = {"К8 несогласное залегание выходов свит":
                                                  [("discord_m", "↑")]}
    if V03C:
        k4 = MODEL["И источник"][FAULT].pop("К4 разломные границы в полях")
        for link in ("И источник", "П путь"):
            MODEL[link][EDGE] = {"К4 разломные границы в полях": list(k4)}
    if b:
        for (link, obj, crit), fl in FORMULA.items():
            fl = [(f, h) for f, h in fl if not (V09 and f in V09_ZONES) and not (V010 and f in V010_LAYERS)]
            if fl:
                MODEL[link].setdefault(obj, {}).setdefault(crit, []).extend(fl)
    if V05T:
        MODEL["И источник"].setdefault("О6 диафторез", {})[
            "К13а близость к зоне диафтореза"] = [(DIAPH_COL, ("радиус", 5000.0, 10000.0))]
        # Канал фаций выведен из той же кровли фундамента (карта свит по
        # разрезу + мощности колонки), поэтому это отдельный объект в группе
        # «поверхность» (Ог1а): вместе с несогласием, складками и палеорельефом
        # закрывает одно звено. Слой фаций формулы (О13, вариант Б) — свободен.
        MODEL["Н место накопления"][COARSE] = {
            "К25а грубообломочная подсвита у поверхности": [("fac_coarse", "↑")]}
        LIT_W_OBJ[COARSE] = LIT_W_OBJ.get("О13 грубообломочные фации", 1.0)
    if V06T:
        MODEL["Н место накопления"].setdefault("О10 коры выветривания", {})[
            "К19а близость к коре PR1-2"] = [("crust_dist_m", "↓")]
        o4 = MODEL["И источник"].setdefault("О4 интрузии", {})
        o4["К9а близость к дайке (ГГК-200)"] = [("dyke_dist_m", ("площадь", 0.06))]
        o4["К10а плотность даек (ГГК-200)"] = [("dyke_dens", "↑")]
        LIT_W_OBJ["О6 диафторез"] = 1.0
    if V08:
        MODEL["М мобилизация"][PALEO] = {"К20 палеоподнятие кровли фундамента":
                                         [("basement_resid_m", "↑")]}
        LIT_W_OBJ[PALEO] = 0.75          # подтверждён только качественно
    if V09:
        o7 = MODEL["М мобилизация"]["О7 реактивация и выщелачивание"]
        o7.pop("К14 магнитный дефицит в блоке", None)
        o7["К14 магнитный дефицит вдоль простирания"] = [("mag_deficit_strike", "↓")]
    if GGK_FAULTS:
        o1 = {l: MODEL[l][FAULT] for l in MODEL if FAULT in MODEL[l]}
        o1["И источник"].setdefault("К2 близость к разломной зоне", []).append(("gf_dist_m", "↓"))
        o1["П путь"].setdefault("К3 раздробленность блока", []).append(("gf_dens", "↑"))
        o1["П путь"].setdefault("К5 простирание вдоль СЗ", []).append(("gf_nw", "доля"))
        o1["Н место накопления"].setdefault("К1 узлы пересечения", []).append(("gf_node_dist_m", "↓"))
    if V04:
        apply_literature()
    # Сглаживание всех четырёх звеньев σ = 1 ячейка (0.5 км) до свёртки — рабочее
    # в v0.10 Б (решение руководителя 30.11.2026; `experiments/gmo_link_smoothing.py`:
    # с несглаженной ρ 0.924, верх 84 %; к σ 0.25/0.75 км устойчиво; 12 из 12
    # настроек; пятен в верхних 20 % 287 → 61). Ключ --без-сглаживания — прежняя.
    if (V010 and "--без-сглаживания" not in argv) or "--сглаживание-звеньев" in argv:
        LINK_SMOOTH.clear()
        LINK_SMOOTH.update({l: 1.0 for l in ("И источник", "М мобилизация", "П путь", "Н место накопления")})
    if V010:
        o4 = MODEL["И источник"].setdefault("О4 интрузии", {})
        # К9а — доля площади по дайкам, а не по гранитам (решение руководителя
        # 01.12.2026): Kreuzer и др., 2025, Minerals 15(12):1255, табл. 4 —
        # орогенное золото Йилгарна, 1773 объекта, близость к долеритовым дайкам
        # 52 % объектов на 48 % площади (Nd 1.08); связь слабая — вес 0.5.
        # Прежняя доля 0.06 (граниты Восточного Куньлуня) к дайкам не относилась.
        o4["К9а близость к дайке (ГГК-200)"] = [("dyke_dist_m", ("площадь", 0.48))]
        o4["К10а плотность даек (ГГК-200)"] = [("dyke_dens", "↑")]
        W_CRIT.update({"К9а": 0.5, "К10а": W_CRIT.get("К10", 1.0)})
        MODEL["Н место накопления"].setdefault("О10 коры выветривания", {})[
            "К19а близость к коре PR1-2"] = [("crust_dist_m", "↓")]
        MODEL["Н место накопления"][O12_OBJ] = {"К24 углеродистые алевропелиты III.7": [("ul_in500", "доля")]}
        MODEL["Н место накопления"][LOCAL_UNC] = {"К8 несогласное залегание выходов свит": [("discord_m", "↑")]}
        # Черные сланцы (О12) — главная обстановка накопления, грубообломочные
        # фации (О13) — второстепенная: решение руководителя 01.12.2026,
        # ВНИГНИ согласны. Было О12 0.5, О13 1.0; К24 и К25 почти обратны по
        # площади (ρ −0.74, `experiments/gmo_k24_k25_overlay.py`). Литература
        # по другому типу (Agterberg 1990, 3 из 68 объектов на 15 % площади)
        # против — экспертное решение для этой модели важнее аналога.
        W_OBJ.update({O12_OBJ: 1.0, LOCAL_UNC: 0.5, "О13 грубообломочные фации": 0.75})
        # Ключ --статья: карта для статьи в «Геоинформатику» (решение руководителя
        # 02.12.2026) — прежние веса О12 0.5 и О13 1.0, т. е. ранги по процедуре
        # статьи (у К24 статистика аналога отрицательная → «противоречиво» 0.5).
        if "--статья" in argv:
            W_OBJ.update({O12_OBJ: 0.5, "О13 грубообломочные фации": 1.0})
        MODEL["И источник"].setdefault("О6 диафторез", {})[
            "К13а близость к зоне диафтореза"] = [("diaph_trace_dist_m", ("радиус", 5000.0, 10000.0))]
    if V03A:
        TAG = ("_v0_6_тест" if V06T else "_v0_5_dpf" if V05T and dpf else "_v0_5" if V05T else "_v0_4" if V04 else "_v0_3d" if V03D else "_v0_3c" if V03C else "_v0_3b" if V03B
               else "_v0_3a") + ("_b" if b else "")
    elif V03:
        TAG = "_v0_3"
    if V07:
        TAG = ("_v0_10" if V010 else "_v0_9" if V09 else "_v0_8" if V08 else "_v0_7") + ("_b" if b else "")
        if LINK_SMOOTH and not V010:
            TAG += "_сгл"
        elif V010 and not LINK_SMOOTH:
            TAG += "_без_сгл"
        if V010 and "--статья" in argv:
            TAG += "_статья"
    elif GGK_FAULTS:
        TAG += "_гф"
    elif PRESERVE:
        TAG += "_s"


def main() -> None:
    configure(sys.argv[1:])
    df = load()
    m = build(df)
    m.to_parquet(OUT.with_name(f"knowledge_map{TAG}.parquet"), index=False)
    print(f"Ячеек {len(m)}")
    for l in MODEL:
        s = m[f"звено {l}"]
        print(f"   звено {l}: наблюдается в {s.notna().mean():.0%} ячеек")
    print(f"   уверенность: {m.уверенность.round(1).value_counts().sort_index().to_dict()}")
    print("   разломная зона закрыла:", m.разлом_закрыл.value_counts().to_dict())
    if m.несогласие_закрыло.notna().any():
        print("   несогласие (поверхность) закрыло:", m.несогласие_закрыло.value_counts().to_dict())
    if m.кромки_закрыли.notna().any():
        print("   кромки полей закрыли:", m.кромки_закрыли.value_counts().to_dict())
    print("   ведущий объект места накопления:",
          m["объект Н место накопления"].value_counts().to_dict())
    explain(m)
    verify(m)
    draw(m)


if __name__ == "__main__":
    main()
