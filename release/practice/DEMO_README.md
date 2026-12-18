# Демонстрация: от снимка до проверенной линии (5–10 минут)

Работает на реальных данных проекта, `C:\projects\GEO`. Действующий код —
`experiments/openlin_*.py`. Скрипты старого учебного ZIP (`scripts/*.py`,
синтетика) **не являются** производственным контуром и здесь не
используются.

Окружение — `08_REPRODUCIBILITY/environment.txt`: Python 3.12.10,
numpy 2.5.4, opencv 5.0.0. GPU не нужен.

```bash
cd C:\projects\GEO
source venv/Scripts/activate        # PowerShell: venv\Scripts\Activate.ps1
export PYTHONIOENCODING=utf-8
```

Большие входы — зимние композиты, ArcticDEM, GTK, OSM — лежат в
`datacache/`. В архив они не входят (сотни МБ). Их хэши — в
`audit/data_manifest.csv`. Все сцены открытые (Sentinel-2 L2A, Planetary
Computer / earth-search).

## Шесть сцен

| Сцена | Вопрос | Файл (06_FIGURES) | Команда, которая его строит |
|---|---|---|---|
| **A** | Где линии на Анабаре? | `real_anabar.png`: обзор + 3 окна «без линий / с линиями» | `python -m experiments.openlin_release_figures` |
| **B** | Что добавляет рельеф? | `real_anabar.png`, третья колонка (DEM1 оранжевым); слепая полоса 19 % → 40 % — `ablation_tradeoff_anabar.png`, `ABLATION_SYNTHESIS.csv` | `python -m experiments.openlin_ablation --site anabar` (≈ 10 мин) |
| **C** | Совпадает ли с геологами? | `real_lapland_gtk.png`: GTK на отдельной панели «оценка, не вход» | та же, что A |
| **D** | Лучше ли простых методов? | `side_by_side_examples.png` (одно окно, одна длина) и `fig_budget_vs_f1_*.png` | `python -m experiments.openlin_release_baselines --site anabar` (≈ 1.5 мин) |
| **E** | Какие ложные прямые бывают? | `problem_cases.png`: береговая дуга, прямая у озёр, дорога, шов, долина вдоль света, Finland65 | та же, что A |
| **F** | Переносится ли? | `transfer_3sites.png`, `real_finland65.png` | та же, что A |

## Две линии «от пикселя до GeoPackage»
Файлы `line_trace_642.png`, `line_trace_25.png`, `line_traces.json`. Линии
выбраны случайно, зерно 20261028, правило — `RELEASE_FIGURE_RULE.md` §5.

| line_id | Пример | Хорда, км | Азимут / к солнцу | A_all | C_all | Доля в зоне «Коры» | В наборе C | У эталона v2 (60 м) |
|---|---|---|---|---|---|---|---|---|
| 642 | в зонах | 2.15 | 44° / 40° | 1.00 | да | 0.76 | да | 46 % |
| 25 | вне зон, класс waterway (признак) | 1.68 | 66° / 62° | 1.00 | да | 0.00 | нет | 98 % |

Панели рисунка:
1. B04;
2. маска до подтверждения A_all;
3. итог C_all рядом с эталоном v2;
4. запись GeoPackage `anabar_lines.gpkg:optical_full`, line_id N.

## Проверка за одну минуту (ничего не перезаписывает)
```bash
python -m experiments.openlin_release_pack check   # 62 числа из CLAIMS_EVIDENCE.csv против первичных файлов
python -m pytest tests/test_nms_orientation.py -q  # утончение не слепо к осям растра
```
Ожидается: «58 VERIFIED, проблем 0 из 62». Остальные 4 строки сверены по
тексту лога, путь указан. Тест — 2 passed.

## Полный повтор центрального прогона (≈ 30–40 мин на лист, CPU)
```bash
python -m experiments.openlin_zone_lines_v3 --site anabar                         # TWIN -> *_бл.npz
python -m experiments.openlin_zone_lines_v3 --site lapland --перенос              # XFER
python -m experiments.openlin_export_vectors                                      # GPKG + обратная растеризация
```
Повтор пишет в те же файлы. Чтобы не потерять замороженный результат,
перед повтором скопируйте `outputs/metrics/openlin_zone_lines_*` в сторону и
сравните маски. Перегон 26.10 совпал бит в бит, кроме одной линии Анабара
(D08).
