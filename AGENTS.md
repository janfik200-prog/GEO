# Repository Guidelines

## Project Structure

Read `README.md` for the forecast hypotheses and their limitations. Keep production forecasting logic in `src/` and reusable parameters in `src/config.py`. The notebooks in `notebook/` run the forecast and validation workflows. Put research scripts in `experiments/` and check `experiments/common.py` before adding helpers.

Keep original GIS inputs in `data/` and downloaded assets in `datacache/`. Git ignores `data/`, so preserve the originals. Maintain customer reports as Markdown under `docs/<topic>/` and regenerate Word copies with `python -m experiments.md_to_docx "docs/<topic>/<report>.md"`.

## Local Development

Run commands from the repository root in PowerShell. The local environment uses Python 3.12.

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook notebook/forecast_main.ipynb
```

These commands activate the existing environment, install dependencies, and open the forecast notebook. Run experiments as modules, for example `python -m experiments.cmmi_terrain`.

## Coding Style

Use four spaces, `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_CASE` for constants. Write comments and docstrings in Russian. Explain the measurement or calculation behind each threshold. Register new forecast features in `src/config.py` and retain the checks in `src/gold_features.py`.

## Testing

Name pytest files `tests/test_<topic>.py` and functions `test_<behavior>`. Add regression tests for changed behavior. Check for skipped tests when GeoPandas is unavailable.

- Run `python -m pytest tests/ -q` for the full suite.
- Run `python -m pytest tests/test_pipeline.py::test_pipeline_smoke_runs_and_scores -q` for the synthetic forecast smoke test.

## Lineament Research

Read `experiments/OPENLIN_RULES.md` before editing `experiments/openlin_*`. Keep this work separate from forecasting. Use imagery, radar, elevation, and district boundaries as inputs. Reserve geological maps, fault maps, and geologists’ annotations for validation.

Before running a new experiment, record metrics, thresholds, and test counts in `audit/<ID>_DECLARATION.md`. Keep thresholds fixed. Save artifacts in `outputs/fam/<run>/`, update `outputs/КАРТА.md`, and document outcomes in `audit/<ID>_RESULTS.md`.

## Commits and Pull Requests

Follow the Russian commit style, for example `Ветка линеаментов: объявление меры сверки с эталоном`. Include the experiment ID when applicable. In pull requests, summarize the change, list tests run, and link relevant declarations and results. Include comparison images when maps change.
