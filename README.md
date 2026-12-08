# Canadian road safety in 2019

**CSCI 6686 Big Data Analytics · Deliverable 2**  
Xiaoshuang Yang and Ruxue Yang

This project studies fatal outcomes among recorded Canadian fatal and non-fatal injury collisions. PySpark reduces person and vehicle records to one row per collision, builds weather and surface summaries, and times two local partition settings. Regularized logistic regression compares a control-only specification with the same model plus weather and surface.

## Reproduce the analysis

### Using the existing local Mac environment

On the configured Mac, Python 3.12 and Temurin Java 17 are installed inside
`.tools/`, with the project dependencies and JupyterLab in `.venv/`.
From the repository root, activate both runtimes before running the project:

```bash
source activate_env.sh
python analysis.py --input data/2019_dataset_en.csv --out verification_results
# Or open Demo.ipynb interactively:
jupyter lab Demo.ipynb
```

`verification_results/` keeps fresh Mac results separate from the report's
recorded results. It is also the default output directory if `--out` is omitted.
The local runtimes, virtual environment and data are ignored by Git.
This setup is specific to this Mac; a fresh clone needs the installation steps below.

### Setup on another machine

Use Python 3.11 or 3.12 and Java 17 on a local machine. Spark 3.5.7 also ran under OpenJDK 21 in the recorded analysis environment. In Terminal from this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
```

Download the English 2019 CSV from [Transport Canada’s official resource page](https://open.canada.ca/data/en/dataset/1eb9eba7-71d1-4b30-9fb1-30cbdab7e63a/resource/1e2a6aa0-c35f-4736-984a-71f2eac1c1dc) and place it at `data/2019_dataset_en.csv`. The supplied file used in the report has SHA-256 `d1d4fcc176b387281dadbf02b9e32890174e7e9e07f05961c54e5e7c4487a87c`. The official resource includes the data dictionary. Data attribution goes to Transport Canada under the [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada).

```bash
python analysis.py --input data/2019_dataset_en.csv --out verification_results
```

If your CSV has a different local name, pass that path to `--input`. To run the notebook interactively, install the demo dependencies with `python -m pip install -r requirements-demo.txt` and launch `jupyter lab` from the repository root.

By default, `Demo.ipynb` displays the report's recorded artifacts from `results/`.
It includes a live Spark aggregation that checks its output against the recorded
grouped counts. Its optional final cell reruns the complete pipeline into
`verification_results/` when `RUN_FULL_PIPELINE` is set to `True`; by default,
running all cells performs the short Spark demonstration and displays results.
To inspect a
fresh run in the notebook, change `results = Path('results')` to
`results = Path('verification_results')` and rerun the display cells after the pipeline
finishes. Execution times depend on the machine and runtime environment.

The CSV is read by Spark with string-valued fields. Spark normalizes keys and codes, groups by collision key, checks for conflicting values, filters invalid labels and aggregates fatal outcomes by weather and surface. The same joint summary is checked against an independent pandas calculation for the supplied file. The model uses unique collision records with a fixed, stratified holdout. Timing forces the Spark result to materialize and checks agreement for every run.

## Result files

The report's recorded tables and figures are kept in `results/`. A complete run
generates the following artifacts in the directory selected with `--out`.

| File | Contents |
| --- | --- |
| `audit.json` | Source dimensions, blanks, duplicates, counts, hash and runtime metadata |
| `weather_surface.csv`, `environment.csv` | Spark joint counts and marginal fatal shares with Wilson intervals |
| `metrics.csv`, `coefficients.csv` | Primary holdout metrics and learned coefficients |
| `metrics_known.csv`, `coefficients_known.csv` | Sensitivity restricted to records with standard codes on all predictors |
| `timing_runs.csv`, `timing_summary.csv` | All measured runs and median/range |
| `*.png` | Fatal-share, precision–recall and processing-performance charts |
| `*.pdf` | Local vector chart exports; excluded from Git |
| `collisions.csv`, `split_assignments.csv`, `test_predictions.csv` | Generated locally by a full run |

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `README.md` | Project overview, setup, data access and reproduction instructions |
| `VIVA.md` | Demonstration sequence, team contributions and questions to rehearse |
| `analysis.py`, `Demo.ipynb` | Analysis implementation and interactive demonstration |
| `requirements.txt`, `requirements-demo.txt` | Analysis and notebook dependencies |
| `requirements-report.txt`, `report/update_report.py` | Optional dependencies and updater for the supplied report PDF |
| `report/recorded_results.json` | Recorded artifact hashes and required PNG figure provenance for report validation |
| `activate_env.sh` | Activation helper for the existing local Mac environment |
| `.gitignore` | Rules excluding local environments, source data and verification outputs |
| `results/` | Recorded summary tables, model metrics and figures used in the report |

Both Markdown files are included in the repository. The implementation report
is submitted separately through Web Campus. The report PDF and three local
vector chart PDFs are excluded from Git; the repository contains the PNG charts.
See [the viva guide](VIVA.md) for the demonstration and team contributions.
The local `.venv/`, `.tools/`, `data/`, `demo_results/` and
`verification_results/` directories are also excluded from Git.

## Redraw figures and update the report

Each run exports the figures as 360 dpi PNGs and vector PDFs. The environmental
plot labels sample sizes and the overall fatal share. The precision–recall figure
shows both the full range and an explicitly labelled enlargement. The timing
figure compares median runtimes using bars on a zero-based time axis. Error bars
show the observed min–max range across three measured runs; median labels sit
above the error bars with enough space to remain readable. Individual run values
remain available in `timing_runs.csv`.

After the full run above has created `verification_results/test_predictions.csv`,
redraw its figures without retraining or repeating the benchmark:

```bash
python analysis.py --plots-only \
  --predictions verification_results/test_predictions.csv --out verification_results
```

To rebuild the revised PDF from the original five-page report:

```bash
python -m pip install -r requirements-report.txt
python report/update_report.py --source /path/to/Canadian_Road_Safety_Deliverable_2_IEEE.pdf
```

The updater preserves its source and writes the revised report to `output/pdf/`.
Its figures use the versioned PNGs and recorded artifacts in `results/`, including
the original Linux timings. No vector chart PDFs or existing revised report PDF
are required. Before building, it checks the recorded CSV and audit hashes
against `report/recorded_results.json`, and verifies the input hashes embedded
in each PNG figure. A different run or a figure from a different run stops
the build before the output PDF is changed. The manifest describes the fixed
report; changing its numerical results also requires updating the report's
tables, interpretation and environment description.

The layout updater is specific to the original five-page report. Its original
PDF template must be supplied separately using `--source`; it is not included
in the repository. The generated report stays local for separate submission.
Fresh analysis results belong in
`verification_results/`; keep `results/` as the report's recorded baseline.

## AI assistance

OpenAI ChatGPT (Codex) provided basic support with coding and assisted with report drafting and review. AI-assisted outputs were verified through code execution and result checks.
