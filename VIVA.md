# Viva and live demonstration

## Before presenting

Follow the setup instructions in [README.md](README.md), then open `Demo.ipynb`
from the repository root. On the configured Mac, run `source activate_env.sh`
before starting JupyterLab.

The notebook initially displays the report's recorded results from `results/`
and includes a short Spark cell that checks its counts against the saved results.
Its optional full rerun writes to `verification_results/` when
`RUN_FULL_PIPELINE` is set to `True`. To display the new outputs,
set the notebook's `results` variable to `Path('verification_results')` and rerun the
display cells after the analysis finishes. State which results are being shown.
The report's timing experiment used Linux; a Mac rerun has its own timings.

## Suggested five-minute sequence

1. **0:00–0:45 · Data and question.** Explain the difference between a source row and a unique collision. Open `results/audit.json` and point to the fatal prevalence.
2. **0:45–1:45 · Spark processing.** Open `analysis.py`. Show the composite-key `groupBy`, distinct-value checks, eligibility filter and weather–surface aggregation. Show the actual grouped output in the notebook. During a live run, the terminal prints the Spark summary before the longer timed block.
3. **1:45–2:35 · Environmental results.** Show the fatal-share plot. Read a rate and its denominator. Explain why the denominator is recorded injury or fatal collisions and how small groups affect interval width.
4. **2:35–3:45 · Model evaluation.** Show the holdout table and precision–recall plot. Explain M0, M1 and M2, the common test set, and why average precision is the primary comparison.
5. **3:45–5:00 · Timing and conclusion.** Show all measured runs and median/range. Describe which Spark settings changed, what the timer includes and how equality was checked. Close with the answer to each research question.

Have the verified results open in the notebook before presenting. Run the short
Spark cell to demonstrate the actual grouping, filtering and aggregation. If
time permits, rerun the complete pipeline into `verification_results/` and show
the regenerated outputs. Keep the report's recorded `results/` intact.

## Team contributions

| Team member | Project contribution | Evidence and demo role |
| --- | --- | --- |
| Xiaoshuang Yang | Data audit, code mappings, descriptive analysis and model pipeline | Audit log, environmental figure, model metrics and sensitivity output. Explain collision definition, descriptive results and model evaluation. |
| Ruxue Yang | PySpark preparation, performance experiment and timing analysis | Spark aggregation and benchmark functions, grouped output, timing log and figure. Explain Spark validation, partitions and benchmark controls. |

Both team members share result interpretation, validation, report integration and presentation preparation. Each should be able to explain every step.

## Questions to rehearse

- **Why does a case ID repeat?** The CSV has person and vehicle records. A composite year-and-case key identifies collisions.
- **Why do accuracy and AP tell different stories?** Fatal collisions are rare. Predicting every collision as non-fatal gives high accuracy but finds no fatal cases. AP measures how well the model ranks fatal cases across thresholds.
- **Why scikit-learn rather than PyTorch?** We compare logistic regression models with and without weather and road surface variables. Scikit-learn already provides logistic regression and cross-validation. These models do not need a custom PyTorch training loop. Spark handles the raw data processing.
- **What can the weather percentages establish?** They describe conditional severity among collisions in the release. Travel exposure and causal factors are outside the data.
- **What exactly did Spark time?** We timed CSV reading, repartitioning, cleaning, grouping and collection. Spark startup and the warm-up runs were excluded. No DataFrames were cached.
