---
name: autolab
description: Closed-loop ML experimentation agent for tabular data. Give it a metric goal (for example "get validation accuracy above 0.85 in under two minutes") and it profiles the dataset, plans a whitelisted preprocessing+model pipeline, runs it in a sandboxed subprocess, scores it with fixed-seed K-fold cross-validation, attributes failures, replans, and exports a reproducible report, JSONL trace and trained model. Use when an agent should iterate toward a metric target on a CSV dataset instead of hand-writing one training script, and when the user wants the experiment history, failure reasons and a reproducible bundle rather than a single model file.
license: MIT
version: 1.0.0
summary: Plan → sandbox → evaluate → attribute → replan → deliver, for tabular ML tasks.
tags: machine-learning, automl, experimentation, tabular-data, mlops, reproducibility, python
keywords: tabular classification, tabular regression, experiment loop, failure attribution, cross-validation, model selection, reproducible ML, recipe transfer
use_cases: reach an accuracy or F1 or MAE target on a CSV dataset; try several operator and model combinations and keep the best; explain why an experiment underperformed; produce a reproducible run bundle with a trained model
docs_url: https://github.com/ThreadDesolated/XMU_AutoLab
---

# AutoLab — autonomous ML experiment loop

AutoLab turns a one-line metric goal into a closed experiment loop on tabular data:

```text
profile data → plan pipeline → execute in sandbox → evaluate (fixed-seed K-fold)
             → attribute failures → replan → export report / trace / model / reproduce bundle
```

Two properties matter when you are an agent:

- **The plan is data, not prose.** Each round's plan is a JSON document that must pass a schema and
  whitelist validator (`configs/whitelist_ops.json`). Unknown operators, out-of-range parameters or
  oversized plans are rejected and fall back to a safe template plan.
- **"Done" is a metric comparison, not a claim.** The loop stops when the measured cross-validation
  mean crosses the threshold, or when budget, round limit or an anti-oscillation guard stops it. The
  reason is written into the trace, the report and the CLI output.

## When to use it

Use it when all of these hold:

- the data is a **tabular CSV** with a target column;
- the user names a metric target (`accuracy ≥ 0.85`, `MAE < 0.45`, "beat the baseline by 5 points");
- the user wants an auditable process: what was tried, why it failed, what changed, what finally won.

Do not use it for image/text deep learning, for tuning one model the user already wrote, or when no
labeled CSV exists. For those, tell the user AutoLab is not the right tool.

## Requirements

| Need | Detail |
|---|---|
| Python | 3.10+ (developed on 3.12) |
| Shell | a real local shell — **this skill cannot run in browser-only or sandbox-less chat agents** |
| Base dependencies | `numpy`, `pandas` (enough for the offline demo) |
| Tree models | `scikit-learn` (optional; without it, failure attribution falls back to a numpy linear model) |
| Web panel | `fastapi` + `uvicorn` (optional) |
| LLM planner | optional; `DEEPSEEK_API_KEY` in `.env`, otherwise the deterministic template planner is used |
| Docker | not required — the sandbox is subprocess + timeout + socket-level network block |

Tell the user up front that they need Python and a shell; do not silently try to install a Python
toolchain for them.

## Setup

Preferred route — clone the public repository:

```bash
git clone https://github.com/ThreadDesolated/XMU_AutoLab.git
cd XMU_AutoLab
python -m pip install -r requirements-core.txt
```

If the skill was delivered as files and there is no network, materialize the files into one
directory and run the same commands there. Optional upgrades:

```bash
python -m pip install -r requirements.txt      # scikit-learn tree models, FLAML, FastAPI
cp .env.example .env                           # then set DEEPSEEK_API_KEY (optional)
```

Verify the environment first (single file, imports nothing from the package):

```bash
python scripts/agensi_check.py
```

## 1. Smoke test — offline, about 20 seconds

```bash
python -m autolab demo
```

Expected shape of the output:

```text
.. [round 1] source=template     accuracy=0.6830  <- missing_values_poor_imputation,feature_scale
OK [round 2] source=attribution  accuracy=0.9070
结论: 达标 ✅  accuracy=0.9070  轮次: 2 / 3
trace:  traces/<run_id>/trace.jsonl
report: reports/<run_id>/report.md (+ reports/<run_id>.zip, model.joblib)
```

This runs the full loop on a built-in synthetic task (missing values + class imbalance). It needs no
dataset, no API key and no network. If this prints `OK`, the installation is healthy — continue.

The repository also ships its own test suite; it runs offline and the cases that need a downloaded
dataset or a real API key skip themselves:

```bash
python -m unittest discover -s tests        # 159 tests, ~3 min, 9 skipped on a clean machine
```

## 2. Run a real or custom task

Bundled tasks: `t1_demo` and `t1_shift` (synthetic, offline), `t1_adult` (real, binary),
`t2_digits` (multiclass), `t3_timeseries` (regression).

```bash
python -m autolab prepare --task t1_adult                # one-time download, UCI Adult 1000 rows
python -m autolab run --task configs/tasks/t1_adult.json
```

`prepare` accepts `t1_adult`, `t2_digits`, `t3_timeseries` and needs network once. `run --task`
accepts either a task id (`--task t1_demo`) or a config path.

### The user's own CSV

Write `configs/tasks/my_task.json`:

```json
{
  "task_id": "my_task",
  "name": "my table",
  "task_type": "binary_classification",
  "data_path": "data/my.csv",
  "target": "label",
  "metric": "accuracy",
  "threshold": 0.85,
  "higher_is_better": true,
  "n_splits": 5,
  "seed": 42,
  "budget_seconds": 120,
  "max_rounds": 3,
  "holdout_ratio": 0.2
}
```

- `task_type`: `binary_classification` | `multiclass_classification` | `regression`
- `metric`: `accuracy` or `f1_macro` (classification); `mae`, `rmse` or `r2` (regression)
- `higher_is_better`: `false` for error metrics such as `mae` / `rmse`
- `holdout_ratio`: `0` disables the held-out re-check; `0.2` reserves 20% and touches it only once,
  after the loop ends (it never influences model selection)
- no `prepare` step is needed for a user CSV — just point `data_path` at it

```bash
python -m autolab run --task configs/tasks/my_task.json
```

### One-line goal override

`--goal` overrides threshold / budget / rounds with deterministic regex parsing. The Chinese form is
the best-tested one; copy it verbatim and substitute numbers:

```bash
python -m autolab run --task configs/tasks/my_task.json --goal "准确率 0.86 以上，预算 90 秒，最多 2 轮"
```

If English phrasing does not change the threshold, that is expected — fall back to the Chinese form
instead of guessing.

## 3. Read and reuse the results

Each run writes into `traces/` and `reports/`:

| Artifact | Path | What it is |
|---|---|---|
| Trace | `traces/<run_id>/trace.jsonl` | every event: goal, profile, plan, round result, attribution, decision |
| Report | `reports/<run_id>/report.md` + `reports/<run_id>.zip` | human-readable report and one-click reproduce bundle |
| Model | `reports/<run_id>/model.joblib` | final pipeline + model + metadata, usable for prediction |
| Plan | `reports/<run_id>/plan.json` | the winning plan JSON, replayable as-is |
| Database | `autolab.sqlite3` | run records, recipe library (successful plans keyed by data profile), attribution library |

```bash
python -m autolab list --limit 5                              # recent runs
python -m autolab replay --run-id <run_id>                    # replay a trace
python -m autolab model-info --run-id <run_id> --top 10       # hyper-parameters, features, importances
python -m autolab predict --model reports/<run_id>/model.joblib --csv new.csv --out preds.csv --proba
python -m autolab run --plan latest                           # rerun the most recent plan unchanged
```

Report what the loop actually measured — the CV mean ± std, the held-out score if enabled, the round
count and `stop_reason`. Do not present the threshold as "achieved" unless the CLI said `OK`.

## 4. Optional: web panel (trace visualization)

```bash
python -m pip install -r requirements-panel.txt
python -m autolab serve --port 8000
```

Open `http://127.0.0.1:8000/` for the experiment workbench: task picker, live trace over SSE,
metric curve, history with single and batch delete, CSV upload to create a task, model download, and
Swagger docs at `/docs`. Use it only when the user can open a browser; the CLI covers everything else.

## 5. Optional: LLM planner

Without a key the loop still works end to end (template planner + rule attribution). With
`DEEPSEEK_API_KEY` set in `.env` and `--llm`, the planner proposes plans as constrained JSON; the
validator still has the final say. Treat the LLM as a proposal source, never as an authority.

```bash
python -m autolab run --task t1_demo --llm
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: numpy` / `pandas` | `python -m pip install -r requirements-core.txt` |
| `sklearn` missing error from a tree model | `python -m pip install -r requirements.txt`, or accept the numpy linear fallback |
| `prepare` fails | needs network once; keep using `demo` / `t1_demo` / `t1_shift` offline |
| demo finishes below 0.85 | run `python -m autolab demo --no-recipe` to force the full fail→attribute→replan path |
| port already in use | `python -m autolab serve --port 8010` |
| Windows helper scripts | use the `python -m autolab ...` commands; the `.cmd` helpers are convenience only |

## Limits and safety

- The plan space is deliberately small: 8 preprocessing operators and 11 models (5 families ×
  classification/regression). If the target needs something outside the whitelist, say so instead of
  patching the validator.
- Experiments run in a subprocess with a timeout and socket-level network blocking. Download data
  **before** `run`, not during it.
- Budgets are enforced in seconds; keep `budget_seconds` and `max_rounds` small for interactive work.
- The tool writes into `traces/`, `reports/`, `data/` and `autolab.sqlite3` in the working directory.
  Do not point it at a directory the user does not want modified.

## Feedback and license

- Issues and questions: https://github.com/ThreadDesolated/XMU_AutoLab/issues
- License: MIT — see `LICENSE`. Author: 泥虾队 · XMU AI Challenge Team.
