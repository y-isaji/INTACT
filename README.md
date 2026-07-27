# INTACT Preview

INTACT provides count time-series factorization and imputation models. The
repository includes the Poisson and negative-binomial INTACT implementations,
example notebooks, and a benchmark that compares INTACT with PyPOTS models.

## TL;DR

Create an environment and run the small benchmark:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m benchmark tune config/experiment.example.json --run-after-tune
```

The benchmark writes tuned parameters to `outputs/params.json` and evaluation
records to `outputs/results.json`. Use the detached launcher for a background
run:

```bash
./scripts/run-example
```

Open `example/download.ipynb` to fetch Wikipedia data. Open
`example/visualize.ipynb` to fit `nbmodel` and inspect its reconstruction.

## Repository layout

| Path | Contents |
| --- | --- |
| `intact/` | INTACT model code, latent-factor optimization, and data conversion |
| `dataset/` | Dataset loaders and the Wikimedia pageview downloader |
| `example/` | Notebooks for downloading data, fitting `nbmodel`, and plotting results |
| `benchmark/` | Experiment configuration, masking, tuning, evaluation, metrics, and diagnostics |
| `config/` | Example experiments and model search spaces |
| `scripts/` | Detached benchmark launchers |

## Setup

The pinned dependencies in `requirements.txt` have been checked with Python
3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run commands from the repository root so Python can import `intact`, `dataset`,
and `benchmark`.

## Examples

### `example/download.ipynb`

This notebook downloads daily Wikipedia pageviews for a list of articles and
language editions. It queries desktop and mobile-web traffic, then writes
gzip-compressed CSV files under `dataset/wikipedia/`.

Before you run the download cells, replace the placeholder in the notebook:

```python
contact = "your-email@example.com"
```

Wikimedia receives this value in the request `User-Agent`. You can edit the
article names, language codes, date range, output path, and `overwrite` flag in
the notebook. The download requires network access.

The repository already contains:

- `dataset/wikipedia/airplane.csv.gz`
- `dataset/wikipedia/idol.csv.gz`

### `example/visualize.ipynb`

This notebook demonstrates the negative-binomial INTACT workflow:

1. Load the airplane pageview data and add day-of-week seasonality.
2. Convert the pandas series to INTACT's sparse tensor representation.
3. Initialize `intact.nbmodel` and compile its Numba kernels.
4. Run warmup and optimization iterations.
5. Plot the latent state, factor components, core matrix, and reconstructed
   series with negative-binomial intervals.

The notebook sets `thread = 12`. Reduce that value if your machine exposes
fewer Numba threads.

## Benchmark

Run the benchmark through the package CLI:

```bash
python -m benchmark --help
```

The evaluation pipeline loads a time-by-feature matrix, creates reproducible
feature-dropout masks, tunes parameters on test-disjoint validation features,
fits each model, and calculates metrics at the held-out test positions. It
reports RMSE, MAE, I-divergence, Pearson correlation, and Spearman correlation.

The benchmark accepts three input layouts:

- Wikipedia pageviews with `timestamp`, `views`, `project`, `article`, and
  `access` columns
- Google Trends data with `date`, `value`, `keyword`, and `region` columns
- A generic CSV whose first column contains time labels and whose remaining
  columns contain non-negative numeric values

For Google Trends data, contact Google for Google Trends Research API.

Wikipedia data keeps article, language, and access as separate INTACT tensor
modes. The loader also derives day-of-week seasonality.

### Models

`benchmark/models.py` supplies adapters for the PyPOTS imputers and both
INTACT models:

- PyPOTS: `Mean`, `Median`, `Lerp`, `LOCF`, `TRMF`, `DLinear`, `SAITS`,
  `ImputeFormer`, `BRITS`, `CSDI`, `TimesNet`, `PatchTST`, `GRUD`,
  `ModernTCN`, `TimeMixerPP`, `TimeLLM`, and `MOMENT`
- INTACT: `pomodel` and `nbmodel`

`config/model-space.json` defines the included search spaces and fixed model
arguments. Use a model object to replace selected arguments with fixed values:

```json
{
  "models": [
    {
      "name": "pomodel",
      "params": {
        "c_rank": 10,
        "z_rank": 10
      }
    }
  ]
}
```

The current model-space file has no `nbmodel` entry. Add a search space there
or provide all required `nbmodel` parameters in the experiment before using
that model.

### Experiment configuration

`config/experiment.example.json` runs a small experiment on the airplane
dataset. `config/all-experiment.json` contains a larger, multi-dataset model
comparison.

Important fields:

| Field | Purpose |
| --- | --- |
| `dataset` / `datasets` | One dataset path or an array of paths and named dataset objects |
| `models` | Model names or model objects with parameter overrides |
| `output` | Result JSON path |
| `tuned_params` | Tuned-parameter JSON path |
| `missing_rates` | Increasing synthetic missing rates between 0 and 1 |
| `feature_dropout_rate` | Fraction withheld from each selected feature |
| `seeds` | Evaluation split and model seeds |
| `trials` | Optuna trials for each model and missing rate |
| `tuning_seed` | Hyperparameter sampler and model seed |
| `tuning_split_seeds` | Independent validation splits used during tuning |
| `validation_rate` | Validation fraction |
| `objective` | Tuning objective: `MAE`, `RMSE`, or `idiv` |
| `device` | Default PyTorch device, such as `cpu`, `cuda`, or `mps` |
| `threads` | Numba thread count for INTACT |
| `tuning_devices` | One device per tuning split for parallel tuning |
| `run_devices` | Device pool for parallel evaluation |
| `run_after_tune` | Run evaluation after tuning |

Relative dataset and output paths resolve from the repository root. Output
paths support a `{name}` placeholder for named datasets. Give each dataset a
separate `tuned_params` path because tuning depends on the dataset.

Both included experiment files set `device` to `cuda`. Change it to `cpu` or
`mps` if your environment has no CUDA device.

### Tune and evaluate

Tune the models and write the selected parameters:

```bash
python -m benchmark tune config/experiment.example.json
```

Run the evaluation with those parameters:

```bash
python -m benchmark run config/experiment.example.json
```

Combine both steps:

```bash
python -m benchmark tune config/experiment.example.json --run-after-tune
```

Useful overrides:

```bash
python -m benchmark tune experiment.json \
  --output outputs/custom-params.json \
  --model-space config/custom-model-space.json

python -m benchmark run experiment.json \
  --params outputs/custom-params.json
```

The `--output` and `--params` overrides accept single-dataset configurations.
You can also omit the `run` subcommand:

```bash
python -m benchmark config/experiment.example.json
```

### Results and resume behavior

Tuning writes one entry per model and missing rate. Evaluation appends one
record per dataset, model, rate, and seed to the configured result JSON. Each
record contains:

- Status and a stable run ID
- Mask sizes, selected parameters, and validation score
- Metrics and training/imputation timing
- Error type, message, and traceback for a failed run

The writers replace JSON files atomically. A repeated command skips run IDs
that the output file already contains, so you can resume an interrupted
experiment with the same command.

### INTACT diagnostics

The CLI also exposes two Wikipedia-specific diagnostic modes:

```bash
python -m benchmark convergence path/to/convergence.json
python -m benchmark scalability path/to/scalability.json
```

`convergence` records Poisson or negative-binomial loss, reconstruction
metrics, and optimizer timing at selected SGD checkpoints. `scalability`
measures INTACT iteration time across thread counts, feature counts, and time
lengths. Diagnostic JSON files require a Wikipedia dataset path and accept
`pomodel` or `nbmodel` parameter overrides.

## Scripts

### `scripts/run-example`

This launcher passes `config/experiment.example.json` to `scripts/run-all`:

```bash
./scripts/run-example
```

The command starts a detached process, prints its PID, and returns. The process
tunes the configured models first and runs the evaluation after tuning.

### `scripts/run-all`

Pass any experiment JSON to the general launcher:

```bash
./scripts/run-all config/all-experiment.json
```

You can select a Python executable and log directory through environment
variables:

```bash
PYTHON=.venv/bin/python \
LOG_DIR=outputs/logs \
./scripts/run-all config/all-experiment.json
```

The launcher uses `nohup`, writes standard output and errors to a timestamped
`all-*.log` file, and saves the process ID beside it as `all-*.pid`. It prints
both paths when it starts:

```text
started PID 12345
log: /path/to/repository/outputs/logs/all-20260726-210000.log
pid: /path/to/repository/outputs/logs/all-20260726-210000.pid
```

Follow the printed log path to monitor the run:

```bash
tail -f outputs/logs/all-20260726-210000.log
```
