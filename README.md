# Enzyme classifier

Graph neural networks that predict the Enzyme Commission (EC) class of a protein from its 3D structure, plus a web application to run the trained models.

![System architecture](saved_models/figures/system_architecture.png)

## Overview

Each PDB structure is converted into an atom graph (35 features per atom, typed edges between atoms closer than 5 Å). Three architectures are trained to classify it into eight categories: the seven EC classes plus a **Non-enzymes** class that acts as a negative control, so a protein without catalytic activity is not forced into an EC class:

| Model | Input graph | Module |
|---|---|---|
| GCN | Atoms | `models/gnn.py` |
| Graph Network (GCN / GINE) | Atoms | `models/graph_network.py` |
| GearNet | Residues (sequential, radius and k-NN relations) | `models/gearnet.py` |

### Classes

| `ec_class_num` | Index | Class | UniProt filter |
|---|---|---|---|
| 1-7 | 0-6 | Oxidoreductases, Transferases, Hydrolases, Lyases, Isomerases, Ligases, Translocases | `reviewed:true AND ec:<n>.-.-.- AND database:pdb AND length:[50 TO 800]` |
| 8 | 7 | Non-enzymes | the same, but `NOT ec:* NOT cc_catalytic_activity:*` |

Class numbers, names and labels live in one place, `data/classes.py`; the rest of the
pipeline reads the number of classes from `processed_dataset/label_map.json`, so nothing
is hard-coded to seven or eight. The download client aims for `TARGET_PER_CLASS = 700`
structures per class, non-enzymes included. EC 6 and EC 7 end up smaller (≈534 and ≈344)
because UniProt has fewer reviewed entries with a PDB structure for them; the trainer
compensates with class weights (`class_weighted`).

## Project structure

| Path | Purpose |
|---|---|
| `data/` | Class definitions, UniProt / RCSB download client and graph dataset |
| `preprocessing/` | PDB parsing, chemistry annotation, atom and residue graphs |
| `models/` | GCN, Graph Network and GearNet classifiers |
| `training/` | Trainer and Optuna hyperparameter tuning |
| `evaluation/` | Publication figures |
| `main.py` | End-to-end pipeline |
| `app.py`, `inference.py`, `visualization.py` | Streamlit web application |
| `saved_models/` | Trained checkpoints, training history and figures |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version from [pytorch.org](https://pytorch.org) if you want GPU acceleration.

## Pipeline

```bash
python main.py
```

Runs `stats`, `distribution`, `tune`, `train` and `figures` for GearNet. The `download` and `process` steps are skipped by default.

### Steps

The pipeline is a fixed sequence of seven steps. `download`, `process`, `stats` and `distribution` run once over the dataset; `tune`, `train` and `figures` run once per model.

| Step | What it does | Output |
|---|---|---|
| `download` | Queries UniProt for the eight classes and downloads the PDB structures from RCSB | `dataset/*.pdb`, `dataset/labels.csv` |
| `process` | Parses every structure and builds the atom graphs | `processed_dataset/` |
| `stats` | Dataset counts per class and graph sizes | printed report |
| `distribution` | Class distribution of the train, validation and test splits | `saved_models/figures/class_distribution_*.pdf` |
| `tune` | Optuna hyperparameter search | `best_params_<model>.json`, `optuna/<model>.db` |
| `train` | Final training with the tuned hyperparameters | `saved_models/<Model>.pt`, `<Model>_history.json` |
| `figures` | Confusion matrix, metrics and architecture figures | `saved_models/figures/<model>/` |

### Complete run

Every step, all three models, from an empty `dataset/`:

```bash
python main.py --models gnn graph_network gearnet --skip --trials 30 --timeout 7200 --workers 8 --keep-going
```

`--skip` with no values skips nothing. This is the only form that triggers `download` and `process`.

### Skipping steps

`--skip` takes any number of step names:

```bash
python main.py --skip download                      # the structures are already in dataset/
python main.py --skip download process              # the graphs are already in processed_dataset/
python main.py --skip download process tune         # train with the existing best_params_<model>.json
python main.py --skip download process tune train   # only rebuild the figures
python main.py --skip stats distribution figures    # download, process, tune and train only
```

Skipping `tune` requires a `best_params_<model>.json` for each selected model; skipping `train` requires its checkpoint in `saved_models/`. Running `download` and `process` again over an existing dataset keeps what is already on disk.

### Options

| Option | Default | Effect |
|---|---|---|
| `--models` | `gearnet` | Any of `gnn`, `graph_network`, `gearnet` |
| `--skip` | `download process` | Step names to skip; empty skips nothing |
| `--trials` | `20` | Optuna trials per model, counted as a total across resumed runs |
| `--timeout` | none | Seconds of tuning per model |
| `--metric` | `f1` | Metric the tuning optimises |
| `--cutoff` | `5.0` | Å between atoms that become an edge |
| `--workers` | every CPU | Processes used by `process` |
| `--storage` | `auto` | `auto` (SQLite per model), `none` (in memory) or a URL |
| `--log` | `auto` | `logs/pipeline_<timestamp>.log`, a path, or `none` |
| `--keep-going` | off | Carry on with the other models when one step fails |

`--keep-going` lets the other models carry on when one step fails, but it never produces a half-valid
result: `download` and `process` still stop the run, and when a model's step fails its remaining steps are
dropped. That matters for `tune` → `train`, because `train` reads the `best_params_<model>.json` that
`tune` has just written; training after a failed tuning would silently reuse whatever that file held
before.

The raw PDB files (`dataset/`) and the processed graphs (`processed_dataset/`) are not versioned because
of their size; `download` and `process` rebuild them from scratch (`labels.csv` is rebuilt too when it is
missing).

## Unattended run on a server

Detached from the SSH session:

```bash
nohup python main.py --models gnn graph_network gearnet --skip --trials 30 --timeout 7200 \
      --workers 8 --keep-going > pipeline.out 2>&1 &
```

Or inside `tmux`, to reattach and watch it:

```bash
tmux new -s enzyme 'python main.py --models gnn graph_network gearnet --skip --trials 30 --timeout 7200 --workers 8 --keep-going'
```

Everything is headless: the figures use the matplotlib `Agg` backend, nothing reads from the terminal and
no browser is opened (only `app.py` does that, and the pipeline never imports it). A full run from an empty
`dataset/` needs about 30 GB of free disk space.

Every stage resumes after an interruption, so re-running the same command picks up where it stopped:

| Stage | How it resumes |
|---|---|
| `download` | keeps the PDB files already on disk and the rows of `labels.csv` that still point at them |
| `process` | reuses the graphs whose `schema` in `manifest.csv` matches the current cutoff |
| `tune` | `--storage auto` keeps the Optuna study in `optuna/<model>.db`; `--trials` is a **total**, so finished trials are not repeated |
| `train`, `figures` | cheap enough to redo; they overwrite `saved_models/` |

A complete run needs no manual cleaning: `tune` rewrites `best_params_<model>.json`, `train` rewrites the
checkpoint and its history in `saved_models/`, and `figures` rewrites the figures. To force a genuinely
empty tuning study instead of resuming one, delete `optuna/` (or pass `--storage none`).

`--timeout` caps the seconds spent tuning **each** model, which is what keeps an unattended run bounded:
tuning is by far the longest stage. The run mirrors its output into `logs/pipeline_<timestamp>.log`
(`logs/` and `optuna/` are not versioned).

## Web application

A Streamlit application that runs the trained checkpoints found in `saved_models/`.

```bash
streamlit run app.py
```

Opens the browser at `http://localhost:8501`. On a server, without a browser:

```bash
streamlit run app.py --server.headless true --server.port 8501 --server.address 0.0.0.0
```

### Using it

1. **Saved model** — pick one of the checkpoints in `saved_models/`. The panel underneath shows its architecture, the graph it takes as input, its layers and its test metrics. `↻` reloads the list after a new training run.
2. **PDB file** — upload a `.pdb` structure, or leave it empty and type a four-character **PDB ID**: it is read from `dataset/` when it is there and downloaded from RCSB otherwise. The buttons under *Dataset examples* fill the field with a structure from `dataset/`.
3. **Classify** — builds the atom graph, converts it to the graph the model expects and runs the model.

The result is the probability of each of the eight classes, the predicted class with its confidence, the size of the atom graph and of the residue graph when the model uses one, the time taken, and an interactive 3D view of the graph the model received. When the winning class is *Non-enzymes* the summary states that the model considers the protein not to be an enzyme. For a structure that belongs to the processed dataset, its true class is shown as well.

A checkpoint whose number of classes differs from the one in `processed_dataset/label_map.json` is rejected with an explicit error instead of being matched against the wrong labels.

Upload size and theme are set in `.streamlit/config.toml`.

![Application architecture](saved_models/figures/app_architecture.png)

## Tests

```bash
pytest tests
```

## Authorship and use of AI

The system architecture and the pipeline were defined by the author, Ember Ubeimar Martinez Flor. The code was written with the support of [Claude Code](https://claude.com/claude-code) (Anthropic), and was verified and audited by the researcher.

## License

Released under the [MIT License](LICENSE).
