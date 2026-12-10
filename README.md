# Enzyme classifier

Graph neural networks that predict the Enzyme Commission (EC) class of a protein from its 3D structure, plus a web application to run the trained models.

![System architecture](saved_models/figures/system_architecture.png)

## Overview

Each PDB structure is converted into an atom graph (35 features per atom, typed edges between atoms closer than 5 Å). Three architectures are trained to classify it into the seven EC classes:

| Model | Input graph | Module |
|---|---|---|
| GCN | Atoms | `models/gnn.py` |
| Graph Network (GCN / GINE) | Atoms | `models/graph_network.py` |
| GearNet | Residues (sequential, radius and k-NN relations) | `models/gearnet.py` |

## Project structure

| Path | Purpose |
|---|---|
| `data/` | UniProt / RCSB download client and graph dataset |
| `preprocessing/` | PDB parsing, chemistry annotation, atom and residue graphs |
| `models/` | GCN, Graph Network and GearNet classifiers |
| `training/` | Trainer and Optuna hyperparameter tuning |
| `evaluation/` | Publication figures |
| `main.py` | End-to-end pipeline |
| `app.py`, `inference.py`, `visualization.py` | Gradio web application |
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

Runs `stats`, `distribution`, `tune`, `train` and `figures` for GearNet. The `download` and `process` steps are skipped by default; run every step with:

```bash
python main.py --skip
```

Other options: `--models gnn graph_network gearnet`, `--trials 30`, `--timeout 3600`, `--metric f1`, `--cutoff 5.0`.

The raw PDB files (`dataset/`) and the processed graphs (`processed_dataset/`) are not versioned because of their size; `download` and `process` rebuild them from `dataset/labels.csv`.

## Web application

```bash
python app.py
```

Opens the browser at `http://127.0.0.1:7860`. Upload a `.pdb` file or enter a PDB ID (downloaded from RCSB), choose a saved model and get the predicted EC class with the class probabilities and an interactive 3D view of the input graph.

![Application architecture](saved_models/figures/app_architecture.png)

## Tests

```bash
pytest tests
```
