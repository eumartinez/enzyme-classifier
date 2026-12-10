import argparse
from functools import partial
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

DATASET_DIR = ROOT / "dataset"
PROCESSED_DIR = ROOT / "processed_dataset"
STEP_NAMES = ("download", "process", "stats", "distribution", "tune", "train", "figures")
MODELS = {
    "gnn": "models.gnn:GnnClassifier",
    "graph_network": "models.graph_network:GraphNetworkClassifier",
    "gearnet": "models.gearnet:GearNetClassifier",
}


def params_path(model: str) -> Path:
    return ROOT / f"best_params_{model}.json"


def download() -> None:
    from data.uniprot_client import UniProtClient

    UniProtClient(str(DATASET_DIR)).run()


def process(cutoff: float) -> None:
    from preprocessing.build_dataset import DatasetBuilder

    DatasetBuilder(DATASET_DIR, PROCESSED_DIR, cutoff).run()


def stats() -> None:
    from preprocessing.graph_stats import GraphDatasetStats

    GraphDatasetStats(PROCESSED_DIR).print_summary()


def distribution() -> None:
    from data.graph_dataset import GraphDataset
    from evaluation.figure_generator import PublicationFigureGenerator
    from training.trainer import DEFAULT_OUTPUT_DIR, TrainConfig, split_ids

    dataset = GraphDataset(PROCESSED_DIR)
    class_names = [dataset.class_names.get(index, f"EC {index + 1}") for index in range(dataset.num_classes)]
    targets = dict(zip(dataset.pdb_ids, dataset.targets))
    train_ids, validation_ids, test_ids = split_ids(dataset, 0.15, 0.15, TrainConfig().seed)
    generator = PublicationFigureGenerator(DEFAULT_OUTPUT_DIR / "figures")
    for split, title, ids in (
        ("dataset", "Dataset", dataset.pdb_ids),
        ("train", "Training set", train_ids),
        ("validation", "Validation set", validation_ids),
        ("test", "Test set", test_ids),
    ):
        generator.class_distribution([targets[pdb_id] for pdb_id in ids], class_names, split, title)


def tune(model: str, trials: int, metric: str, timeout: float | None) -> None:
    from training.tuning import tune as run_tuning

    run_tuning(PROCESSED_DIR, trials, metric, timeout, output=params_path(model), model=MODELS[model])


def train(model: str) -> None:
    from training.trainer import train as run_training

    run_training(PROCESSED_DIR, MODELS[model], params_path(model))


def figures(model: str) -> None:
    from data.graph_dataset import GraphDataset
    from evaluation.figure_generator import PublicationFigureGenerator
    from training.trainer import DEFAULT_OUTPUT_DIR, load_model, model_paths, resolve_model

    model_path, history_path = model_paths(DEFAULT_OUTPUT_DIR, resolve_model(MODELS[model]))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    dataset = GraphDataset(PROCESSED_DIR)
    class_names = [dataset.class_names.get(index, f"EC {index + 1}") for index in range(dataset.num_classes)]
    PublicationFigureGenerator(DEFAULT_OUTPUT_DIR / "figures" / model).generate(load_model(model_path), history, class_names)


def run_pipeline(
    models: tuple[str, ...] = ("gearnet",),
    skip: frozenset[str] = frozenset({"download", "process"}),
    cutoff: float = 5.0,
    trials: int = 30,
    metric: str = "f1",
    timeout: float | None = None,
) -> None:
    steps = (
        ("download", "download", download),
        ("process", "process", partial(process, cutoff)),
        ("stats", "stats", stats),
        ("distribution", "distribution", distribution),
        *(
            (name, f"{name} [{model}]", step)
            for model in models
            for name, step in (
                ("tune", partial(tune, model, trials, metric, timeout)),
                ("train", partial(train, model)),
                ("figures", partial(figures, model)),
            )
        ),
    )
    for index, (name, label, step) in enumerate(steps, 1):
        print(f"\n[{index}/{len(steps)}] {label}")
        if name in skip:
            print("Skipped.")
            continue
        try:
            step()
        except Exception as error:
            sys.exit(f"Step '{label}' failed: {type(error).__name__}: {error}")
    print("\nPipeline finished.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Enzyme classification pipeline")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["gearnet"])
    parser.add_argument("--skip", nargs="*", choices=STEP_NAMES, default=["download", "process"])
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--metric", default="f1")
    parser.add_argument("--timeout", type=float)
    args = parser.parse_args()
    run_pipeline(tuple(args.models), frozenset(args.skip), args.cutoff, args.trials, args.metric, args.timeout)


if __name__ == "__main__":
    main()