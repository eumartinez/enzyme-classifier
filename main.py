import argparse
import time
from contextlib import contextmanager
from datetime import datetime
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
LOG_DIR = ROOT / "logs"
STUDY_DIR = ROOT / "optuna"
STEP_NAMES = ("download", "process", "stats", "distribution", "tune", "train", "figures")
# Nothing downstream can work without these, so they stop the run even with --keep-going.
CRITICAL_STEPS = frozenset({"download", "process"})
MODELS = {
    "gnn": "models.gnn:GnnClassifier",
    "graph_network": "models.graph_network:GraphNetworkClassifier",
    "gearnet": "models.gearnet:GearNetClassifier",
}


class Tee:
    """Writes to the original stream and to the log file at the same time."""

    def __init__(self, stream, log) -> None:
        self.stream, self.log = stream, log

    def write(self, text: str) -> int:
        self.log.write(text)
        try:
            self.stream.write(text)
        except UnicodeEncodeError:
            encoding = getattr(self.stream, "encoding", None) or "utf-8"
            self.stream.write(text.encode(encoding, "replace").decode(encoding, "replace"))
        return len(text)

    def flush(self) -> None:
        self.log.flush()
        self.stream.flush()

    def isatty(self) -> bool:
        return False


@contextmanager
def logging_to(path: Path | None):
    """Mirror stdout and stderr into a log file, so an unattended run leaves a trace.

    Installed before optuna is imported, so its logging handler binds to the tee too.
    """
    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as log:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            yield path
        finally:
            sys.stdout, sys.stderr = stdout, stderr


def params_path(model: str) -> Path:
    return ROOT / f"best_params_{model}.json"


def storage_url(model: str, storage: str) -> str | None:
    """Where Optuna keeps its trials. 'auto' gives one resumable SQLite file per model."""
    if storage == "none":
        return None
    if storage != "auto":
        return storage
    STUDY_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(STUDY_DIR / f'{model}.db').as_posix()}"


def download() -> None:
    from data.uniprot_client import UniProtClient

    UniProtClient(str(DATASET_DIR)).run()


def process(cutoff: float, workers: int | None = None) -> None:
    from preprocessing.build_dataset import DatasetBuilder

    DatasetBuilder(DATASET_DIR, PROCESSED_DIR, cutoff, workers).run()


def stats() -> None:
    from preprocessing.graph_stats import GraphDatasetStats

    GraphDatasetStats(PROCESSED_DIR).print_summary()


def dataset_class_names(dataset) -> list[str]:
    from data.classes import CLASSES

    return [
        dataset.class_names.get(index, CLASSES.get(index + 1, f"Class {index + 1}"))
        for index in range(dataset.num_classes)
    ]


def distribution() -> None:
    from data.graph_dataset import GraphDataset
    from evaluation.figure_generator import PublicationFigureGenerator
    from training.trainer import DEFAULT_OUTPUT_DIR, TrainConfig, split_ids

    dataset = GraphDataset(PROCESSED_DIR)
    class_names = dataset_class_names(dataset)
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


def tune(model: str, trials: int, metric: str, timeout: float | None, storage: str = "auto") -> None:
    from training.tuning import tune as run_tuning

    run_tuning(
        PROCESSED_DIR, trials, metric, timeout,
        storage=storage_url(model, storage), output=params_path(model), model=MODELS[model],
    )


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
    class_names = dataset_class_names(dataset)
    PublicationFigureGenerator(DEFAULT_OUTPUT_DIR / "figures" / model).generate(load_model(model_path), history, class_names)


def run_pipeline(
    models: tuple[str, ...] = ("gearnet",),
    skip: frozenset[str] = frozenset({"download", "process"}),
    cutoff: float = 5.0,
    trials: int = 30,
    metric: str = "f1",
    timeout: float | None = None,
    storage: str = "auto",
    workers: int | None = None,
    keep_going: bool = False,
) -> int:
    steps = (
        ("download", None, "download", download),
        ("process", None, "process", partial(process, cutoff, workers)),
        ("stats", None, "stats", stats),
        ("distribution", None, "distribution", distribution),
        *(
            (name, model, f"{name} [{model}]", step)
            for model in models
            for name, step in (
                ("tune", partial(tune, model, trials, metric, timeout, storage)),
                ("train", partial(train, model)),
                ("figures", partial(figures, model)),
            )
        ),
    )
    started, failures, broken = time.monotonic(), [], set()
    for index, (name, owner, label, step) in enumerate(steps, 1):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{index}/{len(steps)}] {label}  ({stamp}, {time.monotonic() - started:.0f} s elapsed)", flush=True)
        if name in skip:
            print("Skipped.")
            continue
        # 'train' reads the parameters 'tune' writes; running it after a failed tuning
        # would silently fall back to whatever best_params_<model>.json held before.
        if owner in broken:
            print(f"Skipped: an earlier step of '{owner}' failed.", flush=True)
            failures.append(label)
            continue
        step_started = time.monotonic()
        try:
            step()
        except Exception as error:
            message = f"Step '{label}' failed: {type(error).__name__}: {error}"
            if not keep_going or name in CRITICAL_STEPS:
                sys.exit(message)
            print(message, flush=True)
            failures.append(label)
            if owner is not None:
                broken.add(owner)
        else:
            print(f"Step '{label}' finished in {time.monotonic() - step_started:.0f} s.", flush=True)
    if failures:
        print(f"\nPipeline finished with {len(failures)} failed step(s): {', '.join(failures)}")
        return 1
    print(f"\nPipeline finished in {time.monotonic() - started:.0f} s.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Enzyme classification pipeline")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["gearnet"])
    parser.add_argument("--skip", nargs="*", choices=STEP_NAMES, default=["download", "process"])
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--metric", default="f1")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--storage", default="auto",
                        help="Optuna storage: 'auto' (one resumable SQLite file per model), "
                             "'none' (in memory, lost on a crash) or an explicit URL")
    parser.add_argument("--workers", type=int,
                        help="processes used by the 'process' step (default: every CPU)")
    parser.add_argument("--log", nargs="?", const="auto", default="auto",
                        help="mirror the output into this file; 'none' disables it")
    parser.add_argument("--keep-going", action="store_true",
                        help="carry on with the other models when one step fails; 'download' and "
                             "'process' still stop the run, and a model whose step failed is dropped")
    args = parser.parse_args()

    log_path = None
    if args.log != "none":
        log_path = (LOG_DIR / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
                    if args.log == "auto" else Path(args.log))

    with logging_to(log_path) as path:
        if path is not None:
            print(f"Logging to: {path}")
        print(f"Command: {' '.join(sys.argv)}")
        return run_pipeline(
            tuple(args.models), frozenset(args.skip), args.cutoff, args.trials, args.metric,
            args.timeout, args.storage, args.workers, args.keep_going,
        )


if __name__ == "__main__":
    sys.exit(main())