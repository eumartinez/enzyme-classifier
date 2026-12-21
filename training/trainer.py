import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import argparse
import gc
import importlib
import json
import math
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from data.graph_dataset import GraphDataset

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
HISTORY_KEYS = ("loss", *METRICS)
DEFAULT_MODEL = "models.gearnet:GearNetClassifier"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "processed_dataset"
DEFAULT_PARAMS_PATH = ROOT / "best_params_gearnet.json"
DEFAULT_OUTPUT_DIR = ROOT / "saved_models"
GPU_MEMORY_FRACTION = 0.8


def roc_auc(positive: np.ndarray, scores: np.ndarray) -> float:
    positives = int(positive.sum())
    negatives = len(positive) - positives
    ranks = rankdata(scores)
    return float((ranks[positive].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(positive: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    hits, sorted_scores = positive[order], scores[order]
    thresholds = np.append(np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1)
    true_positives = np.cumsum(hits)[thresholds]
    precision = true_positives / (thresholds + 1)
    recall = true_positives / positive.sum()
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def compute_metrics(targets: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = probabilities.argmax(axis=1)
    labels = np.union1d(targets, predictions)
    true_positives = np.array([np.sum((targets == label) & (predictions == label)) for label in labels])
    predicted = np.array([np.sum(predictions == label) for label in labels])
    actual = np.array([np.sum(targets == label) for label in labels])
    precision = np.divide(true_positives, predicted, out=np.zeros(len(labels)), where=predicted > 0)
    recall = np.divide(true_positives, actual, out=np.zeros(len(labels)), where=actual > 0)

    ranking = [label for label in np.unique(targets) if 0 < np.sum(targets == label) < len(targets)]
    positives = {label: targets == label for label in ranking}
    return {
        "accuracy": float(np.mean(predictions == targets)),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(np.mean(2 * true_positives / (predicted + actual))),
        "roc_auc": float(np.mean([roc_auc(positives[label], probabilities[:, label]) for label in ranking]))
        if ranking
        else float("nan"),
        "pr_auc": float(np.mean([average_precision(positives[label], probabilities[:, label]) for label in ranking]))
        if ranking
        else float("nan"),
    }


def is_out_of_memory(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower()
    )


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def class_weights(targets: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(targets, minlength=num_classes)
    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float32)
    weights[present] = counts.sum() / (present.sum() * counts[present])
    return weights


@dataclass(frozen=True, slots=True)
class TrainConfig:
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    epochs: int = 100
    patience: int = 10
    class_weighted: bool = True
    seed: int = 0
    metric: str = "f1"
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    label_smoothing: float = 0.1
    smoothing: float = 0.6

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip < 0:
            raise ValueError("learning_rate must be positive, weight_decay and grad_clip non-negative")
        if min(self.batch_size, self.epochs, self.patience) < 1 or self.warmup_epochs < 0:
            raise ValueError("batch_size, epochs and patience must be at least 1 and warmup_epochs non-negative")
        if not (0.0 <= self.label_smoothing < 1.0 and 0.0 <= self.smoothing < 1.0):
            raise ValueError("label_smoothing and smoothing must be in [0, 1)")
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}: {self.metric}")


TRAIN_FIELDS = tuple(field.name for field in fields(TrainConfig))


def resolve_model(spec: str) -> type:
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        raise ValueError(f"Model must use the format 'module:Class': {spec}")
    return getattr(importlib.import_module(module_name), class_name)


def build_configs(params: dict, in_features: int, num_classes: int, model_class: type) -> tuple:
    model_fields = tuple(field.name for field in fields(model_class.config_class))[2:]
    unknown = set(params) - set(model_fields) - set(TRAIN_FIELDS)
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")
    model_config = model_class.config_class(
        in_features=in_features,
        num_classes=num_classes,
        **{key: value for key, value in params.items() if key in model_fields},
    )
    train_config = TrainConfig(**{key: value for key, value in params.items() if key in TRAIN_FIELDS})
    return model_config, train_config


def load_params(source: str) -> dict:
    raw = source.strip()
    try:
        params = json.loads(raw if raw.startswith("{") else Path(raw).read_text(encoding="utf-8"))
        if not isinstance(params, dict):
            raise ValueError("the content must be a JSON object")
    except (OSError, ValueError) as error:
        print(f"Could not load parameters from '{source}' ({type(error).__name__}: {error}). Using default values.")
        return {}
    print(f"Parameters loaded from '{source}': {params}")
    return params


def load_configs(source: str, in_features: int, num_classes: int, model_class: type) -> tuple:
    try:
        return build_configs(load_params(source), in_features, num_classes, model_class)
    except (TypeError, ValueError) as error:
        print(f"Invalid parameters ({type(error).__name__}: {error}). Using default values.")
        return build_configs({}, in_features, num_classes, model_class)


def model_paths(output_dir: str | Path, model_class: type) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{model_class.__name__}.pt", output_dir / f"{model_class.__name__}_history.json"


def split_ids(dataset: GraphDataset, val_fraction: float, test_fraction: float, seed: int = 0):
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be non-negative and sum to less than 1")
    rng = np.random.default_rng(seed)
    targets = np.asarray(dataset.targets)
    pdb_ids = np.asarray(dataset.pdb_ids)
    train, val, test = [], [], []
    for label in np.unique(targets):
        members = rng.permutation(np.flatnonzero(targets == label))
        val_end = round(len(members) * val_fraction)
        test_end = val_end + round(len(members) * test_fraction)
        val.extend(pdb_ids[members[:val_end]])
        test.extend(pdb_ids[members[val_end:test_end]])
        train.extend(pdb_ids[members[test_end:]])
    return train, val, test


def load_model(path: str | Path, device: str | None = None) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_class = resolve_model(checkpoint["model"])
    model = model_class(model_class.config_class(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")))


class Trainer:
    def __init__(self, model: torch.nn.Module, config: TrainConfig, device: str | None = None) -> None:
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, self.device.index or 0)
        self.model = model.to(self.device)
        self.weight = None

    def fit(self, train_dataset, val_dataset, on_epoch=None) -> dict:
        torch.manual_seed(self.config.seed)
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size)
        self.weight = (
            torch.tensor(class_weights(np.asarray(train_dataset.targets), train_dataset.num_classes), device=self.device)
            if self.config.class_weighted
            else None
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )
        warmup, decay = self.config.warmup_epochs, max(1, self.config.epochs - self.config.warmup_epochs)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda epoch: (epoch + 1) / (warmup + 1) if epoch < warmup else 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / decay)),
        )

        history = {"train": {name: [] for name in HISTORY_KEYS}, "validation": {name: [] for name in HISTORY_KEYS}}
        best_score, best_state, best_epoch, stale_epochs, smoothed = float("-inf"), None, 0, 0, None
        for epoch in range(self.config.epochs):
            self.model.train()
            targets, probabilities, loss_total = [], [], 0.0
            for batch in train_loader:
                total = batch.num_graphs
                optimizer.zero_grad(set_to_none=True)

                def step(chunk):
                    logits = self.model(chunk)
                    loss = F.cross_entropy(logits, chunk.y, weight=self.weight, label_smoothing=self.config.label_smoothing)
                    (loss * chunk.num_graphs / total).backward()
                    return logits.detach().cpu(), chunk.y.cpu(), (loss.detach() * chunk.num_graphs).cpu().reshape(1)

                logits, batch_targets, losses = self._run_chunked(batch, step, lambda: optimizer.zero_grad(set_to_none=True))
                if self.config.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                optimizer.step()
                loss_total += float(losses.sum())
                probabilities.append(F.softmax(logits, dim=1))
                targets.append(batch_targets)
            train_metrics = compute_metrics(torch.cat(targets).numpy(), torch.cat(probabilities).numpy())
            train_metrics["loss"] = loss_total / sum(len(chunk) for chunk in targets)
            validation_metrics = self.evaluate(val_loader)
            scheduler.step()

            for name in HISTORY_KEYS:
                history["train"][name].append(train_metrics[name])
                history["validation"][name].append(validation_metrics[name])
            score = float(np.nan_to_num(validation_metrics[self.config.metric]))
            smoothed = score if smoothed is None else self.config.smoothing * smoothed + (1 - self.config.smoothing) * score
            validation_metrics["score"] = score = smoothed
            if on_epoch is not None:
                on_epoch(epoch, train_metrics, validation_metrics)

            if best_state is None or score > best_score:
                best_score, best_epoch, stale_epochs = score, epoch + 1, 0
                best_state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.patience:
                    break

        self.model.load_state_dict(best_state)
        history["best_epoch"] = best_epoch
        history["best_score"] = best_score
        return history

    def score(self, dataset) -> dict[str, float]:
        return self.evaluate(DataLoader(dataset, batch_size=self.config.batch_size))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "model": f"{type(self.model).__module__}:{type(self.model).__qualname__}",
                "model_config": asdict(self.model.config),
                "train_config": asdict(self.config),
                "state_dict": {key: value.cpu() for key, value in self.model.state_dict().items()},
            },
            temporary,
        )
        temporary.replace(path)

    def predict(self, dataset) -> tuple[np.ndarray, np.ndarray]:
        targets, logits = self._collect(DataLoader(dataset, batch_size=self.config.batch_size))
        return targets.numpy(), logits.argmax(dim=1).numpy()

    def evaluate(self, loader) -> dict[str, float]:
        targets, logits = self._collect(loader)
        metrics = compute_metrics(targets.numpy(), F.softmax(logits, dim=1).numpy())
        weight = None if self.weight is None else self.weight.cpu()
        metrics["loss"] = float(F.cross_entropy(logits, targets, weight=weight))
        return metrics

    @torch.no_grad()
    def _collect(self, loader) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        targets, logits = [], []
        for batch in loader:
            batch_logits, batch_targets = self._run_chunked(batch, lambda chunk: (self.model(chunk).cpu(), chunk.y.cpu()))
            logits.append(batch_logits)
            targets.append(batch_targets)
        return torch.cat(targets), torch.cat(logits)

    def _run_chunked(self, batch, step, on_retry=None) -> tuple[torch.Tensor, ...]:
        graphs, size = None, batch.num_graphs
        while True:
            try:
                chunks = [batch] if graphs is None else [
                    Batch.from_data_list(graphs[start:start + size]) for start in range(0, len(graphs), size)
                ]
                outputs = [step(chunk.to(self.device)) for chunk in chunks]
                return tuple(torch.cat(parts) for parts in zip(*outputs))
            except RuntimeError as error:
                if not is_out_of_memory(error) or size == 1:
                    raise
            if on_retry is not None:
                on_retry()
            release_memory()
            if graphs is None:
                graphs = batch.cpu().to_data_list()
            size = (size + 1) // 2


def format_metrics(metrics: dict[str, float]) -> str:
    return " ".join(f"{name}={metrics[name]:.4f}" for name in HISTORY_KEYS)


def train(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model: str = DEFAULT_MODEL,
    params: str | Path = DEFAULT_PARAMS_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    execute: bool = True,
) -> dict | None:
    if not execute:
        print("Training skipped.")
        return None
    model_class = resolve_model(model)
    transform = getattr(model_class, "transform", None)
    dataset = GraphDataset(data_dir, transform=transform)
    model_config, train_config = load_configs(str(params), dataset.num_features, dataset.num_classes, model_class)
    train_ids, val_ids, test_ids = split_ids(dataset, val_fraction, test_fraction, train_config.seed)
    train_dataset = GraphDataset(data_dir, train_ids, transform)
    val_dataset = GraphDataset(data_dir, val_ids, transform)
    print(f"Train: {len(train_ids)} | validation: {len(val_ids)} | test: {len(test_ids)}")

    trainer = Trainer(model_class(model_config), train_config)
    history = trainer.fit(
        train_dataset,
        val_dataset,
        lambda epoch, train_metrics, validation_metrics: print(
            f"Epoch {epoch + 1} | train: {format_metrics(train_metrics)} | validation: {format_metrics(validation_metrics)}"
        ),
    )
    if test_ids:
        test_dataset = GraphDataset(data_dir, test_ids, transform)
        history["test"] = trainer.score(test_dataset)
        targets, predictions = trainer.predict(test_dataset)
        history["test_predictions"] = {"targets": targets.tolist(), "predictions": predictions.tolist()}
        print(f"Test: {format_metrics(history['test'])}")

    model_path, history_path = model_paths(output_dir, model_class)
    if model_path.exists():
        print(f"Replacing existing model: {model_path}")
    trainer.save(model_path)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Model saved to: {model_path}")
    print(f"History saved to: {history_path}")

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the enzyme classification GNN")
    parser.add_argument("--data-dir", "--data_dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH))
    parser.add_argument("--output-dir", "--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--execute", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    train(
        args.data_dir,
        args.model,
        args.params,
        args.output_dir,
        args.val_fraction,
        args.test_fraction,
        args.execute,
    )


if __name__ == "__main__":
    main()