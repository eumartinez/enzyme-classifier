import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import optuna
import torch

from data.graph_dataset import GraphDataset
from training.trainer import (
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL,
    DEFAULT_PARAMS_PATH,
    METRICS,
    TrainConfig,
    Trainer,
    build_configs,
    load_params,
    is_out_of_memory,
    release_memory,
    resolve_model,
    split_ids,
)


class HyperparameterTuner:
    def __init__(
        self,
        train_dataset,
        val_dataset,
        epochs: int = 50,
        patience: int = 8,
        seed: int = 0,
        metric: str = "f1",
        study_name: str | None = None,
        storage: str | None = None,
        model_class: type | None = None,
    ) -> None:
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}: {metric}")
        self.metric = metric
        self.model_class = model_class or resolve_model(DEFAULT_MODEL)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.epochs = epochs
        self.patience = patience
        self.seed = seed
        self.study = optuna.create_study(
            study_name=study_name or f"enzyme-{self.model_class.__name__}",
            storage=storage,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
        )

    def run(self, num_trials: int, timeout: float | None = None, output: str | Path | None = DEFAULT_PARAMS_PATH) -> dict:
        # With a persistent storage the study may already hold trials from an interrupted
        # run, so only the missing ones are executed and `--trials` stays a total.
        finished = sum(trial.state.is_finished() for trial in self.study.get_trials(deepcopy=False))
        remaining = max(0, num_trials - finished)
        if finished:
            print(f"Study '{self.study.study_name}' already holds {finished} finished trial(s); "
                  f"running {remaining} more to reach {num_trials}.")
        if remaining:
            self.study.optimize(
                self._objective, n_trials=remaining, timeout=timeout,
                catch=(torch.cuda.OutOfMemoryError, torch.AcceleratorError),
            )
        if not any(trial.state == optuna.trial.TrialState.COMPLETE
                   for trial in self.study.get_trials(deepcopy=False)):
            raise RuntimeError(f"No trial of '{self.study.study_name}' completed; nothing to save.")
        best = self.study.best_trial
        print(f"Best trial: {best.number} | validation {self.metric}: {best.value:.4f}")
        print(f"Best parameters: {best.params}")
        if output is not None:
            self.save_params(output)
            print(f"Parameters saved to: {output}")
        return best.params

    def save_params(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.study.best_params, "metric": self.metric}, indent=2), encoding="utf-8")

    def best_config(self) -> tuple:
        return self._build(self.study.best_params)

    def _objective(self, trial: optuna.Trial) -> float:
        model_config, train_config = self._build(self._suggest(trial))

        def report(epoch: int, train: dict, validation: dict) -> None:
            trial.report(validation["score"], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        try:
            return Trainer(self.model_class(model_config), train_config).fit(self.train_dataset, self.val_dataset, report)["best_score"]
        except RuntimeError as error:
            if not is_out_of_memory(error):
                raise
        release_memory()
        raise optuna.TrialPruned("CUDA out of memory")

    def _suggest(self, trial: optuna.Trial) -> dict:
        return {
            **self.model_class.suggest_params(trial),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [4, 8, 16]),
            "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
        }

    def _build(self, params: dict) -> tuple:
        return build_configs(
            {**params, "epochs": self.epochs, "patience": self.patience, "seed": self.seed, "metric": self.metric},
            self.train_dataset.num_features,
            self.train_dataset.num_classes,
            self.model_class,
        )


def tune(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    num_trials: int = 30,
    metric: str = "f1",
    timeout: float | None = None,
    epochs: int = 50,
    patience: int = 8,
    seed: int = 0,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    storage: str | None = None,
    output: str | Path = DEFAULT_PARAMS_PATH,
    execute: bool = True,
    model: str = DEFAULT_MODEL,
) -> dict:
    if not execute:
        print("Tuning skipped.")
        return load_params(str(output))
    model_class = resolve_model(model)
    transform = getattr(model_class, "transform", None)
    train_ids, val_ids, _ = split_ids(GraphDataset(data_dir), val_fraction, test_fraction, seed)
    tuner = HyperparameterTuner(
        GraphDataset(data_dir, train_ids, transform),
        GraphDataset(data_dir, val_ids, transform),
        epochs,
        patience,
        seed,
        metric,
        storage=storage,
        model_class=model_class,
    )
    return tuner.run(num_trials, timeout, output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for the enzyme classification model")
    parser.add_argument("--data-dir", "--data_dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--metric", default="f1", choices=METRICS)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--storage")
    parser.add_argument("--output", default=str(DEFAULT_PARAMS_PATH))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--execute", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    tune(
        args.data_dir,
        args.trials,
        args.metric,
        args.timeout,
        args.epochs,
        args.patience,
        args.seed,
        args.val_fraction,
        args.test_fraction,
        args.storage,
        args.output,
        args.execute,
        args.model,
    )


if __name__ == "__main__":
    main()