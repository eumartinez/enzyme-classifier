import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from data.classes import class_labels

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}


class PublicationFigureGenerator:
    STYLE = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 8,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    COLORS = {
        "loss": "#D55E00",
        "accuracy": "#0072B2",
        "precision": "#56B4E9",
        "recall": "#E69F00",
        "f1": "#009E73",
        "roc_auc": "#CC79A7",
        "pr_auc": "#D55E00",
    }

    BLOCKS = {
        "node": ("#D6EBF8", "#0072B2"),
        "edge": ("#FBE5B8", "#B37A00"),
        "conv": ("#CDEBE0", "#007A5A"),
        "act": ("#F7F3C6", "#8C8400"),
        "norm": ("#E6E6E6", "#555555"),
        "pool": ("#EBDDE7", "#A0527E"),
        "head": ("#F6D5C4", "#B24700"),
        "out": ("#D5ECCB", "#2E7D32"),
    }

    SPLIT_NAMES = {"train": "training", "validation": "validation"}

    DISTRIBUTION_COLORS = {"dataset": "#0072B2", "train": "#009E73", "validation": "#CC79A7", "test": "#D55E00"}

    LINE = "#333333"
    GRID = "#D9D9D9"

    def __init__(
        self,
        output_dir: str | Path = "figures",
        dpi: int = 600,
        single_column_in: float = 3.5,
        double_column_in: float = 7.2,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.dpi = dpi
        self.single_column_in = single_column_in
        self.double_column_in = double_column_in
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def architecture(self, model) -> list[Path]:
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        with plt.rc_context(self.STYLE):
            fig = plt.figure(figsize=(self.double_column_in, self.double_column_in * 0.54))
            ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
            ax.set(xlim=(0, 100), ylim=(-4, 50))
            ax.set_aspect("equal")
            ax.axis("off")
            self._draw_architecture(ax, model.config, trainable)
            return self._save(fig, "architecture")

    def loss_curve(self, history: dict, split: str) -> list[Path]:
        values = history[split]["loss"]
        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(figsize=(self.single_column_in, 2.6), layout="constrained")
            ax.plot(np.arange(1, len(values) + 1), values, color=self.COLORS["loss"], linewidth=1.6)
            self._mark_best(ax, history.get("best_epoch"))
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss (cross-entropy)")
            ax.set_xlim(1, max(len(values), 2))
            self._style_axes(ax)
            if history.get("best_epoch") is not None:
                ax.legend(frameon=False, loc="best", fontsize=7)
            return self._save(fig, f"{self.SPLIT_NAMES[split]}_loss")

    def metric_curves(self, history: dict, split: str) -> list[Path]:
        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(figsize=(self.single_column_in, 3.0), layout="constrained")
            for name, label in METRIC_LABELS.items():
                values = history[split][name]
                ax.plot(np.arange(1, len(values) + 1), values, color=self.COLORS[name], linewidth=1.6, label=label)
            self._mark_best(ax, history.get("best_epoch"))
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Score")
            ax.set_xlim(1, max(len(values), 2))
            ax.set_ylim(0.0, 1.05)
            self._style_axes(ax)
            fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=6.5)
            return self._save(fig, f"{self.SPLIT_NAMES[split]}_metrics")

    def generate(self, model, history: dict, class_names: list[str]) -> list[Path]:
        saved = []
        for split in self.SPLIT_NAMES:
            saved += self.loss_curve(history, split) + self.metric_curves(history, split)
        if "test_predictions" in history:
            targets = np.asarray(history["test_predictions"]["targets"])
            predictions = np.asarray(history["test_predictions"]["predictions"])
            saved += self.test_metrics(targets, predictions, class_names)
            saved += self.test_confusion_matrix(targets, predictions, class_names)
        return saved + self.architecture(model)

    def class_distribution(self, targets, class_names: list[str], split: str, title: str) -> list[Path]:
        counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=len(class_names))
        total = int(counts.sum())
        positions = np.arange(len(class_names))
        share = (lambda count: f"\n({count / total:.1%})") if total else (lambda count: "")
        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(figsize=(self.double_column_in, 3.0), layout="constrained")
            ax.bar(positions, counts, 0.68, color=self.DISTRIBUTION_COLORS[split], edgecolor="black", linewidth=0.4, zorder=2)
            for x, count in zip(positions, counts):
                ax.text(x, count + counts.max() * 0.015, f"{count}{share(count)}", ha="center", va="bottom",
                        fontsize=7, linespacing=1.1)
            ax.set_xticks(positions)
            ax.set_xticklabels(class_labels(class_names, separator="\n"), fontsize=7)
            ax.set_ylim(0, max(counts.max() * 1.25, 1.0))
            ax.set_ylabel("Number of proteins")
            ax.set_title(f"{title}  |  Total = {total}", pad=4, fontweight="bold")
            self._style_axes(ax)
            ax.grid(False, axis="x")
            return self._save(fig, f"class_distribution_{split}")

    def test_metrics(self, targets: np.ndarray, predictions: np.ndarray, class_names: list[str]) -> list[Path]:
        confusion = self._confusion(targets, predictions, len(class_names))
        precision, recall, f1, support = self._class_scores(confusion)
        present = confusion.sum(axis=0) + support > 0
        positions = np.arange(len(class_names))
        width = 0.26

        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(figsize=(self.double_column_in, 2.8), layout="constrained")
            for offset, scores, name in ((-width, precision, "precision"), (0.0, recall, "recall"), (width, f1, "f1")):
                ax.bar(positions + offset, scores, width, label=METRIC_LABELS[name], color=self.COLORS[name],
                       edgecolor="black", linewidth=0.4)
            ax.set_xticks(positions)
            ax.set_xticklabels([f"{name}\n(n={n})" for name, n in zip(class_names, support)], fontsize=6.5)
            ax.set_ylim(0.0, 1.25)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylabel("Test score")
            ax.set_title(
                f"Accuracy = {np.trace(confusion) / confusion.sum():.3f}  |  Macro-F1 = {f1[present].mean():.3f}",
                pad=4,
            )
            ax.legend(loc="upper center", ncol=3, frameon=False, columnspacing=1.0, handlelength=1.2, fontsize=7)
            ax.grid(True, axis="y", color=self.GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            return self._save(fig, "test_metrics")

    def test_confusion_matrix(
        self, targets: np.ndarray, predictions: np.ndarray, class_names: list[str]
    ) -> list[Path]:
        confusion = self._confusion(targets, predictions, len(class_names))
        row_sums = confusion.sum(axis=1, keepdims=True)
        normalized = np.divide(confusion, row_sums, out=np.zeros(confusion.shape), where=row_sums > 0)
        ticks = np.arange(len(class_names))

        with plt.rc_context(self.STYLE):
            fig, ax = plt.subplots(
                figsize=(self.single_column_in + 0.4, self.single_column_in), layout="constrained"
            )
            image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
            for row, column in np.ndindex(confusion.shape):
                ax.text(column, row, f"{confusion[row, column]}\n{100 * normalized[row, column]:.1f}%",
                        ha="center", va="center", fontsize=6.5,
                        color="white" if normalized[row, column] > 0.5 else "black")
            ax.set_xticks(ticks, class_names, rotation=45, ha="right", rotation_mode="anchor")
            ax.set_yticks(ticks, [f"{name} (n={total})" for name, total in zip(class_names, row_sums.ravel())])
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
            ax.set_xticks(ticks - 0.5, minor=True)
            ax.set_yticks(ticks - 0.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=1.0)
            ax.tick_params(which="minor", length=0)
            colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
            colorbar.set_label("Row-normalized proportion")
            colorbar.outline.set_linewidth(0.8)
            return self._save(fig, "confusion_matrix")

    @staticmethod
    def _confusion(targets: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
        pairs = num_classes * np.asarray(targets, dtype=np.int64) + np.asarray(predictions, dtype=np.int64)
        return np.bincount(pairs, minlength=num_classes**2).reshape(num_classes, num_classes)

    @staticmethod
    def _class_scores(confusion: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hits, predicted, actual = np.diag(confusion), confusion.sum(axis=0), confusion.sum(axis=1)
        empty = np.zeros(len(confusion))
        precision = np.divide(hits, predicted, out=empty.copy(), where=predicted > 0)
        recall = np.divide(hits, actual, out=empty.copy(), where=actual > 0)
        f1 = np.divide(2 * hits, predicted + actual, out=empty.copy(), where=predicted + actual > 0)
        return precision, recall, f1, actual

    @staticmethod
    def _mark_best(ax, best_epoch: int | None) -> None:
        if best_epoch is not None:
            ax.axvline(best_epoch, color="#777777", linestyle=":", linewidth=1.0, label=f"Best epoch ({best_epoch})")

    def _style_axes(self, ax) -> None:
        ax.grid(True, color=self.GRID, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    def _save(self, fig, name: str) -> list[Path]:
        saved = []
        for extension in ("png", "pdf", "tiff"):
            path = self.output_dir / f"{name}.{extension}"
            options = {"dpi": self.dpi, "facecolor": "white"}
            if extension == "tiff":
                options["pil_kwargs"] = {"compression": "tiff_lzw"}
            fig.savefig(path, **options)
            saved.append(path)
        plt.close(fig)
        for path in saved:
            print(f"Figure saved to: {path}")
        return saved

    def _box(self, ax, x0, y0, x1, y1, kind, title, lines) -> None:
        fill, edge = self.BLOCKS[kind]
        ax.add_patch(
            FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                           facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=2)
        )
        center_x = (x0 + x1) / 2
        top = (y0 + y1) / 2 + len(lines)
        ax.text(center_x, top, title, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=3)
        for index, line in enumerate(lines, start=1):
            ax.text(center_x, top - 2.0 * index, line, ha="center", va="center", fontsize=6, zorder=3)

    def _arrow(self, ax, points) -> None:
        for start, end in zip(points[:-2], points[1:-1]):
            ax.plot([start[0], end[0]], [start[1], end[1]], color=self.LINE, linewidth=0.9,
                    solid_capstyle="butt", zorder=1)
        ax.annotate("", xy=points[-1], xytext=points[-2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=self.LINE, linewidth=0.9,
                                    shrinkA=0, shrinkB=0, mutation_scale=7))

    def _draw_architecture(self, ax, config, trainable: int) -> None:
        hidden, layers = config.hidden_dim, config.num_layers
        pooled = hidden * (2 if config.pooling == "mean_max" else 1)
        pooling_lines = ["mean and max" if config.pooling == "mean_max" else f"global {config.pooling}", f"{pooled} features"]

        conv_blocks = {
            "gcn": ("conv", "GCNConv", ["edge-gated,", "sym. norm.", f"{hidden} channels"]),
            "gine": ("conv", "GINEConv", ["edge-aware MLP,", "mean aggr.", f"{hidden} channels"]),
            "gearnet": ("conv", "RelConv", [f"{config.num_edge_types} relations,", "sum aggr.", f"{hidden} channels"]),
        }
        blocks = [conv_blocks.get(getattr(config, "conv", None), ("conv", "GCNConv", ["self-loops and", "sym. norm.", f"{hidden} channels"]))]
        if config.batch_norm:
            blocks.append(("norm", "BatchNorm", [f"{hidden} features"]))
        blocks.append(("act", "ReLU", ["Dropout", f"p = {config.dropout:.2f}"]))

        rect_start, rect_end, width, gap = 24, 72, 11, 3
        start = (rect_start + rect_end - len(blocks) * width - (len(blocks) - 1) * gap) / 2
        spans = [(start + index * (width + gap), start + index * (width + gap) + width) for index in range(len(blocks))]

        for x, label in ((10.0, "Input graph"), (48.0, "Message passing"), (80.5, "Readout"), (94.25, "Classifier")):
            ax.text(x, 47.0, label, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#222222")

        ax.add_patch(
            FancyBboxPatch((rect_start, 2), rect_end - rect_start, 42, boxstyle="round,pad=0,rounding_size=2",
                           facecolor="#F4F4F4", edgecolor="#777777", linewidth=0.9, linestyle=(0, (4, 3)), zorder=0)
        )
        ax.text(rect_end - 0.8, 42.2, f"× {layers}", ha="right", va="bottom", fontsize=8,
                fontweight="bold", color="#222222")

        self._box(ax, 1, 24, 19, 38, "node", "Node features",
                  [f"N {getattr(config, 'node_level', 'atoms')} × {config.in_features}", "geometry, element,", "residue, physchem."])
        self._box(ax, 1, 4, 19, 18, "edge", "Edges",
                  [
                      f"{config.num_edge_types} edge types" if config.use_edge_type else "untyped edges",
                      f"{'distance, ' if config.use_edge_weight else ''}dim. {config.edge_dim}"
                      if hasattr(config, "edge_dim") and (config.use_edge_type or config.use_edge_weight)
                      else "w = 1/(1 + d_ij)" if config.use_edge_weight else "unweighted",
                  ])
        for (x0, x1), (kind, title, lines) in zip(spans, blocks):
            self._box(ax, x0, 24, x1, 38, kind, title, lines)
        self._box(ax, 75, 24, 86, 38, "pool", "Pooling", pooling_lines)
        self._box(ax, 89, 24, 99.5, 38, "head", "MLP head",
                  ["Linear, ReLU,", "Dropout, Linear", f"{pooled} → {hidden} → {config.num_classes}"])
        self._box(ax, 89, 6, 99.5, 16, "out", "Output",
                  ["EC class / non-enzyme", f"logits ({config.num_classes})"])

        first_center = (spans[0][0] + spans[0][1]) / 2
        self._arrow(ax, [(19, 31), (spans[0][0], 31)])
        self._arrow(ax, [(19, 11), (first_center, 11), (first_center, 24)])
        for (_, left_end), (right_start, _) in zip(spans, spans[1:]):
            self._arrow(ax, [(left_end, 31), (right_start, 31)])
        self._arrow(ax, [(spans[-1][1], 31), (75, 31)])
        self._arrow(ax, [(86, 31), (89, 31)])
        self._arrow(ax, [(94.25, 24), (94.25, 16)])

        if config.residual and (layers > 1 or hasattr(config, "conv")):
            last_center = (spans[-1][0] + spans[-1][1]) / 2
            self._arrow(ax, [(first_center, 38), (first_center, 41), (last_center, 41), (last_center, 38)])
            ax.text((first_center + last_center) / 2, 41.6, "residual" if hasattr(config, "conv") else "residual (layers ≥ 2)", ha="center", va="bottom",
                    fontsize=6, style="italic", color=self.LINE)

        details = [
            f"Hidden dim. = {hidden}",
            f"Layers L = {layers}",
            f"Dropout = {config.dropout:.2f}",
            f"Pooling = {config.pooling}",
            f"Trainable parameters = {trainable:,}",
        ]
        ax.text(50.0, -2.0, "   |   ".join(details), ha="center", va="center", fontsize=7, color="#222222")