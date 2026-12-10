import argparse
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import numpy as np
import torch

from preprocessing.chemistry import EDGE_TYPES, HYBRIDIZATIONS, HYDROGEN_SCALE, PHYSICOCHEMICAL_COLUMNS
from preprocessing.vocabulary import ProteinVocabulary

IGNORED_PREFIX = "ec_mapping"
NUMERIC_COLUMNS = 4
PROGRESS_INTERVAL = 500


@dataclass(slots=True)
class RunningStats:
    count: int = 0
    total: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def update(self, values) -> None:
        values = np.asarray(values)
        if values.size:
            self.count += values.size
            self.total += float(values.sum(dtype=np.float64))
            self.minimum = min(self.minimum, float(values.min()))
            self.maximum = max(self.maximum, float(values.max()))

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else 0.0

    def __str__(self) -> str:
        if not self.count:
            return "no data"
        return f"min={self.minimum:g} mean={self.mean:.2f} max={self.maximum:g}"


class GraphDatasetStats:
    def __init__(self, data_dir: str | Path, vocabulary: ProteinVocabulary | None = None) -> None:
        vocabulary = vocabulary or ProteinVocabulary()
        self.element_labels = list(vocabulary.active_elements)
        self.amino_acid_labels = list(vocabulary.active_amino_acids)
        self.files = sorted(
            path for path in Path(data_dir).glob("*.pt") if not path.name.startswith(IGNORED_PREFIX)
        )
        if not self.files:
            raise ValueError(f"No valid graph .pt files found in: {data_dir}")

        self.nodes = RunningStats()
        self.edges = RunningStats()
        self.degrees = RunningStats()
        self.distances = RunningStats()
        self.element_counts = np.zeros(len(self.element_labels), dtype=np.int64)
        self.amino_acid_counts = np.zeros(len(self.amino_acid_labels), dtype=np.int64)
        self.charges = RunningStats()
        self.hydrogens = RunningStats()
        self.hybridization_counts = np.zeros(len(HYBRIDIZATIONS), dtype=np.int64)
        self.aromatic_count = 0
        self.edge_type_counts = np.zeros(len(EDGE_TYPES), dtype=np.int64)
        self.target_counts = Counter()
        self.skipped = 0
        self._scan()

    def _scan(self) -> None:
        print(f"Processing {len(self.files)} .pt files...")
        for index, path in enumerate(self.files, 1):
            try:
                self._read(path)
            except Exception as error:
                self.skipped += 1
                print(f"Error processing {path}: {error}")
            if index % PROGRESS_INTERVAL == 0 or index == len(self.files):
                print(f"-> Processed {index}/{len(self.files)} files...")
        print("Processing finished.")

    def _read(self, path: Path) -> None:
        data = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(data, dict) or not hasattr(data, "num_nodes"):
            raise ValueError("file does not contain a graph object")

        num_nodes = data.num_nodes
        edge_index = getattr(data, "edge_index", None)
        degrees = distances = element_sums = amino_acid_sums = physical = edge_types = target = None
        num_edges = 0

        if edge_index is not None:
            edge_index = np.asarray(edge_index)
            num_edges = edge_index.shape[1]
            row, col = edge_index
            if num_nodes > 0:
                degrees = np.bincount(row, minlength=num_nodes)
            if getattr(data, "pos", None) is not None:
                pos = np.asarray(data.pos)
                distances = np.linalg.norm(pos[row] - pos[col], axis=1)

        if getattr(data, "x", None) is not None:
            x = np.asarray(data.x)
            element_end = NUMERIC_COLUMNS + len(self.element_labels)
            element_sums = x[:, NUMERIC_COLUMNS:element_end].sum(axis=0).astype(np.int64)
            amino_acid_sums = x[:, element_end:element_end + len(self.amino_acid_labels)].sum(axis=0).astype(np.int64)
            expected_width = element_end + len(self.amino_acid_labels) + PHYSICOCHEMICAL_COLUMNS
            if x.shape[1] != expected_width:
                raise ValueError(f"node feature width {x.shape[1]} does not match the expected {expected_width}")
            physical = x[:, -PHYSICOCHEMICAL_COLUMNS:]
        if getattr(data, "edge_type", None) is None:
            raise ValueError("graph has no edge types")
        edge_types = np.bincount(np.asarray(data.edge_type), minlength=len(EDGE_TYPES))
        if len(edge_types) != len(EDGE_TYPES):
            raise ValueError("edge type index out of range")

        if getattr(data, "y", None) is not None:
            target = np.asarray(data.y).ravel()[0].item()

        self.nodes.update([num_nodes])
        self.edges.update([num_edges])
        if degrees is not None:
            self.degrees.update(degrees)
        if distances is not None:
            self.distances.update(distances)
        if element_sums is not None:
            self.element_counts += element_sums
            self.amino_acid_counts += amino_acid_sums
        self.edge_type_counts += edge_types
        if physical is not None:
            self.charges.update(physical[:, 0])
            self.hybridization_counts += physical[:, 1:1 + len(HYBRIDIZATIONS)].sum(axis=0).astype(np.int64)
            self.aromatic_count += int(physical[:, 1 + len(HYBRIDIZATIONS)].sum())
            self.hydrogens.update(physical[:, -1] * HYDROGEN_SCALE)
        if target is not None:
            self.target_counts[target] += 1

    def print_summary(self) -> None:
        print(f"Graphs read: {self.nodes.count}/{len(self.files)} (skipped: {self.skipped})")
        print(f"Nodes per graph: {self.nodes}")
        print(f"Edges per graph: {self.edges}")
        print(f"Node degree: {self.degrees}")
        print(f"Edge distance (A): {self.distances}")
        print(f"Elements: {dict(zip(self.element_labels, self.element_counts.tolist()))}")
        print(f"Amino acids: {dict(zip(self.amino_acid_labels, self.amino_acid_counts.tolist()))}")
        print(f"Partial charge: {self.charges}")
        print(f"Hybridization: {dict(zip(HYBRIDIZATIONS, self.hybridization_counts.tolist()))}")
        print(f"Aromatic atoms: {self.aromatic_count}")
        print(f"Attached hydrogens per atom: {self.hydrogens}")
        print(f"Edge types: {dict(zip(EDGE_TYPES, self.edge_type_counts.tolist()))}")
        print(f"Targets: {dict(sorted(self.target_counts.items()))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistics for protein graph datasets")
    parser.add_argument("--data-dir", "--data_dir", default="processed_dataset")
    try:
        stats = GraphDatasetStats(parser.parse_args().data_dir)
    except ValueError as error:
        sys.exit(f"Error: {error}")
    stats.print_summary()


if __name__ == "__main__":
    main()