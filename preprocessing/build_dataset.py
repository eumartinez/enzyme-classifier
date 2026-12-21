import argparse
import csv
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import torch

from preprocessing.graph_builder import GraphBuilder
from preprocessing.pdb_parser import PdbParser

MANIFEST_FIELDS = ("pdb_id", "uniprot_id", "ec_class_num", "num_nodes", "num_edges", "filename", "schema")
PROGRESS_INTERVAL = 500

_parser = _builder = None


def _init_worker(cutoff: float) -> None:
    global _parser, _builder
    _parser, _builder = PdbParser(), GraphBuilder(cutoff)


def _convert(task: tuple[Path, Path, int]):
    pdb_path, output_path, target = task
    try:
        graph = _builder.build(_parser.parse(pdb_path), target)
        temp_path = output_path.with_suffix(".tmp")
        torch.save(graph, temp_path)
        temp_path.replace(output_path)
    except Exception as error:
        return None, str(error)
    return (graph.x.shape[0], graph.edge_index.shape[1]), None


class DatasetBuilder:
    def __init__(
        self,
        dataset_dir: str | Path = "dataset",
        output_dir: str | Path = "processed_dataset",
        cutoff: float = 5.0,
        workers: int | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.cutoff = cutoff
        self.workers = workers
        self.schema = f"{GraphBuilder.SCHEMA}:{cutoff:g}"
        self.labels_file = self.dataset_dir / "labels.csv"
        self.manifest_file = self.output_dir / "manifest.csv"
        self.label_map_file = self.output_dir / "label_map.json"

    def run(self) -> None:
        if not self.labels_file.is_file():
            raise FileNotFoundError(f"Labels file not found: {self.labels_file}")
        with self.labels_file.open(encoding="utf-8", newline="") as file:
            labels = list(csv.DictReader(file))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        previous = {}
        if self.manifest_file.is_file():
            with self.manifest_file.open(encoding="utf-8", newline="") as file:
                previous = {row["pdb_id"]: row for row in csv.DictReader(file)}

        manifest, pending, missing = [], [], 0
        for label in labels:
            pdb_path = self.dataset_dir / label["pdb_filename"]
            output_path = self.output_dir / f"{label['pdb_id']}.pt"
            if (
                label["pdb_id"] in previous
                and previous[label["pdb_id"]].get("schema") == self.schema
                and output_path.is_file()
            ):
                manifest.append(previous[label["pdb_id"]])
            elif pdb_path.is_file():
                pending.append((label, (pdb_path, output_path, int(label["ec_class_num"]) - 1)))
            else:
                missing += 1
        reused, failed = len(manifest), 0

        print(f"Converting {len(pending)} PDB files ({reused} already converted)"
              f"{'' if self.workers is None else f' with {self.workers} workers'}...")
        with ProcessPoolExecutor(
            max_workers=self.workers, initializer=_init_worker, initargs=(self.cutoff,)
        ) as executor:
            results = executor.map(_convert, [task for _, task in pending], chunksize=8)
            for index, ((label, task), (counts, error)) in enumerate(zip(pending, results), 1):
                if error:
                    failed += 1
                    print(f"Error processing {task[0]}: {error}")
                else:
                    manifest.append({
                        "pdb_id": label["pdb_id"],
                        "uniprot_id": label["uniprot_id"],
                        "ec_class_num": label["ec_class_num"],
                        "num_nodes": counts[0],
                        "num_edges": counts[1],
                        "filename": task[1].name,
                        "schema": self.schema,
                    })
                if index % PROGRESS_INTERVAL == 0 or index == len(pending):
                    print(f"-> Processed {index}/{len(pending)} files...")

        with self.manifest_file.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(manifest)
        label_map = {int(label["ec_class_num"]) - 1: label["ec_class_name"] for label in labels}
        self.label_map_file.write_text(json.dumps(dict(sorted(label_map.items())), indent=2), encoding="utf-8")

        print(f"Finished. Converted: {len(pending) - failed}, reused: {reused}, failed: {failed}, missing PDB files: {missing}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDB files into protein graphs")
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", default="processed_dataset")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--workers", type=int, help="worker processes (default: every CPU)")
    arguments = parser.parse_args()
    DatasetBuilder(arguments.dataset_dir, arguments.output_dir, arguments.cutoff, arguments.workers).run()


if __name__ == "__main__":
    main()