import csv
import json
import warnings
from pathlib import Path
import torch
from torch.utils.data import Dataset


class GraphDataset(Dataset):
    def __init__(self, data_dir: str | Path = "processed_dataset", pdb_ids=None, transform=None) -> None:
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.cache_dir = None if transform is None else self.data_dir / transform.name
        if self.cache_dir is not None:
            self.cache_dir.mkdir(exist_ok=True)
        with (self.data_dir / "manifest.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        if pdb_ids is not None:
            selected = set(pdb_ids)
            rows = [row for row in rows if row["pdb_id"] in selected]
        if not rows:
            raise ValueError(f"No graphs found in: {self.data_dir}")

        label_map = json.loads((self.data_dir / "label_map.json").read_text(encoding="utf-8"))
        self.pdb_ids = [row["pdb_id"] for row in rows]
        self.paths = [self.data_dir / row["filename"] for row in rows]
        self.targets = [int(row["ec_class_num"]) - 1 for row in rows]
        self.class_names = {int(index): name for index, name in label_map.items()}
        self.num_classes = max(self.class_names) + 1
        self.num_features = self[0].x.shape[1]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        if self.cache_dir is None:
            return torch.load(self.paths[index], map_location="cpu", weights_only=False)
        cached = self.cache_dir / self.paths[index].name
        if cached.exists():
            return torch.load(cached, map_location="cpu", weights_only=False)
        graph = self.transform(torch.load(self.paths[index], map_location="cpu", weights_only=False))
        temporary = cached.with_suffix(".tmp")
        torch.save(graph, temporary)
        temporary.replace(cached)
        return graph