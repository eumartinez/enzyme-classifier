import csv
import json
import re
import sys
import tempfile
import warnings
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import numpy as np
import requests
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from data.classes import CLASS_NAMES as DEFAULT_CLASS_NAMES, class_label, is_non_enzyme
from preprocessing.graph_builder import GraphBuilder
from preprocessing.pdb_parser import PdbParser
from training.trainer import load_model, resolve_model

MODELS_DIR = ROOT / "saved_models"
PROCESSED_DIR = ROOT / "processed_dataset"
RCSB_URL = "https://files.rcsb.org/download/{}.pdb"
PDB_ID_PATTERN = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
MAX_ATOMS = 25_000


def _training_cutoff() -> float:
    manifest = PROCESSED_DIR / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as file:
            row = next(csv.DictReader(file), None)
        if row and ":" in row.get("schema", ""):
            return float(row["schema"].split(":")[1])
    return 5.0


def _class_names() -> list[str]:
    path = PROCESSED_DIR / "label_map.json"
    if path.is_file():
        label_map = json.loads(path.read_text(encoding="utf-8"))
        return [label_map[str(index)] for index in range(len(label_map))]
    return list(DEFAULT_CLASS_NAMES)


def _known_labels() -> dict[str, int]:
    manifest = PROCESSED_DIR / "manifest.csv"
    if not manifest.is_file():
        return {}
    with manifest.open(encoding="utf-8", newline="") as file:
        return {row["pdb_id"].lower(): int(row["ec_class_num"]) - 1 for row in csv.DictReader(file)}


CUTOFF = _training_cutoff()
CLASS_NAMES = _class_names()
CLASS_LABELS = [class_label(index, name) for index, name in enumerate(CLASS_NAMES)]
KNOWN_LABELS = _known_labels()


@dataclass(frozen=True, slots=True)
class SavedModel:
    name: str
    path: Path
    spec: str
    config: dict
    test_metrics: dict

    @property
    def node_level(self) -> str:
        return "residues" if self.config.get("node_level") == "residues" or "gearnet" in self.spec else "atoms"


def list_saved_models(models_dir: Path = MODELS_DIR) -> dict[str, SavedModel]:
    models = {}
    for path in sorted(models_dir.glob("*.pt")):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            spec, config = checkpoint["model"], checkpoint["model_config"]
        except Exception:
            continue
        history_path = path.with_name(f"{path.stem}_history.json")
        test_metrics = {}
        if history_path.is_file():
            test_metrics = json.loads(history_path.read_text(encoding="utf-8")).get("test", {}) or {}
        models[path.stem] = SavedModel(path.stem, path, spec, dict(config), test_metrics)
    return models


LEGACY_DEFAULTS = {
    "use_edge_type": False,
}


@lru_cache(maxsize=4)
def _load(path: str, modified: float) -> torch.nn.Module:
    try:
        return load_model(path).eval()
    except RuntimeError as error:
        if "state_dict" not in str(error):
            raise
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_class = resolve_model(checkpoint["model"])
    config_fields = {field.name for field in fields(model_class.config_class)}
    legacy = {key: value for key, value in LEGACY_DEFAULTS.items()
              if key in config_fields and key not in checkpoint["model_config"]}
    model = model_class(model_class.config_class(**{**checkpoint["model_config"], **legacy}))
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval()


def get_model(saved: SavedModel) -> torch.nn.Module:
    return _load(str(saved.path), saved.path.stat().st_mtime)


def resolve_pdb(pdb_file: str | None, pdb_id: str | None) -> tuple[Path, str]:
    if pdb_file:
        path = Path(pdb_file)
        return path, path.stem.lower()
    pdb_id = (pdb_id or "").strip().lower()
    if not pdb_id:
        raise ValueError("Upload a .pdb file or enter a PDB ID.")
    if not PDB_ID_PATTERN.match(pdb_id):
        raise ValueError(f"Invalid PDB ID: '{pdb_id}' (example: 1a0c).")
    local = ROOT / "dataset" / f"{pdb_id}.pdb"
    if local.is_file():
        return local, pdb_id
    response = requests.get(RCSB_URL.format(pdb_id.upper()), timeout=30)
    if response.status_code == 404:
        raise ValueError(f"RCSB has no .pdb file for '{pdb_id}' (it may only exist in mmCIF format).")
    response.raise_for_status()
    path = Path(tempfile.gettempdir()) / "enzyme_classifier" / f"{pdb_id}.pdb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path, pdb_id


def build_atom_graph(pdb_path: Path) -> Data:
    atoms = PdbParser().parse(pdb_path)
    if len(atoms.atom_names) > MAX_ATOMS:
        raise ValueError(f"The protein has {len(atoms.atom_names)} atoms; the maximum allowed is {MAX_ATOMS}.")
    return GraphBuilder(CUTOFF).build(atoms)


def model_input(model: torch.nn.Module, graph: Data) -> Data:
    transform = getattr(type(model), "transform", None)
    return transform(graph) if transform is not None else graph


@torch.no_grad()
def predict(model: torch.nn.Module, graph: Data) -> np.ndarray:
    expected = model.config.in_features
    if graph.x.shape[1] != expected:
        raise ValueError(f"The graph has {graph.x.shape[1]} features per node and the model expects {expected}.")
    device = next(model.parameters()).device
    batch = Batch.from_data_list([graph]).to(device)
    return F.softmax(model(batch), dim=1)[0].cpu().numpy()
