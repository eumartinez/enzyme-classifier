"""The eight categories: the seven EC classes plus the non-enzyme negative control.

Covers the shared class definitions, the label <-> index mapping that reaches the
dataset, the UniProt filter for the non-enzyme class, and the output layer of the
three architectures of the project.
"""

import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from data.classes import (
    CLASSES,
    CLASS_NAMES,
    EC_CLASSES,
    NON_ENZYME_CLASS_NAME,
    NON_ENZYME_CLASS_NUM,
    NON_ENZYME_INDEX,
    NUM_CLASSES,
    class_label,
    class_labels,
    is_non_enzyme,
)
from data.graph_dataset import GraphDataset
from data.uniprot_client import UniProtClient
from models.gearnet import GearNetClassifier, GearNetConfig
from models.gnn import GnnClassifier, GnnConfig
from models.graph_network import GraphNetworkClassifier, GraphNetworkConfig
from preprocessing.chemistry import EDGE_TYPES
from preprocessing.residue_graph import ResidueGraph

FEATURES = 35
# Every architecture of the project, with the config field that makes its graph work.
ARCHITECTURES = {
    "gnn": (GnnClassifier, GnnConfig),
    "graph_network": (GraphNetworkClassifier, GraphNetworkConfig),
    "gearnet": (GearNetClassifier, GearNetConfig),
}


# --------------------------------------------------------------------------- #
# Class definitions
# --------------------------------------------------------------------------- #

def test_eight_categories():
    assert len(EC_CLASSES) == 7
    assert sorted(EC_CLASSES) == [1, 2, 3, 4, 5, 6, 7]
    assert NUM_CLASSES == len(CLASS_NAMES) == 8
    assert sorted(CLASSES) == [1, 2, 3, 4, 5, 6, 7, 8]


def test_non_enzyme_is_the_last_index():
    assert NON_ENZYME_CLASS_NUM == 8
    assert NON_ENZYME_INDEX == 7
    assert CLASSES[NON_ENZYME_CLASS_NUM] == NON_ENZYME_CLASS_NAME
    assert CLASS_NAMES[NON_ENZYME_INDEX] == NON_ENZYME_CLASS_NAME
    assert NON_ENZYME_CLASS_NAME not in EC_CLASSES.values()


@pytest.mark.parametrize("index", range(7))
def test_ec_indices_are_not_the_negative_control(index):
    assert not is_non_enzyme(index, CLASS_NAMES[index])


def test_non_enzyme_detected_by_index_and_by_name():
    assert is_non_enzyme(NON_ENZYME_INDEX)
    assert is_non_enzyme(NON_ENZYME_INDEX, NON_ENZYME_CLASS_NAME)
    # A dataset that puts the class elsewhere is still recognised by name.
    assert is_non_enzyme(3, NON_ENZYME_CLASS_NAME)


@pytest.mark.parametrize("index, expected", [(0, "EC 1 · Oxidoreductases"), (2, "EC 3 · Hydrolases"),
                                             (6, "EC 7 · Translocases")])
def test_ec_labels_carry_the_ec_number(index, expected):
    assert class_label(index) == expected


def test_non_enzyme_label_has_no_ec_number():
    label = class_label(NON_ENZYME_INDEX)
    assert label == NON_ENZYME_CLASS_NAME
    assert "EC" not in label


def test_class_labels_cover_every_category():
    labels = class_labels()
    assert len(labels) == NUM_CLASSES
    assert labels[NON_ENZYME_INDEX] == NON_ENZYME_CLASS_NAME
    assert sum("EC " in label for label in labels) == 7


def test_class_labels_accept_a_separator_for_figure_ticks():
    labels = class_labels(separator="\n")
    assert labels[0] == "EC 1\nOxidoreductases"
    assert labels[NON_ENZYME_INDEX] == NON_ENZYME_CLASS_NAME


# --------------------------------------------------------------------------- #
# UniProt download filter
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("class_num", sorted(EC_CLASSES))
def test_ec_query_asks_for_that_ec_class(class_num):
    query = UniProtClient.query_for(class_num)
    assert f"(ec:{class_num}.-.-.-)" in query
    assert "NOT (ec:*)" not in query


def test_non_enzyme_query_excludes_enzymes():
    query = UniProtClient.query_for(NON_ENZYME_CLASS_NUM)
    assert "NOT (ec:*)" in query
    assert "NOT (cc_catalytic_activity:*)" in query
    assert "(reviewed:true)" in query and "(database:pdb)" in query


def test_non_enzyme_only_matches_entries_without_an_ec_number():
    assert UniProtClient.matches_class(NON_ENZYME_CLASS_NUM, "")
    assert UniProtClient.matches_class(NON_ENZYME_CLASS_NUM, "   ")
    assert not UniProtClient.matches_class(NON_ENZYME_CLASS_NUM, "3.1.1.1")
    assert not UniProtClient.matches_class(NON_ENZYME_CLASS_NUM, "1.1.1.1; 2.7.1.1")


def test_ec_classes_reject_multi_class_and_empty_entries():
    assert UniProtClient.matches_class(3, "3.1.1.1")
    assert not UniProtClient.matches_class(3, "3.1.1.1; 2.7.1.1")
    assert not UniProtClient.matches_class(3, "")


def test_download_targets_cover_all_eight_classes():
    assert set(UniProtClient.CLASSES) == set(CLASSES)
    assert UniProtClient.TOTAL_TARGET == UniProtClient.TARGET_PER_CLASS * NUM_CLASSES


# --------------------------------------------------------------------------- #
# Label <-> index mapping through the dataset
# --------------------------------------------------------------------------- #

def _write_processed_dataset(directory: Path, class_nums) -> None:
    """A minimal processed_dataset/ with one graph per requested class number."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, class_num in enumerate(class_nums):
        pdb_id = f"t{position:03d}"
        graph = Data(
            x=torch.randn(6, FEATURES),
            pos=torch.randn(6, 3),
            edge_index=torch.randint(0, 6, (2, 12)),
            edge_attr=torch.rand(12, 1) * 5.0,
            edge_type=torch.randint(0, len(EDGE_TYPES), (12,)),
            y=torch.tensor([class_num - 1]),
        )
        torch.save(graph, directory / f"{pdb_id}.pt")
        rows.append({"pdb_id": pdb_id, "uniprot_id": f"U{position}", "ec_class_num": class_num,
                     "num_nodes": 6, "num_edges": 12, "filename": f"{pdb_id}.pt", "schema": "test:5"})
    with (directory / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    label_map = {class_num - 1: CLASSES[class_num] for class_num in class_nums}
    (directory / "label_map.json").write_text(json.dumps(dict(sorted(label_map.items()))), encoding="utf-8")


@pytest.fixture
def eight_class_dataset(tmp_path):
    _write_processed_dataset(tmp_path / "processed", sorted(CLASSES))
    return GraphDataset(tmp_path / "processed")


def test_dataset_reports_eight_classes(eight_class_dataset):
    assert eight_class_dataset.num_classes == NUM_CLASSES


def test_dataset_maps_class_eight_to_index_seven(eight_class_dataset):
    assert eight_class_dataset.class_names[NON_ENZYME_INDEX] == NON_ENZYME_CLASS_NAME
    assert eight_class_dataset.targets[NON_ENZYME_INDEX] == NON_ENZYME_INDEX
    assert [eight_class_dataset.class_names[index] for index in range(NUM_CLASSES)] == list(CLASS_NAMES)


def test_dataset_without_the_negative_control_still_works(tmp_path):
    """The pipeline reads the class count from label_map.json, so 7 classes stay valid."""
    _write_processed_dataset(tmp_path / "ec_only", sorted(EC_CLASSES))
    dataset = GraphDataset(tmp_path / "ec_only")
    assert dataset.num_classes == 7
    assert NON_ENZYME_CLASS_NAME not in dataset.class_names.values()


# --------------------------------------------------------------------------- #
# The three architectures with eight classes
# --------------------------------------------------------------------------- #

def _make_atom_graph(nodes: int, seed: int) -> Data:
    generator = torch.Generator().manual_seed(seed)
    ranks = torch.arange(nodes).repeat_interleave(3)
    x = torch.randn(len(ranks), FEATURES, generator=generator)
    x[:, 0] = ranks / (nodes - 1)
    edges = len(ranks) * 4
    return Data(
        x=x,
        pos=ranks.unsqueeze(1) * torch.tensor([3.8, 0.0, 0.0]) + torch.randn(len(ranks), 3, generator=generator),
        edge_index=torch.randint(0, len(ranks), (2, edges), generator=generator),
        edge_attr=torch.rand(edges, 1, generator=generator) * 5.0,
        edge_type=torch.randint(0, len(EDGE_TYPES), (edges,), generator=generator),
        y=torch.tensor([seed % NUM_CLASSES]),
    )


def _make_batch(model_class) -> Batch:
    graphs = [_make_atom_graph(nodes, seed) for seed, nodes in enumerate((12, 15, 11))]
    transform = getattr(model_class, "transform", None)
    return Batch.from_data_list(graphs if transform is None else [transform(graph) for graph in graphs])


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_output_layer_has_eight_units(name):
    model_class, config_class = ARCHITECTURES[name]
    model = model_class(config_class(FEATURES, NUM_CLASSES, hidden_dim=16, num_layers=2))
    assert model.config.num_classes == NUM_CLASSES
    assert model.head[-1].out_features == NUM_CLASSES


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_forward_returns_eight_logits(name):
    model_class, config_class = ARCHITECTURES[name]
    model = model_class(config_class(FEATURES, NUM_CLASSES, hidden_dim=16, num_layers=2)).eval()
    logits = model(_make_batch(model_class))
    assert logits.shape == (3, NUM_CLASSES)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_probabilities_pair_with_every_class_label(name):
    """What the app does: one probability per class label, non-enzyme included."""
    model_class, config_class = ARCHITECTURES[name]
    model = model_class(config_class(FEATURES, NUM_CLASSES, hidden_dim=16, num_layers=2)).eval()
    with torch.no_grad():
        probabilities = F.softmax(model(_make_batch(model_class)), dim=1)[0]
    labels = class_labels()
    assert len(probabilities) == len(labels)
    paired = dict(zip(labels, probabilities.tolist()))
    assert NON_ENZYME_CLASS_NAME in paired
    assert pytest.approx(sum(paired.values()), abs=1e-5) == 1.0


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_backward_pass_reaches_the_negative_control_class(name):
    model_class, config_class = ARCHITECTURES[name]
    model = model_class(config_class(FEATURES, NUM_CLASSES, hidden_dim=16, num_layers=2)).train()
    batch = _make_batch(model_class)
    targets = torch.full_like(batch.y, NON_ENZYME_INDEX)
    logits = model(batch)
    F.cross_entropy(logits, targets).backward()
    output_grad = model.head[-1].weight.grad
    assert output_grad.shape[0] == NUM_CLASSES
    assert torch.isfinite(output_grad).all()
    assert output_grad[NON_ENZYME_INDEX].abs().sum() > 0


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_config_roundtrip_keeps_eight_classes(name):
    model_class, config_class = ARCHITECTURES[name]
    config = config_class(FEATURES, NUM_CLASSES, hidden_dim=16, num_layers=2)
    assert config_class(**asdict(config)).num_classes == NUM_CLASSES


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_build_configs_takes_the_class_count_from_the_dataset(name, eight_class_dataset):
    from main import MODELS
    from training.trainer import build_configs, resolve_model

    model_class = resolve_model(MODELS[name])
    model_config, _ = build_configs({"hidden_dim": 16, "num_layers": 2},
                                    eight_class_dataset.num_features,
                                    eight_class_dataset.num_classes,
                                    model_class)
    assert model_config.num_classes == NUM_CLASSES
    assert model_class(model_config).head[-1].out_features == NUM_CLASSES


@pytest.mark.parametrize("name", sorted(ARCHITECTURES))
def test_checkpoint_roundtrip_keeps_eight_outputs(name, tmp_path):
    from training.trainer import TrainConfig, Trainer, load_model

    model_class, config_class = ARCHITECTURES[name]
    model = model_class(config_class(FEATURES, NUM_CLASSES, hidden_dim=16, num_layers=2))
    path = tmp_path / f"{name}.pt"
    Trainer(model, TrainConfig(), device="cpu").save(path)
    restored = load_model(path, device="cpu")
    assert restored.config.num_classes == NUM_CLASSES
    assert restored(_make_batch(model_class)).shape == (3, NUM_CLASSES)
