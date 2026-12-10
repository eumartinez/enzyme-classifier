import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from models.gearnet import GearNetClassifier, GearNetConfig
from models.graph_network import POOLINGS
from preprocessing.residue_graph import NUM_RELATIONS, ResidueGraph

FEATURES, CLASSES = 35, 4


def make_atom_graph(residues: int, seed: int) -> Data:
    generator = torch.Generator().manual_seed(seed)
    ranks = torch.arange(residues).repeat_interleave(3)
    x = torch.randn(len(ranks), FEATURES, generator=generator)
    x[:, 0] = ranks / (residues - 1)
    pos = ranks.unsqueeze(1) * torch.tensor([3.8, 0.0, 0.0]) + torch.randn(len(ranks), 3, generator=generator)
    return Data(x=x, pos=pos, y=torch.tensor([seed % CLASSES]))


def test_residue_graph_structure():
    graph = ResidueGraph()(make_atom_graph(20, 0))
    source, target = graph.edge_index
    assert graph.num_nodes == 20 and graph.y.item() == 0
    assert graph.edge_type.min() >= 0 and graph.edge_type.max() < NUM_RELATIONS
    spatial = graph.edge_type >= 4
    assert ((source - target).abs()[spatial] >= 5).all()
    assert ((source - target).abs()[~spatial] <= 2).all()


@pytest.mark.parametrize("pooling", sorted(POOLINGS))
@pytest.mark.parametrize("batch_norm, residual, concat_hidden", [(True, True, True), (False, False, False)])
def test_forward_and_backward(pooling, batch_norm, residual, concat_hidden):
    transform = ResidueGraph()
    batch = Batch.from_data_list([transform(make_atom_graph(residues, seed)) for seed, residues in enumerate((12, 25, 18))])
    config = GearNetConfig(
        FEATURES, CLASSES, hidden_dim=16, num_layers=2, pooling=pooling, batch_norm=batch_norm, residual=residual,
        concat_hidden=concat_hidden,
    )
    model = GearNetClassifier(config).train()
    logits = model(batch)
    assert logits.shape == (3, CLASSES) and torch.isfinite(logits).all()
    F.cross_entropy(logits, batch.y).backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)


def test_config_roundtrip():
    config = GearNetConfig(FEATURES, CLASSES, pooling="attention", edge_dropout=0.2)
    assert GearNetConfig(**asdict(config)) == config
