import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from models.graph_network import CONVOLUTIONS, POOLINGS, GraphNetworkClassifier, GraphNetworkConfig
from preprocessing.chemistry import EDGE_TYPES

FEATURES, CLASSES = 35, 4


def make_graph(nodes: int, seed: int) -> Data:
    generator = torch.Generator().manual_seed(seed)
    edges = nodes * 4
    return Data(
        x=torch.randn(nodes, FEATURES, generator=generator),
        edge_index=torch.randint(0, nodes, (2, edges), generator=generator),
        edge_attr=torch.rand(edges, 1, generator=generator) * 5.0,
        edge_type=torch.randint(0, len(EDGE_TYPES), (edges,), generator=generator),
        y=torch.tensor([seed % CLASSES]),
    )


def make_batch() -> Batch:
    return Batch.from_data_list([make_graph(nodes, seed) for seed, nodes in enumerate((9, 14, 11))])


@pytest.mark.parametrize(
    "conv, pooling, use_edge_type, use_edge_weight, batch_norm, residual",
    list(itertools.product(sorted(CONVOLUTIONS), sorted(POOLINGS), (True, False), (True, False), (True, False), (True, False))),
)
def test_forward_and_backward(conv, pooling, use_edge_type, use_edge_weight, batch_norm, residual):
    config = GraphNetworkConfig(
        FEATURES, CLASSES, hidden_dim=16, num_layers=2, conv=conv, pooling=pooling, use_edge_type=use_edge_type,
        use_edge_weight=use_edge_weight, batch_norm=batch_norm, residual=residual, edge_dim=8,
    )
    batch = make_batch()
    model = GraphNetworkClassifier(config).train()
    logits = model(batch)
    assert logits.shape == (3, CLASSES) and torch.isfinite(logits).all()
    F.cross_entropy(logits, batch.y).backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize("conv", sorted(CONVOLUTIONS))
@pytest.mark.parametrize("pooling", sorted(POOLINGS))
def test_node_permutation_invariance(conv, pooling):
    model = GraphNetworkClassifier(GraphNetworkConfig(FEATURES, CLASSES, hidden_dim=16, conv=conv, pooling=pooling)).eval()
    graph = make_graph(12, 5)
    permutation = torch.randperm(graph.num_nodes, generator=torch.Generator().manual_seed(1))
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(graph.num_nodes)
    shuffled = Data(
        x=graph.x[permutation], edge_index=inverse[graph.edge_index], edge_attr=graph.edge_attr, edge_type=graph.edge_type
    )
    with torch.no_grad():
        original = model(Batch.from_data_list([graph]))
        permuted = model(Batch.from_data_list([shuffled]))
    assert torch.allclose(original, permuted, atol=1e-4)


def test_config_roundtrip_matches_checkpoint_format():
    from dataclasses import asdict

    config = GraphNetworkConfig(FEATURES, CLASSES, conv="gine", pooling="attention")
    assert GraphNetworkConfig(**asdict(config)) == config


@pytest.mark.parametrize("use_edge_type, use_edge_weight", list(itertools.product((True, False), repeat=2)))
def test_gcn_classifier_with_edge_features(use_edge_type, use_edge_weight):
    from models.gnn import GnnClassifier, GnnConfig

    config = GnnConfig(FEATURES, CLASSES, hidden_dim=16, num_layers=2, use_edge_type=use_edge_type, use_edge_weight=use_edge_weight)
    batch = make_batch()
    model = GnnClassifier(config).train()
    logits = model(batch)
    assert logits.shape == (3, CLASSES) and torch.isfinite(logits).all()
    F.cross_entropy(logits, batch.y).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)