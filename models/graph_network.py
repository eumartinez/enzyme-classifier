import warnings
from dataclasses import dataclass

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import add_self_loops, softmax

from preprocessing.chemistry import EDGE_TYPES

POOLERS = {"mean": global_mean_pool, "max": global_max_pool, "sum": global_add_pool}
POOLINGS = (*POOLERS, "mean_max", "attention")


class EdgeEncoder(nn.Module):
    def __init__(self, edge_dim: int, num_edge_types: int, use_type: bool, use_distance: bool) -> None:
        super().__init__()
        self.type_embedding = nn.Embedding(num_edge_types, edge_dim) if use_type else None
        self.distance = nn.Linear(1, edge_dim) if use_distance else None

    def forward(self, data):
        encoded = None
        if self.type_embedding is not None:
            encoded = self.type_embedding(data.edge_type)
        if self.distance is not None:
            distance = self.distance(1.0 / (1.0 + data.edge_attr.reshape(-1, 1)))
            encoded = distance if encoded is None else encoded + distance
        return encoded


class GcnLayer(MessagePassing):
    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__(aggr="add")
        self.lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gate = nn.Linear(edge_dim, 1) if edge_dim else None
        self.bias = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.shape[0]
        weight = x.new_ones(edge_index.shape[1]) if self.gate is None else torch.sigmoid(self.gate(edge_attr)).reshape(-1)
        edge_index, weight = add_self_loops(edge_index, weight, fill_value=1.0, num_nodes=num_nodes)
        row, col = edge_index
        inverse_sqrt = x.new_zeros(num_nodes).index_add_(0, col, weight).pow(-0.5)
        norm = inverse_sqrt[row] * weight * inverse_sqrt[col]
        return self.propagate(edge_index, x=self.lin(x), norm=norm) + self.bias

    def message(self, x_j, norm):
        return norm.reshape(-1, 1) * x_j


class GineLayer(MessagePassing):
    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__(aggr="mean")
        self.edge_projection = nn.Linear(edge_dim, hidden_dim) if edge_dim else None
        self.epsilon = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self, x, edge_index, edge_attr):
        edge = None if self.edge_projection is None else self.edge_projection(edge_attr)
        return self.mlp((1.0 + self.epsilon) * x + self.propagate(edge_index, x=x, edge=edge))

    def message(self, x_j, edge):
        return F.relu(x_j if edge is None else x_j + edge)


CONVOLUTIONS = {"gcn": GcnLayer, "gine": GineLayer}


class MessagePassingBlock(nn.Module):
    def __init__(self, conv: str, hidden_dim: int, edge_dim: int, dropout: float, batch_norm: bool, residual: bool) -> None:
        super().__init__()
        self.conv = CONVOLUTIONS[conv](hidden_dim, edge_dim)
        self.norm = nn.BatchNorm1d(hidden_dim) if batch_norm else nn.Identity()
        self.dropout = dropout
        self.residual = residual

    def forward(self, x, edge_index, edge_attr):
        hidden = F.dropout(F.relu(self.norm(self.conv(x, edge_index, edge_attr))), self.dropout, self.training)
        return hidden + x if self.residual else hidden


class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden_dim, 1)

    def forward(self, x, batch):
        weight = softmax(self.gate(x).reshape(-1), batch)
        return global_add_pool(x * weight.reshape(-1, 1), batch)


class Readout(nn.Module):
    def __init__(self, pooling: str, hidden_dim: int) -> None:
        super().__init__()
        self.pooling = pooling
        self.attention = AttentionPooling(hidden_dim) if pooling == "attention" else None
        self.output_dim = hidden_dim * (2 if pooling == "mean_max" else 1)

    def forward(self, x, batch):
        if self.attention is not None:
            return self.attention(x, batch)
        if self.pooling == "mean_max":
            return torch.cat((global_mean_pool(x, batch), global_max_pool(x, batch)), dim=-1)
        return POOLERS[self.pooling](x, batch)


@dataclass(frozen=True, slots=True)
class GraphNetworkConfig:
    in_features: int
    num_classes: int
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.3
    conv: str = "gcn"
    pooling: str = "mean_max"
    batch_norm: bool = True
    residual: bool = True
    use_edge_type: bool = True
    use_edge_weight: bool = True
    edge_dim: int = 16
    num_edge_types: int = len(EDGE_TYPES)

    def __post_init__(self) -> None:
        if min(self.in_features, self.num_classes, self.hidden_dim, self.num_layers, self.edge_dim, self.num_edge_types) < 1:
            raise ValueError("in_features, num_classes, hidden_dim, num_layers, edge_dim and num_edge_types must be at least 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1): {self.dropout}")
        if self.conv not in CONVOLUTIONS:
            raise ValueError(f"conv must be one of {sorted(CONVOLUTIONS)}: {self.conv}")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {sorted(POOLINGS)}: {self.pooling}")


class GraphNetworkClassifier(nn.Module):
    config_class = GraphNetworkConfig

    def __init__(self, config: GraphNetworkConfig) -> None:
        super().__init__()
        self.config = config
        edge_dim = config.edge_dim if config.use_edge_type or config.use_edge_weight else 0
        self.encoder = nn.Linear(config.in_features, config.hidden_dim)
        self.edge_encoder = (
            EdgeEncoder(edge_dim, config.num_edge_types, config.use_edge_type, config.use_edge_weight) if edge_dim else None
        )
        self.blocks = nn.ModuleList(
            MessagePassingBlock(config.conv, config.hidden_dim, edge_dim, config.dropout, config.batch_norm, config.residual)
            for _ in range(config.num_layers)
        )
        self.readout = Readout(config.pooling, config.hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(self.readout.output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    @staticmethod
    def suggest_params(trial) -> dict:
        return {
            "num_layers": trial.suggest_int("num_layers", 1, 4),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.6),
            "conv": trial.suggest_categorical("conv", sorted(CONVOLUTIONS)),
            "pooling": trial.suggest_categorical("pooling", sorted(POOLINGS)),
            "batch_norm": trial.suggest_categorical("batch_norm", [True, False]),
            "residual": trial.suggest_categorical("residual", [True, False]),
            "use_edge_type": trial.suggest_categorical("use_edge_type", [True, False]),
            "use_edge_weight": trial.suggest_categorical("use_edge_weight", [True, False]),
            "edge_dim": trial.suggest_categorical("edge_dim", [8, 16, 32]),
        }

    def forward(self, data):
        x = self.encoder(data.x)
        edge_attr = None if self.edge_encoder is None else self.edge_encoder(data)
        for block in self.blocks:
            x = block(x, data.edge_index, edge_attr)
        return self.head(self.readout(x, data.batch))