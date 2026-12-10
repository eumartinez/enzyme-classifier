import warnings
from dataclasses import dataclass

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Linear, Parameter
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import add_self_loops

from preprocessing.chemistry import EDGE_TYPES
from models.graph_network import EdgeEncoder

POOLINGS = {
    "mean": global_mean_pool,
    "max": global_max_pool,
    "sum": global_add_pool,
    "mean_max": lambda x, batch: torch.cat((global_mean_pool(x, batch), global_max_pool(x, batch)), dim=-1),
}


class GCNConv(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int, edge_dim: int = 0) -> None:
        super().__init__(aggr="add")
        self.lin = Linear(in_channels, out_channels, bias=False)
        self.bias = Parameter(torch.empty(out_channels))
        self.gate = Linear(edge_dim, 1) if edge_dim else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.lin.reset_parameters()
        self.bias.data.zero_()
        if self.gate is not None:
            self.gate.reset_parameters()

    def forward(self, x, edge_index, edge_attr=None):
        num_nodes = x.shape[0]
        edge_weight = x.new_ones(edge_index.shape[1]) if self.gate is None else torch.sigmoid(self.gate(edge_attr)).reshape(-1)
        edge_index, edge_weight = add_self_loops(edge_index, edge_weight, fill_value=1.0, num_nodes=num_nodes)
        row, col = edge_index
        degree = x.new_zeros(num_nodes).index_add_(0, col, edge_weight)
        inverse_sqrt = degree.pow(-0.5)
        norm = inverse_sqrt[row] * edge_weight * inverse_sqrt[col]
        return self.propagate(edge_index, x=self.lin(x), norm=norm) + self.bias

    def message(self, x_j, norm):
        return norm.reshape(-1, 1) * x_j


@dataclass(frozen=True, slots=True)
class GnnConfig:
    in_features: int
    num_classes: int
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.2
    pooling: str = "mean"
    batch_norm: bool = True
    residual: bool = True
    use_edge_weight: bool = False
    use_edge_type: bool = True
    num_edge_types: int = len(EDGE_TYPES)
    edge_dim: int = 16

    def __post_init__(self) -> None:
        if min(self.in_features, self.num_classes, self.hidden_dim, self.num_layers, self.num_edge_types, self.edge_dim) < 1:
            raise ValueError("in_features, num_classes, hidden_dim, num_layers, num_edge_types and edge_dim must be at least 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1): {self.dropout}")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {sorted(POOLINGS)}: {self.pooling}")


class GnnClassifier(nn.Module):
    config_class = GnnConfig

    def __init__(self, config: GnnConfig) -> None:
        super().__init__()
        self.config = config
        dims = [config.in_features, *[config.hidden_dim] * config.num_layers]
        edge_dim = config.edge_dim if config.use_edge_type or config.use_edge_weight else 0
        self.edge_encoder = (
            EdgeEncoder(edge_dim, config.num_edge_types, config.use_edge_type, config.use_edge_weight) if edge_dim else None
        )
        self.convs = nn.ModuleList(GCNConv(source, target, edge_dim) for source, target in zip(dims, dims[1:]))
        self.norms = nn.ModuleList(
            nn.BatchNorm1d(config.hidden_dim) if config.batch_norm else nn.Identity()
            for _ in range(config.num_layers)
        )
        pooled_dim = config.hidden_dim * (2 if config.pooling == "mean_max" else 1)
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    @staticmethod
    def suggest_params(trial) -> dict:
        return {
            "num_layers": trial.suggest_int("num_layers", 1, 4),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.6),
            "pooling": trial.suggest_categorical("pooling", sorted(POOLINGS)),
            "batch_norm": trial.suggest_categorical("batch_norm", [True, False]),
            "residual": trial.suggest_categorical("residual", [True, False]),
            "use_edge_weight": trial.suggest_categorical("use_edge_weight", [True, False]),
            "use_edge_type": trial.suggest_categorical("use_edge_type", [True, False]),
            "edge_dim": trial.suggest_categorical("edge_dim", [8, 16, 32]),
        }

    def forward(self, data):
        x = data.x
        edge_attr = None if self.edge_encoder is None else self.edge_encoder(data)
        for index, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            hidden = F.dropout(
                F.relu(norm(conv(x, data.edge_index, edge_attr))), self.config.dropout, self.training
            )
            x = hidden + x if self.config.residual and index else hidden
        return self.head(POOLINGS[self.config.pooling](x, data.batch))