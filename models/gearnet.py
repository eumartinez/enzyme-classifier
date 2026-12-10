import warnings
from dataclasses import dataclass
from typing import ClassVar

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import torch
import torch.nn.functional as F
from torch import nn

from models.graph_network import POOLINGS, Readout
from preprocessing.residue_graph import NUM_RELATIONS, ResidueGraph


class RelationalConv(nn.Module):
    def __init__(self, hidden_dim: int, num_relations: int) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.relations = nn.Linear(num_relations * hidden_dim, hidden_dim)
        self.self_loop = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, edge_index, edge_type):
        source, target = edge_index
        messages = x.new_zeros(x.shape[0] * self.num_relations, x.shape[1])
        messages.index_add_(0, target * self.num_relations + edge_type, x[source])
        return self.relations(messages.view(x.shape[0], -1)) + self.self_loop(x)


@dataclass(frozen=True, slots=True)
class GearNetConfig:
    in_features: int
    num_classes: int
    hidden_dim: int = 128
    num_layers: int = 4
    dropout: float = 0.3
    edge_dropout: float = 0.1
    pooling: str = "mean_max"
    batch_norm: bool = True
    residual: bool = True
    concat_hidden: bool = False
    conv: ClassVar[str] = "gearnet"
    node_level: ClassVar[str] = "residues"
    num_edge_types: ClassVar[int] = NUM_RELATIONS
    use_edge_type: ClassVar[bool] = True
    use_edge_weight: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if min(self.in_features, self.num_classes, self.hidden_dim, self.num_layers) < 1:
            raise ValueError("in_features, num_classes, hidden_dim and num_layers must be at least 1")
        if not (0.0 <= self.dropout < 1.0 and 0.0 <= self.edge_dropout < 1.0):
            raise ValueError(f"dropout and edge_dropout must be in [0, 1): {self.dropout}, {self.edge_dropout}")
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {sorted(POOLINGS)}: {self.pooling}")


class GearNetClassifier(nn.Module):
    config_class = GearNetConfig
    transform = ResidueGraph()

    def __init__(self, config: GearNetConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.Linear(config.in_features, config.hidden_dim)
        self.convs = nn.ModuleList(RelationalConv(config.hidden_dim, NUM_RELATIONS) for _ in range(config.num_layers))
        self.norms = nn.ModuleList(
            nn.BatchNorm1d(config.hidden_dim) if config.batch_norm else nn.Identity() for _ in range(config.num_layers)
        )
        readout_dim = config.hidden_dim * (config.num_layers if config.concat_hidden else 1)
        self.readout = Readout(config.pooling, readout_dim)
        self.head = nn.Sequential(
            nn.Linear(self.readout.output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    @staticmethod
    def suggest_params(trial) -> dict:
        return {
            "num_layers": trial.suggest_int("num_layers", 2, 6),
            "hidden_dim": trial.suggest_categorical("hidden_dim", [64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.6),
            "edge_dropout": trial.suggest_float("edge_dropout", 0.0, 0.3),
            "pooling": trial.suggest_categorical("pooling", sorted(POOLINGS)),
            "residual": trial.suggest_categorical("residual", [True, False]),
            "concat_hidden": trial.suggest_categorical("concat_hidden", [True, False]),
        }

    def forward(self, data):
        edge_index, edge_type = data.edge_index, data.edge_type
        if self.training and self.config.edge_dropout:
            keep = torch.rand(edge_type.shape[0], device=edge_type.device) >= self.config.edge_dropout
            edge_index, edge_type = edge_index[:, keep], edge_type[keep]
        x = self.encoder(data.x)
        layers = []
        for conv, norm in zip(self.convs, self.norms):
            hidden = F.dropout(F.relu(norm(conv(x, edge_index, edge_type))), self.config.dropout, self.training)
            x = hidden + x if self.config.residual else hidden
            layers.append(x)
        x = torch.cat(layers, dim=-1) if self.config.concat_hidden else x
        return self.head(self.readout(x, data.batch))
