import torch
from torch_geometric.data import Data

from preprocessing.vocabulary import ProteinVocabulary

NUM_NUMERIC_FEATURES = 4
C_ALPHA_COLUMN = NUM_NUMERIC_FEATURES + ProteinVocabulary.MASTER_ELEMENTS.index("C_ALPHA")

SEQUENTIAL_OFFSETS = (-2, -1, 1, 2)
NUM_RELATIONS = len(SEQUENTIAL_OFFSETS) + 2


class ResidueGraph:
    def __init__(self, radius: float = 10.0, k: int = 10, min_separation: int = 5) -> None:
        self.radius = radius
        self.k = k
        self.min_separation = min_separation
        self.name = f"residue_ca_r{radius:g}_k{k}_s{min_separation}"

    def __call__(self, data: Data) -> Data:
        residues = torch.unique(data.x[:, 0], return_inverse=True)[1]
        num_residues = int(residues.max()) + 1
        counts = torch.bincount(residues, minlength=num_residues).unsqueeze(1).to(data.x.dtype)
        x = data.x.new_zeros(num_residues, data.x.shape[1]).index_add_(0, residues, data.x) / counts
        pos = data.pos.new_zeros(num_residues, 3).index_add_(0, residues, data.pos) / counts
        alpha = data.x[:, C_ALPHA_COLUMN] > 0.5
        if alpha.any():
            pos[residues[alpha]] = data.pos[alpha]

        index = torch.arange(num_residues)
        sources, targets, types = [], [], []
        for relation, offset in enumerate(SEQUENTIAL_OFFSETS):
            source = index[max(0, -offset): num_residues - max(0, offset)]
            sources.append(source)
            targets.append(source + offset)
            types.append(torch.full_like(source, relation))

        distances = torch.cdist(pos, pos)
        distances[(index[:, None] - index[None, :]).abs() < self.min_separation] = float("inf")
        target, source = torch.nonzero(distances < self.radius, as_tuple=True)
        sources.append(source)
        targets.append(target)
        types.append(torch.full_like(source, len(SEQUENTIAL_OFFSETS)))

        nearest, neighbors = distances.topk(min(self.k, num_residues), dim=1, largest=False)
        target, column = torch.nonzero(torch.isfinite(nearest), as_tuple=True)
        sources.append(neighbors[target, column])
        targets.append(target)
        types.append(torch.full_like(target, len(SEQUENTIAL_OFFSETS) + 1))

        graph = Data(x=x, edge_index=torch.stack((torch.cat(sources), torch.cat(targets))), edge_type=torch.cat(types))
        if "y" in data:
            graph.y = data.y
        return graph
