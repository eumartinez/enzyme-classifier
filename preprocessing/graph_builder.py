import warnings

warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from preprocessing.chemistry import HYBRIDIZATIONS, HYDROGEN_SCALE, annotate
from preprocessing.pdb_parser import ProteinAtoms
from preprocessing.vocabulary import ProteinVocabulary


class GraphBuilder:
    SCHEMA = 2

    def __init__(self, cutoff: float = 5.0, vocabulary: ProteinVocabulary | None = None) -> None:
        self.cutoff = cutoff
        self.vocabulary = vocabulary or ProteinVocabulary()

    def build(self, atoms: ProteinAtoms, target: int | None = None) -> Data:
        residue_names = np.asarray(atoms.residue_names)
        chemistry = annotate(residue_names, np.asarray(atoms.atom_names), atoms.residue_numbers, atoms.coordinates)
        valid = np.flatnonzero(chemistry.valid)
        selected = np.flatnonzero(
            np.isin(np.asarray(atoms.elements)[valid], self.vocabulary.active_elements)
            & np.isin(residue_names[valid], self.vocabulary.active_amino_acids)
        )
        if not len(selected):
            raise ValueError("No atoms match the vocabulary")
        kept = valid[selected]
        positions = atoms.coordinates[kept]
        elements = np.asarray(atoms.elements)[kept]
        residue_names = residue_names[kept]
        num_nodes = len(positions)

        pairs = cKDTree(positions).query_pairs(self.cutoff, output_type="ndarray")
        source = np.concatenate((pairs[:, 0], pairs[:, 1]))
        destination = np.concatenate((pairs[:, 1], pairs[:, 0]))
        distances = np.linalg.norm(positions[source] - positions[destination], axis=1)
        pair_types = chemistry.edge_types(
            selected[pairs[:, 0]], selected[pairs[:, 1]], distances[: len(pairs)]
        )

        degrees = np.bincount(source, minlength=num_nodes)
        mean_distances = np.bincount(source, weights=distances, minlength=num_nodes) / np.maximum(degrees, 1)
        centroid_distances = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
        residue_ranks = np.unique(atoms.residue_numbers[kept], return_inverse=True)[1].ravel()

        numeric_features = np.column_stack((
            residue_ranks / max(residue_ranks.max(), 1),
            centroid_distances / max(centroid_distances.max(), 1e-6),
            degrees / max(degrees.max(), 1),
            mean_distances / self.cutoff,
        ))
        physicochemical_features = np.column_stack((
            chemistry.charge[selected],
            np.eye(len(HYBRIDIZATIONS))[chemistry.hybridization[selected]],
            chemistry.aromatic[selected],
            chemistry.hydrogens[selected] / HYDROGEN_SCALE,
        ))
        features = np.hstack((
            numeric_features,
            self.vocabulary.encode_elements(elements),
            self.vocabulary.encode_amino_acids(residue_names),
            physicochemical_features,
        ))

        graph = Data(
            x=torch.from_numpy(features.astype(np.float32)),
            edge_index=torch.from_numpy(np.stack((source, destination)).astype(np.int64)),
            edge_attr=torch.from_numpy(distances.astype(np.float32).reshape(-1, 1)),
            edge_type=torch.from_numpy(np.concatenate((pair_types, pair_types)).astype(np.int64)),
            pos=torch.from_numpy(np.ascontiguousarray(positions, dtype=np.float32)),
        )
        if target is not None:
            graph.y = torch.tensor([target], dtype=torch.long)
        return graph