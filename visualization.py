import numpy as np
import plotly.graph_objects as go
import torch
from torch_geometric.data import Data

from preprocessing.chemistry import EDGE_TYPES
from preprocessing.residue_graph import SEQUENTIAL_OFFSETS
from preprocessing.vocabulary import ProteinVocabulary

VOCABULARY = ProteinVocabulary()
ELEMENTS_START = 4
AMINO_START = ELEMENTS_START + len(VOCABULARY.active_elements)
ONE_LETTER = dict(zip(ProteinVocabulary.MASTER_AMINO_ACIDS, "ARNDCQEGHILKMFPSTWYV"))

ELEMENT_STYLE = {
    "C": ("#BDBDBD", 3, "C"),
    "C_ALPHA": ("#333333", 5, "Cα"),
    "C_BETA": ("#8A8A8A", 4, "Cβ"),
    "N": ("#0072B2", 4, "N"),
    "O": ("#D55E00", 4, "O"),
    "S": ("#E69F00", 6, "S"),
}
EDGE_STYLE = {
    "covalent_single": ("#333333", 2, "single covalent bond"),
    "covalent_double": ("#000000", 4, "double covalent bond"),
    "covalent_aromatic": ("#CC79A7", 3, "aromatic bond"),
    "hydrogen_bond": ("#0072B2", 2, "hydrogen bond"),
    "salt_bridge": ("#D55E00", 3, "salt bridge"),
    "hydrophobic": ("#009E73", 2, "hydrophobic interaction"),
    "proximity": ("#D9D9D9", 1, "proximity (< cutoff)"),
}
RELATION_STYLE = (
    ("sequential ±1", "#333333", 4),
    ("sequential ±2", "#8A8A8A", 2),
    ("radius (< 10 Å)", "#E69F00", 1),
    ("k-NN (k = 10)", "#56B4E9", 1),
)


def _coords(points: np.ndarray) -> tuple[list, list, list]:
    rounded = np.round(points.astype(np.float64), 3)
    return tuple([None if np.isnan(v) else v for v in rounded[:, axis].tolist()] for axis in range(3))


def _edge_trace(positions: np.ndarray, source: np.ndarray, target: np.ndarray, name: str, color: str,
                width: float, visible: bool | str = True) -> go.Scatter3d:
    segments = np.full((len(source) * 3, 3), np.nan)
    segments[0::3], segments[1::3] = positions[source], positions[target]
    x, y, z = _coords(segments)
    return go.Scatter3d(
        x=x, y=y, z=z, mode="lines", name=f"{name} ({len(source)})",
        line=dict(color=color, width=width), hoverinfo="skip", visible=visible,
    )


def _undirected(edge_index: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source, target = edge_index.numpy()
    keep = source < target
    return source, target, keep


def _layout(title: str) -> go.Layout:
    axis = dict(showbackground=False, showticklabels=False, title="", showgrid=False, zeroline=False)
    return go.Layout(
        title=dict(text=title, font=dict(size=14)),
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data"),
        legend=dict(itemsizing="constant", font=dict(size=11),
                    title=dict(text="click to show or hide")),
        margin=dict(l=0, r=0, t=50, b=0),
        height=650,
    )


def residue_info(atom_graph: Data) -> tuple[torch.Tensor, np.ndarray, list[str]]:
    residues = torch.unique(atom_graph.x[:, 0], return_inverse=True)[1]
    counts = torch.bincount(residues).unsqueeze(1).float()
    centroids = torch.zeros(len(counts), 3).index_add_(0, residues, atom_graph.pos) / counts
    amino_columns = atom_graph.x[:, AMINO_START:AMINO_START + len(VOCABULARY.active_amino_acids)]
    amino = torch.zeros(len(counts), amino_columns.shape[1]).index_add_(0, residues, amino_columns).argmax(1)
    return residues, centroids.numpy(), [VOCABULARY.active_amino_acids[i] for i in amino.tolist()]


def atom_graph_figure(graph: Data, title: str) -> go.Figure:
    positions = graph.pos.numpy()
    source, target, keep = _undirected(graph.edge_index)
    types = graph.edge_type.numpy()
    residues, _, amino = residue_info(graph)
    elements = np.array([VOCABULARY.active_elements[i] for i in
                         graph.x[:, ELEMENTS_START:AMINO_START].argmax(1).tolist()])

    traces = []
    for index, edge_type in enumerate(EDGE_TYPES):
        mask = keep & (types == index)
        if mask.any():
            color, width, label = EDGE_STYLE[edge_type]
            visible = "legendonly" if edge_type == "proximity" else True
            traces.append(_edge_trace(positions, source[mask], target[mask], label, color, width, visible))
    for element, (color, size, label) in ELEMENT_STYLE.items():
        mask = elements == element
        if mask.any():
            residue_ids = residues.numpy()[mask]
            hover = [f"{label} · {amino[r]} {r + 1}" for r in residue_ids]
            traces.append(go.Scatter3d(
                **dict(zip("xyz", _coords(positions[mask]))), mode="markers",
                name=f"atom {label} ({mask.sum()})", marker=dict(size=size, color=color, line=dict(width=0)),
                text=hover, hoverinfo="text",
            ))
    return go.Figure(traces, _layout(title))


def residue_graph_figure(atom_graph: Data, residue_graph: Data, title: str) -> go.Figure:
    _, centroids, amino = residue_info(atom_graph)
    source, target = residue_graph.edge_index.numpy()
    types = residue_graph.edge_type.numpy()
    relation = np.array([abs(offset) - 1 for offset in SEQUENTIAL_OFFSETS] + [2, 3])[types]

    traces = []
    for index, (label, color, width) in enumerate(RELATION_STYLE):
        mask = relation == index
        pairs = np.unique(np.sort(np.stack((source[mask], target[mask]), axis=1), axis=1), axis=0)
        if len(pairs):
            traces.append(_edge_trace(centroids, pairs[:, 0], pairs[:, 1], label, color, width))
    hover = [f"{name} {index + 1} ({ONE_LETTER.get(name, '?')})" for index, name in enumerate(amino)]
    traces.append(go.Scatter3d(
        **dict(zip("xyz", _coords(centroids))), mode="markers+text",
        name=f"residues ({len(centroids)})", text=[ONE_LETTER.get(name, "?") for name in amino],
        textfont=dict(size=8), hovertext=hover, hoverinfo="text",
        marker=dict(size=6, color="white", line=dict(color="#333333", width=1)),
    ))
    return go.Figure(traces, _layout(title))
