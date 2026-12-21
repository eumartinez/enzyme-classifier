import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)

import argparse
import json
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from evaluation.figure_generator import PublicationFigureGenerator
from main import MODELS, PROCESSED_DIR, params_path
from preprocessing.chemistry import EDGE_TYPES, PHYSICOCHEMICAL_COLUMNS
from preprocessing.residue_graph import SEQUENTIAL_OFFSETS
from preprocessing.vocabulary import ProteinVocabulary
from training.trainer import DEFAULT_OUTPUT_DIR, build_configs, resolve_model

ONE_LETTER = dict(zip(ProteinVocabulary.MASTER_AMINO_ACIDS, "ARNDCQEGHILKMFPSTWYV"))
TEXT_LINE, TEXT_GAP = 6.3 * 1.3 / 72, 0.05
ELEMENT_STYLE = {
    "C": ("#BDBDBD", 6, "C"),
    "C_ALPHA": ("#333333", 13, "Cα"),
    "C_BETA": ("#8A8A8A", 8, "Cβ"),
    "N": ("#0072B2", 7, "N"),
    "O": ("#D55E00", 7, "O"),
    "S": ("#E69F00", 10, "S"),
}
EDGE_STYLE = {
    "covalent_single": ("#333333", 0.8, "-", "covalent single"),
    "covalent_double": ("#333333", 1.8, "-", "covalent double"),
    "covalent_aromatic": ("#CC79A7", 1.4, "-", "aromatic"),
    "hydrogen_bond": ("#0072B2", 1.0, "--", "hydrogen bond"),
    "salt_bridge": ("#D55E00", 1.6, "-", "salt bridge"),
    "hydrophobic": ("#009E73", 1.0, ":", "hydrophobic"),
    "proximity": ("#D9D9D9", 0.3, "-", "proximity (< 5 Å)"),
}
RELATION_STYLE = {
    "sequential ±1": ("#333333", 1.6, "-", 0.0),
    "sequential ±2": ("#8A8A8A", 1.0, "-", -0.2),
    "radius (< 10 Å)": ("#E69F00", 0.5, "-", 0.0),
    "k-NN (k = 10)": ("#56B4E9", 0.45, (0, (3, 2)), 0.12),
}
CONVOLUTIONS = {
    "gcn": "GCN, edge gate σ(wᵀe)",
    "gine": "GINE, MLP((1+ε)x + Σ ReLU(x + e))",
    "gearnet": "relational conv Σᵣ Wᵣ Σⱼ hⱼ",
}


def load_configs(in_features: int, num_classes: int) -> dict:
    configs = {}
    for key, spec in MODELS.items():
        model_class = resolve_model(spec)
        path = params_path(key)
        params = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        try:
            configs[key] = build_configs(params, in_features, num_classes, model_class)[0]
        except (TypeError, ValueError):
            configs[key] = build_configs({}, in_features, num_classes, model_class)[0]
    return configs


def project(points: np.ndarray, center: np.ndarray, axes: np.ndarray) -> np.ndarray:
    return (points - center) @ axes


def curve(start: np.ndarray, end: np.ndarray, bend: float) -> np.ndarray:
    middle = (start + end) / 2 + bend * np.array([start[1] - end[1], end[0] - start[0]])
    steps = np.linspace(0, 1, 12)[:, None]
    return (1 - steps) ** 2 * start + 2 * (1 - steps) * steps * middle + steps**2 * end


def draw_atom_graph(ax, graph, coords: np.ndarray, elements: list[str], config) -> None:
    source, target = graph.edge_index.numpy()
    keep = source < target
    source, target = source[keep], target[keep]
    types = graph.edge_type.numpy()[keep]
    distances = graph.edge_attr.numpy().ravel()[keep]
    weights = 1.0 / (1.0 + distances)
    norm = Normalize(weights.min(), weights.max())
    order = [EDGE_TYPES.index("proximity"), *[index for index in range(len(EDGE_TYPES)) if EDGE_TYPES[index] != "proximity"]]
    for edge_type in order:
        mask = types == edge_type if config.use_edge_type else np.full(len(types), edge_type == order[0])
        if not mask.any():
            continue
        color, width, style, _ = EDGE_STYLE[EDGE_TYPES[edge_type]] if config.use_edge_type else ("#9E9E9E", 0.4, "-", "")
        segments = np.stack((coords[source[mask]], coords[target[mask]]), axis=1)
        if config.use_edge_weight:
            scale = 0.4 + 1.6 * norm(weights[mask])
            colors = plt.cm.Greys(0.25 + 0.6 * norm(weights[mask])) if EDGE_TYPES[edge_type] == "proximity" or not config.use_edge_type else color
            ax.add_collection(LineCollection(segments, colors=colors, linewidths=width * scale, linestyles=style, zorder=1))
        else:
            ax.add_collection(LineCollection(segments, colors=color, linewidths=width, linestyles=style, zorder=1))
    for element, (color, size, _) in ELEMENT_STYLE.items():
        mask = np.array([name == element for name in elements])
        if mask.any():
            ax.scatter(*coords[mask].T, s=size, c=color, edgecolors="white", linewidths=0.4, zorder=3)
    if config.use_edge_weight:
        bar = ax.inset_axes((0.03, 0.9, 0.3, 0.035))
        mappable = plt.cm.ScalarMappable(Normalize(distances.min(), distances.max()), plt.cm.Greys_r)
        colorbar = plt.colorbar(mappable, cax=bar, orientation="horizontal")
        colorbar.set_label("d$_{ij}$ (Å) → w = 1/(1+d)", fontsize=5.5, labelpad=1)
        colorbar.ax.tick_params(labelsize=5, length=1.5, pad=1)
        colorbar.outline.set_linewidth(0.4)


def draw_residue_graph(ax, residue_graph, coords: np.ndarray, labels: list[str]) -> None:
    source, target = residue_graph.edge_index.numpy()
    names = list(RELATION_STYLE)
    relation = np.array([names[abs(offset) - 1] for offset in SEQUENTIAL_OFFSETS] + names[2:])[residue_graph.edge_type.numpy()]
    for name, (color, width, style, bend) in RELATION_STYLE.items():
        pairs = {tuple(sorted(pair)) for pair in zip(source[relation == name], target[relation == name])}
        segments = [curve(coords[a], coords[b], bend) for a, b in sorted(pairs)]
        ax.add_collection(LineCollection(segments, colors=color, linewidths=width, linestyles=style, zorder=2 if name in names[:2] else 1))
    ax.scatter(*coords.T, s=55, c="white", edgecolors="#333333", linewidths=0.7, zorder=3, clip_on=False)
    for (x, y), label in zip(coords, labels):
        ax.text(x, y, label, ha="center", va="center", fontsize=4.6, fontweight="bold", color="#222222", zorder=4)


def describe(config, graph, residue_graph, vocabulary) -> list[tuple[str, str]]:
    layout = f"geometry 4, element {len(vocabulary.active_elements)}, residue {len(vocabulary.active_amino_acids)}, physchem {PHYSICOCHEMICAL_COLUMNS}"
    conv = CONVOLUTIONS[getattr(config, "conv", "gcn")]
    norm = "BatchNorm" if config.batch_norm else "no norm"
    common = [
        ("Layers", f"{conv}; {config.num_layers} × {config.hidden_dim} ch, {norm}{', residual' if config.residual else ''}"),
        ("Readout", f"{config.pooling.replace('_', ' + ')} pooling → MLP → {config.num_classes} classes"),
    ]
    if getattr(config, "node_level", "atoms") == "residues":
        return [
            ("Nodes", f"{residue_graph.num_nodes} residues × {residue_graph.x.shape[1]} (mean of atom features)"),
            ("Edges", f"{residue_graph.num_edges} directed, {config.num_edge_types} relations, one Wᵣ per relation"),
            ("Distance", f"only builds edges; DropEdge p = {config.edge_dropout:.2f}"),
            *common,
        ]
    return [
        ("Nodes", f"{graph.num_nodes} atoms × {graph.x.shape[1]} ({layout})"),
        ("Edges", f"{graph.num_edges} directed, {len(EDGE_TYPES)} chemical types → embedding ({config.edge_dim})"
         if config.use_edge_type else f"{graph.num_edges} directed, untyped"),
        ("Distance", f"w = 1/(1+d) → linear ({config.edge_dim})" if config.use_edge_weight else "not used"),
        *common,
    ]


def wrapped(rows: list[tuple[str, str]]) -> list[tuple[str, list[str]]]:
    return [(label, textwrap.wrap(value, 52)) for label, value in rows]


def draw_description(ax, rows: list[tuple[str, list[str]]]) -> None:
    ax.axis("off")
    height = ax.get_position().height * ax.figure.get_figheight()
    line, gap, y = TEXT_LINE / height, TEXT_GAP / height, 1.0
    for label, lines in rows:
        ax.text(0.0, y, label, fontsize=6.3, fontweight="bold", va="top", color="#222222", transform=ax.transAxes)
        ax.text(0.17, y, "\n".join(lines), fontsize=6.3, va="top", color="#444444", linespacing=1.3, transform=ax.transAxes)
        y -= line * len(lines) + gap


def generate(pdb_id: str, output_dir: Path) -> list[Path]:
    from data.graph_dataset import GraphDataset

    dataset = GraphDataset(PROCESSED_DIR, [pdb_id])
    graph = dataset[0]
    vocabulary = ProteinVocabulary()
    configs = load_configs(dataset.num_features, dataset.num_classes)
    residue_graph = resolve_model(MODELS["gearnet"]).transform(graph)

    elements_start = 4
    amino_start = elements_start + len(vocabulary.active_elements)
    elements = [vocabulary.active_elements[i] for i in graph.x[:, elements_start:amino_start].argmax(1).tolist()]
    residues = torch.unique(graph.x[:, 0], return_inverse=True)[1]
    counts = torch.bincount(residues).unsqueeze(1).float()
    centroids = (torch.zeros(len(counts), 3).index_add_(0, residues, graph.pos) / counts).numpy()
    amino_columns = graph.x[:, amino_start:amino_start + len(vocabulary.active_amino_acids)]
    amino = torch.zeros(len(counts), amino_columns.shape[1]).index_add_(0, residues, amino_columns).argmax(1).tolist()
    labels = [ONE_LETTER[vocabulary.active_amino_acids[i]] for i in amino]

    positions = graph.pos.numpy()
    center = positions.mean(axis=0)
    axes = np.linalg.svd(positions - center, full_matrices=False)[2][:2].T
    atom_coords, residue_coords = project(positions, center, axes), project(centroids, center, axes)

    generator = PublicationFigureGenerator(output_dir)
    padding = 0.05 * np.ptp(atom_coords, axis=0)
    limits = np.stack((atom_coords.min(axis=0) - padding, atom_coords.max(axis=0) + padding), axis=1)
    width, margin, title_height = generator.single_column_in, 0.08, 0.42
    graph_height = (width - 2 * margin) * np.ptp(limits[1]) / np.ptp(limits[0])
    element_handles = [Line2D([], [], marker="o", ls="", markerfacecolor=c, markeredgecolor="white", markersize=np.sqrt(s) * 1.2, label=l)
                       for c, s, l in ELEMENT_STYLE.values()]
    edge_handles = [Line2D([], [], color=c, lw=max(w, 0.8), ls=s, label=l) for c, w, s, l in EDGE_STYLE.values()]
    residue_handles = [Line2D([], [], color=c, lw=w, ls=s, label=l) for l, (c, w, s, _) in RELATION_STYLE.items()]
    legend_style = {"fontsize": 5.8, "frameon": False, "handlelength": 1.8, "columnspacing": 0.9, "handletextpad": 0.5}
    panels = [("gnn", "GnnClassifier"), ("graph_network", "GraphNetworkClassifier"), ("gearnet", "GearNetClassifier")]
    saved = []
    with plt.rc_context(generator.STYLE):
        for index, (key, name) in enumerate(panels):
            config = configs[key]
            residue_level = key == "gearnet"
            rows = wrapped(describe(config, graph, residue_graph, vocabulary))
            legend_height = 0.34 if residue_level else 0.44
            text_height = TEXT_LINE * sum(len(lines) for _, lines in rows) + TEXT_GAP * len(rows)
            heights = (graph_height, legend_height, text_height)
            fig_height = title_height + sum(heights) + 0.12
            fig = plt.figure(figsize=(width, fig_height))
            grid = fig.add_gridspec(3, 1, height_ratios=heights, hspace=0.0, left=margin / width, right=1 - margin / width,
                                    top=1 - title_height / fig_height, bottom=0.08 / fig_height)
            ax = fig.add_subplot(grid[0])
            if residue_level:
                draw_residue_graph(ax, residue_graph, residue_coords, labels)
                subtitle = f"residue graph · relational edges · {residue_graph.num_nodes} residues"
            else:
                draw_atom_graph(ax, graph, atom_coords, elements, config)
                subtitle = f"atom graph · {'typed + distance' if config.use_edge_weight else 'typed'} edges · {graph.num_nodes} atoms"
            ax.set_title(f"({'abc'[index]}) {name}\n{subtitle} · PDB {pdb_id.upper()}", fontsize=7.5, fontweight="bold", pad=4)
            ax.set(xlim=limits[0], ylim=limits[1], aspect="equal", xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#D9D9D9")
            legend = fig.add_subplot(grid[1])
            legend.axis("off")
            if residue_level:
                legend.legend(handles=residue_handles, loc="center", ncol=2, **legend_style)
            else:
                legend.add_artist(legend.legend(handles=element_handles, loc="upper center", ncol=6, **legend_style))
                legend.legend(handles=edge_handles, loc="lower center", ncol=4, **legend_style)
            draw_description(fig.add_subplot(grid[2]), rows)
            saved += generator._save(fig, f"graph_{key}_{pdb_id}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Graph representation figure for each model")
    parser.add_argument("--pdb-id", default="2a7u")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR / "figures"))
    args = parser.parse_args()
    generate(args.pdb_id, Path(args.output_dir))


if __name__ == "__main__":
    main()
