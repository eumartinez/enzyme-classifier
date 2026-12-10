import html
import time
from pathlib import Path

import gradio as gr
import plotly

from inference import (
    CLASS_NAMES, CUTOFF, KNOWN_LABELS, ROOT, build_atom_graph, get_model, list_saved_models, model_input, predict,
    resolve_pdb,
)
from visualization import atom_graph_figure, residue_graph_figure

METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1 macro",
                 "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
EXAMPLE_IDS = ("1a0c", "1agn", "11as", "12ca", "1aco")
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
gr.set_static_paths([PLOTLY_JS.parent])


REDRAW_SCENE = """
const plot = document.getElementById('{plot_id}');
const redraw = () => {
    const eye = plot._fullLayout && plot._fullLayout.scene.camera.eye;
    if (eye) Plotly.relayout(plot, {'scene.camera.eye': {x: eye.x, y: eye.y, z: eye.z}});
};
new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) setTimeout(redraw, 150);
}, {threshold: 0.25}).observe(plot);
plot.addEventListener('mouseenter', redraw, {once: true});
"""


def figure_html(figure) -> str:
    page = figure.to_html(include_plotlyjs=f"/gradio_api/file={PLOTLY_JS.as_posix()}", full_html=True,
                          config={"responsive": True, "displaylogo": False}, post_script=REDRAW_SCENE)
    return (f'<iframe srcdoc="{html.escape(page, quote=True)}" '
            'style="width:100%; height:700px; border:0;"></iframe>')


def model_choices() -> list[str]:
    return list(list_saved_models())


def describe_model(name: str | None) -> str:
    models = list_saved_models()
    if not name or name not in models:
        return "No saved models in `saved_models/`. Train one with `python main.py --models gearnet`."
    saved = models[name]
    config = saved.config
    lines = [
        f"**Architecture:** `{saved.spec}`",
        f"**Input graph:** {'residues' if saved.node_level == 'residues' else 'atoms'}",
        f"**Layers:** {config.get('num_layers', '?')} × {config.get('hidden_dim', '?')} · "
        f"pooling `{config.get('pooling', '?')}`",
    ]
    if saved.test_metrics:
        metrics = " · ".join(f"{label} {saved.test_metrics[key]:.3f}"
                             for key, label in METRIC_LABELS.items() if key in saved.test_metrics)
        lines.append(f"**Test:** {metrics}")
    return "\n\n".join(lines)


def refresh_models(current: str | None):
    choices = model_choices()
    value = current if current in choices else (choices[0] if choices else None)
    return gr.update(choices=choices, value=value), describe_model(value)


def classify(model_name: str | None, pdb_file: str | None, pdb_id: str | None):
    models = list_saved_models()
    if not model_name or model_name not in models:
        raise gr.Error("Select a saved model.")
    try:
        pdb_path, protein_id = resolve_pdb(pdb_file, pdb_id)
        started = time.perf_counter()
        atom_graph = build_atom_graph(pdb_path)
        saved = models[model_name]
        model = get_model(saved)
        graph = model_input(model, atom_graph)
        probabilities = predict(model, graph)
        elapsed = time.perf_counter() - started
    except gr.Error:
        raise
    except Exception as error:
        raise gr.Error(f"{type(error).__name__}: {error}") from error

    label = {f"EC {index + 1} · {name}": float(p) for index, (name, p) in enumerate(zip(CLASS_NAMES, probabilities))}
    best = int(probabilities.argmax())
    summary = [
        f"### {protein_id.upper()} → EC {best + 1} · {CLASS_NAMES[best]} ({probabilities[best]:.1%})",
        f"Atom graph: **{atom_graph.num_nodes:,}** nodes, **{atom_graph.num_edges:,}** directed edges "
        f"(cutoff {CUTOFF:g} Å)",
    ]
    if graph is not atom_graph:
        summary.append(f"Residue graph used by the model: **{graph.num_nodes:,}** nodes, "
                       f"**{graph.num_edges:,}** edges")
    if protein_id in KNOWN_LABELS:
        true = KNOWN_LABELS[protein_id]
        mark = "✅" if true == best else "❌"
        summary.append(f"{mark} True class in the dataset: EC {true + 1} · {CLASS_NAMES[true]} "
                       "(this protein may have been in the training set)")
    summary.append(f"Time: {elapsed:.1f} s")

    title = f"PDB {protein_id.upper()} · input graph of {model_name}"
    if saved.node_level == "residues" and graph is not atom_graph:
        figure = residue_graph_figure(atom_graph, graph, title)
    else:
        figure = atom_graph_figure(atom_graph, title)
    return label, "\n\n".join(summary), figure_html(figure)


def build_app() -> gr.Blocks:
    choices = model_choices()
    initial = choices[0] if choices else None
    examples = [[str(ROOT / "dataset" / f"{pdb_id}.pdb")] for pdb_id in EXAMPLE_IDS
                if (ROOT / "dataset" / f"{pdb_id}.pdb").is_file()]

    with gr.Blocks(title="Enzyme classifier (EC)") as app:
        gr.Markdown("# Enzyme classifier by EC class\n"
                    "Upload a `.pdb` structure (or enter a PDB ID), choose a trained model and "
                    "get the predicted EC class together with the graph the model receives.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with gr.Row():
                    model = gr.Dropdown(choices, value=initial, label="Saved model", scale=4)
                    refresh = gr.Button("↻", scale=1, min_width=40)
                model_info = gr.Markdown(describe_model(initial))
                pdb_file = gr.File(label="PDB file", file_types=[".pdb"], type="filepath")
                pdb_id = gr.Textbox(label="… or PDB ID (downloaded from RCSB)", placeholder="e.g. 1a0c")
                run = gr.Button("Classify", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=[pdb_file], label="Dataset examples")
            with gr.Column(scale=2):
                prediction = gr.Label(num_top_classes=len(CLASS_NAMES), label="Probability per class")
                summary = gr.Markdown()
        graph_plot = gr.HTML(label="Protein graph", show_label=True)

        model.change(describe_model, model, model_info)
        refresh.click(refresh_models, model, [model, model_info])
        run.click(classify, [model, pdb_file, pdb_id], [prediction, summary, graph_plot])
        pdb_id.submit(classify, [model, pdb_file, pdb_id], [prediction, summary, graph_plot])
    return app


if __name__ == "__main__":
    build_app().launch(inbrowser=True)
