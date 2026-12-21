import sys
import tempfile
import time
from pathlib import Path

import streamlit as st
from streamlit.runtime import exists as streamlit_is_running

from inference import (
    CLASS_LABELS, CLASS_NAMES, CUTOFF, KNOWN_LABELS, ROOT, build_atom_graph, get_model, is_non_enzyme,
    list_saved_models, model_input, predict, resolve_pdb,
)
from visualization import atom_graph_figure, residue_graph_figure

METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1 macro",
                 "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
EXAMPLE_IDS = ("1a0c", "1agn", "11as", "12ca", "1aco")
NON_ENZYME_NOTE = "the model considers this protein **not** to be an enzyme"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "enzyme_classifier" / "uploads"
INTRO = ("Upload a `.pdb` structure (or enter a PDB ID), choose a trained model and get the predicted "
         "class together with the graph the model receives. Besides the seven EC classes the model has "
         "a **Non-enzymes** class, so a protein without catalytic activity is not forced into an EC class.")


def describe_model(name):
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


def store_upload(upload):
    if upload is None:
        return None
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / upload.name
    path.write_bytes(upload.getvalue())
    return str(path)


def classify(model_name, pdb_file, pdb_id):
    models = list_saved_models()
    if not model_name or model_name not in models:
        raise ValueError("Select a saved model.")
    pdb_path, protein_id = resolve_pdb(pdb_file, pdb_id)
    started = time.perf_counter()
    atom_graph = build_atom_graph(pdb_path)
    saved = models[model_name]
    model = get_model(saved)
    graph = model_input(model, atom_graph)
    probabilities = predict(model, graph)
    elapsed = time.perf_counter() - started

    if len(probabilities) != len(CLASS_LABELS):
        raise ValueError(f"'{model_name}' predicts {len(probabilities)} classes but the dataset defines "
                         f"{len(CLASS_LABELS)} ({', '.join(CLASS_LABELS)}). Retrain it on the current dataset.")

    best = int(probabilities.argmax())
    summary = [
        f"### {protein_id.upper()} → {CLASS_LABELS[best]} ({probabilities[best]:.1%})",
        *([f"⚠️ {NON_ENZYME_NOTE}: no EC class is assigned to it."]
          if is_non_enzyme(best, CLASS_NAMES[best]) else []),
        f"Atom graph: **{atom_graph.num_nodes:,}** nodes, **{atom_graph.num_edges:,}** directed edges "
        f"(cutoff {CUTOFF:g} Å)",
    ]
    if graph is not atom_graph:
        summary.append(f"Residue graph used by the model: **{graph.num_nodes:,}** nodes, "
                       f"**{graph.num_edges:,}** edges")
    if protein_id in KNOWN_LABELS:
        true = KNOWN_LABELS[protein_id]
        mark = "✅" if true == best else "❌"
        summary.append(f"{mark} True class in the dataset: {CLASS_LABELS[true]} "
                       "(this protein may have been in the training set)")
    summary.append(f"Time: {elapsed:.1f} s")

    title = f"PDB {protein_id.upper()} · input graph of {model_name}"
    if saved.node_level == "residues" and graph is not atom_graph:
        figure = residue_graph_figure(atom_graph, graph, title)
    else:
        figure = atom_graph_figure(atom_graph, title)
    probability_map = {label: float(p) for label, p in zip(CLASS_LABELS, probabilities)}
    return probability_map, "\n\n".join(summary), figure


def render_probabilities(probabilities):
    st.caption("Probability per class")
    for label, value in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        st.progress(min(max(value, 0.0), 1.0), text=f"{label} — {value:.1%}")


def main():
    st.set_page_config(page_title="Enzyme classifier (EC)", page_icon="🧬", layout="wide")
    st.title("Enzyme classifier by EC class")
    st.markdown(INTRO)

    if "result" not in st.session_state:
        st.session_state.result = None
    if "pdb_id" not in st.session_state:
        st.session_state.pdb_id = ""

    models = list_saved_models()
    choices = list(models)

    left, right = st.columns([1, 2], gap="large")
    with left:
        selector, refresh = st.columns([4, 1], vertical_alignment="bottom")
        with selector:
            model_name = st.selectbox("Saved model", choices,
                                      index=0 if choices else None,
                                      placeholder="No saved models")
        with refresh:
            if st.button("↻", help="Reload the list of saved models", width="stretch"):
                st.rerun()
        st.markdown(describe_model(model_name))
        upload = st.file_uploader("PDB file", type=["pdb"])
        st.text_input("… or PDB ID (downloaded from RCSB)", key="pdb_id", placeholder="e.g. 1a0c")
        run = st.button("Classify", type="primary", width="stretch")

        examples = [pdb_id for pdb_id in EXAMPLE_IDS if (ROOT / "dataset" / f"{pdb_id}.pdb").is_file()]
        if examples:
            st.caption("Dataset examples")
            for column, pdb_id in zip(st.columns(len(examples)), examples):
                with column:
                    if st.button(pdb_id.upper(), width="stretch"):
                        st.session_state.pdb_id = pdb_id
                        st.rerun()

    if run:
        try:
            with st.spinner("Building the graph and running the model…"):
                st.session_state.result = classify(model_name, store_upload(upload),
                                                   st.session_state.pdb_id)
        except Exception as error:
            st.session_state.result = None
            st.error(f"{type(error).__name__}: {error}")

    result = st.session_state.result
    with right:
        if result is not None:
            probabilities, summary, _ = result
            render_probabilities(probabilities)
            st.markdown(summary)

    if result is not None:
        st.plotly_chart(result[2], width="stretch", height=700)


def run_through_streamlit():
    from streamlit.web import cli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    sys.exit(cli.main())


if __name__ == "__main__":
    if streamlit_is_running():
        main()
    else:
        run_through_streamlit()
