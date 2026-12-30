"""
FedShield - frontend/conventional_ml.py   (Page 4: Random Forest baseline)

Backend calls: model_service.get_available_models(), get_model_info(), get_model_metrics(), evaluate_model(),
load_model(), train_random_forest_baseline(); dataset_service.get_available_datasets().

The Random Forest is the conventional baseline: it is NOT federated. Nothing is trained or evaluated on page
load; training and evaluation start only from their buttons.
Feature importance: from this session's training result, otherwise the PNG saved by the Phase 3 trainer
(reports/<name>_feature_importance.png) if it exists.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend import dataset_service, model_service
from config.settings import REPORT_DIR
from frontend import ui

PAGE_TITLE = "Conventional ML"
PAGE_ICON = "🌲"


def _training_panel() -> None:
    with st.expander("Train a new Random Forest baseline"):
        st.caption("Trains once, on click only, using the held-out split workflow of Phase 3. It may take minutes on "
                   "large datasets.")
        datasets = [d for d in ui.call(dataset_service.get_available_datasets, default=[]) if d["exists"]]
        if not datasets:
            st.info("No dataset file exists yet. Create one on the Datasets page.")
            return
        names = {d["dataset_id"]: d["name"] + (" [synthetic]" if d["is_synthetic"] else "") for d in datasets}
        left, right = st.columns(2)
        dataset_id = left.selectbox("Dataset", list(names), format_func=names.get, key="rf_train_dataset")
        model_name = right.text_input("Model name", value="random_forest", key="rf_train_name",
                                      help="Letters, digits, '_' and '-' only.")
        a, b, c, d = st.columns(4)
        n_estimators = a.number_input("Trees", 1, 1000, 100, key="rf_train_trees")
        max_depth = b.number_input("Max depth (0 = unlimited)", 0, 200, 0, key="rf_train_depth")
        min_split = c.number_input("Min samples split", 2, 100, 2, key="rf_train_split")
        min_leaf = d.number_input("Min samples leaf", 1, 100, 1, key="rf_train_leaf")
        e, f = st.columns(2)
        class_weight = e.selectbox("Class weight", ["balanced", "balanced_subsample", "none"], key="rf_train_cw")
        seed = f.number_input("Random seed", 0, 1_000_000, 42, key="rf_train_seed")
        overwrite = st.checkbox("Replace an existing model with this name", key="rf_train_overwrite")
        if st.button("Train Random Forest", key="rf_train_start", type="primary"):
            params = {"n_estimators": int(n_estimators), "max_depth": int(max_depth) or None,
                      "min_samples_split": int(min_split), "min_samples_leaf": int(min_leaf),
                      "class_weight": None if class_weight == "none" else class_weight}
            with st.spinner("Training the Random Forest..."):
                result = ui.call(model_service.train_random_forest_baseline, dataset_id, model_name.strip(),
                                 params, None, int(seed), overwrite)
            if result:
                st.session_state.setdefault("rf_training", {})[result["model_id"]] = result
                st.session_state["rf_model_select"] = result["model_id"]
                ui.flash(f"Model {result['model_id']} was trained and evaluated on its held-out test split.")
                st.rerun()


def _feature_importance(model_id: str, name: str) -> None:
    trained = st.session_state.get("rf_training", {}).get(model_id)
    if trained and trained.get("top_features"):
        top = pd.DataFrame(trained["top_features"]).sort_values("importance")
        fig = go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h",
                               marker_color=ui.COLORS["primary"]))
        fig.update_xaxes(title="Importance (training data)")
        ui.show_chart(fig, f"rf_importance_{model_id}", 380, "Top feature importances")
        return
    image = REPORT_DIR / f"{name}_feature_importance.png"
    if image.is_file():
        st.image(str(image), caption="Feature importance saved during training", use_container_width=True)
    else:
        ui.empty_state("No feature importance available",
                       "It is produced when the model is trained from this page or with the training script.")


def _metrics_for(model_id: str) -> tuple:
    evaluated = st.session_state.get("rf_eval", {}).get(model_id)
    if evaluated:
        return evaluated["metrics"], "Re-evaluated in this session on the held-out test split"
    stored = ui.call(model_service.get_model_metrics, model_id)
    if stored and stored.get("available"):
        return stored.get("metrics") or stored["summary"], f"Stored results ({stored.get('source')})"
    return None, (stored or {}).get("reason", "")


def render_page() -> None:
    """Render the conventional ML (Random Forest) page."""
    ui.begin_page(PAGE_TITLE, "Random Forest baseline for comparison with the federated MLP.", PAGE_ICON)
    st.caption("The Random Forest is a conventional model. It is not federated and its trees are never averaged.")
    _training_panel()

    models = [m for m in ui.call(model_service.get_available_models, default=[])
              if m["model_type"] == "random_forest" and m["available"]]
    if not models:
        ui.empty_state("No trained Random Forest found", "Train one with the panel above.")
        return
    ids = [m["model_id"] for m in models]
    if st.session_state.get("rf_model_select") not in ids:
        st.session_state.pop("rf_model_select", None)
    model_id = st.selectbox("Random Forest model", ids, key="rf_model_select")

    info = ui.call(model_service.get_model_info, model_id)
    if not info:
        return
    dataset = info.get("dataset") or {}
    training = info.get("training_info") or {}
    ui.html_block(f"<b>{info['name']}</b> &nbsp; {ui.badge('Trained', 'success')} &nbsp; "
                  f"{ui.badge('Conventional baseline', 'info')}")
    if str(dataset.get("dataset_name", "")).lower().startswith("synthetic"):
        st.warning("Trained on SYNTHETIC data. These numbers only show that the software works.")
    ui.metric_row([("Dataset", str(dataset.get("dataset_name") or "n/a")),
                   ("Features", ui.fmt_int(info.get("feature_count"))),
                   ("Training rows", ui.fmt_int(training.get("num_train_samples"))),
                   ("Training time", ui.fmt_duration(training.get("training_seconds"))),
                   ("Trained", ui.fmt_time(info.get("trained_at")))])
    with st.expander("Hyperparameters"):
        st.json(info.get("hyperparameters") or {})

    load_col, eval_col = st.columns(2)
    if load_col.button("Check that the model loads", key="rf_load"):
        loaded = ui.call(model_service.load_model, model_id)
        if loaded:
            st.success(f"Model loaded successfully ({len(loaded.feature_names)} features).")
    if eval_col.button("Evaluate on held-out test data", key="rf_evaluate"):
        with st.spinner("Evaluating the saved model..."):
            result = ui.call(model_service.evaluate_model, model_id)
        if result:
            st.session_state.setdefault("rf_eval", {})[model_id] = result
            st.success("Evaluation finished. The numbers below were computed from real predictions.")

    ui.section("Evaluation results")
    metrics, source = _metrics_for(model_id)
    if metrics is None:
        ui.empty_state("No stored evaluation for this model", source or "Click 'Evaluate on held-out test data'.")
    else:
        st.caption(f"Source: {source}. The test set was never used for training.")
        ui.show_evaluation(metrics, f"rf_{model_id}")

    ui.section("Feature importance")
    _feature_importance(model_id, info["name"])