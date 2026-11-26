from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from clustering import (
    add_cluster_columns,
    build_cluster_table,
    calculate_k_metrics,
    prepare_features,
    run_clustering,
    suggest_feature_columns,
)
from llm import choose_elbow_k, name_clusters


APP_FOLDER = Path(__file__).parent
SAMPLE_FILE = APP_FOLDER / "Iris.csv"
RESULT_KEYS = (
    "cluster_labels",
    "cluster_summary",
    "cluster_signature",
    "analysis_results",
    "analysis_signature",
)

st.set_page_config(
    page_title="Segment Studio",
    page_icon=":material/hub:",
    layout="wide",
)

st.session_state.setdefault("source_key", None)
st.session_state.setdefault("source_name", None)
st.session_state.setdefault("source_data", None)
st.session_state.setdefault("source_error", None)
st.session_state.setdefault("cluster_labels", None)
st.session_state.setdefault("cluster_summary", None)
st.session_state.setdefault("cluster_signature", None)
st.session_state.setdefault("analysis_results", None)
st.session_state.setdefault("analysis_signature", None)


def set_source(data: bytes, filename: str) -> None:
    """Load a new CSV and clear results that belong to the previous file."""
    file_key = hashlib.sha256(filename.encode("utf-8") + data).hexdigest()
    if file_key != st.session_state.source_key:
        try:
            frame = pd.read_csv(BytesIO(data))
        except (pd.errors.ParserError, UnicodeDecodeError, pd.errors.EmptyDataError) as error:
            st.session_state.source_data = None
            st.session_state.source_key = file_key
            st.session_state.source_name = filename
            st.session_state.source_error = str(error)
            for key in RESULT_KEYS:
                st.session_state[key] = None
            return

        st.session_state.source_data = frame
        st.session_state.source_key = file_key
        st.session_state.source_name = filename
        st.session_state.source_error = None
        for key in RESULT_KEYS:
            st.session_state[key] = None
        st.session_state.feature_widget_key = f"features_{file_key[:12]}"


st.title("Segment Studio", icon=":material/hub:")
st.caption("Find meaningful groups in your data. Upload a CSV, shape your features, and explore the segments.")

with st.container(border=True):
    st.subheader("Step 1 · Upload your data", anchor=False)
    upload_column, sample_column = st.columns([3, 1], vertical_alignment="bottom")
    with upload_column:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Your source data is kept unchanged; only the model input is preprocessed.",
        )
    with sample_column:
        load_sample = st.button(
            "Try Iris sample",
            icon=":material/science:",
            width="stretch",
            help="Load the bundled Iris.csv example.",
        )

if uploaded_file is not None:
    set_source(uploaded_file.getvalue(), uploaded_file.name)
elif load_sample:
    try:
        set_source(SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name)
    except OSError as error:
        st.error(f"Could not load the bundled sample: {error}")

source_data: pd.DataFrame | None = st.session_state.source_data
source_name: str | None = st.session_state.source_name

if source_data is None:
    if st.session_state.source_error:
        st.error(f"Could not read this CSV: {st.session_state.source_error}")
    else:
        st.info(
            "Upload a CSV to get started, or choose **Try Iris sample** to explore the workflow.",
            icon=":material/upload_file:",
        )
    st.stop()

metric_columns = st.columns(3)
metric_columns[0].metric("Rows", f"{len(source_data):,}", border=True)
metric_columns[1].metric("Columns", f"{len(source_data.columns):,}", border=True)
metric_columns[2].metric("File", source_name or "Uploaded CSV", border=True)

st.dataframe(source_data, hide_index=True, alt="Original uploaded data")

if source_data.empty or source_data.shape[1] == 0:
    st.error("This CSV has no data rows or columns to cluster.")
    st.stop()
if len(source_data) < 2:
    st.error("At least two rows are needed to create clusters.")
    st.stop()

with st.container(border=True):
    st.subheader("Step 2 · Prepare features and explore K", anchor=False)
    st.caption(
        "ID-like and likely target columns are excluded by default. Choose any columns to include; "
        "the original table remains unchanged."
    )

    feature_key = st.session_state.get("feature_widget_key", "feature_columns")
    if feature_key not in st.session_state:
        st.session_state[feature_key] = suggest_feature_columns(source_data)
    selected_columns = st.multiselect(
        "Columns for clustering",
        options=list(source_data.columns),
        key=feature_key,
        help="Numeric columns are mean-filled; categorical columns are mode-filled and one-hot encoded.",
    )

    if not selected_columns:
        st.warning("Select at least one feature column to continue.")
        st.stop()

    try:
        scaled_features, model_feature_names = prepare_features(source_data, selected_columns)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    distinct_feature_rows = np.unique(scaled_features, axis=0).shape[0]

    st.caption(
        f"{len(selected_columns)} source columns become {len(model_feature_names)} model features "
        f"after imputation, encoding, and scaling. These rows contain {distinct_feature_rows} "
        "distinct feature combinations."
    )

    with st.form("k_analysis_form"):
        analysis_columns = st.columns(3)
        with analysis_columns[0]:
            minimum_k = st.number_input(
                "Minimum K", min_value=1, max_value=distinct_feature_rows, value=1, step=1
            )
        with analysis_columns[1]:
            maximum_default = min(10, distinct_feature_rows)
            maximum_k = st.number_input(
                "Maximum K",
                min_value=1,
                max_value=distinct_feature_rows,
                value=maximum_default,
                step=1,
            )
        with analysis_columns[2]:
            score_method = st.selectbox(
                "Chart and auto-pick metric",
                options=["WCSS", "Silhouette score"],
                help="WCSS shows the elbow curve. Silhouette score favors compact, well-separated groups.",
            )
        run_analysis = st.form_submit_button(
            "Run K analysis", type="primary", icon=":material/query_stats:"
        )

    current_feature_signature = (st.session_state.source_key, tuple(selected_columns))
    if run_analysis:
        if minimum_k > maximum_k:
            st.error("Minimum K must be less than or equal to Maximum K.")
        else:
            with st.spinner("Fitting K-Means models and measuring cluster quality..."):
                try:
                    metrics = calculate_k_metrics(
                        scaled_features,
                        int(minimum_k),
                        int(maximum_k),
                        include_silhouette=score_method == "Silhouette score",
                    )
                    st.session_state.analysis_results = metrics
                    st.session_state.analysis_signature = (
                        current_feature_signature,
                        score_method,
                    )
                except ValueError as error:
                    st.error(str(error))

    analysis_results: pd.DataFrame | None = st.session_state.analysis_results
    analysis_signature = st.session_state.analysis_signature
    if analysis_results is not None:
        if analysis_signature is None or analysis_signature[0] != current_feature_signature:
            st.warning("The feature selection changed. Run K analysis again to refresh these results.")
        else:
            st.dataframe(
                analysis_results,
                hide_index=True,
                alt="K-Means WCSS and silhouette measurements",
            )
            metric_column = "WCSS" if score_method == "WCSS" else "Silhouette score"
            if metric_column not in analysis_results:
                st.info("Run K analysis again to calculate the selected metric.")
            else:
                st.line_chart(
                    analysis_results,
                    x="K",
                    y=metric_column,
                    alt=f"{metric_column} by number of clusters",
                )

    st.subheader("Step 3 · Create clusters", anchor=False)
    can_auto_pick = (
        analysis_results is not None
        and analysis_signature is not None
        and analysis_signature[0] == current_feature_signature
        and analysis_signature[1] == score_method
    )
    if can_auto_pick:
        auto_column, _ = st.columns([1, 2])
        with auto_column:
            if st.button(
                "Auto choose K",
                icon=":material/auto_awesome:",
                help="Use the highest silhouette score or ask Ollama to identify the WCSS elbow.",
            ):
                if score_method == "Silhouette score":
                    valid_scores = analysis_results.dropna(subset=["Silhouette score"])
                    if valid_scores.empty:
                        st.error("No valid silhouette scores are available. Try a K between 2 and rows - 1.")
                    else:
                        st.session_state.selected_k = int(
                            valid_scores.loc[valid_scores["Silhouette score"].idxmax(), "K"]
                        )
                else:
                    try:
                        with st.spinner("Asking Ollama to identify a useful elbow..."):
                            st.session_state.selected_k = choose_elbow_k(analysis_results)
                    except (ConnectionError, OSError, ValueError, KeyError) as error:
                        st.error(f"Could not choose K with Ollama: {error}")

    default_cluster_count = min(3, distinct_feature_rows)
    if "selected_k" not in st.session_state or st.session_state.selected_k > distinct_feature_rows:
        st.session_state.selected_k = default_cluster_count
    chosen_k = st.number_input(
        "Number of clusters (K)",
        min_value=1,
        max_value=distinct_feature_rows,
        step=1,
        key="selected_k",
    )
    remove_outliers = st.toggle(
        "Remove unusually distant points",
        value=False,
        help="Points more than three standard deviations above their cluster's mean distance are marked as outliers.",
    )
    if st.button(
        "Create clusters",
        type="primary",
        icon=":material/groups:",
        width="stretch",
    ):
        with st.spinner(f"Creating {int(chosen_k)} clusters..."):
            try:
                labels, removed_count = run_clustering(
                    scaled_features, int(chosen_k), remove_outliers=remove_outliers
                )
                summary = build_cluster_table(labels)
                st.session_state.cluster_labels = labels
                st.session_state.cluster_summary = summary
                st.session_state.cluster_signature = current_feature_signature
                st.session_state.cluster_k = int(chosen_k)
                st.session_state.outlier_count = removed_count
                st.session_state.cluster_names_signature = None
            except ValueError as error:
                st.error(str(error))

    cluster_labels = st.session_state.cluster_labels
    cluster_summary = st.session_state.cluster_summary
    clusters_match_features = st.session_state.cluster_signature == current_feature_signature

    if cluster_labels is not None and cluster_summary is not None:
        if not clusters_match_features:
            st.warning("These clusters use an earlier feature selection. Create clusters again to update them.")
        else:
            if st.session_state.outlier_count:
                st.caption(
                    f"{st.session_state.outlier_count:,} outlier "
                    f"{'row was' if st.session_state.outlier_count == 1 else 'rows were'} "
                    "removed from segments and marked with cluster_id -1."
                )
            st.dataframe(
                cluster_summary,
                hide_index=True,
                alt="Cluster sizes, names, and descriptions",
            )
            with st.expander("Preview original rows with cluster IDs", icon=":material/table_view:"):
                assigned_data = source_data.copy()
                if "cluster_id" in assigned_data.columns:
                    original_name = "original_cluster_id"
                    suffix = 2
                    while original_name in assigned_data.columns:
                        original_name = f"original_cluster_id_{suffix}"
                        suffix += 1
                    assigned_data = assigned_data.rename(columns={"cluster_id": original_name})
                assigned_data["cluster_id"] = cluster_labels
                st.dataframe(assigned_data, hide_index=True, alt="Original records with cluster assignments")

            st.subheader("Step 4 · Name your clusters", anchor=False)
            st.caption("Ollama runs locally. Each name is based on original, unscaled values.")
            if st.button(
                "Generate names with Ollama",
                icon=":material/auto_awesome:",
                disabled=bool((cluster_labels == -1).all()),
            ):
                with st.spinner("Summarizing each segment with llama3.2..."):
                    try:
                        named_summary = name_clusters(source_data, cluster_labels)
                        st.session_state.cluster_summary = named_summary
                        st.session_state.cluster_names_signature = st.session_state.cluster_signature
                    except (ConnectionError, OSError, ValueError, KeyError, TypeError) as error:
                        st.error(
                            f"Could not generate cluster names. Make sure Ollama is running and "
                            f"llama3.2 is available (`ollama pull llama3.2`). Details: {error}"
                        )

            cluster_summary = st.session_state.cluster_summary
            st.dataframe(
                cluster_summary,
                hide_index=True,
                alt="Cluster sizes with generated names and descriptions",
            )

            st.subheader("Step 5 · Export your segments", anchor=False)
            export_data = add_cluster_columns(source_data, cluster_labels, cluster_summary)
            original_stem = Path(source_name or "data.csv").stem
            st.download_button(
                "Download clustered CSV",
                data=export_data.to_csv(index=False).encode("utf-8"),
                file_name=f"{original_stem}_clustered.csv",
                mime="text/csv",
                icon=":material/download:",
                type="primary",
            )
