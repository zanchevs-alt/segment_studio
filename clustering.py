from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


TARGET_NAME_PARTS = {
    "class",
    "label",
    "target",
    "species",
    "outcome",
    "groundtruth",
    "churn",
}


def suggest_feature_columns(data: pd.DataFrame) -> list[str]:
    """Exclude likely identifiers and targets from the initial feature selection."""
    suggested = []
    for column in data.columns:
        normalized_name = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
        name_parts = set(normalized_name.split("_"))
        identifier_name = (
            normalized_name in {"id", "uuid", "index", "row_number", "record_number"}
            or normalized_name.endswith("_id")
            or normalized_name.endswith("_uuid")
        )
        target_name = bool(name_parts & TARGET_NAME_PARTS)
        unique_identifier = len(data) > 1 and data[column].nunique(dropna=False) == len(data)
        if not (identifier_name or target_name or unique_identifier):
            suggested.append(column)
    return suggested


def prepare_features(
    data: pd.DataFrame, selected_columns: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Impute, encode, and scale a separate model-input copy of the selected data."""
    if not selected_columns:
        raise ValueError("Select at least one column for clustering.")

    features = data.loc[:, selected_columns].copy()
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in selected_columns if column not in numeric_columns]

    for column in numeric_columns:
        numeric_values = pd.to_numeric(features[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        average = numeric_values.mean()
        features[column] = numeric_values.fillna(0 if pd.isna(average) else average)

    for column in categorical_columns:
        values = features[column].astype("object")
        most_frequent = values.mode(dropna=True)
        fill_value = most_frequent.iloc[0] if not most_frequent.empty else "Unknown"
        features[column] = values.fillna(fill_value)

    encoded_features = pd.get_dummies(
        features,
        columns=categorical_columns,
        drop_first=True,
        dtype=float,
    )
    if encoded_features.shape[1] == 0:
        raise ValueError(
            "These columns do not produce any model features after encoding. "
            "Choose a numeric column or a categorical column with multiple values."
        )

    scaled = StandardScaler().fit_transform(encoded_features)
    if not np.isfinite(scaled).all():
        raise ValueError("Preprocessing produced non-finite values. Check the selected columns.")
    return scaled, encoded_features.columns.astype(str).tolist()


def calculate_k_metrics(
    features: np.ndarray,
    minimum_k: int,
    maximum_k: int,
    *,
    include_silhouette: bool,
) -> pd.DataFrame:
    """Fit K-Means for each requested K and return WCSS and optional silhouette scores."""
    row_count = features.shape[0]
    distinct_rows = np.unique(features, axis=0).shape[0]
    if minimum_k < 1 or maximum_k < minimum_k or maximum_k > distinct_rows:
        raise ValueError(
            f"Choose K values from 1 to {distinct_rows}, with minimum K <= maximum K. "
            "K cannot exceed the number of distinct feature rows."
        )

    results = []
    for k in range(minimum_k, maximum_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(features)
        result = {"K": k, "WCSS": float(model.inertia_)}
        if include_silhouette:
            label_count = np.unique(labels).size
            result["Silhouette score"] = (
                float(silhouette_score(features, labels))
                if 1 < label_count < row_count
                else np.nan
            )
        results.append(result)
    return pd.DataFrame(results)


def run_clustering(
    features: np.ndarray, k: int, *, remove_outliers: bool
) -> tuple[np.ndarray, int]:
    """Assign labels and optionally mark unusually distant rows as outliers (-1)."""
    row_count = features.shape[0]
    distinct_rows = np.unique(features, axis=0).shape[0]
    if not 1 <= k <= distinct_rows:
        raise ValueError(f"Choose a cluster count from 1 to {distinct_rows} distinct feature rows.")

    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(features)
    if not remove_outliers:
        return labels, 0

    distances = np.linalg.norm(features - model.cluster_centers_[labels], axis=1)
    outlier_mask = np.zeros(row_count, dtype=bool)
    for cluster_id in np.unique(labels):
        cluster_mask = labels == cluster_id
        cluster_distances = distances[cluster_mask]
        threshold = cluster_distances.mean() + 3 * cluster_distances.std()
        outlier_mask[cluster_mask] = cluster_distances > threshold

    labels[outlier_mask] = -1
    return labels, int(outlier_mask.sum())


def build_cluster_table(labels: np.ndarray) -> pd.DataFrame:
    """Build the editable-facing summary rows for actual clusters."""
    cluster_ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    return pd.DataFrame(
        {
            "cluster_id": cluster_ids.astype(int),
            "count": counts.astype(int),
            "name": ["" for _ in cluster_ids],
            "description": ["" for _ in cluster_ids],
        }
    )


def add_cluster_columns(
    data: pd.DataFrame,
    labels: np.ndarray,
    cluster_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Return original data with cluster assignments and names, preserving name collisions."""
    if len(data) != len(labels):
        raise ValueError("The number of cluster labels must match the number of source rows.")

    export_data = data.copy()
    for output_column in ("cluster_id", "cluster_name"):
        if output_column in export_data.columns:
            original_name = f"original_{output_column}"
            suffix = 2
            while original_name in export_data.columns:
                original_name = f"original_{output_column}_{suffix}"
                suffix += 1
            export_data = export_data.rename(columns={output_column: original_name})

    names_by_id = dict(zip(cluster_summary["cluster_id"], cluster_summary["name"]))
    export_data["cluster_id"] = labels
    export_data["cluster_name"] = [
        "Outlier" if label == -1 else names_by_id.get(label, "")
        for label in labels
    ]
    return export_data
