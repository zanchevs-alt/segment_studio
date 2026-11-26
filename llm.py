from __future__ import annotations

import json
import math
import re

import httpx
import numpy as np
import ollama
import pandas as pd


MODEL_NAME = "llama3.2"
FORBIDDEN_NAME_WORDS = {"summary", "cluster", "dataset"}
CLUSTER_NAMES_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "cluster_id": {"type": "integer"},
            "name": {"type": "string"},
            "description": {"type": "string"},
        },
        "required": ["cluster_id", "name", "description"],
        "additionalProperties": False,
    },
}


def _request_json(
    prompt: str,
    response_format: str | dict[str, object] = "json",
) -> object:
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Respond with valid JSON only and follow the requested top-level shape. Do not include markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        format=response_format,
        options={"temperature": 0},
    )
    content = response["message"]["content"]
    return json.loads(content)


def _clean_response_error(error: Exception) -> ValueError:
    if isinstance(error, ollama.ResponseError):
        return ValueError(f"Ollama could not use {MODEL_NAME}: {error.error}")
    if isinstance(error, httpx.HTTPError):
        return ValueError(f"Could not connect to Ollama: {error}")
    if isinstance(error, (ConnectionError, OSError)):
        return ValueError(f"Could not connect to Ollama: {error}")
    return ValueError(f"Ollama returned an invalid response: {error}")


def _is_identifier_column(data: pd.DataFrame, column: str) -> bool:
    normalized_name = re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")
    named_identifier = (
        normalized_name in {"id", "uuid", "index", "row_number", "record_number"}
        or normalized_name.endswith("_id")
        or normalized_name.endswith("_uuid")
    )
    unique_values = len(data) > 1 and data[column].nunique(dropna=False) == len(data)
    return named_identifier or unique_values


def _cluster_summary(
    full_data: pd.DataFrame,
    members: pd.DataFrame,
    cluster_id: int,
    excluded_columns: set[str],
) -> dict[str, object]:
    numeric_columns = [
        column
        for column in full_data.select_dtypes(include="number").columns
        if column not in excluded_columns
    ]
    categorical_columns = [
        column
        for column in full_data.columns
        if column not in numeric_columns and column not in excluded_columns
    ]

    numeric_comparisons = {}
    for column in numeric_columns:
        cluster_mean = members[column].mean()
        overall_mean = full_data[column].mean()
        if (
            not pd.isna(cluster_mean)
            and math.isfinite(float(cluster_mean))
            and not pd.isna(overall_mean)
            and math.isfinite(float(overall_mean))
        ):
            numeric_comparisons[str(column)] = {
                "cluster_mean": float(cluster_mean),
                "overall_mean": float(overall_mean),
            }

    common_values = {}
    for column in categorical_columns:
        modes = members[column].mode(dropna=True)
        common_values[str(column)] = str(modes.iloc[0]) if not modes.empty else "Missing"

    return {
        "cluster_id": cluster_id,
        "row_count": int(len(members)),
        "numeric_means": numeric_comparisons,
        "most_common_categorical_values": common_values,
    }


def name_clusters(data: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Ask the local LLM to distinguish and name all groups in one request."""
    cluster_summaries = []
    row_counts = {}
    excluded_columns = {
        str(column) for column in data.columns if _is_identifier_column(data, column)
    }

    for cluster_id in np.unique(labels[labels >= 0]):
        members = data.iloc[np.flatnonzero(labels == cluster_id)]
        cluster_summaries.append(
            _cluster_summary(data, members, int(cluster_id), excluded_columns)
        )
        row_counts[int(cluster_id)] = int(len(members))

    if not cluster_summaries:
        raise ValueError("There are no non-outlier clusters to name.")

    prompt = (
        "Name every data segment in the supplied summaries. Return a JSON array with exactly "
        "one object per cluster_id. Each object must have exactly these fields: integer "
        '"cluster_id", "name" (a distinctive, concise name of at most 5 words), and '
        '"description" (one concise line). Names must be unique across this list. Describe '
        "the segment's character using its strongest distinguishing traits, comparing its "
        "numeric means with the overall means. Use specific, natural names such as "
        '"Large-petal flowers" or "Young big spenders". Never use the words "summary", '
        '"cluster", or "dataset" in any name. Do not invent facts; rely only on the supplied '
        "statistics. Return the array only.\n"
        f"Segment summaries:\n{json.dumps(cluster_summaries, ensure_ascii=False)}"
    )
    try:
        response = _request_json(prompt, response_format=CLUSTER_NAMES_SCHEMA)
        if not isinstance(response, list):
            raise ValueError("Ollama returned JSON that was not a list.")

        results_by_id = {}
        names_seen = set()
        for item in response:
            if not isinstance(item, dict):
                raise ValueError("Ollama returned a segment entry that was not an object.")
            cluster_id = item.get("cluster_id")
            name = item.get("name")
            description = item.get("description")
            if isinstance(cluster_id, bool) or not isinstance(cluster_id, int):
                raise ValueError("A generated segment is missing an integer cluster_id.")
            if cluster_id not in row_counts or cluster_id in results_by_id:
                raise ValueError("Ollama returned a missing, duplicate, or unexpected cluster_id.")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Cluster {cluster_id} did not receive a non-empty name.")
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f"Cluster {cluster_id} did not receive a non-empty description.")

            clean_name = " ".join(name.split())
            name_words = set(re.findall(r"\b[a-z]+\b", clean_name.casefold()))
            if name_words & FORBIDDEN_NAME_WORDS:
                raise ValueError(
                    f"Cluster {cluster_id} received a generic name. Generate names based on its traits."
                )
            if clean_name.casefold() in names_seen:
                raise ValueError("Ollama returned duplicate names; segment names must be distinct.")
            names_seen.add(clean_name.casefold())
            results_by_id[cluster_id] = {
                "cluster_id": cluster_id,
                "count": row_counts[cluster_id],
                "name": clean_name,
                "description": " ".join(description.split()),
            }

        if set(results_by_id) != set(row_counts):
            raise ValueError("Ollama did not return a name for every cluster.")
    except (
        ollama.ResponseError,
        httpx.HTTPError,
        ConnectionError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        raise _clean_response_error(error) from error

    return pd.DataFrame(
        [results_by_id[int(cluster_id)] for cluster_id in sorted(row_counts)],
        columns=["cluster_id", "count", "name", "description"],
    )


def choose_elbow_k(metrics: pd.DataFrame) -> int:
    """Ask Ollama to choose an elbow K from measured WCSS values."""
    available_k = [int(value) for value in metrics["K"].tolist()]
    prompt = (
        "Choose the K that offers a practical elbow: the point after which additional clusters "
        "give diminishing reductions in WCSS. Return a JSON object with one integer field named "
        '"k". Choose only from these measured values; do not calculate new values.\n'
        f"WCSS results: {metrics[['K', 'WCSS']].to_dict(orient='records')}\n"
        f"Allowed K values: {available_k}"
    )
    try:
        response = _request_json(prompt)
        if not isinstance(response, dict):
            raise ValueError("Ollama returned JSON that was not an object.")
        raw_k = response.get("k")
        if isinstance(raw_k, bool) or not isinstance(raw_k, int):
            raise ValueError("Ollama did not return an integer K.")
        chosen_k = raw_k
    except (ollama.ResponseError, httpx.HTTPError, ConnectionError, OSError, ValueError, KeyError, TypeError) as error:
        raise _clean_response_error(error) from error
    if chosen_k not in available_k:
        raise ValueError(f"Ollama chose K={chosen_k}, which was not in the measured results.")
    return chosen_k
