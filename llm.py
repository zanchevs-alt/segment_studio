from __future__ import annotations

import json
import math

import httpx
import numpy as np
import ollama
import pandas as pd


MODEL_NAME = "llama3.2"


def _request_json(prompt: str) -> dict[str, object]:
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Respond with a valid JSON object only. Do not include markdown.",
            },
            {"role": "user", "content": prompt},
        ],
        format="json",
        options={"temperature": 0},
    )
    content = response["message"]["content"]
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("Ollama returned JSON that was not an object.")
    return result


def _clean_response_error(error: Exception) -> ValueError:
    if isinstance(error, ollama.ResponseError):
        return ValueError(f"Ollama could not use {MODEL_NAME}: {error.error}")
    if isinstance(error, httpx.HTTPError):
        return ValueError(f"Could not connect to Ollama: {error}")
    if isinstance(error, (ConnectionError, OSError)):
        return ValueError(f"Could not connect to Ollama: {error}")
    return ValueError(f"Ollama returned an invalid response: {error}")


def _cluster_summary(data: pd.DataFrame) -> dict[str, object]:
    numeric_columns = data.select_dtypes(include="number").columns
    categorical_columns = [column for column in data.columns if column not in numeric_columns]

    means = {}
    for column in numeric_columns:
        mean = data[column].mean()
        if not pd.isna(mean) and math.isfinite(float(mean)):
            means[str(column)] = float(mean)
    common_values = {}
    for column in categorical_columns:
        modes = data[column].mode(dropna=True)
        common_values[str(column)] = str(modes.iloc[0]) if not modes.empty else "Missing"

    return {
        "row_count": int(len(data)),
        "numeric_means": means,
        "most_common_categorical_values": common_values,
    }


def name_clusters(data: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Ask the local LLM to name each group using original, unscaled source values."""
    result_rows = []
    for cluster_id in np.unique(labels[labels >= 0]):
        members = data.iloc[np.flatnonzero(labels == cluster_id)]
        summary = _cluster_summary(members)
        prompt = (
            "Name this data segment. Return a JSON object with exactly two string fields: "
            '"name" (a short, memorable label, at most 5 words) and "description" '
            "(one concise line describing the segment). Do not infer facts not supported by "
            "the statistics. Here is the cluster summary:\n"
            f"{json.dumps(summary, ensure_ascii=False)}"
        )
        try:
            response = _request_json(prompt)
            name = response.get("name")
            description = response.get("description")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("The response did not contain a non-empty cluster name.")
            if not isinstance(description, str) or not description.strip():
                raise ValueError("The response did not contain a non-empty description.")
        except (ollama.ResponseError, httpx.HTTPError, ConnectionError, OSError, ValueError, KeyError, TypeError) as error:
            raise _clean_response_error(error) from error

        result_rows.append(
            {
                "cluster_id": int(cluster_id),
                "count": int(len(members)),
                "name": name.strip(),
                "description": " ".join(description.split()),
            }
        )

    return pd.DataFrame(
        result_rows,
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
        chosen_k = int(response["k"])
    except (ollama.ResponseError, httpx.HTTPError, ConnectionError, OSError, ValueError, KeyError, TypeError) as error:
        raise _clean_response_error(error) from error
    if chosen_k not in available_k:
        raise ValueError(f"Ollama chose K={chosen_k}, which was not in the measured results.")
    return chosen_k
