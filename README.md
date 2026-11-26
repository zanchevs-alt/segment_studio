# Segment Studio

Segment Studio is a Streamlit app for discovering groups in uploaded CSV data. It prepares
numeric and categorical features, compares K-Means models, summarizes segments, and exports
the original rows with cluster assignments.

## Workflow

1. **Upload data** — Upload a CSV or try the included Iris sample.
2. **Prepare and analyze** — Choose features, handle missing values, encode and scale the
   model input, then compare K values with WCSS or Silhouette Score.
3. **Create clusters** — Assign each row to a segment, with optional outlier marking.
4. **Name clusters** — Generate a short name and description for each segment.
5. **Export** — Download the original data with `cluster_id` and `cluster_name` columns.

## Run on Windows

Install the Python dependencies:

```powershell
py -m pip install -r requirements.txt
```

Pull the local language model:

```powershell
ollama pull llama3.2
```

Start the app:

```powershell
py -m streamlit run app.py
```

## LLM

Cluster names and descriptions, as well as WCSS-based automatic K selection, use **Ollama
with `llama3.2` running locally**. Start Ollama and pull the model before using these
features. Clustering and CSV export work without Ollama.

## Screenshots

Add screenshots of the running app in this section:

<!-- Replace these placeholders with your screenshots. -->

- Upload and data preview: `screenshots/upload-preview.png`
- K analysis and clusters: `screenshots/clusters.png`
- Exported segments: `screenshots/export.png`
