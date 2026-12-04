# AI-Powered Resume Screening & Candidate Ranking Platform

An explainable resume-to-role matching project with a lightweight lexical baseline and an optional Hugging Face Sentence-BERT + BM25 + FAISS hybrid ranker. The API and Databricks batch job return relevance evidence for human review; they do not make hiring decisions.

## Implemented

- Validates candidate records and enforces unique candidate IDs.
- Extracts required terms from the role description and explicit required skills.
- Provides a deterministic lexical baseline with matched/missing term explanations.
- Optional hybrid ranking uses **Sentence-BERT** embeddings from Hugging Face, **BM25** lexical relevance, and **FAISS** inner-product nearest-neighbor search.
- Exposes both ranking modes through FastAPI, including configurable top-k and semantic/lexical weighting.
- Includes an **Azure Databricks / PySpark** batch scoring job that reads resume JSON, scores semantic similarity with Sentence-BERT, and writes reviewable results to **Delta Lake**.
- Keeps a manual-review flag and exposes the separate lexical, BM25, and semantic signals.

## Technology stack

Python, FastAPI, PyTorch, Hugging Face Transformers, Sentence-BERT, BM25, FAISS, Azure Databricks, PySpark, Delta Lake, pytest.

The semantic and Databricks dependencies are optional so the lexical API and offline tests remain lightweight. The Databricks job is a batch-scoring integration, not a claim of a deployed Azure workspace.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev,semantic]"
pytest -q
```

The first hybrid request downloads the configured model. Default: `sentence-transformers/all-MiniLM-L6-v2`.

## Run the API

```bash
uvicorn ai_resume_screening_candidate_ranking.api:app --reload
```

Open `http://127.0.0.1:8000/docs`.

### Lexical baseline

`POST /analyze`

```json
{
  "records": [
    {"candidate_id": "candidate-1", "resume_text": "Python SQL Spark data pipelines"},
    {"candidate_id": "candidate-2", "resume_text": "Python reporting"}
  ],
  "job_description": "Build reliable data pipelines",
  "required_skills": ["Python", "SQL", "Spark"],
  "mode": "lexical"
}
```

### Sentence-BERT + BM25 + FAISS hybrid mode

Use the same payload with `"mode": "hybrid"`. Optional parameters:

- `top_k`: maximum number of ranked candidates (1–500).
- `semantic_weight`: semantic contribution from 0 to 1; lexical BM25 contribution is the remainder.

Hybrid results include `semantic_score`, `bm25_score`, matched/missing explicit skills, and an overall relevance score. These are relevance signals, not validated hiring probabilities.

## Azure Databricks batch scoring

Install the Databricks job dependencies on the cluster (PySpark, Sentence Transformers, PyTorch, Transformers, and Delta Lake). Configure:

```text
RESUME_INPUT_PATH=/Volumes/<catalog>/<schema>/<volume>/resumes.json
RESUME_OUTPUT_PATH=/Volumes/<catalog>/<schema>/<volume>/scored-resumes
JOB_DESCRIPTION=<role description>
RESUME_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Run `databricks/score_resumes.py` as a Python task. Input records must contain `candidate_id` and `resume_text`. The output Delta dataset contains semantic score, review flag, and scoring timestamp. This reference job is intended for small batches; scale-out workloads should use a pandas UDF or managed model serving and validate cluster sizing.

## Responsible use and limitations

- Scores are not predictions of job performance and must never automatically reject or select applicants.
- Lexical matching can miss synonyms and context; semantic similarity can encode bias or rank superficially similar text.
- Validate the model and evaluation data for the target role and population before any real hiring use.
- Human review, bias testing, retention controls, and access controls are required.
- Repository examples are synthetic demonstration records; no real candidate personal data is included.
- The Databricks script has not been represented as deployed to a live workspace.

## Tests

```bash
pytest -q
python -m compileall -q src tests databricks
```

Tests use the deterministic lexical baseline and do not download model weights. Install `.[semantic]` to run the optional hybrid ranking against a local Hugging Face model.

## License

MIT
