# AI Resume Screening & Candidate Ranking

An explainable lexical baseline for comparing resume text with job requirements. It returns match coverage, matched terms, missing terms, and a manual-review reminder.

## Implemented

- Validate candidate IDs and resume text.
- Extract normalized lexical terms from the job description and explicitly supplied skills.
- Rank candidates by required-term coverage with deterministic tie-breaking.
- Return matched and missing terms so the score is inspectable.
- Expose job description, required skills, and candidate records through FastAPI.

The current scoring method is deterministic lexical overlap. PyTorch, Hugging Face Transformers, Sentence-BERT, BM25, FAISS, and Azure Databricks are not implemented and are not claimed.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -q
```

## Run the API

```bash
uvicorn ai_resume_screening_candidate_ranking.api:app --reload
```

Open http://127.0.0.1:8000/docs.

## Responsible use

The score is not a prediction of job performance and must not be used to automatically reject or select applicants. Lexical matching can miss synonyms, context, seniority, transferable skills, and evidence quality. Human review and bias evaluation are required before any real hiring use. Example resumes are synthetic.

## License

MIT