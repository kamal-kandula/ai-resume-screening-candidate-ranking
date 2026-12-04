"""HTTP interface for explainable resume-to-role matching."""
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from . import core

app = FastAPI(
    title="AI-Powered Resume Screening & Candidate Ranking Platform",
    version="1.2.0",
    description="Explainable lexical or optional Sentence-BERT/BM25/FAISS matching for human review.",
)


class AnalyzeRequest(BaseModel):
    records: list[dict[str, Any]]
    job_description: str = ""
    required_skills: list[str] = Field(default_factory=list)
    mode: str = Field(default="lexical", pattern="^(lexical|hybrid)$")
    top_k: int = Field(default=20, ge=1, le=500)
    semantic_weight: float = Field(default=0.6, ge=0.0, le=1.0)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ai_resume_screening_candidate_ranking"}


@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
    errors = core.validate_records(payload.records)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    try:
        if payload.mode == "hybrid":
            from .semantic import HuggingFaceHybridRanker
            results = HuggingFaceHybridRanker().rank(
                payload.records, payload.job_description, payload.required_skills,
                top_k=payload.top_k, semantic_weight=payload.semantic_weight,
            )
            return {"mode": "hybrid", "result": results}
        results = core.analyze(
            payload.records, job_description=payload.job_description,
            required_skills=payload.required_skills,
        )
        return {"mode": "lexical", "result": results[:payload.top_k]}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
