"""HTTP interface for explainable resume-to-role matching."""
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from . import core

app = FastAPI(title="AI-Powered Resume Screening & Candidate Ranking Platform", version="1.1.0",
              description="Explainable lexical matching; outputs support human review, not hiring decisions.")

class AnalyzeRequest(BaseModel):
    records: list[dict[str, Any]]
    job_description: str = ""
    required_skills: list[str] = Field(default_factory=list)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ai_resume_screening_candidate_ranking"}

@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
    errors = core.validate_records(payload.records)
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    try:
        result = core.analyze(payload.records, job_description=payload.job_description,
                              required_skills=payload.required_skills)
        return {"result": result}
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
