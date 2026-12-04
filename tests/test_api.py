from fastapi.testclient import TestClient
from ai_resume_screening_candidate_ranking.api import app

client = TestClient(app)

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_analyze_uses_role_requirements_and_explains_match():
    response = client.post("/analyze", json={"records":[
        {"candidate_id":"c1","resume_text":"Python SQL"},
        {"candidate_id":"c2","resume_text":"Python"}],
        "job_description":"Build data pipelines","required_skills":["Python","SQL"]})
    assert response.status_code == 200
    results = response.json()["result"]
    assert results[0]["candidate_id"] == "c1"
    assert "sql" in results[1]["missing_terms"]
    assert "manually" in results[0]["review_note"]

def test_invalid_candidates_return_422():
    response = client.post("/analyze", json={"records":[{"candidate_id":"c1","resume_text":123}]})
    assert response.status_code == 422


def test_lexical_mode_is_explicit():
    response = client.post("/analyze", json={
        "records": [{"candidate_id": "c1", "resume_text": "Python SQL"}],
        "required_skills": ["Python", "SQL"],
        "mode": "lexical",
    })
    assert response.status_code == 200
    assert response.json()["mode"] == "lexical"
    assert response.json()["result"][0]["match_score"] == 1.0


def test_unknown_mode_is_rejected():
    response = client.post("/analyze", json={
        "records": [{"candidate_id": "c1", "resume_text": "Python"}],
        "mode": "magic",
    })
    assert response.status_code == 422
