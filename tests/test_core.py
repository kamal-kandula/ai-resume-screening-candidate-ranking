import pytest
from ai_resume_screening_candidate_ranking.core import analyze, validate_records

def test_candidates_rank_by_skill_coverage():
 rows=[{"candidate_id":"b","resume_text":"Python SQL"},{"candidate_id":"a","resume_text":"Python SQL Spark"}]
 result=analyze(rows,"Python SQL Spark")
 assert [x["candidate_id"] for x in result]==["a","b"]
def test_matching_is_case_insensitive():
 assert analyze([{"candidate_id":"1","resume_text":"PYTHON"}],"python")[0]["match_score"]==1
def test_missing_terms_are_explained():
 item=analyze([{"candidate_id":"1","resume_text":"Python"}],"Python Spark")[0]
 assert item["matched_terms"]==["python"] and "spark" in item["missing_terms"]
def test_explicit_required_skills_are_included():
 item=analyze([{"candidate_id":"1","resume_text":"SQL and dbt"}],required_skills=["SQL","dbt"])[0]
 assert item["match_score"]==1
def test_empty_requirements_have_zero_score():
 assert analyze([{"candidate_id":"1","resume_text":"Python"}])[0]["match_score"]==0
def test_deterministic_tie_breaking():
 rows=[{"candidate_id":"z","resume_text":"SQL"},{"candidate_id":"a","resume_text":"SQL"}]
 assert [x["candidate_id"] for x in analyze(rows,"SQL")] == ["a","z"]
def test_validation_requires_unique_ids_and_text():
 assert len(validate_records([{"candidate_id":"x","resume_text":""},{"candidate_id":"x","resume_text":4}]))==2
def test_bad_required_skills_rejected():
 with pytest.raises(ValueError): analyze([],required_skills=[""])
def test_review_note_is_present():
 assert "manually" in analyze([{"candidate_id":"1","resume_text":"SQL"}],"SQL")[0]["review_note"]
