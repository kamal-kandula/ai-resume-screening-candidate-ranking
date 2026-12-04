"""Explainable lexical resume matching; not an automated hiring decision."""
from __future__ import annotations
import re
from typing import Any

STOP_WORDS={"a","an","and","are","as","at","be","by","for","from","in","is","of","on","or","the","to","with","years","year"}

def validate_records(records: list[dict[str,Any]]) -> list[str]:
    if not isinstance(records,list): return ["records must be a list"]
    errors=[]; seen=set()
    for i,row in enumerate(records):
        if not isinstance(row,dict): errors.append(f"record[{i}] must be an object"); continue
        cid=row.get("candidate_id")
        if not isinstance(cid,str) or not cid.strip(): errors.append(f"record[{i}].candidate_id is required")
        elif cid in seen: errors.append(f"record[{i}].candidate_id must be unique")
        else: seen.add(cid)
        if not isinstance(row.get("resume_text",""),str): errors.append(f"record[{i}].resume_text must be text")
    return errors

def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z][a-z0-9+#.]{1,}",text.casefold()) if t not in STOP_WORDS}

def analyze(records: list[dict[str,Any]], job_description: str="", required_skills: list[str]|None=None) -> list[dict[str,Any]]:
    if not isinstance(job_description,str): raise ValueError("job_description must be text")
    if required_skills is not None and (not isinstance(required_skills,list) or any(not isinstance(x,str) or not x.strip() for x in required_skills)): raise ValueError("required_skills must be a list of non-empty strings")
    required={s.casefold().strip() for s in required_skills or []}
    required |= _terms(job_description)
    out=[]
    for row in records:
        text=row.get("resume_text",""); terms=_terms(text)
        matched=sorted(required & terms); missing=sorted(required-terms)
        coverage=len(matched)/len(required) if required else 0.0
        out.append({"candidate_id":row.get("candidate_id"),"match_score":round(coverage,4),"matched_terms":matched,"missing_terms":missing,"resume_terms":len(terms),"review_note":"Use as a shortlist aid; review experience, context, and potential bias manually."})
    return sorted(out,key=lambda item:(-item["match_score"],str(item["candidate_id"])))
