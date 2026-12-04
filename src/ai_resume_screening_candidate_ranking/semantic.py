"""Optional Hugging Face Sentence-BERT + BM25 + FAISS ranking.

The default package remains lightweight. Install the semantic extra to enable
this implementation. It returns ranking evidence, not hiring decisions.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class HuggingFaceHybridRanker:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            from rank_bm25 import BM25Okapi
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "Hybrid ranking requires optional dependencies: "
                "pip install -e '.[semantic]'"
            ) from exc
        self.model = SentenceTransformer(model_name)
        self.BM25Okapi = BM25Okapi
        self.faiss = faiss

    @staticmethod
    def _tokens(text: str) -> list[str]:
        import re
        return re.findall(r"[a-z0-9+#.]+", text.casefold())

    def rank(
        self,
        records: Sequence[dict[str, Any]],
        job_description: str,
        required_skills: Sequence[str] | None = None,
        top_k: int = 20,
        semantic_weight: float = 0.6,
    ) -> list[dict[str, Any]]:
        if not records:
            return []
        if not job_description.strip() and not required_skills:
            raise ValueError("job_description or required_skills must be provided")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0 <= semantic_weight <= 1:
            raise ValueError("semantic_weight must be between 0 and 1")

        resume_texts = [str(row.get("resume_text", "")) for row in records]
        query = " ".join([job_description, *(required_skills or [])]).strip()
        corpus_tokens = [self._tokens(text) for text in resume_texts]
        bm25 = self.BM25Okapi(corpus_tokens)
        lexical_scores = bm25.get_scores(self._tokens(query))

        embeddings = self.model.encode(
            resume_texts, normalize_embeddings=True, convert_to_numpy=True
        )
        query_vector = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        )
        vectors = embeddings.astype("float32")
        query_vector = query_vector.astype("float32")
        index = self.faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        semantic_scores = [0.0] * len(records)
        distances, indices = index.search(query_vector, len(records))
        for score, idx in zip(distances[0].tolist(), indices[0].tolist()):
            if idx >= 0:
                semantic_scores[idx] = max(0.0, min(1.0, float(score)))

        max_bm25 = max((float(score) for score in lexical_scores), default=0.0)
        required = {skill.casefold().strip() for skill in (required_skills or [])}
        output = []
        for i, row in enumerate(records):
            terms = set(corpus_tokens[i])
            matched = sorted(skill for skill in required if skill in terms or skill in resume_texts[i].casefold())
            missing = sorted(required - set(matched))
            bm25_score = float(lexical_scores[i]) / max_bm25 if max_bm25 > 0 else 0.0
            dense_score = semantic_scores[i]
            score = semantic_weight * dense_score + (1 - semantic_weight) * bm25_score
            output.append({
                "candidate_id": row["candidate_id"],
                "match_score": round(score, 4),
                "semantic_score": round(dense_score, 4),
                "bm25_score": round(bm25_score, 4),
                "matched_terms": matched,
                "missing_terms": missing,
                "review_note": "Model-assisted relevance signal only; a human must review evidence, context, and fairness.",
            })
        return sorted(output, key=lambda item: (-item["match_score"], str(item["candidate_id"])))[:top_k]
