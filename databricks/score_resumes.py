"""Azure Databricks batch scoring job for resume relevance.

Run as a Databricks Python task on a cluster with pyspark, sentence-transformers,
torch, transformers, and delta-spark available. Input is JSON/JSONL with
candidate_id and resume_text. This job writes similarity evidence to Delta;
it does not make hiring decisions.
"""
from __future__ import annotations

import os

from pyspark.sql import SparkSession, functions as F, types as T


MODEL_NAME = os.environ.get("RESUME_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
INPUT_PATH = os.environ["RESUME_INPUT_PATH"]
OUTPUT_PATH = os.environ["RESUME_OUTPUT_PATH"]
JOB_DESCRIPTION = os.environ["JOB_DESCRIPTION"]


@F.udf(returnType=T.FloatType())
def _semantic_similarity(resume_text: str) -> float:
    # This scalar UDF is intended for small portfolio batches. For larger
    # workloads, use a pandas UDF or a managed model-serving endpoint.
    from sentence_transformers import SentenceTransformer
    import numpy as np

    if not hasattr(_semantic_similarity, "model"):
        _semantic_similarity.model = SentenceTransformer(MODEL_NAME)
        _semantic_similarity.query_vector = _semantic_similarity.model.encode(
            [JOB_DESCRIPTION], normalize_embeddings=True
        )[0]
    if not resume_text:
        return 0.0
    vector = _semantic_similarity.model.encode([resume_text], normalize_embeddings=True)[0]
    return float(np.dot(vector, _semantic_similarity.query_vector))


def main() -> None:
    spark = SparkSession.builder.appName("resume-semantic-screening").getOrCreate()
    resumes = spark.read.json(INPUT_PATH)
    required = {"candidate_id", "resume_text"}
    missing = required - set(resumes.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    scored = (
        resumes.select("candidate_id", "resume_text")
        .withColumn("semantic_score", _semantic_similarity(F.col("resume_text")))
        .withColumn("review_required", F.lit(True))
        .withColumn("scored_at", F.current_timestamp())
    )
    (
        scored.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .save(OUTPUT_PATH)
    )
    spark.stop()


if __name__ == "__main__":
    main()
