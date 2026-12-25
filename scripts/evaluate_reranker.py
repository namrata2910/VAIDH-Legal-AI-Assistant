
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Applied_AI_Student_Pack" / "data"
ARTIFACTS = ROOT / "artifacts"
TASK2 = ARTIFACTS / "task2"
TASK3 = ARTIFACTS / "task3"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_features(q_emb, p_emb, config):
    if config == "A":
        return np.concatenate(
            [q_emb, p_emb, np.abs(q_emb - p_emb), q_emb * p_emb],
            axis=1
        )
    return np.concatenate([q_emb, p_emb], axis=1)


def calculate_metrics(ranked_results, references):
    reference_map = {
        item["query_id"]: {
            p["document_id"] for p in item["relevant_passages"]
        }
        for item in references
    }

    recalls = []
    reciprocal_ranks = []
    details = []

    for item in ranked_results:
        qid = item["query_id"]
        relevant = reference_map.get(qid, set())

        # Document-level de-duplication before cutoff.
        seen = set()
        unique = []
        for candidate in item["results"]:
            doc_id = candidate["document_id"]
            if doc_id not in seen:
                seen.add(doc_id)
                unique.append(candidate)

        top5 = unique[:5]
        found_rank = next(
            (
                rank for rank, candidate in enumerate(top5, start=1)
                if candidate["document_id"] in relevant
            ),
            None
        )

        recalls.append(
            1.0 if any(x["document_id"] in relevant for x in top5) else 0.0
        )
        reciprocal_ranks.append(
            1.0 / found_rank if found_rank is not None else 0.0
        )

        details.append({
            "query_id": qid,
            "relevant_document_ids": sorted(relevant),
            "top5_document_ids": [
                x["document_id"] for x in top5
            ],
            "first_relevant_rank": found_rank
        })

    return {
        "recall_at_5": float(np.mean(recalls)),
        "mrr_at_5": float(np.mean(reciprocal_ranks)),
        "query_count": len(ranked_results),
        "details": details
    }


def main():
    hybrid_path = TASK2 / "hybrid_results.json"
    reference_path = DATA / "evaluation" / "retrieval_reference_passages.jsonl"

    hybrid = json.load(hybrid_path.open(encoding="utf-8"))
    references = load_jsonl(reference_path)

    # Check that each public question has a reference.
    reference_ids = {x["query_id"] for x in references}
    hybrid_ids = {x["query_id"] for x in hybrid}
    if hybrid_ids != reference_ids:
        raise ValueError(
            f"Query mismatch. Hybrid={hybrid_ids}, references={reference_ids}"
        )

    print("Public questions:", len(hybrid))
    print("Candidate counts:", {
        x["query_id"]: len(x["results"]) for x in hybrid
    })

    # Keep original Hybrid candidate pool unchanged.
    baseline = calculate_metrics(hybrid, references)

    encoder = SentenceTransformer(MODEL_NAME)

    reranked = {"A": [], "B": []}

    for item in hybrid:
        question = item["question"]
        candidates = item["results"]

        q_emb = encoder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        p_emb = encoder.encode(
            [x["text"] for x in candidates],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        q_matrix = np.repeat(q_emb, len(candidates), axis=0)

        for config in ("A", "B"):
            model_path = TASK3 / f"reranker_config_{config}.joblib"
            model = joblib.load(model_path)

            features = make_features(q_matrix, p_emb, config)
            scores = model.predict_proba(features)[:, 1]

            scored = []
            for candidate, score in zip(candidates, scores):
                copy = dict(candidate)
                copy["reranker_score"] = float(score)
                scored.append(copy)

            scored.sort(
                key=lambda x: x["reranker_score"],
                reverse=True
            )

            reranked[config].append({
                "query_id": item["query_id"],
                "question": question,
                "results": scored
            })

    results = {
        "Hybrid": baseline,
        "Config_A": calculate_metrics(reranked["A"], references),
        "Config_B": calculate_metrics(reranked["B"], references)
    }

    for name, metrics in results.items():
        print(f"\n===== {name} =====")
        print("Recall@5:", round(metrics["recall_at_5"], 4))
        print("MRR@5:", round(metrics["mrr_at_5"], 4))
        for detail in metrics["details"]:
            print(
                detail["query_id"],
                "rank =", detail["first_relevant_rank"],
                "top5 =", detail["top5_document_ids"]
            )

    output = {
        "evaluation_type": "document-level known-positive-anchor evaluation",
        "candidate_policy": (
            "Original Hybrid candidates only; no reference passages inserted."
        ),
        "candidate_counts": {
            x["query_id"]: len(x["results"]) for x in hybrid
        },
        "results": {
            name: {
                "recall_at_5": metrics["recall_at_5"],
                "mrr_at_5": metrics["mrr_at_5"],
                "query_count": metrics["query_count"],
                "details": metrics["details"]
            }
            for name, metrics in results.items()
        },
        "reranked_results": reranked
    }

    output_path = TASK3 / "public_reranker_evaluation.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
