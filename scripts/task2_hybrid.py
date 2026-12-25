
import json
from pathlib import Path

from task2_bm25 import OUTPUT_DIR, load_jsonl, evaluate


RRF_K = 60
TOP_K = 5


def load_results(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing results file: {path}\n"
            "Run the BM25 and dense scripts first."
        )

    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    return {
        item["query_id"]: item["results"]
        for item in records
    }


def reciprocal_rank_fusion(bm25_results, dense_results):
    fused = {}

    for method_results in (bm25_results, dense_results):
        for rank, result in enumerate(method_results, start=1):
            doc_id = result["document_id"]

            if doc_id not in fused:
                fused[doc_id] = {
                    "document_id": doc_id,
                    "title": result["title"],
                    "court": result.get("court"),
                    "decision_date": result.get("decision_date"),
                    "document_type": result.get("document_type"),
                    "citations": result.get("citations"),
                    "text": result.get("text"),
                    "chunk_id": result.get("chunk_id"),
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "dense_rank": None
                }

            fused[doc_id]["rrf_score"] += 1.0 / (
                RRF_K + rank
            )

            if method_results is bm25_results:
                fused[doc_id]["bm25_rank"] = rank
            else:
                fused[doc_id]["dense_rank"] = rank

    ranked = sorted(
        fused.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    output = []

    for rank, item in enumerate(ranked[:TOP_K], start=1):
        item["rank"] = rank
        item["rrf_score"] = round(item["rrf_score"], 8)
        output.append(item)

    return output


def main():
    print("=" * 65)
    print("VAIDH - TASK 2: HYBRID RETRIEVAL (RRF)")
    print("=" * 65)

    bm25_path = OUTPUT_DIR / "bm25_results.json"
    dense_path = OUTPUT_DIR / "dense_results.json"

    bm25_results = load_results(bm25_path)
    dense_results = load_results(dense_path)

    from task2_bm25 import DATA_DIR

    queries = load_jsonl(
        DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
    )

    references = load_jsonl(
        DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"
    )

    results_by_query = {}
    all_results = []

    for query in queries:
        query_id = query["query_id"]

        fused_results = reciprocal_rank_fusion(
            bm25_results.get(query_id, []),
            dense_results.get(query_id, [])
        )

        results_by_query[query_id] = fused_results

        all_results.append({
            "query_id": query_id,
            "question": query["question"],
            "results": fused_results
        })

        print(f"\n{query_id}: {query['question']}")
        print("-" * 65)

        for result in fused_results:
            print(
                f"Rank {result['rank']} | "
                f"RRF: {result['rrf_score']} | "
                f"BM25 rank: {result['bm25_rank']} | "
                f"Dense rank: {result['dense_rank']} | "
                f"{result['title']}"
            )

    metrics = evaluate(
        results_by_query,
        references
    )

    results_path = OUTPUT_DIR / "hybrid_results.json"
    metrics_path = OUTPUT_DIR / "hybrid_metrics.json"

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(
            all_results,
            f,
            indent=2,
            ensure_ascii=False
        )

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            metrics,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("HYBRID RETRIEVAL EVALUATION")
    print("=" * 65)
    print(f"Evaluation queries: {metrics['evaluation_queries']}")
    print(f"Recall@5: {metrics['Recall@5']}")
    print(f"MRR@5: {metrics['MRR@5']}")

    print("\nSaved:")
    print(results_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
