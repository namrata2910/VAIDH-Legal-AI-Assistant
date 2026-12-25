
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from task2_bm25 import (
    DATA_DIR,
    OUTPUT_DIR,
    TOP_K,
    create_chunks,
    evaluate,
    load_jsonl,
    passes_filters,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("VAIDH - TASK 2: DENSE LEGAL RETRIEVAL")
    print("=" * 65)

    documents = load_jsonl(
        DATA_DIR / "clean_corpus" / "documents.jsonl"
    )

    queries = load_jsonl(
        DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
    )

    references = load_jsonl(
        DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"
    )

    print(f"\nLoaded documents: {len(documents)}")
    print(f"Loaded queries: {len(queries)}")

    # Create passages using the same chunking as BM25.
    chunks = []

    for document in documents:
        chunks.extend(create_chunks(document))

    print(f"Generated passages: {len(chunks)}")

    # Load embedding model.
    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    # Include document title in embedding input.
    passage_texts = [
        chunk["title"] + ". " + chunk["text"]
        for chunk in chunks
    ]

    print("\nGenerating passage embeddings...")

    passage_embeddings = model.encode(
        passage_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    passage_embeddings = np.asarray(
        passage_embeddings,
        dtype="float32"
    )

    # FAISS inner-product search on normalized vectors
    # is equivalent to cosine similarity.
    dimension = passage_embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(passage_embeddings)

    print("\nFAISS index created successfully.")
    print(f"Embedding dimension: {dimension}")
    print(f"Indexed passages: {index.ntotal}")

    results_by_query = {}
    all_results = []

    for query in queries:
        print(f"\nSearching: {query['query_id']}")

        query_embedding = model.encode(
            [query["question"]],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        # Search broadly first, then apply metadata filters.
        search_k = min(len(chunks), max(100, TOP_K * 20))

        scores, indices = index.search(
            query_embedding,
            search_k
        )

        candidates = []

        for score, chunk_index in zip(
            scores[0],
            indices[0]
        ):
            if chunk_index < 0:
                continue

            chunk = chunks[int(chunk_index)]

            if not passes_filters(chunk, query):
                continue

            candidates.append((float(score), chunk))

        # Highest cosine similarity first.
        candidates.sort(
            key=lambda item: item[0],
            reverse=True
        )

        # Keep one best passage per document.
        results = []
        seen_documents = set()

        for score, chunk in candidates:
            document_id = chunk["document_id"]

            if document_id in seen_documents:
                continue

            seen_documents.add(document_id)

            results.append({
                "rank": len(results) + 1,
                "score": round(score, 6),
                "document_id": document_id,
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "court": chunk["court"],
                "decision_date": chunk["decision_date"],
                "document_type": chunk["document_type"],
                "citations": chunk["citations"],
                "text": chunk["text"],
                "word_start": chunk["word_start"],
                "word_end": chunk["word_end"]
            })

            if len(results) >= TOP_K:
                break

        results_by_query[query["query_id"]] = results

        all_results.append({
            "query_id": query["query_id"],
            "question": query["question"],
            "results": results
        })

        print("-" * 65)

        for result in results:
            print(
                f"Rank {result['rank']} | "
                f"Cosine similarity: {result['score']} | "
                f"{result['title']}"
            )

        if not results:
            print("No matching documents found.")

    # Evaluate against supplied document-level anchors.
    metrics = evaluate(
        results_by_query,
        references
    )

    results_path = OUTPUT_DIR / "dense_results.json"
    metrics_path = OUTPUT_DIR / "dense_metrics.json"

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
    print("DENSE RETRIEVAL EVALUATION")
    print("=" * 65)

    print(f"Evaluation queries: {metrics['evaluation_queries']}")
    print(f"Recall@5: {metrics['Recall@5']}")
    print(f"MRR@5: {metrics['MRR@5']}")

    print("\nSaved:")
    print(results_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
