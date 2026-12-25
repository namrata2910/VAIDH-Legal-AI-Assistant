
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from datetime import date


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR.parent / "Applied_AI_Student_Pack" / "data"

DOCUMENTS_FILE = DATA_DIR / "clean_corpus" / "documents.jsonl"
QUERIES_FILE = DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
REFERENCES_FILE = DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"

OUTPUT_DIR = PROJECT_DIR / "artifacts" / "task2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 5
CHUNK_WORDS = 450
OVERLAP_WORDS = 80


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


# ---------------------------------------------------------
# TEXT PROCESSING
# ---------------------------------------------------------

def tokenize(text):
    text = text.lower()
    return re.findall(r"[a-z0-9]+", text)


def create_chunks(document):
    words = document.get("text", "").split()

    if not words:
        return []

    chunks = []
    start = 0
    chunk_id = 0
    step = CHUNK_WORDS - OVERLAP_WORDS

    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        chunk_text = " ".join(words[start:end])

        chunks.append({
            "chunk_id": f"{document['document_id']}_chunk_{chunk_id}",
            "document_id": document["document_id"],
            "case_family_id": document.get("case_family_id"),
            "title": document.get("title", ""),
            "court": document.get("court", ""),
            "decision_date": document.get("decision_date"),
            "document_type": document.get("document_type", ""),
            "language": document.get("language", ""),
            "citations": document.get("citations", ""),
            "text": chunk_text,
            "word_start": start,
            "word_end": end
        })

        chunk_id += 1

        if end == len(words):
            break

        start += step

    return chunks


# ---------------------------------------------------------
# METADATA FILTERING
# ---------------------------------------------------------

def passes_filters(chunk, query):
    requested_court = query.get("court")
    if requested_court:
        if chunk.get("court") != requested_court:
            return False

    requested_type = query.get("document_type")
    if requested_type:
        if chunk.get("document_type") != requested_type:
            return False

    date_limit = query.get("decision_date_to")
    document_date = chunk.get("decision_date")

    if date_limit:
        if not document_date:
            return False

        try:
            if date.fromisoformat(document_date) > date.fromisoformat(date_limit):
                return False
        except ValueError:
            return False

    return True


# ---------------------------------------------------------
# BM25 IMPLEMENTATION
# ---------------------------------------------------------

class BM25:
    def __init__(self, tokenized_documents, k1=1.5, b=0.75):
        self.documents = tokenized_documents
        self.k1 = k1
        self.b = b

        self.doc_lengths = [len(doc) for doc in tokenized_documents]
        self.avgdl = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths else 0
        )

        self.doc_freq = Counter()

        for doc in tokenized_documents:
            for term in set(doc):
                self.doc_freq[term] += 1

        self.N = len(tokenized_documents)

    def score(self, query_tokens, document_index):
        doc = self.documents[document_index]
        frequencies = Counter(doc)
        doc_length = self.doc_lengths[document_index]

        score = 0.0

        for term in query_tokens:
            frequency = frequencies.get(term, 0)

            if frequency == 0:
                continue

            df = self.doc_freq.get(term, 0)

            idf = math.log(
                1 + (self.N - df + 0.5) / (df + 0.5)
            )

            denominator = frequency + self.k1 * (
                1 - self.b + self.b * doc_length / max(self.avgdl, 1)
            )

            score += idf * (
                frequency * (self.k1 + 1)
            ) / denominator

        return score


# ---------------------------------------------------------
# RETRIEVAL
# ---------------------------------------------------------

def retrieve(query, chunks, bm25, tokenized_chunks, top_k=TOP_K):
    query_tokens = tokenize(query["question"])

    candidates = []

    for i, chunk in enumerate(chunks):
        if not passes_filters(chunk, query):
            continue

        score = bm25.score(query_tokens, i)

        if score > 0:
            candidates.append((score, chunk))

    candidates.sort(key=lambda item: item[0], reverse=True)

    # Return unique documents, retaining the highest-scoring chunk.
    results = []
    seen_documents = set()

    for score, chunk in candidates:
        doc_id = chunk["document_id"]

        if doc_id in seen_documents:
            continue

        seen_documents.add(doc_id)

        results.append({
            "rank": len(results) + 1,
            "score": round(score, 6),
            "document_id": doc_id,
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

        if len(results) >= top_k:
            break

    return results


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def evaluate(results_by_query, references):
    reference_map = {
        item["query_id"]: {
            passage["document_id"]
            for passage in item.get("relevant_passages", [])
        }
        for item in references
    }

    recalls = []
    reciprocal_ranks = []
    evaluated = []

    for query_id, results in results_by_query.items():
        relevant = reference_map.get(query_id, set())

        if not relevant:
            continue

        retrieved_ids = [
            result["document_id"] for result in results
        ]

        hits = len(set(retrieved_ids) & relevant)
        recall = hits / len(relevant)

        reciprocal_rank = 0.0

        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant:
                reciprocal_rank = 1.0 / rank
                break

        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)

        evaluated.append({
            "query_id": query_id,
            "relevant_documents": sorted(relevant),
            "retrieved_documents": retrieved_ids,
            "hits": hits,
            "recall_at_5": round(recall, 4),
            "reciprocal_rank": round(reciprocal_rank, 4)
        })

    return {
        "evaluation_queries": len(evaluated),
        "Recall@5": round(sum(recalls) / len(recalls), 4) if recalls else 0,
        "MRR@5": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
        if reciprocal_ranks else 0,
        "per_query": evaluated
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("VAIDH - TASK 2: BM25 LEGAL RETRIEVAL")
    print("=" * 65)

    documents = load_jsonl(DOCUMENTS_FILE)
    queries = load_jsonl(QUERIES_FILE)
    references = load_jsonl(REFERENCES_FILE)

    print(f"\nLoaded documents: {len(documents)}")
    print(f"Loaded queries: {len(queries)}")

    chunks = []

    for document in documents:
        chunks.extend(create_chunks(document))

    print(f"Generated passages: {len(chunks)}")

    tokenized_chunks = [
        tokenize(chunk["title"] + " " + chunk["text"])
        for chunk in chunks
    ]

    bm25 = BM25(tokenized_chunks)

    print("\nBM25 index created successfully.")

    results_by_query = {}
    all_results = []

    for query in queries:
        results = retrieve(
            query,
            chunks,
            bm25,
            tokenized_chunks
        )

        results_by_query[query["query_id"]] = results

        all_results.append({
            "query_id": query["query_id"],
            "question": query["question"],
            "results": results
        })

        print(f"\n{query['query_id']}: {query['question']}")
        print("-" * 65)

        for result in results:
            print(
                f"Rank {result['rank']} | "
                f"Score: {result['score']} | "
                f"{result['title']}"
            )

        if not results:
            print("No matching documents found.")

    metrics = evaluate(results_by_query, references)

    results_path = OUTPUT_DIR / "bm25_results.json"
    metrics_path = OUTPUT_DIR / "bm25_metrics.json"

    with results_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("BM25 EVALUATION")
    print("=" * 65)
    print(f"Evaluation queries: {metrics['evaluation_queries']}")
    print(f"Recall@5: {metrics['Recall@5']}")
    print(f"MRR@5: {metrics['MRR@5']}")

    print("\nSaved:")
    print(results_path)
    print(metrics_path)


if __name__ == "__main__":
    main()
