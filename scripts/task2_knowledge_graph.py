
import json
import re
from pathlib import Path
from collections import defaultdict

import networkx as nx

from task2_bm25 import DATA_DIR, OUTPUT_DIR, load_jsonl, evaluate


TOP_K = 5
GRAPH_WEIGHT = 0.003
MAX_EXPANSION = 20


def normalize_citation(value):
    """Normalize citation text for exact matching."""
    value = value.lower()
    value = re.sub(r"[^a-z0-9]", "", value)
    return value


def extract_citation_aliases(citation_text):
    """Extract comma-separated citation identifiers."""
    if not citation_text:
        return []

    aliases = []

    for part in citation_text.split(","):
        normalized = normalize_citation(part)

        if len(normalized) >= 5:
            aliases.append(normalized)

    return list(set(aliases))


def build_graph(documents):
    graph = nx.Graph()

    citation_to_documents = defaultdict(list)

    for doc in documents:
        doc_id = doc["document_id"]

        graph.add_node(
            doc_id,
            node_type="document",
            title=doc.get("title", ""),
            document_type=doc.get("document_type", ""),
            court=doc.get("court", ""),
            decision_date=doc.get("decision_date"),
        )

        # Case-family relationship.
        family = doc.get("case_family_id")

        if family:
            family_node = f"family::{family}"

            graph.add_node(
                family_node,
                node_type="case_family"
            )

            graph.add_edge(
                doc_id,
                family_node,
                relation="belongs_to_family"
            )

        # Court relationship.
        court = doc.get("court")

        if court:
            court_node = f"court::{court}"

            graph.add_node(
                court_node,
                node_type="court"
            )

            graph.add_edge(
                doc_id,
                court_node,
                relation="decided_by"
            )

        # Document-type relationship.
        doc_type = doc.get("document_type")

        if doc_type:
            type_node = f"type::{doc_type}"

            graph.add_node(
                type_node,
                node_type="document_type"
            )

            graph.add_edge(
                doc_id,
                type_node,
                relation="has_document_type"
            )

        # Citation aliases are collected for exact matching.
        aliases = extract_citation_aliases(
            doc.get("citations", "")
        )

        for alias in aliases:
            citation_to_documents[alias].append(doc_id)

    # Connect documents only when an exact normalized
    # citation alias is shared.
    for alias, document_ids in citation_to_documents.items():
        unique_ids = list(set(document_ids))

        if len(unique_ids) < 2:
            continue

        citation_node = f"citation::{alias}"

        graph.add_node(
            citation_node,
            node_type="citation_alias"
        )

        for doc_id in unique_ids:
            graph.add_edge(
                doc_id,
                citation_node,
                relation="has_citation_alias"
            )

    return graph


def document_metadata_passes(doc, query):
    if query.get("court"):
        if doc.get("court") != query["court"]:
            return False

    if query.get("document_type"):
        if doc.get("document_type") != query["document_type"]:
            return False

    limit = query.get("decision_date_to")
    doc_date = doc.get("decision_date")

    if limit:
        if not doc_date or doc_date > limit:
            return False

    return True


def graph_neighbours(graph, document_id):
    """Return document nodes connected through citation aliases."""
    neighbours = set()

    for node in graph.neighbors(document_id):
        if graph.nodes[node].get("node_type") != "citation_alias":
            continue

        for other in graph.neighbors(node):
            if other != document_id:
                if graph.nodes[other].get("node_type") == "document":
                    neighbours.add(other)

    return neighbours


def main():
    print("=" * 65)
    print("VAIDH - TASK 2: KNOWLEDGE GRAPH")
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

    hybrid_path = OUTPUT_DIR / "hybrid_results.json"

    with hybrid_path.open("r", encoding="utf-8") as f:
        hybrid_records = json.load(f)

    hybrid_by_query = {
        item["query_id"]: item["results"]
        for item in hybrid_records
    }

    document_map = {
        doc["document_id"]: doc
        for doc in documents
    }

    # Build graph.
    graph = build_graph(documents)

    document_nodes = [
        node for node, data in graph.nodes(data=True)
        if data.get("node_type") == "document"
    ]

    citation_nodes = [
        node for node, data in graph.nodes(data=True)
        if data.get("node_type") == "citation_alias"
    ]

    print(f"\nGraph nodes: {graph.number_of_nodes()}")
    print(f"Graph edges: {graph.number_of_edges()}")
    print(f"Document nodes: {len(document_nodes)}")
    print(f"Citation alias nodes: {len(citation_nodes)}")

    # Save graph structure.
    graph_path = OUTPUT_DIR / "legal_knowledge_graph.graphml"
    
    # GraphML does not support None-valued attributes.
    graph_to_save = graph.copy()

    for node, attributes in graph_to_save.nodes(data=True):
        for key, value in list(attributes.items()):
            if value is None:
                attributes[key] = ""

    for source, target, attributes in graph_to_save.edges(data=True):
        for key, value in list(attributes.items()):
            if value is None:
                attributes[key] = ""

    nx.write_graphml(graph_to_save, graph_path)

    results_off = {}
    results_on = {}
    graph_records = []

    for query in queries:
        query_id = query["query_id"]

        original = hybrid_by_query.get(query_id, [])

        # Graph OFF: unchanged hybrid ranking.
        results_off[query_id] = original[:TOP_K]

        # Graph ON: expand using explicit citation relationships.
        candidate_scores = {}

        for item in original:
            doc_id = item["document_id"]

            candidate_scores[doc_id] = {
                "base": float(item["rrf_score"]),
                "graph_support": 0,
                "item": item
            }

        # Expand only from the existing top-five hybrid seeds.
        for seed in original:
            seed_id = seed["document_id"]

            neighbours = graph_neighbours(graph, seed_id)

            for neighbour_id in neighbours:
                doc = document_map.get(neighbour_id)

                if not doc:
                    continue

                if not document_metadata_passes(doc, query):
                    continue

                if neighbour_id not in candidate_scores:
                    candidate_scores[neighbour_id] = {
                        "base": 0.0,
                        "graph_support": 0,
                        "item": {
                            "document_id": neighbour_id,
                            "title": doc.get("title", ""),
                            "court": doc.get("court"),
                            "decision_date": doc.get("decision_date"),
                            "document_type": doc.get("document_type"),
                            "citations": doc.get("citations", ""),
                            "text": doc.get("text", "")[:3000],
                            "chunk_id": None,
                            "bm25_rank": None,
                            "dense_rank": None
                        }
                    }

                candidate_scores[neighbour_id]["graph_support"] += 1

        ranked = []

        for doc_id, data in candidate_scores.items():
            score = (
                data["base"]
                + GRAPH_WEIGHT * data["graph_support"]
            )

            item = dict(data["item"])
            item["graph_support"] = data["graph_support"]
            item["graph_score"] = round(score, 8)

            ranked.append((score, item))

        ranked.sort(key=lambda x: x[0], reverse=True)

        graph_results = []

        for rank, (_, item) in enumerate(ranked[:TOP_K], start=1):
            item["rank"] = rank
            graph_results.append(item)

        results_on[query_id] = graph_results

        graph_records.append({
            "query_id": query_id,
            "question": query["question"],
            "results": graph_results
        })

        print(f"\n{query_id}: Graph-enhanced results")

        for item in graph_results:
            print(
                f"Rank {item['rank']} | "
                f"Graph support: {item['graph_support']} | "
                f"{item['title']}"
            )

    metrics_off = evaluate(results_off, references)
    metrics_on = evaluate(results_on, references)

    comparison = {
        "graph_off": {
            "Recall@5": metrics_off["Recall@5"],
            "MRR@5": metrics_off["MRR@5"]
        },
        "graph_on": {
            "Recall@5": metrics_on["Recall@5"],
            "MRR@5": metrics_on["MRR@5"]
        },
        "graph_weight": GRAPH_WEIGHT,
        "graph_relation_used_for_expansion": "exact_shared_citation_alias",
        "note": (
            "Graph-on results use citation-neighbour expansion from "
            "the initial hybrid top-five. This is an experimental "
            "comparison, not a trained graph retriever."
        )
    }

    with (OUTPUT_DIR / "graph_results.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(graph_records, f, indent=2, ensure_ascii=False)

    with (OUTPUT_DIR / "graph_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("GRAPH ON/OFF COMPARISON")
    print("=" * 65)

    print("Graph OFF:")
    print("Recall@5:", metrics_off["Recall@5"])
    print("MRR@5:", metrics_off["MRR@5"])

    print("\nGraph ON:")
    print("Recall@5:", metrics_on["Recall@5"])
    print("MRR@5:", metrics_on["MRR@5"])

    print("\nSaved:")
    print(graph_path)
    print(OUTPUT_DIR / "graph_results.json")
    print(OUTPUT_DIR / "graph_metrics.json")


if __name__ == "__main__":
    main()
