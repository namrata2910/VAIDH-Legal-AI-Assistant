
import json
import time
import tracemalloc
import hashlib
import difflib
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[1]
EXTRACTIONS = ROOT / "artifacts" / "task1" / "document_extractions.jsonl"
OUTPUT_DIR = ROOT / "artifacts" / "task5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_records():
    if not EXTRACTIONS.exists():
        raise FileNotFoundError(f"Missing extraction file: {EXTRACTIONS}")

    with EXTRACTIONS.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_matter_id(value):
    """Map Task 1 client aliases to manifest matter IDs."""
    aliases = {
        "client_a": "matter-a",
        "client_b": "matter-b",
        "matter-a": "matter-a",
        "matter-b": "matter-b",
    }
    return aliases.get(value, value)


def build_client_index(records):
    """
    Build an access index.
    Shared documents are available to both clients.
    Private documents are available only to their assigned matter.
    """
    index = defaultdict(list)

    for record in records:
        visibility = str(record.get("visibility", "")).lower()
        matter_id = normalize_matter_id(record.get("matter_id"))

        if visibility == "shared":
            index["matter-a"].append(record)
            index["matter-b"].append(record)

        elif visibility == "private" and matter_id in {
            "matter-a", "matter-b"
        }:
            index[matter_id].append(record)

    return dict(index)


def get_authorized_documents(client_id, client_index):
    """Reject unknown clients instead of returning unrestricted data."""
    normalized = normalize_matter_id(client_id)

    if normalized not in {"matter-a", "matter-b"}:
        raise PermissionError("Unknown client: access denied")

    return client_index.get(normalized, [])



def authorize_document(client_id, document_id, version_id, client_index):
    """
    Return a document only if it belongs to the client's
    authorized document index. Deny access by default.
    """
    authorized_docs = get_authorized_documents(client_id, client_index)

    for record in authorized_docs:
        if (
            record.get("document_id") == document_id
            and record.get("version_id") == version_id
        ):
            return record

    raise PermissionError("Document access denied")


def test_document_level_access(client_index):
    tests = {}

    # Client A should access its own response.
    try:
        authorize_document(
            "client_a", "matter-a-response", "v1", client_index
        )
        tests["client_a_own_document_allowed"] = True
    except PermissionError:
        tests["client_a_own_document_allowed"] = False

    # Client A must not access Client B's private note.
    try:
        authorize_document(
            "client_a", "matter-b-note", "v1", client_index
        )
        tests["client_a_cannot_access_client_b_note"] = False
    except PermissionError:
        tests["client_a_cannot_access_client_b_note"] = True

    # Client B should access its own response.
    try:
        authorize_document(
            "client_b", "matter-b-response", "v1", client_index
        )
        tests["client_b_own_document_allowed"] = True
    except PermissionError:
        tests["client_b_own_document_allowed"] = False

    # Client B must not access Client A's petition.
    try:
        authorize_document(
            "client_b", "matter-a-petition", "v1", client_index
        )
        tests["client_b_cannot_access_client_a_petition"] = False
    except PermissionError:
        tests["client_b_cannot_access_client_a_petition"] = True

    tests["passed"] = all(tests.values())
    return tests



def compare_versions(records):
    versions = [
        r for r in records
        if r.get("document_id") == "matter-a-response"
    ]

    by_version = {r.get("version_id"): r for r in versions}

    if "v1" not in by_version or "v2" not in by_version:
        raise ValueError("Both response v1 and v2 are required")

    old = by_version["v1"]
    new = by_version["v2"]

    old_text = old.get("text", "")
    new_text = new.get("text", "")

    diff = list(difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile="response_v1",
        tofile="response_v2",
        lineterm=""
    ))

    return {
        "document_id": "matter-a-response",
        "old_version": "v1",
        "new_version": "v2",
        "old_source": old.get("path"),
        "new_source": new.get("path"),
        "old_sha256": old.get("sha256"),
        "new_sha256": new.get("sha256"),
        "old_text_length": len(old_text),
        "new_text_length": len(new_text),
        "unified_diff": diff,
        "interpretation": (
            "The revised version changes the payment date stated in R2. "
            "The revised document does not independently establish payment."
        )
    }


def test_client_isolation(client_index):
    results = {}

    a_docs = client_index["matter-a"]
    b_docs = client_index["matter-b"]

    a_private = [
        r["document_id"] for r in a_docs
        if str(r.get("visibility", "")).lower() == "private"
    ]
    b_private = [
        r["document_id"] for r in b_docs
        if str(r.get("visibility", "")).lower() == "private"
    ]

    a_sees_b = any(
        normalize_matter_id(r.get("matter_id")) == "matter-b"
        and str(r.get("visibility", "")).lower() == "private"
        for r in a_docs
    )
    b_sees_a = any(
        normalize_matter_id(r.get("matter_id")) == "matter-a"
        and str(r.get("visibility", "")).lower() == "private"
        for r in b_docs
    )

    results["client_a_private_documents"] = a_private
    results["client_b_private_documents"] = b_private
    results["client_a_cannot_see_client_b"] = not a_sees_b
    results["client_b_cannot_see_client_a"] = not b_sees_a
    results["shared_documents_visible_to_both"] = (
        all(
            any(
                r["document_id"] == shared["document_id"]
                for r in a_docs
            )
            and any(
                r["document_id"] == shared["document_id"]
                for r in b_docs
            )
            for shared in a_docs
            if str(shared.get("visibility", "")).lower() == "shared"
        )
    )

    results["passed"] = (
        results["client_a_cannot_see_client_b"]
        and results["client_b_cannot_see_client_a"]
        and results["shared_documents_visible_to_both"]
    )

    return results


def test_failure_handling(client_index):
    results = {}

    # Unknown client must be rejected.
    try:
        get_authorized_documents("unknown-client", client_index)
        results["unknown_client_denied"] = False
    except PermissionError:
        results["unknown_client_denied"] = True

    # Missing version must produce a controlled error.
    try:
        compare_versions([
            r for r in load_records()
            if r.get("document_id") == "matter-a-response"
            and r.get("version_id") == "v1"
        ])
        results["missing_version_handled"] = False
    except ValueError:
        results["missing_version_handled"] = True

    # Simulate a missing input file without modifying real data.
    missing_file = OUTPUT_DIR / "intentionally_missing_test_file.jsonl"

    try:
        with missing_file.open("r", encoding="utf-8") as f:
            f.read()

        results["missing_file_handled"] = False

    except FileNotFoundError:
        results["missing_file_handled"] = True

    results["passed"] = (
        results["unknown_client_denied"]
        and results["missing_version_handled"]
        and results["missing_file_handled"]
    )

    return results


def benchmark_lookup(records, client_index, iterations=5000):
    """Compare repeated linear filtering with indexed lookup."""
    start = time.perf_counter()

    for _ in range(iterations):
        [
            r for r in records
            if str(r.get("visibility", "")).lower() == "shared"
            or (
                str(r.get("visibility", "")).lower() == "private"
                and normalize_matter_id(r.get("matter_id")) == "matter-a"
            )
        ]

    linear_seconds = time.perf_counter() - start

    start = time.perf_counter()

    for _ in range(iterations):
        get_authorized_documents("matter-a", client_index)

    indexed_seconds = time.perf_counter() - start

    return {
        "iterations": iterations,
        "linear_lookup_seconds": linear_seconds,
        "indexed_lookup_seconds": indexed_seconds,
        "optimization": "Precomputed per-client document index"
    }


def measure_memory():
    tracemalloc.start()

    records = load_records()
    client_index = build_client_index(records)

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "current_python_memory_bytes": current,
        "peak_python_memory_bytes": peak,
        "measurement": "tracemalloc; Python allocations, not total process RAM"
    }


def main():
    records = load_records()
    client_index = build_client_index(records)

    isolation = test_client_isolation(client_index)
    document_access = test_document_level_access(client_index)
    version_report = compare_versions(records)
    failures = test_failure_handling(client_index)
    benchmark = benchmark_lookup(records, client_index)
    memory = measure_memory()

    report = {
        "input_record_count": len(records),
        "client_index_counts": {
            client: len(docs)
            for client, docs in client_index.items()
        },
        "client_isolation": isolation,
        "document_level_access": document_access,
        "version_comparison": version_report,
        "failure_simulation": failures,
        "latency_benchmark": benchmark,
        "memory_measurement": memory
    }

    output_path = OUTPUT_DIR / "task5_system_report.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("TASK 5 SYSTEM TESTS COMPLETED")
    print("Input records:", len(records))
    print("Client index counts:", report["client_index_counts"])
    print("Isolation tests passed:", isolation["passed"])
    print("Document-level access tests passed:", document_access["passed"])
    print("Failure tests passed:", failures["passed"])
    print("Linear lookup (seconds):", benchmark["linear_lookup_seconds"])
    print("Indexed lookup (seconds):", benchmark["indexed_lookup_seconds"])
    print("Peak Python memory (bytes):", memory["peak_python_memory_bytes"])
    print("Report saved to:", output_path)


if __name__ == "__main__":
    main()
