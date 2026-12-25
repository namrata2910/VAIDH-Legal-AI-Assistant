
import json
import re
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Applied_AI_Student_Pack" / "data"
OUT = ROOT / "artifacts" / "task3"
OUT.mkdir(parents=True, exist_ok=True)

docs = {
    d["document_id"]: d
    for d in (
        json.loads(line)
        for line in (DATA / "clean_corpus" / "documents.jsonl")
        .read_text(encoding="utf-8").splitlines()
    )
}

splits = [
    json.loads(line)
    for line in (DATA / "clean_corpus" / "splits.jsonl")
    .read_text(encoding="utf-8").splitlines()
]

train_ids = {
    x["document_id"] for x in splits if x["split"] == "train"
}

family_docs = {}
for doc_id in train_ids:
    d = docs[doc_id]
    family_docs.setdefault(d["case_family_id"], []).append(d)

# Six training questions from six separate families.
# Three validation questions from two held-out families.
questions = [
    {
        "id": "TR01", "family": "family-33e1f2303dc90777",
        "split": "train",
        "question": "Why was a Bar Association's resolution expressing want of confidence in judicial officers treated as contempt of court?",
        "anchor": "sc-02cb57b113ddae02",
        "start": 12641, "end": 12954
    },
    {
        "id": "TR02", "family": "family-8af613e8043afb21",
        "split": "train",
        "question": "Why did the earlier Velliappa decision consider prosecution of a company problematic?",
        "anchor": "sc-03d72be4fab2889e",
        "start": 23485, "end": 23720
    },
    {
        "id": "TR03", "family": "family-944b723c7f066c92",
        "split": "train",
        "question": "Which forum was held to have exclusive jurisdiction over the earlier liabilities of the erstwhile insurance companies?",
        "anchor": "sc-04aa1bcb8d622040",
        "start": 1084, "end": 1386
    },
    {
        "id": "TR04", "family": "family-4e655fc38bcb1296",
        "split": "train",
        "question": "When did the sale become complete under the registration analysis in Ram Saran Lall?",
        "anchor": "sc-053834f2b5372087",
        "start": 8214, "end": 8555
    },
    {
        "id": "TR05", "family": "family-b1350036e3e1e211",
        "split": "train",
        "question": "What constitutional issue was considered in relation to compulsory prison labour?",
        "anchor": "sc-10cf092d7ab21198",
        "start": 16422, "end": 16680
    },
    {
        "id": "TR07", "family": "family-91d96c2fa6dbc7fc",
        "split": "train",
        "question": "What criminal charges were brought against Surja Ram and his sons?",
        "anchor": "sc-06e98281786c17f0",
        "start": 535, "end": 1300
    },
    {
        "id": "TR08", "family": "family-b1350036e3e1e211",
        "split": "train",
        "question": "What did the Court say about prisoners' entitlement to wages for their labour?",
        "anchor": "sc-10cf092d7ab21198",
        "start": 22728, "end": 23035
    },
    {
        "id": "VA01", "family": "family-13fa51170921fcb7",
        "split": "validation",
        "question": "According to the Sheodan Singh principle discussed in this judgment, what cannot be done once a decree has attained finality?",
        "anchor": "sc-063a67367afddce7",
        "start": 17592, "end": 17845
    },
    {
        "id": "VA02", "family": "family-13fa51170921fcb7",
        "split": "validation",
        "question": "In the absence of cross appeals or cross objections, could the First Appellate Court grant specific performance that the trial court had not granted?",
        "anchor": "sc-063a67367afddce7",
        "start": 25830, "end": 26175
    },
    {
        "id": "VA03", "family": "family-4190836a91a18b26",
        "split": "validation",
        "question": "What subscription-payment condition affected continued trade-union membership?",
        "anchor": "sc-122e8bffe47141a6",
        "start": 27594, "end": 28108
    }
]

# Validate split isolation.
train_families = {
    q["family"] for q in questions if q["split"] == "train"
}
val_families = {
    q["family"] for q in questions if q["split"] == "validation"
}
assert len(train_families) >= 5
assert len(val_families) >= 2
assert train_families.isdisjoint(val_families)

# Candidate passage extraction.
def make_chunks(doc, size=650, stride=450):
    text = doc["text"]
    chunks = []
    for start in range(0, len(text), stride):
        end = min(len(text), start + size)
        passage = text[start:end].strip()
        if len(passage) >= 180:
            chunks.append((start, end, passage))
        if end == len(text):
            break
    return chunks

# Only training documents are eligible for both training and validation.
eligible_docs = [docs[x] for x in train_ids]
all_chunks = []
for d in eligible_docs:
    for start, end, passage in make_chunks(d):
        all_chunks.append({
            "document_id": d["document_id"],
            "case_family_id": d["case_family_id"],
            "start": start,
            "end": end,
            "passage": passage
        })

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=100000
)

matrix = vectorizer.fit_transform(
    [c["passage"] for c in all_chunks]
)

rows = []

for q in questions:
    anchor_doc = docs[q["anchor"]]
    text = anchor_doc["text"]

    if q["end"] > len(text):
        raise ValueError(f"Invalid anchor offsets: {q['id']}")

    positive = text[q["start"]:q["end"]]

    # Exact source-anchor validation.
    if len(positive.strip()) < 100:
        raise ValueError(f"Anchor too short: {q['id']}")

    rows.append({
        "question_id": q["id"],
        "question": q["question"],
        "document_id": q["anchor"],
        "case_family_id": q["family"],
        "passage": positive,
        "start_offset": q["start"],
        "end_offset": q["end"],
        "proposed_label": 1,
        "reason": "Proposed source-anchored positive; verify that it fully answers the question.",
        "split": q["split"],
        "review_status": "pending_review"
    })

    query_vector = vectorizer.transform([q["question"]])
    similarities = cosine_similarity(query_vector, matrix).ravel()

    # Exclude the positive document and every passage from its family.
    eligible = [
        i for i, c in enumerate(all_chunks)
        if c["case_family_id"] != q["family"]
    ]

    ranked = sorted(
        eligible,
        key=lambda i: similarities[i],
        reverse=True
    )

    selected = []
    seen_docs = set()

    for idx in ranked:
        c = all_chunks[idx]
        if c["document_id"] in seen_docs:
            continue

        selected.append((c, float(similarities[idx])))
        seen_docs.add(c["document_id"])

        if len(selected) == 5:
            break

    for c, score in selected:
        rows.append({
            "question_id": q["id"],
            "question": q["question"],
            "document_id": c["document_id"],
            "case_family_id": c["case_family_id"],
            "passage": c["passage"],
            "start_offset": c["start"],
            "end_offset": c["end"],
            "proposed_label": 0,
            "reason": (
                f"TF-IDF hard-negative candidate; cosine similarity={score:.4f}. "
                "Manually verify that this passage does not answer the question."
            ),
            "split": q["split"],
            "review_status": "pending_review"
        })

csv_path = OUT / "reranker_pairs_review.csv"
fields = [
    "question_id", "question", "document_id", "case_family_id",
    "passage", "start_offset", "end_offset",
    "proposed_label", "reason", "split", "review_status"
]

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("Draft rows:", len(rows))
print("Questions:", len(questions))
print("Training questions:", sum(q["split"] == "train" for q in questions))
print("Validation questions:", sum(q["split"] == "validation" for q in questions))
print("Training families:", len(train_families))
print("Validation families:", len(val_families))
print("Family overlap:", train_families & val_families)
print("Rows per question:")
for q in questions:
    print(q["id"], sum(r["question_id"] == q["id"] for r in rows))
print("Saved:", csv_path)
print("All labels remain pending manual review.")
