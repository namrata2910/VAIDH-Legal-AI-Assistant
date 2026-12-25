
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer, AutoModel


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT.parent / "Applied_AI_Student_Pack"
MEETING_DIR = PACK / "data" / "meetings"
ARTIFACT_DIR = ROOT / "artifacts" / "task4"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHECKPOINT = ARTIFACT_DIR / "best_contextual_classifier.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LENGTH = 192

# Use exactly the same label ordering as the training script.
schema = json.loads(
    (MEETING_DIR / "label_schema.json").read_text(encoding="utf-8")
)
labels = sorted(schema["labels"], key=lambda x: x["id"])
label_names = [item["name"] for item in labels]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class ContextualRoleClassifier(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(
            self.encoder.config.hidden_size,
            num_labels,
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        token_embeddings = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1)

        pooled = (token_embeddings * mask).sum(dim=1)
        pooled = pooled / mask.sum(dim=1).clamp(min=1)

        return self.classifier(self.dropout(pooled))


model = ContextualRoleClassifier(
    MODEL_NAME,
    len(label_names),
).to(DEVICE)

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )
)
model.eval()


# Load Client A meeting from the public evaluation split.
public_path = MEETING_DIR / "public_eval.jsonl"

meetings = [
    json.loads(line)
    for line in public_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

meeting = next(
    (m for m in meetings if m["meeting_id"] == "matter-a-meeting"),
    None,
)

if meeting is None:
    raise ValueError("Client A meeting 'matter-a-meeting' was not found.")

source_path = PACK / meeting["source_file"]
full_text = source_path.read_text(encoding="utf-8")

results = []

for span in meeting["spans"]:
    start = int(span["offset_start"])
    end = int(span["offset_end"])
    target_text = span["text"]

    if start < 0 or end > len(full_text) or start >= end:
        raise ValueError(
            f"Invalid offsets for span {span.get('span_id')}: {start}-{end}"
        )

    # Check that the supplied offsets point to the supplied text.
    actual_text = full_text[start:end]
    if actual_text != target_text:
        raise ValueError(
            f"Text/offset mismatch in span {span.get('span_id')}. "
            "Stopping to avoid incorrect source citations."
        )

    before = full_text[max(0, start - 450):start]
    after = full_text[end:min(len(full_text), end + 450)]

    contextual_text = (
        before
        + f" [SPEAKER: {span['speaker']}] [TARGET SPAN] "
        + target_text
        + " [/TARGET SPAN] "
        + after
    )

    encoded = tokenizer(
        contextual_text,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(
            encoded["input_ids"],
            encoded["attention_mask"],
        )
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())
    predicted_label = label_names[predicted_id]
    confidence = float(probabilities[predicted_id].item())

    results.append({
        "span_id": span.get("span_id", ""),
        "turn_id": span.get("turn_id", ""),
        "speaker": span["speaker"],
        "text": target_text,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 4),
        "start_offset": start,
        "end_offset": end,
        "source_file": meeting["source_file"],
        "annotation_label_for_evaluation_only": span["label"],
    })


# Group predictions under all 12 roles.
grouped = {label: [] for label in label_names}

for item in results:
    grouped[item["predicted_label"]].append(item)


# Save detailed JSON with source-linked spans.
output_json = {
    "meeting_id": meeting["meeting_id"],
    "meeting_date": meeting.get("meeting_date"),
    "source_file": meeting["source_file"],
    "model": MODEL_NAME,
    "checkpoint": str(CHECKPOINT),
    "total_spans": len(results),
    "groups": grouped,
    "all_predictions": results,
}

json_path = ARTIFACT_DIR / "client_a_structured_minutes.json"
json_path.write_text(
    json.dumps(output_json, indent=2, ensure_ascii=False),
    encoding="utf-8",
)


# Save a readable Markdown version.
display_names = {
    "OTHER": "Other meeting discussion",
    "FACT": "Reported facts and assertions",
    "LEGAL_REFERENCE": "Legal references",
    "LEGAL_INTERPRETATION": "Legal interpretations",
    "DOCUMENT_STATUS": "Document and evidence status",
    "ACTION_ITEM": "Action items",
    "DECISION": "Decisions",
    "RECOMMENDATION": "Recommendations",
    "OPEN_QUESTION": "Open questions",
    "RISK": "Risks",
    "SCHEDULED_EVENT": "Scheduled events",
    "DEADLINE": "Deadlines",
}

lines = [
    "# Client A — Structured Meeting Minutes",
    "",
    f"- Meeting ID: {meeting['meeting_id']}",
    f"- Meeting date: {meeting.get('meeting_date', 'Not specified')}",
    f"- Source: `{meeting['source_file']}`",
    f"- Classified spans: {len(results)}",
    "- Generated using the trained 12-label contextual classifier.",
    "- Items below are model classifications, not independent legal findings.",
    "",
]

for label in label_names:
    items = grouped[label]
    lines.append(f"## {display_names[label]}")
    lines.append("")

    if not items:
        lines.append("No spans classified under this category.")
        lines.append("")
        continue

    for item in items:
        lines.append(f"- **{item['speaker']}**: {item['text']}")
        lines.append(
            f"  - Span: `{item['span_id']}`; "
            f"offsets: `{item['start_offset']}-{item['end_offset']}`"
        )
        lines.append(
            f"  - Model confidence: `{item['confidence']:.4f}`"
        )

    lines.append("")

md_path = ARTIFACT_DIR / "client_a_structured_minutes.md"
md_path.write_text("\n".join(lines), encoding="utf-8")


# Report predicted label distribution.
print("\nCLIENT A MINUTES GENERATED")
print("Meeting:", meeting["meeting_id"])
print("Total spans:", len(results))
print("\nPredicted label distribution:")

for label in label_names:
    print(f"{label}: {len(grouped[label])}")

print("\nSaved:")
print(json_path)
print(md_path)
