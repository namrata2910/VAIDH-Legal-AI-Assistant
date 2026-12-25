
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from tqdm import tqdm


# ---------------------------------------------------------
# 1. Paths and reproducibility
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT.parent / "Applied_AI_Student_Pack"
MEETING_DIR = PACK / "data" / "meetings"
ARTIFACT_DIR = ROOT / "artifacts" / "task4"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 192
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


# ---------------------------------------------------------
# 2. Read label schema
# ---------------------------------------------------------

schema = json.loads(
    (MEETING_DIR / "label_schema.json").read_text(encoding="utf-8")
)

labels = sorted(schema["labels"], key=lambda x: x["id"])
label_names = [item["name"] for item in labels]
label_to_id = {name: i for i, name in enumerate(label_names)}
id_to_label = {i: name for name, i in label_to_id.items()}

NUM_LABELS = len(label_names)

print("Labels:", label_names)


# ---------------------------------------------------------
# 3. Load meetings and construct contextual span examples
# ---------------------------------------------------------

def load_jsonl(filename):
    path = MEETING_DIR / filename
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_examples(filename):
    meetings = load_jsonl(filename)
    examples = []

    source_cache = {}

    for meeting in meetings:
        source_file = meeting["source_file"]

        if source_file not in source_cache:
            source_path = PACK / source_file
            if not source_path.exists():
                raise FileNotFoundError(
                    f"Meeting source file not found: {source_path}"
                )
            source_cache[source_file] = source_path.read_text(
                encoding="utf-8"
            )

        full_text = source_cache[source_file]

        for span in meeting["spans"]:
            start = int(span["offset_start"])
            end = int(span["offset_end"])
            target_text = span["text"]
            label = span["label"]

            if label not in label_to_id:
                raise ValueError(f"Unknown label: {label}")

            if start < 0 or end > len(full_text) or start >= end:
                raise ValueError(
                    f"Invalid offsets in {meeting['meeting_id']}: "
                    f"{start}-{end}"
                )

            # Use surrounding meeting text to provide context.
            left = max(0, start - 450)
            right = min(len(full_text), end + 450)

            before = full_text[left:start]
            after = full_text[end:right]

            # Explicitly mark the target span.
            contextual_text = (
                before
                + f" [SPEAKER: {span['speaker']}] [TARGET SPAN] "
                + target_text
                + " [/TARGET SPAN] "
                + after
            )

            examples.append({
                "meeting_id": meeting["meeting_id"],
                "source_file": source_file,
                "span_id": span.get("span_id", ""),
                "start": start,
                "end": end,
                "text": target_text,
                "context": contextual_text,
                "label": label_to_id[label],
            })

    return examples


train_examples = load_examples("train.jsonl")
dev_examples = load_examples("dev.jsonl")
public_examples = load_examples("public_eval.jsonl")

print("\nLoaded examples:")
print("Train:", len(train_examples))
print("Dev:", len(dev_examples))
print("Public evaluation:", len(public_examples))


# ---------------------------------------------------------
# 4. Load pretrained encoder and tokenizer
# ---------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME)

hidden_size = encoder.config.hidden_size
print("Encoder hidden size:", hidden_size)


def encode_texts(texts, model, batch_size=BATCH_SIZE):
    model.eval()
    all_embeddings = []

    with torch.no_grad():
        for start in tqdm(
            range(0, len(texts), batch_size),
            desc="Creating frozen embeddings"
        ):
            batch = texts[start:start + batch_size]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            outputs = model(**inputs)

            # Mean pooling with attention-mask handling.
            token_embeddings = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)

            summed = (token_embeddings * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)
            pooled = summed / counts

            all_embeddings.append(pooled.cpu().numpy())

    return np.vstack(all_embeddings)


# ---------------------------------------------------------
# 5. Initial baseline: frozen encoder + Logistic Regression
# ---------------------------------------------------------

print("\nPreparing initial frozen-encoder baseline...")

train_texts = [x["context"] for x in train_examples]
dev_texts = [x["context"] for x in dev_examples]
public_texts = [x["context"] for x in public_examples]

X_train = encode_texts(train_texts, encoder)
X_dev = encode_texts(dev_texts, encoder)
X_public = encode_texts(public_texts, encoder)

y_train = np.array([x["label"] for x in train_examples])
y_dev = np.array([x["label"] for x in dev_examples])
y_public = np.array([x["label"] for x in public_examples])

baseline = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=SEED,
)

baseline.fit(X_train, y_train)

baseline_dev_pred = baseline.predict(X_dev)

baseline_dev_macro_f1 = f1_score(
    y_dev,
    baseline_dev_pred,
    average="macro",
    zero_division=0,
)

print("Initial baseline dev macro-F1:", round(baseline_dev_macro_f1, 4))

joblib.dump(
    baseline,
    ARTIFACT_DIR / "initial_frozen_encoder_classifier.joblib"
)


# ---------------------------------------------------------
# 6. Dataset for contextual fine-tuning
# ---------------------------------------------------------

class SpanDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        item = self.examples[index]

        encoded = tokenizer(
            item["context"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(item["label"], dtype=torch.long),
        }


train_loader = DataLoader(
    SpanDataset(train_examples),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

dev_loader = DataLoader(
    SpanDataset(dev_examples),
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# ---------------------------------------------------------
# 7. Contextual classifier
# ---------------------------------------------------------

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
    NUM_LABELS,
).to(DEVICE)


# Class weights reduce the effect of label imbalance.
counts = np.bincount(y_train, minlength=NUM_LABELS)
class_weights = len(y_train) / (
    NUM_LABELS * np.maximum(counts, 1)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
)


# ---------------------------------------------------------
# 8. Validation helper
# ---------------------------------------------------------

def predict_loader(model, loader):
    model.eval()
    predictions = []
    actual = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels_batch = batch["label"].cpu().numpy()

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1).cpu().numpy()

            predictions.extend(preds.tolist())
            actual.extend(labels_batch.tolist())

    return np.array(actual), np.array(predictions)


# ---------------------------------------------------------
# 9. Fine-tune the contextual encoder
# ---------------------------------------------------------

best_dev_f1 = -1.0
best_epoch = 0
history = []

print("\nStarting contextual fine-tuning...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch in progress:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        targets = batch["label"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=round(loss.item(), 4))

    actual, predicted = predict_loader(model, dev_loader)

    dev_macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0,
    )

    average_loss = total_loss / max(len(train_loader), 1)

    history.append({
        "epoch": epoch + 1,
        "training_loss": average_loss,
        "dev_macro_f1": dev_macro_f1,
    })

    print(
        f"Epoch {epoch + 1}: "
        f"loss={average_loss:.4f}, "
        f"dev_macro_f1={dev_macro_f1:.4f}"
    )

    if dev_macro_f1 > best_dev_f1:
        best_dev_f1 = dev_macro_f1
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            ARTIFACT_DIR / "best_contextual_classifier.pt",
        )


# ---------------------------------------------------------
# 10. Load best checkpoint and evaluate
# ---------------------------------------------------------

model.load_state_dict(
    torch.load(
        ARTIFACT_DIR / "best_contextual_classifier.pt",
        map_location=DEVICE,
        weights_only=True,
    )
)

model.eval()

public_loader = DataLoader(
    SpanDataset(public_examples),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

public_actual, public_predicted = predict_loader(
    model,
    public_loader,
)

public_macro_f1 = f1_score(
    public_actual,
    public_predicted,
    average="macro",
    zero_division=0,
)

baseline_public_pred = baseline.predict(X_public)

baseline_public_macro_f1 = f1_score(
    y_public,
    baseline_public_pred,
    average="macro",
    zero_division=0,
)


# ---------------------------------------------------------
# 11. Save reports
# ---------------------------------------------------------

report = {
    "model": MODEL_NAME,
    "task": "12-label contextual semantic role classification",
    "train_meetings": 80,
    "dev_meetings": 10,
    "public_eval_meetings": 10,
    "train_spans": len(train_examples),
    "dev_spans": len(dev_examples),
    "public_eval_spans": len(public_examples),
    "labels": label_names,
    "initial_frozen_encoder": {
        "dev_macro_f1": float(baseline_dev_macro_f1),
        "public_macro_f1": float(baseline_public_macro_f1),
        "classification_report": classification_report(
            y_public,
            baseline_public_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
    },
    "fine_tuned_contextual_model": {
        "best_epoch": best_epoch,
        "best_dev_macro_f1": float(best_dev_f1),
        "public_macro_f1": float(public_macro_f1),
        "classification_report": classification_report(
            public_actual,
            public_predicted,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            public_actual,
            public_predicted,
        ).tolist(),
    },
    "training_history": history,
}

(ARTIFACT_DIR / "task4_classifier_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== TASK 4 RESULTS ==========")
print("Initial baseline dev macro-F1:", round(baseline_dev_macro_f1, 4))
print("Fine-tuned best dev macro-F1:", round(best_dev_f1, 4))
print("Initial baseline public macro-F1:", round(baseline_public_macro_f1, 4))
print("Fine-tuned public macro-F1:", round(public_macro_f1, 4))
print("Best epoch:", best_epoch)

print("\nFine-tuned public classification report:")
print(
    classification_report(
        public_actual,
        public_predicted,
        target_names=label_names,
        zero_division=0,
    )
)

print("\nSaved artifacts in:", ARTIFACT_DIR)
