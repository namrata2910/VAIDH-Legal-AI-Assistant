
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "task3"
PAIR_FILE = ARTIFACTS / "reranker_pairs_checked.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TRAIN_IDS = {"TR01", "TR02", "TR03", "TR04", "TR05", "TR07", "TR08"}
VALID_IDS = {"VA01", "VA02", "VA03"}


def make_features(q_emb, p_emb, config):
    if config == "A":
        return np.concatenate(
            [q_emb, p_emb, np.abs(q_emb - p_emb), q_emb * p_emb],
            axis=1
        )
    return np.concatenate([q_emb, p_emb], axis=1)


def mrr_at_5(frame):
    reciprocal_ranks = []

    for qid, group in frame.groupby("question_id"):
        ranked = group.sort_values("score", ascending=False)
        labels = ranked["label"].tolist()

        rank = next(
            (i + 1 for i, label in enumerate(labels[:5]) if label == 1),
            None
        )
        reciprocal_ranks.append(1 / rank if rank else 0.0)

    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PAIR_FILE)
    required = {
        "question_id", "question", "document_id",
        "start_offset", "end_offset", "label"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["label"].isna().any():
        raise ValueError("Missing labels found.")

    df["label"] = df["label"].astype(int)

    train = df[df["question_id"].isin(TRAIN_IDS)].copy()
    valid = df[df["question_id"].isin(VALID_IDS)].copy()

    if train.empty or valid.empty:
        raise ValueError("Training or validation split is empty.")

    if set(train["question_id"]) & set(valid["question_id"]):
        raise ValueError("Question leakage between train and validation.")

    if train["label"].nunique() != 2:
        raise ValueError("Training data must contain both labels.")

    for qid, group in valid.groupby("question_id"):
        if set(group["label"]) != {0, 1}:
            raise ValueError(f"{qid} must contain positive and negative rows.")

    print("Training rows:", len(train))
    print("Validation rows:", len(valid))
    print("Training questions:", train["question_id"].nunique())
    print("Validation questions:", valid["question_id"].nunique())

    print("\nLoading sentence-transformer...")
    encoder = SentenceTransformer(MODEL_NAME)

    all_questions = df["question"].astype(str).tolist()
    all_passages = []

    # Recover exact passage text using the source corpus and offsets.
    corpus_path = (
        ROOT.parent / "Applied_AI_Student_Pack" /
        "data" / "clean_corpus" / "documents.jsonl"
    )

    docs = {}
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            docs[obj["document_id"]] = obj["text"]

    for row in df.itertuples():
        text = docs[row.document_id]
        start, end = int(row.start_offset), int(row.end_offset)
        if start < 0 or end > len(text) or start >= end:
            raise ValueError(f"Invalid passage offsets for {row.question_id}")
        all_passages.append(text[start:end])

    print("Encoding question and passage pairs...")
    q_embeddings = encoder.encode(
        all_questions, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=True
    )
    p_embeddings = encoder.encode(
        all_passages, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=True
    )

    df["q_index"] = np.arange(len(df))
    df["p_index"] = np.arange(len(df))

    train_idx = train.index.to_numpy()
    valid_idx = valid.index.to_numpy()

    results = {}

    for config in ("A", "B"):
        print(f"\n===== CONFIG {config} =====")

        X_train = make_features(
            q_embeddings[train_idx], p_embeddings[train_idx], config
        )
        X_valid = make_features(
            q_embeddings[valid_idx], p_embeddings[valid_idx], config
        )

        model = LogisticRegression(
            C=1.0, class_weight="balanced",
            max_iter=2000, random_state=42
        )
        model.fit(X_train, train["label"].to_numpy())

        validation_output = valid[
            ["question_id", "document_id", "start_offset",
             "end_offset", "label"]
        ].copy()
        validation_output["score"] = model.predict_proba(X_valid)[:, 1]

        score = mrr_at_5(validation_output)
        results[config] = score

        print("Validation MRR@5:", round(score, 4))
        print("Validation ranking:")
        for qid, group in validation_output.groupby("question_id"):
            ranked = group.sort_values("score", ascending=False)
            print(
                qid,
                [
                    (r.document_id, int(r.label), round(float(r.score), 4))
                    for r in ranked.itertuples()
                ]
            )

        validation_output.to_csv(
            ARTIFACTS / f"validation_config_{config}.csv",
            index=False
        )

        # Retrain on all 60 pairs after validation.
        X_all = make_features(
            q_embeddings, p_embeddings, config
        )
        final_model = LogisticRegression(
            C=1.0, class_weight="balanced",
            max_iter=2000, random_state=42
        )
        final_model.fit(X_all, df["label"].to_numpy())

        joblib.dump(
            final_model,
            ARTIFACTS / f"reranker_config_{config}.joblib"
        )

        print(f"Saved frozen Config {config} model.")

    preferred = max(results, key=results.get)

    report = {
        "model": MODEL_NAME,
        "training_question_ids": sorted(TRAIN_IDS),
        "validation_question_ids": sorted(VALID_IDS),
        "training_rows": int(len(train)),
        "validation_rows": int(len(valid)),
        "all_rows": int(len(df)),
        "validation_mrr_at_5": results,
        "selected_configuration": preferred,
        "final_models_retrained_on_all_60_pairs": True,
        "note": (
            "Validation metrics select the configuration. "
            "Final model files are retrained on all 60 labelled pairs."
        )
    }

    with (ARTIFACTS / "reranker_training_report.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    print("\nSelected configuration:", preferred)
    print("Validation scores:", results)
    print("Training report saved.")


if __name__ == "__main__":
    main()
