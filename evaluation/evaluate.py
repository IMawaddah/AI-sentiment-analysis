"""Evaluate the saved BERT sentiment model on the Amazon Cell Phones & Accessories
test split, reproducing the team's data pipeline (src/colab_pipeline/01_data_loading.py +
02_preprocessing.py): first 100,000 non-empty reviews, rating >=4 -> Positive,
3 -> Neutral, else Negative; 15% stratified test split with random_state=42.

Usage: python evaluate.py <reviews.json> <model_dir> <out_dir> [--limit N]
"""
import argparse, html, json, os, re, time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from transformers import BertForSequenceClassification, BertTokenizer

LABEL_NAMES = ["Negative", "Neutral", "Positive"]


def load_records(path, max_rows=100_000):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if len(records) >= max_rows:
                break
            try:
                obj = json.loads(line.strip())
            except Exception:
                continue
            rating = obj.get("overall", 0)
            text = ((obj.get("reviewText", "") or "") + " " + (obj.get("summary", "") or "")).strip()
            if not text:
                continue
            label = 2 if rating >= 4 else (1 if rating == 3 else 0)
            records.append({"review_text": text, "label": label})
    return pd.DataFrame(records)


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N test rows (quick check)")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    df = load_records(a.data)
    df["clean_text"] = df["review_text"].apply(preprocess_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    _, test_df = train_test_split(df[["clean_text", "label"]], test_size=0.15,
                                  stratify=df["label"], random_state=42)
    test_df = test_df.reset_index(drop=True)
    print("rows:", len(df), "test:", len(test_df))
    print("test distribution:", test_df["label"].map(dict(enumerate(LABEL_NAMES))).value_counts().to_dict())
    if a.limit:
        test_df = test_df.iloc[: a.limit]

    torch.set_num_threads(os.cpu_count() or 4)
    tok = BertTokenizer.from_pretrained(a.model_dir)
    model = BertForSequenceClassification.from_pretrained(a.model_dir).eval()

    texts = test_df["clean_text"].tolist()
    preds = []
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), a.batch):
            enc = tok(texts[i:i + a.batch], max_length=128, padding=True, truncation=True,
                      return_token_type_ids=False, return_tensors="pt")
            preds.extend(model(**enc).logits.argmax(1).tolist())
            if (i // a.batch) % 20 == 0:
                print(f"{i + len(texts[i:i + a.batch])}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    y = test_df["label"].to_numpy()
    p = np.array(preds)

    acc = accuracy_score(y, p)
    prec = precision_score(y, p, average="macro", zero_division=0)
    rec = recall_score(y, p, average="macro", zero_division=0)
    f1 = f1_score(y, p, average="macro", zero_division=0)
    wf1 = f1_score(y, p, average="weighted", zero_division=0)
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    report = classification_report(y, p, target_names=LABEL_NAMES, digits=4, zero_division=0)

    summary = {
        "test_samples": int(len(y)),
        "accuracy": round(acc * 100, 2),
        "precision_macro": round(prec * 100, 2),
        "recall_macro": round(rec * 100, 2),
        "f1_macro": round(f1 * 100, 2),
        "f1_weighted": round(wf1 * 100, 2),
        "true_distribution": {LABEL_NAMES[k]: int((y == k).sum()) for k in range(3)},
        "pred_distribution": {LABEL_NAMES[k]: int((p == k).sum()) for k in range(3)},
        "confusion_matrix": cm.tolist(),
        "seconds": round(time.time() - t0),
    }
    print(json.dumps(summary, indent=2))
    print(report)
    tag = f"_first{a.limit}" if a.limit else ""
    with open(os.path.join(a.out_dir, f"metrics{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(a.out_dir, f"classification_report{tag}.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    pd.DataFrame({"text": test_df["clean_text"], "true": [LABEL_NAMES[k] for k in y],
                  "pred": [LABEL_NAMES[k] for k in p]}).to_csv(
        os.path.join(a.out_dir, f"predictions{tag}.csv"), index=False)


if __name__ == "__main__":
    main()
