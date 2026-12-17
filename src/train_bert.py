#!/usr/bin/env python3
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


LABELS = [
    "candidate_party_character",
    "policy_issue",
    "campaign_horse_race",
    "election_process_integrity",
]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_split(path, split_column, split_name):
    with open(path, newline="", encoding="utf-8") as source:
        rows = [
            row
            for row in csv.DictReader(source)
            if row.get(split_column) == split_name
            and row.get("label") in LABEL_TO_ID
            and row.get("text_normalized")
        ]
    for row in rows:
        row["label_id"] = LABEL_TO_ID[row["label"]]
    return rows


class TweetDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows = rows
        self.labels = torch.tensor([row["label_id"] for row in rows], dtype=torch.long)
        self.encodings = tokenizer(
            [row["text_normalized"] for row in rows],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    predictions, gold, probabilities = [], [], []
    for batch in loader:
        labels = batch.pop("labels")
        inputs = {key: value.to(device) for key, value in batch.items()}
        logits = model(**inputs).logits
        probabilities.extend(torch.softmax(logits, dim=1).cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        gold.extend(labels.tolist())
    return {
        "accuracy": accuracy_score(gold, predictions),
        "macro_f1": f1_score(gold, predictions, average="macro", zero_division=0),
        "predictions": predictions,
        "gold": gold,
        "probabilities": probabilities,
    }


def metrics_only(result):
    return {key: result[key] for key in ("accuracy", "macro_f1")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split-column", choices=("split_time", "split_random"), default="split_random")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2270)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = choose_device()

    train_rows = read_split(args.data, args.split_column, "train")
    val_rows = read_split(args.data, args.split_column, "val")
    test_rows = read_split(args.data, args.split_column, "test")
    if not all((train_rows, val_rows, test_rows)):
        raise SystemExit("At least one requested split is empty; check the CSV and split column.")

    train_counts = np.bincount([row["label_id"] for row in train_rows], minlength=len(LABELS))
    class_weights = len(train_rows) / (len(LABELS) * train_counts)
    print("Device:", device)
    print("Split column:", args.split_column)
    print("Split sizes:", len(train_rows), len(val_rows), len(test_rows))
    print("Train label counts:", dict(zip(LABELS, train_counts.tolist())))
    print("Class weights:", np.round(class_weights, 3).tolist())

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_loader = DataLoader(TweetDataset(train_rows, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TweetDataset(val_rows, tokenizer, args.max_length), batch_size=args.eval_batch_size)
    test_loader = DataLoader(TweetDataset(test_rows, tokenizer, args.max_length), batch_size=args.eval_batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=ID_TO_LABEL, label2id=LABEL_TO_ID
    ).to(device)
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=args.epochs * len(train_loader)
    )

    best_validation_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = args.output_dir / "best_state_dict.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            logits = model(**inputs).logits
            loss = loss_function(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        validation = evaluate(model, val_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader),
            "validation": metrics_only(validation),
        }
        history.append(record)
        print(
            f"Epoch {epoch} | train loss {record['train_loss']:.4f} | "
            f"validation accuracy {validation['accuracy']:.4f} | macro-F1 {validation['macro_f1']:.4f}"
        )
        if validation["macro_f1"] > best_validation_f1:
            best_validation_f1 = validation["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({"state_dict": model.state_dict(), "best_epoch": epoch, "labels": LABELS}, checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {args.patience} non-improving validation epochs.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test = evaluate(model, test_loader, device)
    report = classification_report(test["gold"], test["predictions"], target_names=LABELS, output_dict=True, zero_division=0)
    matrix = confusion_matrix(test["gold"], test["predictions"], labels=range(len(LABELS))).tolist()
    summary = {
        "model": args.model,
        "device": str(device),
        "split_column": args.split_column,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_validation_f1,
        "test": metrics_only(test),
        "history": history,
        "labels": LABELS,
        "confusion_matrix": matrix,
        "classification_report": report,
    }
    with open(args.output_dir / "metrics.json", "w", encoding="utf-8") as destination:
        json.dump(summary, destination, indent=2)
    with open(args.output_dir / "test_predictions.csv", "w", newline="", encoding="utf-8") as destination:
        fields = ["uid", "text_normalized", "gold_label", "predicted_label"] + [f"prob_{label}" for label in LABELS]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for row, gold, prediction, probs in zip(test_rows, test["gold"], test["predictions"], test["probabilities"]):
            writer.writerow({
                "uid": row["uid"],
                "text_normalized": row["text_normalized"],
                "gold_label": ID_TO_LABEL[gold],
                "predicted_label": ID_TO_LABEL[prediction],
                **{f"prob_{label}": probability for label, probability in zip(LABELS, probs)},
            })

    print("FINAL HELD-OUT TEST RESULTS")
    print(json.dumps(summary["test"], indent=2))
    print("Confusion matrix in label order:", LABELS)
    print(np.array(matrix))
    print("Saved metrics.json, test_predictions.csv, and best_state_dict.pt in", args.output_dir)


if __name__ == "__main__":
    main()
