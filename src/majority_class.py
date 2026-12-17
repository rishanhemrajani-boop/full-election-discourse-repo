#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


LABELS = [
    "candidate_party_character",
    "policy_issue",
    "campaign_horse_race",
    "election_process_integrity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Labeled-splits CSV.")
    parser.add_argument(
        "--split_column",
        choices=["split_time", "split_random"],
        default="split_time",
        help="Use split_time for the primary chronological experiment.",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/majority_class"))
    parser.add_argument(
        "--exclude_review",
        action="store_true",
        help="Exclude needs_human_review=yes rows for a sensitivity analysis only.",
    )
    return parser.parse_args()


def read_rows(path: Path, split_column: str, exclude_review: bool) -> dict[str, list[dict[str, str]]]:
    required = {"uid", "tweet_id", "date", "label", split_column}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)

    partitions = {split: [] for split in ("train", "val", "test")}
    for row in rows:
        if row["label"] not in LABELS:
            continue
        if exclude_review and row.get("needs_human_review", "no") == "yes":
            continue
        split = row[split_column]
        if split not in partitions:
            raise ValueError(f"Unexpected split value {split!r} for uid={row['uid']}")
        partitions[split].append(row)
    return partitions


def metric_summary(true_labels: Iterable[str], predicted_labels: Iterable[str]) -> dict[str, object]:
    true_list = list(true_labels)
    predicted_list = list(predicted_labels)
    confusion = {true: {predicted: 0 for predicted in LABELS} for true in LABELS}
    for true, predicted in zip(true_list, predicted_list):
        confusion[true][predicted] += 1

    per_class = {}
    f1_values = []
    for label in LABELS:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in LABELS if other != label)
        false_negative = sum(confusion[label][other] for other in LABELS if other != label)
        support = sum(confusion[label].values())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        f1_values.append(f1)

    return {
        "accuracy": sum(true == predicted for true, predicted in zip(true_list, predicted_list)) / len(true_list),
        "macro_f1": sum(f1_values) / len(f1_values),
        "per_class": per_class,
        "confusion_matrix": [[confusion[true][predicted] for predicted in LABELS] for true in LABELS],
    }


def write_predictions(rows: list[dict[str, str]], majority_label: str, destination: Path) -> None:
    fields = ["uid", "tweet_id", "date", "true_label", "predicted_label", "correct", "needs_human_review"]
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "uid": row["uid"],
                    "tweet_id": row["tweet_id"],
                    "date": row["date"],
                    "true_label": row["label"],
                    "predicted_label": majority_label,
                    "correct": "yes" if row["label"] == majority_label else "no",
                    "needs_human_review": row.get("needs_human_review", ""),
                }
            )


def main() -> None:
    args = parse_args()
    partitions = read_rows(args.data, args.split_column, args.exclude_review)
    training_counts = Counter(row["label"] for row in partitions["train"])
    majority_label = max(LABELS, key=lambda label: training_counts[label])

    metrics = {}
    for split, rows in partitions.items():
        metrics[split] = metric_summary(
            (row["label"] for row in rows),
            (majority_label for _ in rows),
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(partitions["val"], majority_label, args.output_dir / "validation_predictions.csv")
    write_predictions(partitions["test"], majority_label, args.output_dir / "test_predictions.csv")
    summary = {
        "model": "majority-class baseline",
        "data": str(args.data.resolve()),
        "split_column": args.split_column,
        "exclude_review": args.exclude_review,
        "majority_label": majority_label,
        "training_label_counts": dict(training_counts),
        "metrics": metrics,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)

    print(f"Training majority label: {majority_label}")
    print(json.dumps({"validation": metrics["val"], "test": metrics["test"]}, indent=2))
    print(f"Saved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
