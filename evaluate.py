"""
Compare hand labels with the rule-based classes: precision, recall, confusion matrix.

Usage (after labelling in label_app.py):
    python evaluate.py

Two views:
  - by segment: every labelled segment counts once
  - by time: segments weighted by duration (a 2-hour field segment matters more than a 3-minute one)
Writes data/batch/evaluation.md
"""
import os

import geopandas as gpd
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

BATCH = "data/batch"
CLASSES = ["road", "defined_field", "undefined_field"]


def report(y_true, y_pred, weights=None) -> str:
    rep = classification_report(y_true, y_pred, labels=CLASSES, sample_weight=weights,
                                zero_division=0, digits=3)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES, sample_weight=weights)
    cm = pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    if weights is not None:
        cm = (cm / 3600).round(1)  # hours
    return rep + "\nConfusion matrix" + (" (hours)" if weights is not None else " (segments)") + ":\n" + cm.to_string()


def main():
    segs = gpd.read_file(os.path.join(BATCH, "segments.geojson"))[["segment_id", "class", "duration_s", "length_m"]]
    labels = pd.read_csv(os.path.join(BATCH, "labels.csv"))
    df = labels.merge(segs, on="segment_id", how="inner")

    unsure = (df["label"] == "unsure").sum()
    df = df[df["label"] != "unsure"]
    if df.empty:
        print("No usable labels yet")
        return

    by_seg = report(df["label"], df["class"])
    by_time = report(df["label"], df["class"], weights=df["duration_s"])

    errors = df[df["label"] != df["class"]][["segment_id", "label", "class", "duration_s", "length_m"]]
    errors = errors.rename(columns={"label": "true", "class": "predicted"}).sort_values("duration_s", ascending=False)

    text = (
        f"# Rule-based classifier evaluation\n\n"
        f"Labelled segments: {len(df)} (plus {unsure} marked 'not sure', excluded)\n\n"
        f"## By segment\n\n```\n{by_seg}\n```\n\n"
        f"## By time (weighted by duration)\n\n```\n{by_time}\n```\n\n"
        f"## Misclassified segments (longest first)\n\n```\n{errors.head(30).to_string(index=False)}\n```\n"
    )
    out = os.path.join(BATCH, "evaluation.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("Saved:", out)


if __name__ == "__main__":
    main()