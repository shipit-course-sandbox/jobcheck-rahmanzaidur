"""Evaluate the trained model on the held-out test set.

Writes:
  metrics.json          numbers (used by CI, the release, and the web app footer)
  confusion_matrix.png  picture of right/wrong predictions
  report.md             the Markdown table CI posts on your pull request

Run from the repository root, after `python -m src.train`:
    python -m src.evaluate            # write the files above
    python -m src.evaluate --gate     # quality gate: fail if F1 is below config's min_f1
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed (CI has no screen)
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.train import MODEL_PATH, load_config, load_data, split_data  # noqa: E402

METRICS_PATH = Path("metrics.json")
MATRIX_PATH = Path("confusion_matrix.png")
REPORT_PATH = Path("report.md")


def compute_metrics(y_true, y_pred):
    """Metrics for the *fake* class (label 1), plus overall accuracy."""
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "f1_fraud": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision_fraud": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_fraud": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        # What you'd score by always answering "real": the trap behind "accuracy lies".
        "always_real_accuracy": (tn + fp) / len(y_true),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "n_test": len(y_true),
    }


def save_matrix_png(cm, path):
    cells = [[cm["true_negative"], cm["false_positive"]],
             [cm["false_negative"], cm["true_positive"]]]
    fig, ax = plt.subplots(figsize=(4, 3.6), dpi=120)
    ax.imshow(cells, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cells[i][j], ha="center", va="center", fontsize=14,
                    color="white" if cells[i][j] > max(map(max, cells)) / 2 else "black")
    ax.set_xticks([0, 1], ["predicted real", "predicted fake"])
    ax.set_yticks([0, 1], ["actually real", "actually fake"])
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_report(metrics, cfg):
    d = cfg["report"]["decimals"]
    cm = metrics["confusion_matrix"]
    model_cfg = cfg["model"]
    lines = [
        f"## {cfg['report']['title']}",
        "",
        "| Metric (fake class) | Value |",
        "|---|---|",
        f"| **F1** (headline) | **{metrics['f1_fraud']:.{d}f}** |",
        f"| Precision | {metrics['precision_fraud']:.{d}f} |",
        f"| Recall | {metrics['recall_fraud']:.{d}f} |",
        f"| Accuracy (all postings) | {metrics['accuracy']:.{d}f} |",
        "",
        f"> Why accuracy lies: a model that *always* says \"real\" would score "
        f"{metrics['always_real_accuracy']:.{d}f} accuracy here, while catching zero fakes.",
        "",
        "**Confusion matrix** (test set, " + str(metrics["n_test"]) + " postings)",
        "",
        "| | predicted real | predicted fake |",
        "|---|---|---|",
        f"| **actually real** | {cm['true_negative']} ✅ | {cm['false_positive']} ⚠️ false alarm |",
        f"| **actually fake** | {cm['false_negative']} ❌ missed | {cm['true_positive']} ✅ caught |",
        "",
        "<details><summary>Settings used</summary>",
        "",
        "| Setting | Value |",
        "|---|---|",
    ]
    lines += [f"| `model.{k}` | `{v}` |" for k, v in model_cfg.items()]
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def evaluate(config_path):
    cfg = load_config(config_path)
    model = joblib.load(MODEL_PATH)
    texts, labels = load_data(cfg["data"])
    _, x_test, _, y_test = split_data(cfg["data"], texts, labels)

    metrics = compute_metrics(y_test, model.predict(x_test))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_matrix_png(metrics["confusion_matrix"], MATRIX_PATH)
    REPORT_PATH.write_text(build_report(metrics, cfg), encoding="utf-8")
    print(f"F1 (fake) = {metrics['f1_fraud']:.4f}   accuracy = {metrics['accuracy']:.4f}")
    print(f"Wrote {METRICS_PATH}, {MATRIX_PATH}, {REPORT_PATH}")


def quality_gate(config_path):
    """Return 0 if F1 meets the threshold in config.yaml, 1 otherwise."""
    cfg = load_config(config_path)
    threshold = cfg["quality_gate"]["min_f1"]
    f1 = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["f1_fraud"]
    if f1 < threshold:
        # "::error::" makes GitHub Actions show this line as a red annotation.
        print(f"::error::Quality gate FAILED: F1 {f1:.4f} is below the minimum {threshold}.")
        return 1
    print(f"Quality gate passed: F1 {f1:.4f} >= {threshold}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Evaluate the model.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--gate", action="store_true",
                        help="check metrics.json against quality_gate.min_f1")
    args = parser.parse_args()
    if args.gate:
        sys.exit(quality_gate(args.config))
    evaluate(args.config)


if __name__ == "__main__":
    main()
