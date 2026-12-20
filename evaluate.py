import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from src.engine import RebuttalClassifierEngine

POSTURES = [
    "Agree and amend",
    "Clarify",
    "Partial agree",
    "Contest with evidence",
]


def norm(text: str) -> str:
    return " ".join(text.strip().split())


def main() -> None:
    dataset = json.loads(Path("data/practice_set.json").read_text(encoding="utf-8-sig"))
    engine = RebuttalClassifierEngine()

    boundary_tp = boundary_fp = boundary_fn = 0
    attr_correct = attr_total = 0
    y_true: List[str] = []
    y_pred: List[str] = []
    errors: List[Dict] = []
    runtimes: List[float] = []

    for case in dataset:
        t0 = time.time()
        preds = engine.classify_report(case["report"], case.get("author_notes") or None)
        elapsed = time.time() - t0
        runtimes.append(elapsed)

        gold_by_text = {norm(g["text"]): g for g in case["gold"]}
        pred_by_text = {norm(p["text"]): p for p in preds}

        for text, g in gold_by_text.items():
            if text in pred_by_text:
                boundary_tp += 1
                p = pred_by_text[text]
                attr_total += 1
                if p["reviewer"] == g["reviewer"]:
                    attr_correct += 1
                y_true.append(g["posture"])
                y_pred.append(p["posture"])
                if p["posture"] != g["posture"]:
                    errors.append(
                        {
                            "report": case["name"],
                            "reviewer": p["reviewer"],
                            "text": p["text"],
                            "gold": g["posture"],
                            "pred": p["posture"],
                            "reason": p["reason"],
                        }
                    )
            else:
                boundary_fn += 1

        for text in pred_by_text:
            if text not in gold_by_text:
                boundary_fp += 1

    b_prec = boundary_tp / (boundary_tp + boundary_fp) if (boundary_tp + boundary_fp) else 0.0
    b_rec = boundary_tp / (boundary_tp + boundary_fn) if (boundary_tp + boundary_fn) else 0.0
    boundary_f1 = (2 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) else 0.0
    attr_acc = (attr_correct / attr_total) if attr_total else 0.0

    # Per-class F1 and macro-F1
    f1s = []
    for label in POSTURES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    macro_f1 = sum(f1s) / len(f1s)

    # False "contest" rate = false contest predictions / total non-contest gold items
    non_contest = sum(1 for t in y_true if t != "Contest with evidence")
    false_contest = sum(
        1 for t, p in zip(y_true, y_pred) if t != "Contest with evidence" and p == "Contest with evidence"
    )
    false_contest_rate = (false_contest / non_contest) if non_contest else 0.0

    print("=== METRICS ===")
    print(f"Comment boundary F1 : {boundary_f1:.3f} (target >= 0.85)")
    print(f"Reviewer attribution: {attr_acc * 100:.1f}% (target >= 95%)")
    print(f"Posture macro-F1    : {macro_f1:.3f} (target >= 0.60)")
    print(f"False contest rate  : {false_contest_rate * 100:.1f}% (target <= 5%)")
    print(f"Avg runtime/report  : {sum(runtimes) / len(runtimes):.2f}s (target < 30s)")

    print("\n=== CONFUSION MATRIX (rows=gold, cols=pred) ===")
    matrix = defaultdict(lambda: defaultdict(int))
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    header = "Gold \\ Pred".ljust(24) + "".join(lbl[:10].ljust(12) for lbl in POSTURES)
    print(header)
    for g in POSTURES:
        row = g.ljust(24) + "".join(str(matrix[g][p]).ljust(12) for p in POSTURES)
        print(row)

    print(f"\n=== ERRORS ({len(errors)}) ===")
    for i, e in enumerate(errors[:5], 1):
        print(f"{i}. [{e['report']} | {e['reviewer']}] gold={e['gold']} pred={e['pred']}")
        print(f"   text  : {e['text']}")
        print(f"   reason: {e['reason']}")


if __name__ == "__main__":
    main()