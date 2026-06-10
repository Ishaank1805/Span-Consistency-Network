# Official evaluation: overlap-based Macro F1 with greedy IoU span matching.

import numpy as np


class OverlapMacroF1Evaluator:
    def __init__(self, marker_types):
        self.marker_types = marker_types
        self.reset()

    def reset(self):
        self.predictions = []
        self.gold = []

    def add(self, pred_markers, gold_markers):
        self.predictions.append(pred_markers)
        self.gold.append(gold_markers)

    def spans_overlap(self, span1, span2):
        start1, end1 = span1["startIndex"], span1["endIndex"]
        start2, end2 = span2["startIndex"], span2["endIndex"]
        return start1 < end2 and start2 < end1

    def compute_iou(self, span1, span2):
        start1, end1 = span1["startIndex"], span1["endIndex"]
        start2, end2 = span2["startIndex"], span2["endIndex"]

        inter_start = max(start1, start2)
        inter_end = min(end1, end2)

        if inter_end <= inter_start:
            return 0.0

        intersection = inter_end - inter_start
        union = (end1 - start1) + (end2 - start2) - intersection
        return intersection / union if union > 0 else 0.0

    def compute_overlap_f1_per_type(self, marker_type):
        tp, fp, fn = 0, 0, 0

        for pred_markers, gold_markers in zip(self.predictions, self.gold):
            pred_type = [m for m in pred_markers if m["type"] == marker_type]
            gold_type = [m for m in gold_markers if m["type"] == marker_type]

            pred_matched = [False] * len(pred_type)
            gold_matched = [False] * len(gold_type)

            matches = []
            for pi, pred in enumerate(pred_type):
                for gi, gold in enumerate(gold_type):
                    if self.spans_overlap(pred, gold):
                        iou = self.compute_iou(pred, gold)
                        matches.append((iou, pi, gi))

            matches.sort(reverse=True, key=lambda x: x[0])

            for iou, pi, gi in matches:
                if not pred_matched[pi] and not gold_matched[gi]:
                    pred_matched[pi] = True
                    gold_matched[gi] = True
                    tp += 1

            fp += sum(1 for m in pred_matched if not m)
            fn += sum(1 for m in gold_matched if not m)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn
        }

    def compute_macro_f1(self):
        per_type_metrics = {}
        f1_scores = []

        for marker_type in self.marker_types:
            metrics = self.compute_overlap_f1_per_type(marker_type)
            per_type_metrics[marker_type] = metrics
            f1_scores.append(metrics["f1"])

        macro_f1 = np.mean(f1_scores)
        macro_precision = np.mean([m["precision"] for m in per_type_metrics.values()])
        macro_recall = np.mean([m["recall"] for m in per_type_metrics.values()])

        return {
            "macro_f1": macro_f1,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "per_type": per_type_metrics
        }

    def print_report(self):
        metrics = self.compute_macro_f1()

        print("\n" + "="*70)
        print("      OFFICIAL EVALUATION: OVERLAP-BASED MACRO F1 (ENSEMBLE)")
        print("="*70)

        print("\n" + "★"*40)
        print(f"★  MACRO F1 (OFFICIAL METRIC): {metrics['macro_f1']:.4f}  ★")
        print("★"*40)

        print(f"\nMacro Precision: {metrics['macro_precision']:.4f}")
        print(f"Macro Recall: {metrics['macro_recall']:.4f}")

        print("\n" + "-"*60)
        print(f"{'Type':<12} {'Prec':>8} {'Rec':>8} {'F1':>8} {'TP':>6} {'FP':>6} {'FN':>6}")
        print("-"*60)

        for marker_type in self.marker_types:
            m = metrics["per_type"][marker_type]
            print(f"{marker_type:<12} {m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['tp']:>6} {m['fp']:>6} {m['fn']:>6}")

        print("-"*60)

        return metrics
