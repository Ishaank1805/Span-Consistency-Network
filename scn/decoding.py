# Span decoding helpers: turn token probabilities into character-level spans; per-marker overlap F1.

import torch

from .config import MARKERS


def decode_to_spans(probs, offset_mapping, text, thresholds):
    spans = []

    for m_idx, marker in enumerate(MARKERS):
        τ = thresholds.get(marker, 0.3)

        if torch.is_tensor(probs):
            preds = (probs[:, m_idx] >= τ).cpu().numpy()
        else:
            preds = probs[:, m_idx] >= τ

        start_tok = None
        for i in range(len(preds)):
            off = offset_mapping[i]
            if off is None or (off[0] == 0 and off[1] == 0):
                if start_tok is not None:
                    spans.append((start_tok, i - 1, marker))
                    start_tok = None
                continue

            if preds[i]:
                if start_tok is None:
                    start_tok = i
            else:
                if start_tok is not None:
                    spans.append((start_tok, i - 1, marker))
                    start_tok = None

        if start_tok is not None:
            spans.append((start_tok, len(preds) - 1, marker))

    char_spans = []
    for start_tok, end_tok, marker in spans:
        start_char, end_char = None, None
        for t in range(start_tok, end_tok + 1):
            off = offset_mapping[t]
            if off and not (off[0] == 0 and off[1] == 0):
                if start_char is None:
                    start_char = off[0]
                end_char = off[1]

        if start_char is not None and end_char is not None:
            char_spans.append({
                "startIndex": start_char,
                "endIndex": end_char,
                "type": marker,
                "text": text[start_char:end_char]
            })

    return char_spans


def compute_overlap_f1(pred_spans, gold_spans, marker):
    pred = [(s["startIndex"], s["endIndex"]) for s in pred_spans if s["type"] == marker]
    gold = [(g["startIndex"], g["endIndex"]) for g in gold_spans if g.get("type") == marker]

    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0

    def iou(p, g):
        inter = max(0, min(p[1], g[1]) - max(p[0], g[0]))
        union = max(p[1], g[1]) - min(p[0], g[0])
        return inter / union if union > 0 else 0

    prec = sum(max(iou(p, g) for g in gold) for p in pred) / len(pred)
    rec = sum(max(iou(p, g) for p in pred) for g in gold) / len(gold)

    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
