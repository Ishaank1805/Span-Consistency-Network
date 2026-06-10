# Entry point: 5-fold ensemble inference, dev threshold tuning/evaluation, and test submission.
# Usage: python scripts/infer_span.py

import json
import sys
import os
from collections import defaultdict

import torch
from transformers import DebertaV2TokenizerFast
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from scn.config import MODEL_NAME, MARKERS, NUM_MARKERS
from scn.evaluation import OverlapMacroF1Evaluator
from scn.decoding import decode_to_spans
from scn.inference import (
    load_data,
    EnsembleModel,
    find_ensemble_models,
    load_ensemble_config,
    tune_thresholds_ensemble,
)


ENSEMBLE_DIR = "/scratch/ishaan.karan/scn-deberta-large-ensemble"
DEV_FILE = os.path.join(_REPO_ROOT, "data", "dev_public.jsonl")
TEST_FILE = os.path.join(_REPO_ROOT, "data", "test_rehydrated.jsonl")
SUBMISSION_FILE = os.path.join(_REPO_ROOT, "results", "submission_ensemble.jsonl")
MAX_LENGTH = 256

MARKER_MAX_SPAN_WIDTH = {
    "Action": 15,
    "Actor": 8,
    "Effect": 18,
    "Evidence": 18,
    "Victim": 8
}

DEFAULT_THRESHOLDS = {
    "Action": 0.35,
    "Actor": 0.40,
    "Effect": 0.30,
    "Evidence": 0.28,
    "Victim": 0.30
}


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("="*70)
    print("5-FOLD ENSEMBLE INFERENCE")
    print("="*70)
    print(f"Ensemble dir: {ENSEMBLE_DIR}")
    print(f"Device: {device}")

    model_paths = find_ensemble_models(ENSEMBLE_DIR)

    if not model_paths:
        print(f"ERROR: No fold models found in {ENSEMBLE_DIR}")
        print("Expected structure: {ENSEMBLE_DIR}/fold-*/model.pt")
        sys.exit(1)

    print(f"\nFound {len(model_paths)} fold models:")
    for p in model_paths:
        print(f"  {p}")

    config = load_ensemble_config(ENSEMBLE_DIR, {
        "model_name": MODEL_NAME,
        "markers": MARKERS,
        "marker_max_span_width": MARKER_MAX_SPAN_WIDTH,
        "gamma": 1.5
    })
    model_name = config.get("model_name", MODEL_NAME)
    marker_widths = config.get("marker_max_span_width", MARKER_MAX_SPAN_WIDTH)
    gamma = config.get("gamma", 1.5)

    ensemble = EnsembleModel(
        model_paths,
        model_name,
        NUM_MARKERS,
        marker_widths,
        gamma,
        device
    )

    try:
        tokenizer = DebertaV2TokenizerFast.from_pretrained(model_name)
    except Exception as e:
        print(f"  Fast tokenizer failed: {e}")
        print(f"  Falling back to slow tokenizer...")
        from transformers import DebertaV2Tokenizer
        tokenizer = DebertaV2Tokenizer.from_pretrained(model_name)

    print(f"\n{'='*70}")
    print(f"Loading DEV set: {DEV_FILE}")
    print(f"{'='*70}")

    dev_data = load_data(DEV_FILE)
    print(f"Loaded {len(dev_data)} dev samples")

    thresholds, dev_probs, dev_gold, dev_offsets, dev_texts = tune_thresholds_ensemble(
        ensemble, dev_data, tokenizer, device, MAX_LENGTH
    )
    print(f"\nTuned thresholds: {thresholds}")

    print("\n" + "="*60)
    print("EVALUATING ON DEV SET (ENSEMBLE)")
    print("="*60)

    dev_predictions = []
    for probs, offsets, text in zip(dev_probs, dev_offsets, dev_texts):
        spans = decode_to_spans(probs, offsets, text, thresholds)
        dev_predictions.append(spans)

    evaluator = OverlapMacroF1Evaluator(MARKERS)
    for i in range(len(dev_data)):
        evaluator.add(dev_predictions[i], dev_gold[i])

    metrics = evaluator.print_report()

    metrics_file = os.path.join(_REPO_ROOT, "results", "evaluation_metrics_ensemble.json")
    with open(metrics_file, "w") as f:
        json.dump({
            "official_macro_f1": metrics["macro_f1"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "thresholds": thresholds,
            "num_models": len(model_paths),
            "per_type": {k: {kk: float(vv) if isinstance(vv, (int, float)) else vv
                            for kk, vv in v.items()}
                        for k, v in metrics["per_type"].items()}
        }, f, indent=2)
    print(f"\nMetrics saved to {metrics_file}")

    print(f"\n{'='*70}")
    print(f"Loading TEST set: {TEST_FILE}")
    print(f"{'='*70}")

    test_data = load_data(TEST_FILE)
    print(f"Loaded {len(test_data)} test samples")

    print("\nGenerating ensemble predictions on test set...")
    test_predictions = []

    ensemble.eval()
    with torch.no_grad():
        for item in tqdm(test_data, desc="Predicting (ensemble)"):
            enc = tokenizer(
                item["text"], truncation=True, padding="max_length",
                max_length=MAX_LENGTH, return_offsets_mapping=True, return_tensors="pt"
            )

            probs = ensemble.predict_probs(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device)
            )
            probs = probs.squeeze(0)

            spans = decode_to_spans(probs, enc["offset_mapping"].squeeze(0).tolist(),
                                   item["text"], thresholds)
            test_predictions.append(spans)

    print(f"\nSaving ensemble test predictions to {SUBMISSION_FILE}...")
    with open(SUBMISSION_FILE, "w") as f:
        for item, preds in zip(test_data, test_predictions):
            f.write(json.dumps({
                "_id": item["_id"],
                "conspiracy": item["conspiracy"],
                "markers": preds
            }) + "\n")

    total = sum(len(p) for p in test_predictions)
    by_type = defaultdict(int)
    for preds in test_predictions:
        for s in preds:
            by_type[s["type"]] += 1

    print(f"\nTest Prediction Statistics (Ensemble):")
    print(f"  Total spans: {total}")
    print(f"  Avg per sample: {total/len(test_data):.2f}")
    print(f"\nBy marker:")
    for m in MARKERS:
        print(f"  {m}: {by_type[m]}")

    print("\n" + "="*70)
    print(f"ENSEMBLE INFERENCE COMPLETE!")
    print(f"{'='*70}")
    print(f"  Models used: {len(model_paths)}")
    print(f"  Dev metrics: {metrics_file}")
    print(f"  Test submission: {SUBMISSION_FILE}")
    print("="*70)
