# Inference helpers: eval-data loading, the probability-averaging ensemble, and threshold tuning.

import json
import os
import glob
import torch
import numpy as np
from tqdm import tqdm

from .config import MARKERS, MARKER_TO_ID
from .model import SpanConsistencyNetwork
from .decoding import decode_to_spans, compute_overlap_f1


def load_data(path):
    data = []
    with open(path) as f:
        for i, line in enumerate(f):
            try:
                item = json.loads(line.strip())
                item.setdefault("_id", f"sample_{i}")
                item.setdefault("text", "")
                if item.get("markers") is None:
                    item["markers"] = []
                item.setdefault("conspiracy", "No")
                data.append(item)
            except:
                pass
    return data


class EnsembleModel:
    def __init__(self, model_paths, model_name, num_markers, marker_max_widths, gamma, device):
        self.models = []
        self.device = device

        print(f"\nLoading {len(model_paths)} ensemble models...")

        for i, path in enumerate(model_paths):
            print(f"  Loading model {i+1}: {path}")

            model = SpanConsistencyNetwork(
                model_name,
                num_markers,
                marker_max_widths=marker_max_widths,
                gamma=gamma
            )

            ckpt = torch.load(path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)
            model.eval()

            self.models.append(model)

        print(f"Loaded {len(self.models)} models for ensemble")

    def predict_probs(self, input_ids, attention_mask):
        all_probs = []

        with torch.no_grad():
            for model in self.models:
                logits = model(input_ids, attention_mask)
                probs = torch.sigmoid(logits)
                all_probs.append(probs)

        stacked = torch.stack(all_probs, dim=0)
        averaged = stacked.mean(dim=0)

        return averaged

    def eval(self):
        for model in self.models:
            model.eval()


def find_ensemble_models(ensemble_dir):
    model_paths = []

    fold_dirs = sorted(glob.glob(os.path.join(ensemble_dir, "fold-*")))

    for fold_dir in fold_dirs:
        model_path = os.path.join(fold_dir, "model.pt")
        if os.path.exists(model_path):
            model_paths.append(model_path)

    return model_paths


def load_ensemble_config(ensemble_dir, default_config):
    config_path = os.path.join(ensemble_dir, "ensemble_config.json")

    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)

    return default_config


def tune_thresholds_ensemble(ensemble, data, tokenizer, device, max_length):
    print("\n" + "="*60)
    print("THRESHOLD TUNING ON DEV SET (ENSEMBLE)")
    print("="*60)

    all_probs = []
    all_gold = []
    all_offsets = []
    all_texts = []

    ensemble.eval()
    with torch.no_grad():
        for item in tqdm(data, desc="Computing ensemble probabilities"):
            enc = tokenizer(
                item["text"], truncation=True, padding="max_length",
                max_length=max_length, return_offsets_mapping=True, return_tensors="pt"
            )

            probs = ensemble.predict_probs(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device)
            )
            probs = probs.squeeze(0).cpu().numpy()

            all_probs.append(probs)
            all_gold.append(item.get("markers") or [])
            all_offsets.append(enc["offset_mapping"].squeeze(0).tolist())
            all_texts.append(item["text"])

    threshold_range = [0.15, 0.20, 0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40, 0.45, 0.50]
    best_thresholds = {}

    for marker in MARKERS:
        best_f1 = -1
        best_t = 0.3
        m_idx = MARKER_TO_ID[marker]

        for t in threshold_range:
            f1_scores = []

            for probs, gold, offsets, text in zip(all_probs, all_gold, all_offsets, all_texts):
                temp_thresh = {m: 0.5 for m in MARKERS}
                temp_thresh[marker] = t

                pred_spans = decode_to_spans(probs, offsets, text, temp_thresh)
                f1 = compute_overlap_f1(pred_spans, gold, marker)
                f1_scores.append(f1)

            avg_f1 = np.mean(f1_scores)
            if avg_f1 > best_f1:
                best_f1 = avg_f1
                best_t = t

        best_thresholds[marker] = best_t
        print(f"  {marker}: threshold = {best_t:.2f}, F1 = {best_f1:.4f}")

    return best_thresholds, all_probs, all_gold, all_offsets, all_texts
