# Training data handling: loading, token-level label creation, dataset, and stratified folds.

import json
import torch
import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold

from .config import MARKERS, NUM_MARKERS, MARKER_TO_ID, MANUAL_CLASS_WEIGHTS


def load_data(path):
    data = []
    with open(path) as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except:
                pass
    return data


def compute_class_weights(data):
    weights = MANUAL_CLASS_WEIGHTS.copy()
    total = sum(weights.values())
    weights = {m: w * NUM_MARKERS / total for m, w in weights.items()}
    return torch.tensor([weights[m] for m in MARKERS])


def create_labels(markers, offset_mapping):
    labels = torch.zeros(len(offset_mapping), NUM_MARKERS)

    for marker in markers:
        mtype = marker.get("type")
        if mtype not in MARKER_TO_ID:
            continue

        m_idx = MARKER_TO_ID[mtype]
        start_char, end_char = marker.get("startIndex", 0), marker.get("endIndex", 0)

        for tok_idx, (ts, te) in enumerate(offset_mapping):
            if ts is None or te is None or (ts == 0 and te == 0):
                continue
            if ts < end_char and te > start_char:
                labels[tok_idx, m_idx] = 1.0

    return labels


class SpanDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer, max_length):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tokenizer(
            item.get("text", ""), truncation=True, padding="max_length",
            max_length=self.max_length, return_offsets_mapping=True, return_tensors="pt"
        )
        labels = create_labels(item.get("markers", []), enc["offset_mapping"].squeeze(0).tolist())

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": labels
        }


def collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch])
    }


def get_stratification_labels(data):
    labels = []
    for item in data:
        markers_present = set()
        for marker in item.get("markers", []):
            mtype = marker.get("type")
            if mtype in MARKERS:
                markers_present.add(mtype)

        label = 0
        for i, m in enumerate(MARKERS):
            if m in markers_present:
                label += (1 << i)
        labels.append(label)

    return np.array(labels)


def create_folds(data, num_folds, seed):
    labels = get_stratification_labels(data)

    label_counts = Counter(labels)

    can_stratify = all(count >= num_folds for count in label_counts.values())

    if can_stratify:
        print(f"Using stratified K-fold (seed={seed})")
        kfold = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        folds = list(kfold.split(np.zeros(len(data)), labels))
    else:
        print(f"Using simple K-fold (some labels too rare for stratification)")
        from sklearn.model_selection import KFold
        kfold = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
        folds = list(kfold.split(np.zeros(len(data))))

    return folds
