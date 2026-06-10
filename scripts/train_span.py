# Entry point: 5-fold cross-validation training of the SCN ensemble.
# Usage: python scripts/train_span.py [--fold N]   (N in 0..4; omit to train all folds)

import json
import os
import math
import sys
import argparse

import torch
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Subset
from transformers import DebertaV2TokenizerFast
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from scn.config import MODEL_NAME, MARKERS, NUM_MARKERS
from scn.model import SpanConsistencyNetwork
from scn.losses import SCRTLoss
from scn.data import load_data, compute_class_weights, SpanDataset, collate_fn, create_folds


TRAIN_FILE = os.path.join(_REPO_ROOT, "data", "train_rehydrated.jsonl")
OUTPUT_DIR = "/scratch/ishaan.karan/scn-deberta-large-ensemble"

NUM_FOLDS = 5
RANDOM_SEED = 42

BATCH_SIZE = 2
GRAD_ACCUM = 8
LEARNING_RATE = 2e-5
NUM_EPOCHS = 12
WARMUP_RATIO = 0.1

MAX_LENGTH = 128

MARKER_MAX_SPAN_WIDTH = {
    "Action": 12,
    "Actor": 6,
    "Effect": 14,
    "Evidence": 14,
    "Victim": 6
}

TVERSKY_ALPHA = 0.3
TVERSKY_BETA = 0.7
LAMBDA_SCRD = 0.15
GAMMA = 1.5

USE_FP16 = True
GRADIENT_CHECKPOINTING = False


def train_epoch(model, loader, criterion, optimizer, scheduler, device, class_weights, grad_accum, scaler=None):
    model.train()
    total_loss = 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc="Training", leave=False)
    for i, batch in enumerate(pbar):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels, attention_mask, class_weights.to(device))
                loss = loss / grad_accum

            scaler.scale(loss).backward()

            if (i + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
        else:
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels, attention_mask, class_weights.to(device))
            loss = loss / grad_accum

            loss.backward()

            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        total_loss += loss.item() * grad_accum
        pbar.set_postfix({"loss": f"{loss.item() * grad_accum:.4f}"})

    return total_loss / len(loader)


def train_fold(fold_idx, train_indices, val_indices, full_dataset, tokenizer, device):
    print(f"\n{'='*70}")
    print(f"FOLD {fold_idx + 1}/{NUM_FOLDS}")
    print(f"{'='*70}")
    print(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")

    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True,
                             collate_fn=collate_fn, num_workers=0)

    model = SpanConsistencyNetwork(
        MODEL_NAME,
        NUM_MARKERS,
        marker_max_widths=MARKER_MAX_SPAN_WIDTH,
        gamma=GAMMA
    )
    model.to(device)

    criterion = SCRTLoss(
        alpha=TVERSKY_ALPHA,
        beta=TVERSKY_BETA,
        lambda_reg=LAMBDA_SCRD
    )

    class_weights = compute_class_weights(full_dataset.data)

    optimizer = optim.AdamW([
        {"params": model.encoder.parameters(), "lr": LEARNING_RATE},
        {"params": model.token_scorers.parameters(), "lr": LEARNING_RATE * 5},
        {"params": model.consistency_layers.parameters(), "lr": LEARNING_RATE * 5},
        {"params": model.cross_marker_attn.parameters(), "lr": LEARNING_RATE * 5}
    ], weight_decay=0.01)

    num_steps = (len(train_loader) // GRAD_ACCUM) * NUM_EPOCHS
    warmup_steps = int(num_steps * WARMUP_RATIO)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, num_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = torch.cuda.amp.GradScaler() if USE_FP16 and device.type == "cuda" else None

    for epoch in range(1, NUM_EPOCHS + 1):
        avg_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler,
                              device, class_weights, GRAD_ACCUM, scaler)
        print(f"  Fold {fold_idx + 1} | Epoch {epoch}/{NUM_EPOCHS} | Loss: {avg_loss:.4f}")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="5-Fold CV Training for SCN")
    parser.add_argument("--fold", type=int, default=None,
                        help="Specific fold to train (0-4). If not provided, trains all folds sequentially.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("="*70)
    print("5-FOLD CROSS-VALIDATION ENSEMBLE TRAINING")
    print("="*70)
    print(f"Model: SCN + DeBERTa-v3-large + Tversky Loss")
    print(f"Folds: {NUM_FOLDS}")
    print(f"Seed: {RANDOM_SEED}")
    print(f"Device: {device}")

    if args.fold is not None:
        print(f"Training ONLY fold: {args.fold}")
    else:
        print(f"Training ALL folds sequentially")
    print("="*70)

    if args.fold is not None and (args.fold < 0 or args.fold >= NUM_FOLDS):
        print(f"ERROR: --fold must be between 0 and {NUM_FOLDS - 1}")
        sys.exit(1)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print(f"\nLoading data from {TRAIN_FILE}...")
    train_data = load_data(TRAIN_FILE)
    print(f"Loaded {len(train_data)} training examples")

    print(f"\nLoading tokenizer: {MODEL_NAME}")
    try:
        tokenizer = DebertaV2TokenizerFast.from_pretrained(MODEL_NAME)
    except Exception as e:
        print(f"  Fast tokenizer failed: {e}")
        print(f"  Falling back to slow tokenizer...")
        from transformers import DebertaV2Tokenizer
        tokenizer = DebertaV2Tokenizer.from_pretrained(MODEL_NAME)

    full_dataset = SpanDataset(train_data, tokenizer, MAX_LENGTH)

    print(f"\nCreating {NUM_FOLDS} folds...")
    folds = create_folds(train_data, NUM_FOLDS, RANDOM_SEED)

    if args.fold is not None:
        folds_to_train = [(args.fold, folds[args.fold])]
    else:
        folds_to_train = list(enumerate(folds))

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for fold_idx, (train_indices, val_indices) in folds_to_train:
        model = train_fold(fold_idx, train_indices, val_indices, full_dataset, tokenizer, device)

        fold_dir = os.path.join(OUTPUT_DIR, f"fold-{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)

        torch.save({
            "fold": fold_idx,
            "model_state_dict": model.state_dict(),
            "config": {
                "model_name": MODEL_NAME,
                "markers": MARKERS,
                "marker_max_span_width": MARKER_MAX_SPAN_WIDTH,
                "gamma": GAMMA,
                "tversky_alpha": TVERSKY_ALPHA,
                "tversky_beta": TVERSKY_BETA,
                "num_folds": NUM_FOLDS
            },
            "val_indices": val_indices.tolist() if hasattr(val_indices, 'tolist') else list(val_indices)
        }, os.path.join(fold_dir, "model.pt"))

        print(f"  Saved fold {fold_idx} to {fold_dir}")

        del model
        torch.cuda.empty_cache()

    if args.fold is None or args.fold == 0:
        tokenizer.save_pretrained(OUTPUT_DIR)

        with open(os.path.join(OUTPUT_DIR, "ensemble_config.json"), "w") as f:
            json.dump({
                "num_folds": NUM_FOLDS,
                "model_name": MODEL_NAME,
                "markers": MARKERS,
                "marker_max_span_width": MARKER_MAX_SPAN_WIDTH,
                "gamma": GAMMA,
                "tversky_alpha": TVERSKY_ALPHA,
                "tversky_beta": TVERSKY_BETA,
                "seed": RANDOM_SEED
            }, f, indent=2)

    print(f"\n{'='*70}")
    if args.fold is not None:
        print(f"FOLD {args.fold} TRAINING COMPLETE!")
    else:
        print(f"ALL FOLDS TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Output directory: {OUTPUT_DIR}")

    if args.fold is not None:
        print(f"\nTo train remaining folds in parallel, run:")
        for i in range(NUM_FOLDS):
            if i != args.fold:
                print(f"  python train_span_kfold.py --fold {i}")

    print(f"\nAfter all folds are trained, run ensemble inference:")
    print(f"  python infer_span_ensemble.py")
    print(f"{'='*70}")
