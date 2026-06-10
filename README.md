# Span-Consistency Network for Conspiracy Marker Extraction

Code for **CredenceAI at SemEval-2026 Task 10: A Span-Consistency Network with Cross-Marker Attention for Conspiracy Marker Extraction** (Ishaan Karan, IIIT Hyderabad).

This system tackles **Subtask 1 (Conspiracy Marker Extraction)**: given English social-media text, identify character-level spans belonging to five marker types grounded in evolutionary psychology — **Actor** (who is responsible), **Action** (what they do), **Effect** (the consequences), **Evidence** (the cited justification), and **Victim** (who is harmed). Spans of different types may overlap. The task is scored with overlap-based Macro F1, where predicted and gold spans are matched greedily by IoU and per-type F1 scores are averaged equally.

On the held-out test set the system reached **0.24 Macro F1, placing second** among participating teams; on the 100-sample dev set it reaches **0.40 Macro F1**.

## Approach

Standard token classifiers score each position independently, which fragments spans and ignores the fact that the five marker types co-occur. The **Span-Consistency Network (SCN)** is a token-classification model built on `DeBERTa-v3-large` with three additions:

1. **Span Consistency Layer (SCL).** For each marker type, SCL computes a min-over-span "weakest-link" score for every window up to a per-marker maximum width, weights those signals by a learnable softmax over widths, scatters them back to tokens with a max-over-covering-spans operation, and blends the result into the original logits through a learnable gate. A token's boosted score therefore depends on its neighbours, which encourages coherent spans and discourages fragmentation. The min never crosses marker types, so overlapping spans of different types can share the same offsets.
2. **Cross-Marker Attention (CMA).** A per-token operation that mixes the five marker probabilities through a learned 5×5 correlation matrix (initialised to `0.5·I`) plus a gated MLP (gate initialised to `0.3`). It captures dependencies such as Actor co-occurring with Action, without smoothing across positions, so it preserves SCL's per-type spatial independence. It adds essentially no inference cost.
3. **Recall-biased Tversky loss + Span Count Regularization (SCR).** The Tversky term uses asymmetric weights (`α=0.3`, `β=0.7`) so false negatives are penalised more than false positives, favouring coverage on the heavily negative-skewed data. Tversky alone can be minimised by spreading probability diffusely instead of forming discrete spans, so SCR adds a penalty on `(predicted span count − gold count)²`, where the predicted count is half the total variation of the probability sequence. This pushes the model toward sharp, threshold-crossing spans.

At inference, five models trained via stratified 5-fold cross-validation are ensembled by **averaging their sigmoid probabilities**. Per-marker thresholds are tuned on the dev set, then consecutive above-threshold tokens are grouped and converted to character offsets via the tokenizer's offset mapping.

## Repository layout

The logic is split into a reusable `scn/` package and thin entry-point scripts that hold configuration and orchestration. Source, data, and outputs live in separate folders.

```
.
├── README.md
├── scn/                       # Importable library shared by both entry points
│   ├── __init__.py
│   ├── config.py              # Encoder name, marker inventory, manual class weights
│   ├── model.py               # SpanConsistencyLayer, CrossMarkerAttention, SpanConsistencyNetwork
│   ├── losses.py              # SCRTLoss (Span-Count-Regularized Tversky loss)
│   ├── data.py                # Training data loading, label creation, dataset, stratified folds
│   ├── evaluation.py          # OverlapMacroF1Evaluator (official greedy-IoU Macro F1)
│   ├── decoding.py            # Token probabilities -> character-level spans; per-marker overlap F1
│   └── inference.py           # Eval-data loading, probability-averaging EnsembleModel, threshold tuning
├── scripts/
│   ├── train_span.py          # Entry point: 5-fold CV training of the ensemble
│   ├── infer_span.py          # Entry point: ensemble inference, threshold tuning, submission
│   ├── train.sh               # SLURM launcher for training
│   └── infer.sh               # SLURM launcher for inference
├── data/
│   ├── train_rehydrated.jsonl # Training posts
│   ├── dev_public.jsonl       # Development set (100 samples)
│   └── test_rehydrated.jsonl  # Test posts
└── results/
    ├── submission_ensemble.jsonl         # Ensemble predictions on the test set
    └── evaluation_metrics_ensemble.json  # Dev metrics for the ensemble
```

The entry scripts add the repository root to `sys.path` and resolve `data/` and `results/` paths relative to themselves, so they can be launched from any working directory.

`config.py` holds the values shared by training and inference (encoder, marker order, class weights). Each entry-point script keeps its own run configuration — file paths, batch/optimization settings, per-marker maximum span widths, sequence length, and thresholds — and imports the building blocks from `scn`.

## Installation

Requires Python 3.9+ and a CUDA-capable GPU for training (an 11 GB RTX 2080 Ti is sufficient).

```bash
pip install torch transformers numpy scikit-learn tqdm sentencepiece
```

`sentencepiece` is needed for the DeBERTa-v3 tokenizer. The encoder weights (`microsoft/deberta-v3-large`) are downloaded automatically from the HuggingFace Hub on first run.

## Data format

Each line of the `.jsonl` files in `data/` is one post:

```json
{
  "_id": "...",
  "text": "the full post text",
  "subreddit": "conspiracy",
  "conspiracy": true,
  "markers": [
    {"startIndex": 8, "endIndex": 15, "type": "Evidence", "text": "article"}
  ],
  "annotator": "..."
}
```

`markers` is a list of character-level spans; `startIndex`/`endIndex` are character offsets into `text`, and `type` is one of the five marker types.

## Usage

All commands are run from the project root.

### Training

Train all five folds:

```bash
python scripts/train_span.py
```

Train a single fold (`N` in `0..4`):

```bash
python scripts/train_span.py --fold 2
```

Each fold model is saved under the configured output directory as `fold-*/model.pt`. To run on a SLURM cluster, edit and submit `scripts/train.sh` (`sbatch scripts/train.sh`).

### Inference and evaluation

```bash
python scripts/infer_span.py
```

This loads every `fold-*/model.pt` found under the ensemble directory, averages their probabilities, tunes per-marker thresholds on the dev set, reports overlap-based Macro F1, writes `results/evaluation_metrics_ensemble.json`, and saves test-set predictions to `results/submission_ensemble.jsonl`. The SLURM equivalent is `sbatch scripts/infer.sh`.

Before running either script, set the output/ensemble directory paths near the top of `scripts/train_span.py` and `scripts/infer_span.py` to match your environment.

## Hyperparameters

Values as reported in the paper (Appendix A):

| Parameter | Value |
|---|---|
| Encoder | DeBERTa-v3-large |
| Max sequence length | 256 |
| Effective batch size | 16 (micro-batch 2 × accumulation 8) |
| Learning rate (encoder / heads) | 2×10⁻⁵ / 1×10⁻⁴ |
| Weight decay | 0.01 |
| Epochs | 12 |
| Warmup / schedule | 0.1 / cosine |
| Tversky α / β | 0.3 / 0.7 |
| SCR λ / SCL gate γ | 0.15 / 1.5 |
| SCR schedule | on from epoch 1 |
| CMA gate / hidden | 0.3 / 64 |
| Scorer hidden dims / dropout | 512, 256 / 0.1 |
| Folds | 5 |
| Threshold τ (tuned on full model) | 0.45–0.50 |
| Precision | FP16 |

Per-marker training statistics and maximum span-width priors:

| Marker | Count | Class weight | Mean length | Max width |
|---|---|---|---|---|
| Action | 4,841 | 1.00 | 26.7 ch | 12 |
| Actor | 6,416 | 0.85 | 13.0 ch | 6 |
| Effect | 3,739 | 1.10 | 35.4 ch | 14 |
| Evidence | 3,654 | 1.12 | 35.1 ch | 14 |
| Victim | 3,315 | 1.20 | 12.5 ch | 6 |

Each scoring head is a two-layer MLP (512, 256) with GELU activations and dropout 0.1. Training takes roughly two hours per fold on a single RTX 2080 Ti.

## Results and ablations

Development-set Macro F1 (100 samples; thresholds tuned on the full model and held fixed across configurations):

| Configuration | F1 | P | R |
|---|---|---|---|
| Full SCN | 0.40 | 0.39 | 0.44 |
| w/o SCR (λ=0) | 0.17 | 0.18 | 0.17 |
| w/o Tversky (BCE) | 0.34 | 0.41 | 0.29 |
| DeBERTa + CRF (BIO) | 0.34 | – | – |
| DeBERTa + MLP + BCE (baseline) | 0.32 | 0.36 | 0.28 |

Key findings:

- **SCR is the most impactful component.** Removing it drops Macro F1 from 0.40 to 0.17, and Effect, Evidence, and Victim collapse to zero predictions because their sigmoid outputs never cross the tuned thresholds.
- **The Tversky loss helps recall.** Replacing it with BCE drops F1 to 0.34 and recall from 0.44 to 0.29, with Evidence hit hardest.
- **The full system beats a DeBERTa+MLP+BCE baseline by 8 points** (0.40 vs 0.32) and a per-marker linear-chain CRF baseline by 6 points, with the gain concentrated on long-span markers (Effect, Evidence).
- **SCR should be on from the start.** Enabling it from epoch 1 reaches 0.564 on a single fold, whereas delaying it to epoch 3 or 6 collapses single-fold dev F1 to 0.23–0.26.
- **CMA is nearly free** (about −0.38 ms/sample, within noise); the SCL min-over-windows accounts for the bulk of the added latency (~+7.6 ms/sample over the plain baseline).

Overlapping spans of different types are detected about 1.5× more reliably than non-overlapping spans, consistent with CMA providing mutually reinforcing evidence when types co-activate over the same offsets.

## Ethical considerations

Automated conspiracy-marker extraction is dual-use: it can support content moderation and media-literacy research, but could also be misused to target individuals or craft more persuasive conspiratorial content. The system is released for research purposes. The training data consists of publicly available social-media posts collected and annotated by the task organizers.

## Limitations

Evaluation rests on a 100-sample dev set, so small differences between configurations cannot be separated from noise, and there is a notable gap between dev (0.40) and test (0.24) performance. The system also relies on two manually configured sets of priors — per-marker maximum span widths and per-marker class weights — chosen from this dataset's statistics; they are unlikely to transfer to tasks with different marker inventories or length distributions. Subtask 2 (Detection) is not addressed.

## Citation

```bibtex
@inproceedings{karan2026credenceai,
  title     = {CredenceAI at SemEval-2026 Task 10: A Span-Consistency Network with Cross-Marker Attention for Conspiracy Marker Extraction},
  author    = {Karan, Ishaan},
  booktitle = {Proceedings of the 20th International Workshop on Semantic Evaluation (SemEval-2026)},
  year      = {2026},
  address   = {San Diego, United States},
  publisher = {Association for Computational Linguistics}
}
```

The task itself: Samory, Soldner, and Batzdorfer (2026), *SemEval-2026 Task 10: PsyCoMark — Psycholinguistic Conspiracy Marker Extraction and Detection*.
