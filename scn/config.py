# Shared constants: encoder name, marker inventory, and training class weights.

MODEL_NAME = "microsoft/deberta-v3-large"

MARKERS = ["Action", "Actor", "Effect", "Evidence", "Victim"]
NUM_MARKERS = len(MARKERS)
MARKER_TO_ID = {m: i for i, m in enumerate(MARKERS)}

MANUAL_CLASS_WEIGHTS = {
    "Action": 1.0,
    "Actor": 0.85,
    "Effect": 1.10,
    "Evidence": 1.12,
    "Victim": 1.20,
}
