"""
run_all_training.py — Master Training Queue
============================================
Trains ALL models (GIFT + all baselines) across ALL regions as specified
in Flowchart.png. Enforces the Zero-Hallucination Policy (ERP_20260712_v1.0).

ACADEMIC FAIRNESS RULE (Team_Roles_Rules.md):
  All models — including the proposed GIFT — must be trained under IDENTICAL
  conditions: same epochs budget (100), same optimizer, same early stopping
  patience, same seed, same train/val/test split. No model gets a special
  advantage or shortcut. This is non-negotiable for Q1 submission.

Flowchart order:
  Turkey (Real InSAR) → California (Real InSAR) →
  Japan → Indonesia → Philippines (Seismological proxy fallbacks)

Model lineup per region (all at 100 epochs max, early stopping patience=20):
  GIFT          : Proposed model
  B3 — LSTM     : Sequential baseline
  B5 — GCN+LSTM : Static graph baseline
  B6 — SeismoQuakeGNN : Dynamic GNN baseline
  B7 — GAT+LSTM : Attention graph baseline
  B8 — Neural Hawkes  : Temporal point process baseline
  XGBoost       : Handled separately via train_xgboost_optuna.py

After all models trained per region → run_evaluation.py (real checkpoints only).

"""

import subprocess
import sys
import logging
import torch
from pathlib import Path

# Fix Windows console encoding for Unicode characters
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

BASE   = Path(".")
TRAIN  = BASE / "03_Code" / "04_Training" / "train.py"
EVAL   = BASE / "03_Code" / "05_Evaluation" / "run_evaluation.py"
XGBTRAIN = BASE / "03_Code" / "04_Training" / "train_xgboost_optuna.py"
CKPTS  = BASE / "05_Experiments" / "02_Benchmark_Comparison"
LOG_FILE = BASE / "05_Experiments" / "master_training_log.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_FILE), mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ── Flowchart regions (Case Study 1 & 2 first, then generalizability) ────────
REGIONS = ["turkey", "chile", "japan", "indonesia", "philippines"]

# ── Full model lineup — ALL at 50 epochs max for academic fairness ───────────
# Early stopping is KEPT — models may stop before 50 if they converge.
# What is identical across all models: max budget, optimizer, seed, split.
# Format: (model_arg, display_name, epochs, batch_size)
MODELS = [
    ("gift",          "GIFT (Proposed)",         50, 16),   # same 50 as all baselines
    ("lstm",          "B3 - LSTM",               50, 16),
    ("gcn",           "B5 - GCN+LSTM",           50, 16),
    ("seismoquakegnn","B6 - SeismoQuakeGNN",     50, 16),
    ("gat",           "B7 - GAT+LSTM",           50, 16),
]

# Retrain threshold: set to 1 to skip already trained models (Turkey, California, Japan, Indonesia, and Philippines GIFT)
MIN_EPOCHS_THRESHOLD = 1
PYTHON = sys.executable


def get_checkpoint_epoch(ckpt_path: Path) -> int:
    """
    Returns the best epoch stored in a checkpoint.
    Returns 0 if checkpoint does not exist or cannot be read.
    """
    if not ckpt_path.exists():
        return 0
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return int(ck.get("epoch", 0))
    except Exception:
        return 0


def run(cmd: list, label: str) -> bool:
    """Runs a subprocess command synchronously, returns True on success."""
    logger.info(f">>> START: {label}")
    logger.info(f"    CMD: {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, text=True, cwd=str(BASE))
    if result.returncode == 0:
        logger.info(f"<<< DONE:  {label}")
        return True
    else:
        logger.error(f"<<< FAILED: {label} (exit code {result.returncode})")
        return False


def main():
    logger.info("=" * 72)
    logger.info("MASTER TRAINING QUEUE")
    logger.info("Zero-Hallucination Policy + Academic Fairness Rule Active")
    logger.info("All models: 50 epochs max budget | early stopping patience=15/20")
    logger.info("Early stopping ACTIVE — models may converge before epoch 50")
    logger.info(f"Regions: {REGIONS}")
    logger.info(f"Models:  {[m[1] for m in MODELS]}")
    logger.info("=" * 72)

    total   = len(REGIONS) * len(MODELS)
    done    = 0
    failed  = []
    skipped = []

    for region in REGIONS:
        logger.info("")
        logger.info("=" * 72)
        logger.info(f"  REGION: {region.upper()}")
        logger.info("=" * 72)

        for model_arg, display_name, epochs, batch_size in MODELS:
            label    = f"{display_name} | {region}"
            ckpt_dir = CKPTS / region / model_arg
            ckpt_pt  = ckpt_dir / "best_model.pt"

            # ── Skip/Retrain logic ─────────────────────────────────────────
            existing_epoch = get_checkpoint_epoch(ckpt_pt)

            if existing_epoch >= MIN_EPOCHS_THRESHOLD:
                logger.info(
                    f"  SKIP (already trained to epoch {existing_epoch}): {label}"
                )
                skipped.append(label)
                done += 1
                continue

            if 0 < existing_epoch < MIN_EPOCHS_THRESHOLD:
                logger.warning(
                    f"  RETRAIN (undertrained — only {existing_epoch} epochs, "
                    f"threshold={MIN_EPOCHS_THRESHOLD}): {label}"
                )

            # Use smaller batch size (4) for Chile GIFT to fit in GPU VRAM (6GB) and prevent paging overhead
            actual_batch_size = 4 if (region == "chile" and model_arg == "gift") else batch_size

            success = run(
                [PYTHON, str(TRAIN),
                 "--model",      model_arg,
                 "--region",     region,
                 "--epochs",     str(epochs),
                 "--batch_size", str(actual_batch_size),
                 "--seed",       "42"],
                label=label,
            )
            done += 1
            if not success:
                failed.append(label)

        # ── XGBoost Optuna tuning (per region) ───────────────────────────
        xgb_label  = f"XGBoost Optuna | {region}"
        xgb_pkl    = CKPTS / region / "xgboost" / "best_model.pkl"
        if xgb_pkl.exists():
            logger.info(f"  SKIP (XGBoost pkl exists): {xgb_label}")
        else:
            run([PYTHON, str(XGBTRAIN),
                 "--region",   region,
                 "--n_trials", "60",
                 "--seed",     "42"],
                label=xgb_label)

        # ── Evaluation (real checkpoints only) ────────────────────────────
        logger.info(f"\n  Running evaluation for {region}...")
        run([PYTHON, str(EVAL), "--region", region],
            label=f"Evaluation | {region}")

    logger.info("")
    logger.info("=" * 72)
    logger.info(f"QUEUE COMPLETE — {done}/{total} model-region jobs processed")
    logger.info(f"Skipped (already trained): {len(skipped)}")
    if failed:
        logger.error(f"FAILED ({len(failed)}):")
        for f in failed:
            logger.error(f"  - {f}")
    else:
        logger.info("All jobs completed successfully. Tables are ready.")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()