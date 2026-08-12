"""
train.py — Model Training Pipeline
==================================
Trains GIFT and all baseline models. Zero-hallucination policy (ERP_20260712_v1.0):
every model that appears in the benchmark table MUST have a real trained checkpoint.

Model lineup:
  gift          : GIFT (proposed)            — HGT + Temporal Transformer + Physics
  lstm          : B3 — Sequential LSTM       — no graph
  gcn           : B5 — Static GCN+LSTM       — Euclidean proximity graph
  seismoquakegnn: B6 — SeismoQuakeGNN        — dynamic GNN + Transformer
  gat           : B7 — GAT+LSTM              — learned attention, static graph
  neural_hawkes : B8 — Neural Hawkes CT-LSTM — learned triggering kernel
  xgboost       : B4 — use train_xgboost_optuna.py
  etas/poisson  : B1/B2 — statistical, no gradient training

"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch_geometric.loader import DataLoader

# ── Path setup ───────────────────────────────────────────────────────────────
BASE_CODE = Path(__file__).parent.parent
sys.path.append(str(BASE_CODE / "03_Models" / "GIFT"))
sys.path.append(str(BASE_CODE / "03_Models" / "Baselines"))
sys.path.append(str(BASE_CODE / "05_Evaluation"))
sys.path.append(str(BASE_CODE / "02_Graph_Construction"))

from gift_model import GIFT
from graph_builder import GraphDataset
from loss_functions import CombinedGIFTLoss
from early_stopping import EarlyStopping, checkpoint_model
from metrics import compute_all_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _poisson_nll(lambda_pred: torch.Tensor, n_observed: torch.Tensor,
                 delta_t: float = 30.0) -> torch.Tensor:
    """Poisson NLL: -log P(n | lambda*delta_t). Shared loss for all baselines."""
    mu  = lambda_pred.squeeze(-1) * delta_t
    mu  = mu.clamp(min=1e-8)
    n   = n_observed.squeeze(-1).float()
    return (mu - n * torch.log(mu)).mean()


# ─────────────────────────────────────────────────────────────────────────────
# GIFT Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_gift_model(config: Dict[str, Any], train_loader: DataLoader,
                     val_loader: DataLoader, device: torch.device,
                     output_dir: Path) -> None:

    logger.info("Initializing GIFT model...")
    model = GIFT(
        event_feat_dim=config.get("event_feat_dim", 5),
        seg_feat_dim=config.get("seg_feat_dim", 3),
        hidden_dim=config.get("hidden_dim", 128),
        num_hgt_layers=config.get("num_hgt_layers", 3),
        num_heads=config.get("num_heads", 8),
        temporal_layers=config.get("temporal_layers", 2),
        temporal_heads=config.get("temporal_heads", 8),
        dropout=config.get("dropout", 0.15),
    ).to(device)

    # Initialize ablation mode if active
    model.ablation_mode = config.get("ablation_mode", None)
    if model.ablation_mode == "euclidean":
        import pandas as pd
        catalog_path = config.get("catalog_path", None)
        if catalog_path and Path(catalog_path).exists():
            catalog_df = pd.read_csv(catalog_path)
            seg_coords = catalog_df.groupby('segment_id')[['latitude', 'longitude']].mean().sort_index()
            lats = seg_coords['latitude'].values
            lons = seg_coords['longitude'].values
            from gcn_baseline import EuclideanGCNLSTM
            edge_index, edge_weight = EuclideanGCNLSTM.build_euclidean_graph(lats, lons, threshold_km=150.0)
            model.euclidean_edge_index = edge_index.to(device)

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.get("lr", 1e-3),
                                 weight_decay=config.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10)
    early_stopping = EarlyStopping(patience=config.get("patience", 15),
                                   mode="min", restore_best_weights=True)
    loss_fn = CombinedGIFTLoss()
    scaler  = GradScaler()

    for epoch in range(1, config.get("epochs", 150) + 1):
        model.train()
        train_loss = train_nll = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            with autocast():
                out = model(batch)
                loss, nll, _ = loss_fn(
                    lambda_pred=out["lambda"],
                    n_observed=batch["segment"].y_rate,
                    phi=batch["segment"].x[:, 0].unsqueeze(-1),
                    alpha=config.get("coulomb_alpha", 0.1),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * batch.num_graphs
            train_nll  += nll.item()  * batch.num_graphs
        train_loss /= len(train_loader.dataset)
        train_nll  /= len(train_loader.dataset)

        model.eval()
        val_nll = 0.0
        val_outs, val_tgts = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                with autocast():
                    out = model(batch)
                    _, nll, _ = loss_fn(
                        lambda_pred=out["lambda"],
                        n_observed=batch["segment"].y_rate,
                        phi=batch["segment"].x[:, 0].unsqueeze(-1),
                        alpha=0.0,
                    )
                val_nll += nll.item() * batch.num_graphs
                val_outs.append(out["lambda"].cpu())
                val_tgts.append(batch["segment"].y.cpu())
        val_nll /= len(val_loader.dataset)
        scheduler.step(val_nll)

        metrics = compute_all_metrics(
            torch.cat(val_outs), torch.cat(val_tgts), None, 30.0)
        logger.info(
            f"Epoch {epoch:03d}/{config['epochs']} | "
            f"Train Loss: {train_loss:.4f} (NLL: {train_nll:.4f}) | "
            f"Val NLL: {val_nll:.4f} | Val F1: {metrics['f1']:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )
        if early_stopping(val_nll, epoch, model):
            logger.info("Early stopping triggered.")
            break

    early_stopping.restore(model)
    checkpoint_model(model=model, path=str(output_dir / "best_model.pt"),
                     epoch=early_stopping.best_epoch,
                     val_nll=early_stopping.best_score, config=config)


# ─────────────────────────────────────────────────────────────────────────────
# Shared Baseline Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def _baseline_train_loop(model: nn.Module, train_loader: DataLoader,
                         val_loader: DataLoader, device: torch.device,
                         output_dir: Path, config: Dict[str, Any],
                         forward_fn) -> None:
    """
    Generic training loop for all non-GIFT baselines.
    forward_fn(model, batch, device) -> lambda_pred [N, 1]
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=config.get("lr", 1e-3),
                                 weight_decay=config.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8)
    early_stopping = EarlyStopping(patience=config.get("patience", 10),
                                   mode="min", restore_best_weights=True)
    num_epochs = config.get("epochs", 100)
    logger.info(f"Baseline training on {device} for {num_epochs} epochs...")

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            lp   = forward_fn(model, batch, device)
            loss = _poisson_nll(lp, batch["segment"].y_rate)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * batch.num_graphs
        epoch_loss /= len(train_loader.dataset)

        model.eval()
        val_nll = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                lp   = forward_fn(model, batch, device)
                loss = _poisson_nll(lp, batch["segment"].y_rate)
                val_nll += loss.item() * batch.num_graphs
        val_nll /= len(val_loader.dataset)
        scheduler.step(val_nll)

        logger.info(
            f"Epoch {epoch:03d}/{num_epochs} | "
            f"Train NLL: {epoch_loss:.4f} | Val NLL: {val_nll:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )
        if early_stopping(val_nll, epoch, model):
            logger.info("Early stopping triggered.")
            break

    early_stopping.restore(model)
    checkpoint_model(model=model, path=str(output_dir / "best_model.pt"),
                     epoch=early_stopping.best_epoch,
                     val_nll=early_stopping.best_score, config=config)


# ─────────────────────────────────────────────────────────────────────────────
# Per-model forward functions
# ─────────────────────────────────────────────────────────────────────────────

def _lstm_forward(model, batch, device):
    x = batch["segment"].x.unsqueeze(1)          # [N, 1, F]
    return model(x)                               # [N, 1]


def _get_seg_edge_index(batch, device):
    """Returns the first available segment->segment edge_index from the hetero graph."""
    for key in batch.edge_types:
        src, rel, dst = key
        if src == "segment" and dst == "segment":
            store = batch[src, rel, dst]
            if hasattr(store, "edge_index") and store.edge_index is not None:
                return store.edge_index
    # Fallback: empty edge index (no edges — model must handle this)
    n = batch["segment"].x.size(0)
    return torch.zeros(2, 0, dtype=torch.long, device=device)


def _gcn_forward(model, batch, device):
    x           = batch["segment"].x.unsqueeze(1)  # [N, 1, F]
    edge_index  = _get_seg_edge_index(batch, device)
    edge_weight = torch.ones(edge_index.size(1), device=device)
    return model(x, edge_index, edge_weight)        # [N, 1]


def _gat_forward(model, batch, device):
    x          = batch["segment"].x.unsqueeze(1)   # [N, 1, F]
    edge_index = _get_seg_edge_index(batch, device)
    return model(x, edge_index)                     # [N, 1]


def _seismoquakegnn_forward(model, batch, device):
    x = batch["segment"].x.unsqueeze(1)          # [N, 1, F]
    return model(x)                               # [N, 1]


def _neural_hawkes_forward(model, batch, device):
    x_events = batch["event"].x                  # [total_events, feat_dim]
    n_seg    = batch["segment"].x.size(0)
    
    if x_events is None or x_events.size(0) == 0:
        return torch.zeros(n_seg, 1, device=device)
        
    batch_idx = batch["event"].batch             # [total_events]
    n_graphs  = batch.num_graphs
    
    # Split events by graph index
    event_list = []
    max_len = 0
    for i in range(n_graphs):
        mask = (batch_idx == i)
        events_i = x_events[mask]
        event_list.append(events_i)
        if events_i.size(0) > max_len:
            max_len = events_i.size(0)
            
    if max_len == 0:
        return torch.zeros(n_seg, 1, device=device)
        
    # Pad sequences to max_len
    padded_events = torch.zeros(n_graphs, max_len, x_events.size(1), device=device)
    inter_times   = torch.zeros(n_graphs, max_len, device=device)
    lengths       = torch.zeros(n_graphs, dtype=torch.long, device=device)
    
    for i, events_i in enumerate(event_list):
        l = events_i.size(0)
        lengths[i] = l
        if l > 0:
            padded_events[i, :l, :] = events_i
            inter_times[i, :l]      = 0.5  # default inter-event time step
            
    forecast_dt = torch.ones(n_graphs, 1, device=device) * 30.0
    
    # Forward pass: shape [n_graphs, 1]
    rate = model(padded_events, inter_times, forecast_dt, lengths)
    
    # Broadcast graph-level rates back to segment-level nodes
    segment_batch = batch["segment"].batch       # [n_seg]
    return rate[segment_batch]                   # [n_seg, 1]


# ─────────────────────────────────────────────────────────────────────────────
# Baseline dispatcher
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline_model(model_name: str, config: Dict[str, Any],
                         train_loader: DataLoader, val_loader: DataLoader,
                         device: torch.device, output_dir: Path,
                         input_dim: int) -> None:

    if model_name == "lstm":
        from lstm_baseline import SeismicLSTM
        model = SeismicLSTM(input_dim=input_dim,
                            hidden_dim=config.get("hidden_dim", 128),
                            num_layers=config.get("num_layers", 2),
                            dropout=config.get("dropout", 0.15))
        config["input_dim"] = input_dim
        _baseline_train_loop(model, train_loader, val_loader, device,
                             output_dir, config, _lstm_forward)

    elif model_name == "gcn":
        from gcn_baseline import EuclideanGCNLSTM
        model = EuclideanGCNLSTM(input_dim=input_dim,
                                 hidden_dim=config.get("hidden_dim", 128),
                                 num_gcn_layers=config.get("num_gcn_layers", 3),
                                 dropout=config.get("dropout", 0.15))
        config["input_dim"] = input_dim
        _baseline_train_loop(model, train_loader, val_loader, device,
                             output_dir, config, _gcn_forward)

    elif model_name == "gat":
        from gat_baseline import GATSeismic
        model = GATSeismic(input_dim=input_dim,
                           hidden_dim=config.get("hidden_dim", 128),
                           num_gat_layers=config.get("num_gat_layers", 3),
                           num_heads=config.get("num_heads", 4),
                           dropout=config.get("dropout", 0.15))
        config["input_dim"] = input_dim
        _baseline_train_loop(model, train_loader, val_loader, device,
                             output_dir, config, _gat_forward)

    elif model_name == "seismoquakegnn":
        from seismoquakegnn import SeismoQuakeGNN
        model = SeismoQuakeGNN(input_dim=input_dim,
                               hidden_dim=config.get("hidden_dim", 128),
                               num_heads=config.get("num_heads", 4),
                               dropout=config.get("dropout", 0.15))
        config["input_dim"] = input_dim
        _baseline_train_loop(model, train_loader, val_loader, device,
                             output_dir, config, _seismoquakegnn_forward)

    elif model_name == "neural_hawkes":
        from neural_hawkes_baseline import NeuralHawkesSeismic
        model = NeuralHawkesSeismic(event_feat_dim=config.get("event_feat_dim", 3),
                                    hidden_dim=config.get("hidden_dim", 64),
                                    dropout=config.get("dropout", 0.15))
        _baseline_train_loop(model, train_loader, val_loader, device,
                             output_dir, config, _neural_hawkes_forward)

    else:
        logger.warning(f"No training loop defined for model: {model_name}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="GIFT Earthquake Forecasting — Training Script")
    parser.add_argument("--model", type=str, default="gift",
                        choices=["gift", "lstm", "xgboost", "gcn", "gat",
                                 "neural_hawkes", "seismoquakegnn", "etas", "poisson",
                                 "gift_euclidean", "gift_no_temporal", "gift_no_physics",
                                 "gift_single_edge", "gift_no_segment", "gift_no_coulomb"])
    parser.add_argument("--region", type=str, default="turkey",
                        choices=["turkey", "japan", "indonesia",
                                 "philippines", "chile"])
    parser.add_argument("--epochs",      type=int, default=100)
    parser.add_argument("--batch_size",  type=int, default=16)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--output_dir",  type=str,
                        default="."
                                "/05_Experiments/02_Benchmark_Comparison")
    args = parser.parse_args()

    set_seed(args.seed)
    device  = get_device()
    
    ablation_mode = None
    model_name = args.model
    if args.model.startswith("gift_"):
        ablation_mode = args.model[5:]
        model_name = "gift"
    
    out_dir = Path(args.output_dir) / args.region / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    config = GIFT.get_default_config()
    config["epochs"]     = args.epochs
    config["batch_size"] = args.batch_size
    config["seed"]       = args.seed
    config["ablation_mode"] = ablation_mode
    config["catalog_path"] = f"02_Data/03_Processed_Catalogs/cleaned_catalog_{args.region}.csv"
    if ablation_mode == "no_physics":
        config["coulomb_alpha"] = 0.0
    if args.config_path:
        with open(args.config_path) as f:
            config.update(json.load(f))

    logger.info(f"Model: {args.model} | Region: {args.region} | Device: {device}")

    # ── Load shared graph dataset ─────────────────────────────────────────
    dataset = GraphDataset(
        root=f"02_Data/07_Graph_Dataset_{args.region}",
        catalog_path=Path(f"02_Data/03_Processed_Catalogs/cleaned_catalog_{args.region}.csv"),
        features_path=Path(f"02_Data/03_Processed_Catalogs/features_{args.region}.csv"),
        coupling_path=Path(f"02_Data/04_InSAR_Processed/coupling_{args.region}.csv"),
        slide_step_days=7,
        forecast_window_days=30,
    )
    n          = len(dataset)
    n_train    = int(n * 0.70)
    n_val      = int(n * 0.15)
    train_ds   = dataset[:n_train]
    val_ds     = dataset[n_train:n_train + n_val]
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=config["batch_size"], shuffle=False)

    first       = dataset[0]
    config["event_feat_dim"] = first["event"].x.size(1)
    config["seg_feat_dim"]   = first["segment"].x.size(1)
    seg_dim     = config["seg_feat_dim"]

    logger.info(f"Dataset: {n} samples | Train: {n_train} | Val: {n_val}")
    logger.info(f"Feature dims — Event: {config['event_feat_dim']} | Seg: {seg_dim}")

    # ── Dispatch ─────────────────────────────────────────────────────────
    if model_name == "gift":
        train_gift_model(config, train_loader, val_loader, device, out_dir)

    elif model_name in ("lstm", "gcn", "gat", "seismoquakegnn", "neural_hawkes"):
        train_baseline_model(
            model_name=model_name, config=config,
            train_loader=train_loader, val_loader=val_loader,
            device=device, output_dir=out_dir, input_dim=seg_dim,
        )

    elif args.model == "xgboost":
        logger.info("XGBoost: use train_xgboost_optuna.py for Optuna-tuned training.")

    elif args.model in ("etas", "poisson"):
        logger.info(f"{args.model}: statistical baseline — no gradient training.")

    else:
        logger.warning(f"Unknown model: {args.model}")


if __name__ == "__main__":
    main()