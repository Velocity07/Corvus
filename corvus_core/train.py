import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from corvus_core.data.dataset import CorvusAerodynamicDataset
from corvus_core.data.preprocess import (
    PreprocessConfig,
    generate_synthetic_verification_shards,
)
from corvus_core.models.baselines import FourierFeatureMLP, PointNetAerodynamicBaseline
from corvus_core.models.geofno import GeoFNO2D
from corvus_core.physics.losses import CorvusPhysicsLoss


@dataclass
class TrainConfig:
    model_type: str = "geofno"        # "geofno" | "mlp" | "pointnet"
    data_dir: str = "data/shards"
    save_dir: str = "artifacts/geofno"
    epochs: int = 30
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    latent_channels: int = 64
    grid_size: int = 32
    modes: int = 12
    num_layers: int = 4
    w_continuity: float = 1e-4
    seed: int = 42


def build_model(cfg: TrainConfig) -> Tuple[nn.Module, Dict[str, int]]:
    mtype = cfg.model_type.lower()
    if mtype == "geofno":
        kwargs = {
            "in_dim": 6,
            "latent_channels": cfg.latent_channels,
            "grid_size": cfg.grid_size,
            "modes": cfg.modes,
            "num_layers": cfg.num_layers,
        }
        return GeoFNO2D(**kwargs), kwargs
    if mtype == "mlp":
        kwargs = {"in_dim": 6, "hidden_dim": 128, "num_frequencies": 16}
        return FourierFeatureMLP(**kwargs), kwargs
    if mtype == "pointnet":
        kwargs = {"in_dim": 6, "hidden_dim": 128}
        return PointNetAerodynamicBaseline(**kwargs), kwargs
    raise ValueError(f"Unknown model_type: {cfg.model_type}")


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: CorvusPhysicsLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    steps = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        vol_pred, surf_pred = model(batch["vol_inputs"], batch["surf_inputs"])
        _, metrics = criterion(vol_pred, surf_pred, batch)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.0) + v
        steps += 1
    return {k: v / max(1, steps) for k, v in totals.items()}


def train_surrogate(cfg: TrainConfig) -> Dict[str, object]:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = Path(cfg.data_dir)
    save_path = Path(cfg.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    train_ds = CorvusAerodynamicDataset(data_path, split="train")
    val_ds = CorvusAerodynamicDataset(data_path, split="val")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model, model_kwargs = build_model(cfg)
    model = model.to(device)
    field_std = train_ds.field_std.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.02
    )

    with open(data_path / "norm_stats.json", "r", encoding="utf-8") as fp:
        norm_stats = json.load(fp)

    best_val_loss = float("inf")
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        # Activate autograd continuity residual in the second half of training
        active_cont = cfg.w_continuity if epoch > (cfg.epochs // 2) else 0.0
        criterion = CorvusPhysicsLoss(w_continuity=active_cont)

        train_totals: Dict[str, float] = {}
        steps = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)

            vol_pred, surf_pred = model(
                batch["vol_inputs"], batch["surf_inputs"])
            loss, metrics = criterion(
                vol_pred, surf_pred, batch, model=model, field_std=field_std
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            for k, v in metrics.items():
                train_totals[k] = train_totals.get(k, 0.0) + v
            steps += 1

        scheduler.step()
        train_metrics = {k: v / max(1, steps) for k, v in train_totals.items()}
        val_criterion = CorvusPhysicsLoss(w_continuity=0.0)
        val_metrics = evaluate_epoch(model, val_loader, val_criterion, device)

        record = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(record)

        if val_metrics["loss_total"] < best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            torch.save(
                {
                    "model_type": cfg.model_type.lower(),
                    "model_kwargs": model_kwargs,
                    "model_state_dict": model.state_dict(),
                    "norm_stats": norm_stats,
                    "train_config": asdict(cfg),
                    "best_val_metrics": val_metrics,
                },
                save_path / "best.pt",
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(
                f"[{cfg.model_type.upper()}] Epoch {epoch:03d}/{cfg.epochs:03d} | "
                f"Train Loss: {train_metrics['loss_total']:.4f} | "
                f"Val Loss: {val_metrics['loss_total']:.4f} | "
                f"Val Cp: {val_metrics['loss_cp']:.4f}"
            )

    elapsed = time.perf_counter() - t_start
    with open(save_path / "history.json", "w", encoding="utf-8") as fp:
        json.dump(history, fp, indent=2)

    return {
        "best_val_loss": best_val_loss,
        "elapsed_sec": elapsed,
        "checkpoint": str(save_path / "best.pt"),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Project Corvus Aerodynamic Surrogate")
    parser.add_argument("--model", type=str, default="geofno",
                        choices=["geofno", "mlp", "pointnet"])
    parser.add_argument("--data-dir", type=str, default="data/shards")
    parser.add_argument("--save-dir", type=str, default="artifacts/geofno")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--w-continuity", type=float, default=1e-4)
    parser.add_argument(
        "--auto-generate-demo",
        action="store_true",
        help="Generate local verification shards if --data-dir does not exist yet.",
    )
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    if args.auto_generate_demo and not (data_path / "norm_stats.json").exists():
        print(f"Generating verification shards at {data_path}...")
        generate_synthetic_verification_shards(
            data_path, num_samples=48, config=PreprocessConfig(num_volume_nodes=1024)
        )

    cfg = TrainConfig(
        model_type=args.model,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        w_continuity=args.w_continuity,
    )
    res = train_surrogate(cfg)
    print(
        f"Training complete in {res['elapsed_sec']:.1f}s -> {res['checkpoint']}")


if __name__ == "__main__":
    main()
