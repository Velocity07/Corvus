import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from corvus_core.data.dataset import CorvusAerodynamicDataset
from corvus_core.models.baselines import FourierFeatureMLP, PointNetAerodynamicBaseline
from corvus_core.models.geofno import GeoFNO2D
from corvus_core.physics.losses import integrate_aerodynamic_forces


def load_trained_model(checkpoint_path: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mtype = ckpt["model_type"]
    kwargs = ckpt["model_kwargs"]
    if mtype == "geofno":
        model = GeoFNO2D(**kwargs)
    elif mtype == "mlp":
        model = FourierFeatureMLP(**kwargs)
    elif mtype == "pointnet":
        model = PointNetAerodynamicBaseline(**kwargs)
    else:
        raise ValueError(f"Unsupported checkpoint model_type: {mtype}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    data_dir: str | Path,
    classical_cfd_sec: float = 180.0,
) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_trained_model(checkpoint_path, device)
    test_ds = CorvusAerodynamicDataset(data_dir, split="test")
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    vol_rel_l2 = []
    cp_rel_l2 = []
    cl_abs_err = []
    cd_counts_err = []
    latencies_ms = []

    # Warmup
    sample = next(iter(loader))
    _ = model(sample["vol_inputs"].to(device),
              sample["surf_inputs"].to(device))

    for batch in loader:
        vol_in = batch["vol_inputs"].to(device)
        surf_in = batch["surf_inputs"].to(device)
        vol_true = batch["vol_targets_norm"].to(device)
        surf_cp_true = batch["surf_cp"].to(device)
        surf_cf_true = batch["surf_cf"].to(device)
        surf_xy = surf_in[..., :2]
        alpha_rad = batch["globals_phys"][:, 1].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        vol_pred, surf_pred = model(vol_in, surf_in)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        surf_cp_pred = surf_pred[..., 0]
        surf_cf_pred = surf_pred[..., 1].clamp(min=0.0)

        v_err = torch.linalg.norm(vol_pred - vol_true) / \
            (torch.linalg.norm(vol_true) + 1e-6)
        c_err = torch.linalg.norm(
            surf_cp_pred - surf_cp_true) / (torch.linalg.norm(surf_cp_true) + 1e-6)
        vol_rel_l2.append(float(v_err.item()) * 100.0)
        cp_rel_l2.append(float(c_err.item()) * 100.0)

        aero_pred = integrate_aerodynamic_forces(
            surf_xy, surf_cp_pred, surf_cf_pred, alpha_rad)
        aero_true = integrate_aerodynamic_forces(
            surf_xy, surf_cp_true, surf_cf_true, alpha_rad)

        cl_abs_err.append(float(torch.abs(aero_pred.cl - aero_true.cl).item()))
        # 1 drag count = 1e-4 in Cd
        cd_counts_err.append(
            float(torch.abs(aero_pred.cd - aero_true.cd).item()) * 1e4)

    mean_latency_ms = float(np.mean(latencies_ms))
    speedup = (classical_cfd_sec * 1000.0) / max(mean_latency_ms, 1e-4)

    return {
        "model_type": ckpt["model_type"],
        "vol_rel_l2_pct": float(np.mean(vol_rel_l2)),
        "surf_cp_rel_l2_pct": float(np.mean(cp_rel_l2)),
        "cl_mae": float(np.mean(cl_abs_err)),
        "cd_mae_counts": float(np.mean(cd_counts_err)),
        "latency_ms": mean_latency_ms,
        "speedup_vs_rans": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Corvus Surrogates on Physics Metrics")
    parser.add_argument("--data-dir", type=str, default="data/shards")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--out-json", type=str,
                        default="benchmarks/pareto_results.json")
    args = parser.parse_args()

    results: List[Dict[str, float]] = []
    print("\n| Model | Vol Rel L2 (%) | Surf Cp L2 (%) | |dCl| MAE | Drag Err (counts) | Latency (ms) | Speedup vs RANS |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for ckpt_path in args.checkpoints:
        res = evaluate_checkpoint(ckpt_path, args.data_dir)
        results.append(res)
        print(
            f"| {res['model_type'].upper()} | "
            f"{res['vol_rel_l2_pct']:.2f}% | "
            f"{res['surf_cp_rel_l2_pct']:.2f}% | "
            f"{res['cl_mae']:.4f} | "
            f"{res['cd_mae_counts']:.1f} | "
            f"{res['latency_ms']:.2f} ms | "
            f"{res['speedup_vs_rans']:,.0f}x |"
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)


if __name__ == "__main__":
    main()
