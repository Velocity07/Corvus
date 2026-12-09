import argparse
import json
from pathlib import Path

import torch

from benchmarks.pareto_eval import evaluate_checkpoint, load_trained_model
from corvus_core.data.preprocess import PreprocessConfig, process_airfrans_root
from corvus_core.optimize.inverse_design import InverseAirfoilOptimizer, export_selig_dat
from corvus_core.train import TrainConfig, train_surrogate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full AirfRANS preprocessing, 3-model ablation training, and inverse design verification."
    )
    parser.add_argument("--airfrans-raw", type=str,
                        default="/kaggle/working/airfrans_raw")
    parser.add_argument("--shards-dir", type=str,
                        default="/kaggle/working/corvus_shards")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    raw_dir = Path(args.airfrans_raw)
    shards_dir = Path(args.shards_dir)
    artifacts_dir = Path(args.artifacts_dir)

    # 1. Download official AirfRANS dataset if not present
    if not raw_dir.exists():
        import airfrans as af
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading AirfRANS dataset to {raw_dir}...")
        af.dataset.download(root=str(raw_dir),
                            file_name="Dataset", unzip=True, OpenFOAM=False)

    # Find extracted Dataset folder
    dataset_root = raw_dir / \
        "Dataset" if (raw_dir / "Dataset").exists() else raw_dir

    # 2. Preprocess into boundary-layer-weighted .npz shards (~400 MB)
    if not (shards_dir / "norm_stats.json").exists():
        print("Preprocessing AirfRANS meshes into boundary-layer-weighted shards...")
        counts = process_airfrans_root(
            airfrans_root=dataset_root,
            output_dir=shards_dir,
            task="full",
            config=PreprocessConfig(
                num_volume_nodes=4096, boundary_layer_fraction=0.70),
        )
        print(f"Shard split counts: {counts}")

    # 3. Train Geo-FNO and two ablation baselines on identical splits
    checkpoints = []
    for model_name in ["mlp", "pointnet", "geofno"]:
        save_dir = artifacts_dir / model_name
        cfg = TrainConfig(
            model_type=model_name,
            data_dir=str(shards_dir),
            save_dir=str(save_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=2e-3,
            latent_channels=64,
            grid_size=32,
            modes=12,
            num_layers=4,
            w_continuity=1e-4,
        )
        res = train_surrogate(cfg)
        checkpoints.append(res["checkpoint"])

    # 4. Evaluate all three models on held-out test split
    results = [evaluate_checkpoint(ckpt, shards_dir) for ckpt in checkpoints]
    out_json = Path("benchmarks/pareto_results_airfrans.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)

    print("\n=== AIRFRANS ABLATION TABLE (PASTE INTO README & PAPER) ===")
    print("| Model | Vol Rel L2 (%) | Surf Cp L2 (%) | |dCl| MAE | Drag Err (counts) | Latency (ms) | Speedup vs RANS |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['model_type'].upper()} | {r['vol_rel_l2_pct']:.2f}% | "
            f"{r['surf_cp_rel_l2_pct']:.2f}% | {r['cl_mae']:.4f} | "
            f"{r['cd_mae_counts']:.1f} | {r['latency_ms']:.2f} ms | {r['speedup_vs_rans']:,.0f}x |"
        )

    # 5. Run differentiable inverse optimization from NACA 0012 and export Selig .dat
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geofno_model, ckpt = load_trained_model(
        artifacts_dir / "geofno" / "best.pt", device)
    opt = InverseAirfoilOptimizer(
        model=geofno_model, norm_stats=ckpt["norm_stats"], device=device)

    w_naca0012 = torch.tensor(
        [0.171, 0.158, 0.145, 0.135, 0.125, 0.118,
         0.171, 0.158, 0.145, 0.135, 0.125, 0.118],
        dtype=torch.float32,
    )
    opt_res = opt.optimize(
        initial_weights=w_naca0012,
        mach=0.25,
        alpha_deg=4.0,
        reynolds=3.0e6,
        steps=100,
        min_thickness=0.115,
    )
    export_selig_dat(opt_res.optimized_coords,
                     "benchmarks/su2_verify/corvus_opt_airfoil.dat")
    print(
        f"\nInverse Design L/D: {opt_res.initial_l_over_d:.2f} -> {opt_res.optimized_l_over_d:.2f} "
        f"(t/c = {opt_res.max_thickness:.3f}) | Exported to benchmarks/su2_verify/corvus_opt_airfoil.dat"
    )


if __name__ == "__main__":
    main()
