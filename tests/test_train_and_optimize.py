from pathlib import Path
import torch

from benchmarks.pareto_eval import evaluate_checkpoint, load_trained_model
from corvus_core.data.preprocess import (
    PreprocessConfig,
    generate_synthetic_verification_shards,
)
from corvus_core.optimize.inverse_design import (
    InverseAirfoilOptimizer,
    export_selig_dat,
)
from corvus_core.train import TrainConfig, train_surrogate


def test_end_to_end_train_eval_and_inverse_design(tmp_path: Path):
    data_dir = tmp_path / "shards"
    save_dir = tmp_path / "artifacts"

    # 1. Generate compact shards
    generate_synthetic_verification_shards(
        data_dir,
        num_samples=16,
        config=PreprocessConfig(num_volume_nodes=256,
                                num_surface_half_points=65, seed=11),
    )

    # 2. Train GeoFNO2D for a short run
    cfg = TrainConfig(
        model_type="geofno",
        data_dir=str(data_dir),
        save_dir=str(save_dir),
        epochs=6,
        batch_size=4,
        latent_channels=32,
        grid_size=16,
        modes=6,
        num_layers=2,
        w_continuity=0.05,
    )
    train_res = train_surrogate(cfg)
    ckpt_path = Path(train_res["checkpoint"])
    assert ckpt_path.exists()

    # 3. Run Physics Pareto Evaluation
    metrics = evaluate_checkpoint(ckpt_path, data_dir)
    assert metrics["latency_ms"] > 0.0
    assert metrics["speedup_vs_rans"] > 100.0
    assert "cd_mae_counts" in metrics

    # 4. Run Differentiable Inverse Airfoil Shape Optimization
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_trained_model(ckpt_path, device)
    optimizer = InverseAirfoilOptimizer(
        model=model, norm_stats=ckpt["norm_stats"], device=device)

    w_naca0012 = torch.tensor(
        [0.171, 0.158, 0.145, 0.135, 0.125, 0.118,
         0.171, 0.158, 0.145, 0.135, 0.125, 0.118],
        dtype=torch.float32,
    )
    opt_res = optimizer.optimize(
        initial_weights=w_naca0012,
        mach=0.65,
        alpha_deg=3.0,
        reynolds=5.0e6,
        steps=20,
        min_thickness=0.115,
    )

    assert opt_res.max_thickness >= 0.112
    assert opt_res.optimized_l_over_d >= opt_res.initial_l_over_d - 1e-3

    # 5. Export Selig .dat file for SU2 / OpenFOAM verification
    dat_path = tmp_path / "corvus_opt.dat"
    export_selig_dat(opt_res.optimized_coords, dat_path)
    assert dat_path.exists()
    lines = dat_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "Corvus-Opt-01"
    assert len(lines) == 258  # 1 header + 257 closed contour points
