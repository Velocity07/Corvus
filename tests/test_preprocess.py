from pathlib import Path
import torch
from torch.utils.data import DataLoader

from corvus_core.data.preprocess import (
    PreprocessConfig,
    generate_synthetic_verification_shards,
)
from corvus_core.data.dataset import CorvusAerodynamicDataset


def test_shard_generation_and_dataloader(tmp_path: Path):
    cfg = PreprocessConfig(num_volume_nodes=512,
                           num_surface_half_points=65, seed=7)
    counts = generate_synthetic_verification_shards(
        tmp_path, num_samples=12, config=cfg)

    assert counts["train"] == 9
    assert counts["val"] == 1
    assert counts["test"] == 2
    assert (tmp_path / "norm_stats.json").exists()

    train_ds = CorvusAerodynamicDataset(tmp_path, split="train")
    loader = DataLoader(train_ds, batch_size=3, shuffle=True)
    batch = next(iter(loader))

    assert batch["vol_inputs"].shape == (3, 512, 6)
    assert batch["vol_targets_norm"].shape == (3, 512, 4)
    assert batch["surf_inputs"].shape == (3, 129, 6)
    assert batch["surf_cp"].shape == (3, 129)
    assert batch["cst_weights"].shape == (3, 12)
    assert not torch.isnan(batch["vol_inputs"]).any()
    assert not torch.isnan(batch["surf_cp"]).any()
