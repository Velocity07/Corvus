import math
import torch

from corvus_core.geometry.cst import CSTAirfoil
from corvus_core.models.geofno import GeoFNO2D
from corvus_core.models.baselines import FourierFeatureMLP, PointNetAerodynamicBaseline
from corvus_core.physics.losses import (
    CorvusPhysicsLoss,
    integrate_aerodynamic_forces,
)


def test_models_forward_and_ablation_shapes():
    vol_in = torch.randn(2, 256, 6)
    surf_in = torch.randn(2, 129, 6)

    for model in [
        GeoFNO2D(latent_channels=32, grid_size=16, modes=6, num_layers=2),
        FourierFeatureMLP(hidden_dim=64, num_frequencies=8),
        PointNetAerodynamicBaseline(hidden_dim=64),
    ]:
        vp, sp = model(vol_in, surf_in)
        assert vp.shape == (2, 256, 4)
        assert sp.shape == (2, 129, 2)
        assert not torch.isnan(vp).any()
        assert not torch.isnan(sp).any()


def test_aerodynamic_force_integration_physics():
    cst = CSTAirfoil(order=5, num_points=65)
    w_sym = torch.tensor(
        [[0.17, 0.16, 0.15, 0.14, 0.13, 0.12,
          0.17, 0.16, 0.15, 0.14, 0.13, 0.12]],
        dtype=torch.float32,
    )
    contour = cst(w_sym)
    coords = contour.coords  # (1, 129, 2)
    alpha_zero = torch.tensor([0.0])

    # 1. Symmetric Cp distribution at alpha=0 -> Cl must be ~0
    cp_sym = -0.5 * (1.0 - coords[..., 0])
    cf_zero = torch.zeros_like(cp_sym)
    aero_sym = integrate_aerodynamic_forces(
        coords, cp_sym, cf_zero, alpha_zero)
    assert abs(aero_sym.cl.item()) < 1e-5

    # 2. Upper surface suction (y > 0 -> Cp < 0) -> positive lift Cl > 0
    cp_cambered = -1.2 * coords[..., 1]
    aero_lift = integrate_aerodynamic_forces(
        coords, cp_cambered, cf_zero, alpha_zero)
    assert aero_lift.cl.item() > 0.05


def test_end_to_end_cst_to_geofno_autograd_and_continuity():
    cst = CSTAirfoil(order=5, num_points=65)
    model = GeoFNO2D(latent_channels=32, grid_size=16, modes=6, num_layers=2)
    criterion = CorvusPhysicsLoss(w_continuity=0.1)

    w = torch.full((1, 12), 0.15, requires_grad=True)
    contour = cst(w)
    surf_xy = contour.coords  # (1, 129, 2)
    n_surf = surf_xy.shape[1]

    globals_phys = torch.tensor([[0.65, math.radians(3.0), 6.5]])
    g_norm = torch.zeros_like(globals_phys)

    surf_inputs = torch.cat(
        [surf_xy, torch.zeros(1, n_surf, 1), g_norm.unsqueeze(
            1).expand(-1, n_surf, -1)],
        dim=-1,
    )
    vol_inputs = torch.randn(1, 128, 6)

    batch = {
        "vol_inputs": vol_inputs,
        "vol_targets_norm": torch.randn(1, 128, 4),
        "surf_inputs": surf_inputs,
        "surf_cp": torch.zeros(1, n_surf),
        "surf_cf": torch.zeros(1, n_surf),
        "globals_phys": globals_phys,
    }

    vol_pred, surf_pred = model(vol_inputs, surf_inputs)
    loss, metrics = criterion(
        vol_pred, surf_pred, batch, model=model, field_std=torch.ones(4)
    )
    loss.backward()

    assert "loss_continuity" in metrics
    assert w.grad is not None
    assert torch.linalg.norm(w.grad).item() > 0.0
