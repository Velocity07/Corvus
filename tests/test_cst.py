import torch
from corvus_core.geometry.cst import CSTAirfoil


def naca_4digit_symmetric(x: torch.Tensor, t: float = 0.12) -> torch.Tensor:
    """Analytical NACA 00XX half-thickness formula."""
    return 5.0 * t * (
        0.2969 * torch.sqrt(x.clamp(min=0.0))
        - 0.1260 * x
        - 0.3516 * (x ** 2)
        + 0.2843 * (x ** 3)
        - 0.1036 * (x ** 4)
    )


def test_cst_fit_normals_and_autograd():
    cst = CSTAirfoil(order=5, num_points=129)
    x_ref = cst.x.clone()
    y_ref = naca_4digit_symmetric(x_ref, t=0.12)

    # 1. Fit CST weights to NACA 0012
    w_fit = cst.fit_coordinates(x_ref, y_ref, -y_ref)
    assert w_fit.shape == (12,)

    # 2. Forward pass with autograd enabled
    w = w_fit.clone().detach().requires_grad_(True)
    contour = cst(w)

    # Check reconstruction accuracy (< 5e-4 max error)
    max_err = torch.max(torch.abs(contour.y_upper[0] - y_ref)).item()
    assert max_err < 5e-4, f"CST reconstruction error too high: {max_err}"

    # Check thickness-to-chord ratio (~0.12)
    tc = cst.max_thickness(w)[0].item()
    assert abs(tc - 0.12) < 1e-3, f"Expected t/c ~ 0.12, got {tc}"

    # 3. Verify outward unit normals (norm == 1, upper ny > 0, lower ny < 0)
    norms = torch.linalg.norm(contour.panel_normals[0], dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    mid = cst.num_points - 1
    # Exclude extreme LE/TE edge panels and check upper surface ny > 0, lower ny < 0
    assert (contour.panel_normals[0, 5: mid - 5, 1] > 0).all()
    assert (contour.panel_normals[0, mid + 5: -5, 1] < 0).all()

    # 4. Verify end-to-end autograd back to CST weights
    mock_cp = -contour.panel_centers[..., 1]  # dummy pressure field
    lift_proxy = - \
        (mock_cp * contour.panel_normals[..., 1] * contour.panel_lengths).sum()
    loss = lift_proxy + 0.1 * cst.smoothness_penalty(w)
    loss.backward()

    assert w.grad is not None
    assert torch.linalg.norm(w.grad).item() > 0.0
