from dataclasses import dataclass
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AeroCoefficients:
    cl: torch.Tensor        # (B,) Lift coefficient
    # (B,) Total drag coefficient (pressure + skin friction)
    cd: torch.Tensor
    cd_p: torch.Tensor      # (B,) Pressure drag coefficient
    cd_f: torch.Tensor      # (B,) Skin-friction drag coefficient
    l_over_d: torch.Tensor  # (B,) Aerodynamic efficiency L/D


def integrate_aerodynamic_forces(
    surf_coords: torch.Tensor,
    surf_cp: torch.Tensor,
    surf_cf: torch.Tensor,
    alpha_rad: torch.Tensor,
) -> AeroCoefficients:
    """
    Differentiable contour integration of surface Cp and Cf into wind-axis Cl and Cd.

    Args:
        surf_coords: (B, N_surf, 2) closed CCW contour (TE -> upper -> LE -> lower -> TE)
        surf_cp:     (B, N_surf) nodal pressure coefficient
        surf_cf:     (B, N_surf) nodal skin-friction coefficient
        alpha_rad:   (B,) angle of attack in radians
    """
    # Panel geometry
    tangents = surf_coords[:, 1:, :] - \
        surf_coords[:, :-1, :]  # (B, N_panels, 2)
    dx = tangents[..., 0]
    dy = tangents[..., 1]
    ds = torch.sqrt(dx ** 2 + dy ** 2 + 1e-16)

    # Outward unit normal for CCW contour
    nx = dy / ds
    ny = -dx / ds

    # Panel-averaged Cp and Cf (trapezoidal rule)
    cp_panel = 0.5 * (surf_cp[:, :-1] + surf_cp[:, 1:])
    cf_panel = 0.5 * (surf_cf[:, :-1] + surf_cf[:, 1:])

    # Pressure force: F_p = - \oint Cp * n ds
    fx_p = -(cp_panel * nx * ds).sum(dim=-1)
    fy_p = -(cp_panel * ny * ds).sum(dim=-1)

    # Downstream wall-shear tangent aligned with freestream direction e_inf = (cos a, sin a)
    cos_a = torch.cos(alpha_rad)
    sin_a = torch.sin(alpha_rad)
    t1_x, t1_y = ny, -nx
    dot_stream = t1_x * cos_a.unsqueeze(-1) + t1_y * sin_a.unsqueeze(-1)
    align_sign = torch.where(dot_stream >= 0.0, 1.0, -1.0)
    tx_flow = align_sign * t1_x
    ty_flow = align_sign * t1_y

    # Viscous force: F_v = \oint Cf * t_flow ds
    fx_v = (cf_panel * tx_flow * ds).sum(dim=-1)
    fy_v = (cf_panel * ty_flow * ds).sum(dim=-1)

    # Rotate body-axis forces into wind axes (Lift perpendicular to U_inf, Drag parallel)
    cl = -(fx_p + fx_v) * sin_a + (fy_p + fy_v) * cos_a
    cd_p = fx_p * cos_a + fy_p * sin_a
    cd_f = fx_v * cos_a + fy_v * sin_a
    cd = cd_p + cd_f
    l_over_d = cl / (cd.clamp(min=1e-4))

    return AeroCoefficients(cl=cl, cd=cd, cd_p=cd_p, cd_f=cd_f, l_over_d=l_over_d)


def compute_continuity_residual(
    model: nn.Module,
    vol_inputs: torch.Tensor,
    surf_inputs: torch.Tensor,
    field_std: torch.Tensor,
) -> torch.Tensor:
    """
    Computes mean squared divergence ||du/dx + dv/dy||^2 via exact autograd
    with respect to spatial coordinates (x, y).
    """
    vol_req = vol_inputs.detach().clone().requires_grad_(True)
    vol_pred, _ = model(vol_req, surf_inputs)

    u_phys = vol_pred[..., 0] * field_std[0]
    v_phys = vol_pred[..., 1] * field_std[1]

    grad_u = torch.autograd.grad(
        u_phys.sum(), vol_req, create_graph=True, retain_graph=True
    )[0]
    grad_v = torch.autograd.grad(
        v_phys.sum(), vol_req, create_graph=True, retain_graph=True
    )[0]

    du_dx = grad_u[..., 0]
    dv_dy = grad_v[..., 1]
    div = du_dx + dv_dy
    return (div ** 2).mean()


class CorvusPhysicsLoss(nn.Module):
    """
    Composite physics-informed aerodynamic loss:
      1. Relative L2 volume field error (u, v, Cp, nu_t)
      2. Surface Cp and Cf SmoothL1/MSE error
      3. Integrated Lift (Cl) and Drag (Cd) consistency loss
      4. Optional autograd continuity residual ||div(u)||^2
    """

    def __init__(
        self,
        w_field: float = 1.0,
        w_surf_cp: float = 2.5,
        w_surf_cf: float = 1.0,
        w_forces: float = 0.5,
        w_continuity: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_field = w_field
        self.w_surf_cp = w_surf_cp
        self.w_surf_cf = w_surf_cf
        self.w_forces = w_forces
        self.w_continuity = w_continuity

    @staticmethod
    def _relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff_norm = torch.linalg.norm(pred - target, dim=1)
        targ_norm = torch.linalg.norm(target, dim=1) + 1e-6
        return (diff_norm / targ_norm).mean()

    def forward(
        self,
        vol_pred: torch.Tensor,
        surf_pred: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        model: nn.Module | None = None,
        field_std: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        vol_target = batch["vol_targets_norm"]
        surf_cp_true = batch["surf_cp"]
        surf_cf_true = batch["surf_cf"]
        surf_coords = batch["surf_inputs"][..., :2]
        alpha_rad = batch["globals_phys"][:, 1]

        surf_cp_pred = surf_pred[..., 0]
        surf_cf_pred = surf_pred[..., 1]

        loss_field = self._relative_l2(vol_pred, vol_target)
        loss_cp = F.smooth_l1_loss(surf_cp_pred, surf_cp_true, beta=0.1)
        loss_cf = F.smooth_l1_loss(surf_cf_pred, surf_cf_true, beta=0.002)

        aero_pred = integrate_aerodynamic_forces(
            surf_coords, surf_cp_pred, surf_cf_pred, alpha_rad)
        aero_true = integrate_aerodynamic_forces(
            surf_coords, surf_cp_true, surf_cf_true, alpha_rad)
        loss_forces = (
            F.smooth_l1_loss(aero_pred.cl, aero_true.cl, beta=0.05)
            + 5.0 * F.smooth_l1_loss(aero_pred.cd, aero_true.cd, beta=0.005)
        )

        total = (
            self.w_field * loss_field
            + self.w_surf_cp * loss_cp
            + self.w_surf_cf * loss_cf
            + self.w_forces * loss_forces
        )

        metrics = {
            "loss_total": float(total.item()),
            "loss_field": float(loss_field.item()),
            "loss_cp": float(loss_cp.item()),
            "loss_forces": float(loss_forces.item()),
        }

        if self.w_continuity > 0.0 and model is not None and field_std is not None:
            loss_cont = compute_continuity_residual(
                model, batch["vol_inputs"], batch["surf_inputs"], field_std
            )
            total = total + self.w_continuity * loss_cont
            metrics["loss_continuity"] = float(loss_cont.item())
            metrics["loss_total"] = float(total.item())

        return total, metrics
